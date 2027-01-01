# surgery/pairs.jl — CPU surgery stage.

@inline function _probe_in_closed_contour(probe, c::PVContour, periodic, Lx, Ly)
    # Spanning contours do not define a closed interior in the local surgery sense.
    is_spanning(c) && return false
    return _probe_in_polygon(probe, nnodes(c), i -> c.nodes[i], periodic, Lx, Ly)
end

function _point_in_closed_contour(pt::SVector{2,T}, c::PVContour{T},
                                   domain::AbstractDomain) where {T}
    periodic, Lx, Ly = _flat_surgery_domain(domain, T)
    probe = (zero(T), zero(T), pt[1], pt[2])
    return _probe_in_closed_contour(probe, c, periodic, Lx, Ly)
end

# Orientation sign of each closed contour: a clockwise contour with jump q
# bounds a region of -q (the documented inner-boundary form), so local PV
# levels must weight each enclosing contour by it.
_contour_orientation_signs(contours::Vector{PVContour{T}}) where {T} =
    T[is_spanning(c) ? zero(T) : sign(vortex_area(c)) for c in contours]

# Only merges may translate one segment relative to the other. A split
# must use the actual neck of the closed contour, never a periodic copy.
@inline function _contact_segments(ci, a, b, cj, c, d, periodic, Lx, Ly)
    (!periodic || ci == cj) && return a, b, c, d
    if ci < cj
        cx, cy, dx, dy = _flat_contact_image(a[1], a[2], b[1], b[2],
                                              c[1], c[2], d[1], d[2], Lx, Ly)
        return a, b, SVector(cx, cy), SVector(dx, dy)
    end
    ax, ay, bx, by = _flat_contact_image(c[1], c[2], d[1], d[2],
                                          a[1], a[2], b[1], b[2], Lx, Ly)
    return SVector(ax, ay), SVector(bx, by), c, d
end

"""
    find_close_segments(contours, spatial_index, δ[, domain])

Find pairs of contour segments in node-to-segment contact: an endpoint of one
segment lies within `δ` of the other straight segment (Dritschel's surgery
condition, `_surgery_contact_distance2`). This is not the full
segment-to-segment distance: two segments that cross while all four endpoints
are farther than `δ` from the opposite segment are not reported. The spatial
index is used for candidate filtering.
Returns vector of `(ci, i, cj, j)` tuples where `i`,`j` are segment indices
(each segment goes from node `i` to `next_node(c, i)`).

A pair is reported only if
- same contour: the segments are more than two segments apart along it (and,
  in a periodic domain, the contact is not with the contour's own image);
- different contours: the PV jumps agree, both far sides have the same
  direction relative to traversal and bound the same PV level;
- the pair is not two parts of one reconnection stitch: a labelled corner
  endpoint of one segment must not coincide with a node within two nodes of
  the other segment (`_flat_stitch_protected`). This keeps a fresh split or
  merge from being undone on the next pass, while corners with no coincident
  partner — promoted high-curvature corners on either side of a thin neck, or
  a stitch corner approached by a distant contour part — reconnect normally.

For `PeriodicDomain`, minimum-image distances are used so that segments
close across the periodic boundary are correctly detected.
"""
function find_close_segments(contours::Vector{PVContour{T}}, idx::SpatialIndex{T}, δ,
                            domain::AbstractDomain=UnboundedDomain()) where {T}
    δ = T(δ)
    bin_size = idx.bin_size
    # Every contact has an endpoint. The closest indexed sample on the
    # opposing segment may be another half bin beyond the cutoff.
    radius = ceil(Int, δ / bin_size + T(0.5))
    close_pairs = Tuple{Int,Int,Int,Int}[]
    δ2 = δ^2
    # Compact deduplication: encode each canonical pair as a UInt64 when indices
    # fit in 16 bits (covers up to 65535 contours × 65535 nodes each).  This
    # halves the per-entry memory vs Set{Tuple{Int,Int,Int,Int}} and speeds
    # hashing.  Fall back to the tuple Set for (impractically) large problems.
    max_idx = 0

    for c in contours
        max_idx = max(max_idx, nnodes(c))
    end

    use_compact = length(contours) <= typemax(UInt16) && max_idx <= typemax(UInt16)
    seen_compact = use_compact ? Set{UInt64}() : nothing
    seen_tuple = use_compact ? nothing : Set{Tuple{Int,Int,Int,Int}}()
    side_cache = Dict{Tuple{Int,Int,Bool}, BitVector}()
    orientation = _contour_orientation_signs(contours)
    periodic, Lx, Ly = _flat_surgery_domain(domain, T)

    @inline function _pair_seen(ci, i, cj, j)
        a, b, c_idx, d = (ci, i) < (cj, j) ? (ci, i, cj, j) : (cj, j, ci, i)
        if use_compact
            key = (UInt64(a) << 48) | (UInt64(b) << 32) | (UInt64(c_idx) << 16) | UInt64(d)
            return key in seen_compact::Set{UInt64}
        else
            return (a, b, c_idx, d) in seen_tuple::Set{Tuple{Int,Int,Int,Int}}
        end
    end

    @inline function _pair_insert!(ci, i, cj, j)
        a, b, c_idx, d = (ci, i) < (cj, j) ? (ci, i, cj, j) : (cj, j, ci, i)
        if use_compact
            key = (UInt64(a) << 48) | (UInt64(b) << 32) | (UInt64(c_idx) << 16) | UInt64(d)
            push!(seen_compact::Set{UInt64}, key)
        else
            push!(seen_tuple::Set{Tuple{Int,Int,Int,Int}}, (a, b, c_idx, d))
        end
    end

    function _cached_enclosing(ci, i, side::T)
        return get!(side_cache, (ci, i, side > zero(T))) do
            a = contours[ci].nodes[i]
            b = next_node(contours[ci], i)
            probe = _side_probe(a[1], a[2], b[1], b[2], side, δ)
            BitVector(_probe_in_closed_contour(probe, c, periodic, Lx, Ly) for c in contours)
        end
    end

    # Dritschel's merge condition: the two parts must bound the same fluid
    # level on their far sides (away from the gap between them). For matching
    # jumps those sides must both be on the left or both on the right. With
    # offset tips the probes can otherwise both land in exterior fluid even
    # for counter-rotating patches.
    @inline function _same_far_side_q(ci, i, ai, bi, cj, j, aj, bj)
        mid_i = (ai + bi) / 2
        mid_j = (aj + bj) / 2
        side_i = _flat_far_side(ai[1], ai[2], bi[1], bi[2], mid_j[1], mid_j[2])
        side_j = _flat_far_side(aj[1], aj[2], bj[1], bj[2], mid_i[1], mid_i[2])
        side_i == side_j || return false
        mask_i = _cached_enclosing(ci, i, side_i)
        mask_j = _cached_enclosing(cj, j, side_j)
        return _same_side_level(contours[ci].pv, contours[cj].pv, length(contours),
                                k -> mask_i[k], k -> mask_j[k],
                                k -> orientation[k] * contours[k].pv)
    end

    for (ci, c) in enumerate(contours)
        is_spanning(c) && continue
        nc = nnodes(c)
        getnode_i = l -> (c.nodes[l][1], c.nodes[l][2])
        corner_i = l -> c.corners[l]
        for i in 1:nc
            a_i = c.nodes[i]
            b_i = next_node(c, i)
            query_bins = Tuple{Int,Int}[]
            for endpoint in (a_i, b_i)
                pt = wrap_node(endpoint, domain)
                bx = floor(Int, pt[1] / bin_size)
                by = floor(Int, pt[2] / bin_size)
                for dbx in -radius:radius, dby in -radius:radius
                    key = (bx + dbx, by + dby)
                    key in query_bins || push!(query_bins, key)
                end
            end

            for key in query_bins
                haskey(idx.bins, key) || continue
                for (cj, j) in idx.bins[key]
                    # Canonical ordering to avoid duplicates
                    _pair_seen(ci, i, cj, j) && continue
                    pair = (ci, i) < (cj, j) ? (ci, i, cj, j) : (cj, j, ci, i)
                    # The index omits spanning contours.
                    if ci == cj
                        ncj = nnodes(contours[cj])
                        dist_along = min(abs(i - j), ncj - abs(i - j))
                        dist_along <= 2 && continue
                    else
                        _same_surgery_pv(contours[ci].pv, contours[cj].pv) || continue
                    end

                    a_j = contours[cj].nodes[j]
                    b_j = next_node(contours[cj], j)

                    a_i_img, b_i_img, a_j_img, b_j_img = _contact_segments(
                        ci, a_i, b_i, cj, a_j, b_j, periodic, Lx, Ly)
                    _surgery_contact_distance2(a_i_img, b_i_img, a_j_img, b_j_img) < δ2 || continue

                    if ci != cj
                        _same_far_side_q(ci, i, a_i_img, b_i_img,
                                         cj, j, a_j_img, b_j_img) || continue
                    end
                    # Leave the two sides of one reconnection stitch alone
                    # (see `_flat_stitch_protected`).
                    c_j = contours[cj]
                    _flat_stitch_protected(
                        getnode_i, corner_i, nc, i,
                        l -> (c_j.nodes[l][1], c_j.nodes[l][2]),
                        l -> c_j.corners[l], nnodes(c_j), j,
                        ci == cj, δ, periodic, Lx, Ly) && continue
                    _pair_insert!(ci, i, cj, j)
                    push!(close_pairs, pair)
                end
            end
        end
    end

    return close_pairs
end

function _close_pair_distance2(contours::Vector{PVContour{T}},
                               pair::Tuple{Int,Int,Int,Int},
                               domain::AbstractDomain=UnboundedDomain()) where {T}
    # Recompute the same endpoint-to-segment surgery distance used during
    # candidate discovery. This is used only for ranking selected pairs.
    ci, i, cj, j = pair
    c_i = contours[ci]
    c_j = contours[cj]
    a_i = c_i.nodes[i]

    b_i = next_node(c_i, i)
    a_j = c_j.nodes[j]
    b_j = next_node(c_j, j)

    periodic, Lx, Ly = _flat_surgery_domain(domain, T)
    a_i_img, b_i_img, a_j_img, b_j_img = _contact_segments(
        ci, a_i, b_i, cj, a_j, b_j, periodic, Lx, Ly)
    return _surgery_contact_distance2(a_i_img, b_i_img, a_j_img, b_j_img)
end

# A symmetric neck can produce two equally close contacts. Rounding from
# the remesh scans and the squared distance can reverse their order across
# backends. Sort by distance first, then by canonical indices within a
# narrow band of its minimum. Anchoring each band avoids a non-transitive
# approximate comparison and prevents a chain of ties spanning a wide gap.
function _sort_reconnection_candidates!(ranked)
    sort!(ranked)
    lo = 1
    while lo <= length(ranked)
        d2 = first(ranked[lo])
        tol = 256 * eps(typeof(d2)) * d2
        hi = lo
        while hi < length(ranked) && first(ranked[hi + 1]) - d2 <= tol
            hi += 1
        end
        if first(ranked[hi]) != d2
            sort!(view(ranked, lo:hi); by=Base.tail)
        end
        lo = hi + 1
    end
    return ranked
end

function _select_reconnection_pairs(contours::Vector{PVContour{T}},
                                    close_pairs::Vector{Tuple{Int,Int,Int,Int}},
                                    domain::AbstractDomain=UnboundedDomain()) where {T}
    isempty(close_pairs) && return close_pairs

    # Sort by physical proximity so the most urgent contacts are handled before
    # weaker candidates that may disappear after remeshing.
    ranked = Vector{Tuple{T,Tuple{Int,Int,Int,Int}}}(undef, length(close_pairs))
    for (k, pair) in pairs(close_pairs)
        ranked[k] = (_close_pair_distance2(contours, pair, domain), pair)
    end
    _sort_reconnection_candidates!(ranked)

    # Process the closest independent reconnections first.  Limiting each
    # contour to one reconnect per pass avoids repeated local surgery on the
    # same bridge before remeshing has removed near-duplicate stitch nodes.
    used_contours = Set{Int}()
    selected = Tuple{Int,Int,Int,Int}[]
    sizehint!(selected, min(length(close_pairs), length(contours)))

    for (_, pair) in ranked
        ci, _, cj, _ = pair
        (ci in used_contours || cj in used_contours) && continue
        push!(selected, pair)
        push!(used_contours, ci)
        push!(used_contours, cj)
    end

    return selected
end
