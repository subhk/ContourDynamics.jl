# surgery/cleanup.jl — CPU surgery stage.

# ── Filament Removal ─────────────────────────────────────

function _contour_perimeter(c::PVContour{T}) where {T}
    # Perimeter bounds how many nodes fit on the contour at spacing μ.
    n = nnodes(c)
    n < 2 && return zero(T)
    perimeter = zero(T)
    @inbounds for i in 1:n
        d = next_node(c, i) - c.nodes[i]
        perimeter += sqrt(d[1]^2 + d[2]^2)
    end
    return perimeter
end

# Whether a labelled-corner contour is unresolved reconnection debris. Every
# clause is bounded by the remeshing resolution, so a contour the mesh can
# still represent is never discarded here, however thin it is:
#
#   * four or fewer nodes (Dritschel 1988);
#   * area at most μ²: smaller than one cell of the finest mesh;
#   * perimeter below 4μ: fewer than four nodes fit even at the finest spacing;
#   * mean width 2A/P below μ *and* perimeter below 4Δ_max: a sliver less than
#     one cell wide that remeshing is allowed to reduce to four or fewer nodes
#     (its area is below 2μΔ_max). These are the lens- and wedge-shaped
#     offcuts left between two nearby reconnections.
#
# Thinness alone is deliberately *not* a criterion. Split daughters, merged
# contours, and shed arms all carry corner labels, and a long arm of mean width
# below μ can hold order-one circulation. Filaments thinner than δ are pinched
# off by reconnection, and the pieces are then removed by the bounded rules
# above or by `area_min`.
#
# The device twin `_mark_filament_contours_kernel!` applies the identical
# predicate; keep the two in step.
function _is_corner_filament(c::PVContour{T}, area::T, perimeter::T, μ::T,
                             Δ_max::T=zero(T)) where {T}
    any(c.corners) || return false
    # Dritschel (1988) removes contours with too few nodes (four or fewer) as
    # unresolved surgical debris.  Restricting this rule to labelled-corner
    # contours preserves coarse user-provided input contours until remeshing has
    # a chance to resolve them.
    nnodes(c) <= 4 && return true
    μ > zero(T) || return false
    (area <= μ * μ || perimeter < T(4) * μ) && return true
    return perimeter < T(4) * Δ_max && T(2) * area < μ * perimeter
end

"""
    remove_filaments!(contours, area_min[, μ[, Δ_max]])

Remove unresolved closed contours from `contours` in place.

Closed contours with fewer than three nodes or with area below `area_min` are
discarded. Contours carrying a labelled corner (split daughters, merged
contours, and contours with a promoted high-curvature node) are additionally
discarded as reconnection debris when they are below the remeshing resolution:

- four or fewer nodes;
- if `μ` is supplied: area at most `μ^2`, or perimeter below `4μ`;
- if `Δ_max` is also supplied: mean width `2A/P` below `μ` together with
  perimeter below `4Δ_max` (area below `2μΔ_max`).

Thinness alone never removes a contour: a long filament of mean width below `μ`
is kept. Spanning contours are retained.

A closed contour without corner labels is kept whenever its area is at least
`area_min`. If its perimeter is below `4μ` a one-time warning is logged: the
contour is below the remeshing resolution. [`surgery!`](@ref) keeps it — such
contours are exempt from high-curvature corner labelling, so they never become
corner debris on their own — but cannot resolve its shape.
"""
function remove_filaments!(contours::Vector{PVContour{T}}, area_min, μ=nothing,
                           Δ_max=nothing) where {T}
    amin = T(area_min)
    μ_cut = μ === nothing ? zero(T) : T(μ)
    Δ_cut = (μ === nothing || Δ_max === nothing) ? zero(T) : T(Δ_max)
    filter!(contours) do c
        is_spanning(c) && return true
        nnodes(c) >= 3 || return false
        area = abs(vortex_area(c))
        area >= amin || return false
        perimeter = _contour_perimeter(c)
        # Size rules beyond area_min apply only to labelled-corner contours.
        any(c.corners) && return !_is_corner_filament(c, area, perimeter, μ_cut, Δ_cut)
        perimeter < T(4) * μ_cut &&
            @warn "remove_filaments!: a closed contour of perimeter $perimeter < 4μ = $(4μ_cut) is below the remeshing resolution (fewer than four nodes fit at spacing μ). It is kept as given: surgery does not label corners on it and does not remove it, but remeshing cannot resolve its shape. Reduce μ and δ to resolve it." maxlog=1
        return true
    end
end

function _demote_obtuse_corners!(contours::Vector{PVContour{T}}, δ=zero(T),
                                 domain::AbstractDomain=UnboundedDomain()) where {T}
    # Batch wrapper used after every remesh stage, when fixed corners may have
    # relaxed into ordinary smooth contour points. `δ` sets the tolerance for
    # recognising the coincident nodes of a reconnection stitch, which keep
    # their labels. Node positions are not changed, so updating the contours
    # one at a time does not affect the coincidence test.
    periodic, Lx, Ly = _flat_surgery_domain(domain, T)
    for i in eachindex(contours)
        contours[i] = _demote_obtuse_corners(contours, i, T(δ), periodic, Lx, Ly)
    end
    return contours
end

# ── Top-Level Surgery ────────────────────────────────────

"""
    _check_spanning_proximity(contours, δ[, domain])

Warn if any closed contour node is within `δ` of a spanning contour node.
This situation cannot be resolved by surgery (spanning contours are exempt from
reconnection) and may indicate insufficient resolution or an overly large δ.

For `PeriodicDomain`, minimum-image distances are used.
"""
function _check_spanning_proximity(contours::Vector{PVContour{T}}, δ,
                                   domain::AbstractDomain=UnboundedDomain()) where {T}
    δ = T(δ)
    δ2 = δ^2
    # Bin spanning nodes for O(1) proximity lookup instead of O(N_spanning) per query.
    # Wrap coordinates before binning so that spanning nodes (which may have drifted
    # outside [-Lx,Lx) since wrap_nodes! skips them) land in the same bin space as
    # the wrapped closed-contour nodes.
    spanning_bins = Dict{Tuple{Int,Int}, Vector{SVector{2,T}}}()
    has_spanning = false
    _push_spanning_bin!(bins, key, sn) = (v = get!(bins, key, SVector{2,T}[]); push!(v, sn))

    for c in contours
        is_spanning(c) || continue
        has_spanning = true
        for sn in c.nodes
            sn_w = wrap_node(sn, domain)
            bx = floor(Int, sn_w[1] / δ)
            by = floor(Int, sn_w[2] / δ)
            _push_spanning_bin!(spanning_bins, (bx, by), sn)
            # Ghost entries near periodic boundaries (same 2*δ threshold
            # as _insert_bin!) so 3×3 queries find spanning nodes across seams.
            if domain isa PeriodicDomain
                Lx, Ly = domain.Lx, domain.Ly
                two_δ = 2 * δ
                near_xhi = sn_w[1] > Lx - two_δ
                near_xlo = sn_w[1] < -Lx + two_δ
                near_yhi = sn_w[2] > Ly - two_δ
                near_ylo = sn_w[2] < -Ly + two_δ
                near_xhi && _push_spanning_bin!(spanning_bins, (floor(Int, (sn_w[1] - 2Lx) / δ), by), sn)
                near_xlo && _push_spanning_bin!(spanning_bins, (floor(Int, (sn_w[1] + 2Lx) / δ), by), sn)
                near_yhi && _push_spanning_bin!(spanning_bins, (bx, floor(Int, (sn_w[2] - 2Ly) / δ)), sn)
                near_ylo && _push_spanning_bin!(spanning_bins, (bx, floor(Int, (sn_w[2] + 2Ly) / δ)), sn)
                near_xhi && near_yhi && _push_spanning_bin!(spanning_bins, (floor(Int, (sn_w[1] - 2Lx) / δ), floor(Int, (sn_w[2] - 2Ly) / δ)), sn)
                near_xhi && near_ylo && _push_spanning_bin!(spanning_bins, (floor(Int, (sn_w[1] - 2Lx) / δ), floor(Int, (sn_w[2] + 2Ly) / δ)), sn)
                near_xlo && near_yhi && _push_spanning_bin!(spanning_bins, (floor(Int, (sn_w[1] + 2Lx) / δ), floor(Int, (sn_w[2] - 2Ly) / δ)), sn)
                near_xlo && near_ylo && _push_spanning_bin!(spanning_bins, (floor(Int, (sn_w[1] + 2Lx) / δ), floor(Int, (sn_w[2] + 2Ly) / δ)), sn)
            end
        end
    end
    has_spanning || return

    for c in contours
        is_spanning(c) && continue
        for node in c.nodes
            node_w = wrap_node(node, domain)
            bx = floor(Int, node_w[1] / δ)
            by = floor(Int, node_w[2] / δ)
            for dbx in -1:1, dby in -1:1
                key = (bx + dbx, by + dby)
                haskey(spanning_bins, key) || continue
                for sn in spanning_bins[key]
                    r = _min_image(node - sn, domain)
                    d2 = r[1]^2 + r[2]^2
                    if d2 < δ2
                        @warn "surgery!: closed contour node within δ of spanning contour — this cannot be resolved by reconnection" distance=sqrt(d2) δ maxlog=1
                        return
                    end
                end
            end
        end
    end
end
