# Scalar contact and surgery predicates used by both backends.

# PV jumps and interior levels carry units. An absolute epsilon floor would
# identify distinct weak levels (even opposite signs) as the same fluid.
@inline function _same_surgery_pv(a::T, b::T) where {T}
    return a == b || abs(a - b) <= sqrt(eps(T)) * max(abs(a), abs(b))
end

# Compare the difference of the two levels. Cancel every common enclosing
# contour before summation so a large background cannot hide a weak jump.
# Allow the mismatch of the already compatible jumps and the rounding of
# the terms that actually enter the sum.
@inline function _same_side_level(pv_i::T, pv_j::T, n, inside_i::F, inside_j::G,
                                  signed_jump::H) where {T,F,G,H}
    difference = zero(T)
    scale = zero(T)
    terms = 0
    @inbounds for k in 1:n
        left = inside_i(k)
        left == inside_j(k) && continue
        q = signed_jump(k)
        difference += left ? q : -q
        scale += abs(q)
        terms += 1
    end
    return abs(difference) <= abs(pv_i - pv_j) + terms * eps(T) * scale
end

# Side of segment a→b facing away from point (ox, oy): +1 for the left side
# (the point lies to the right of or on the segment line), -1 for the right.
@inline function _flat_far_side(ax, ay, bx, by, ox, oy)
    cross = (bx - ax) * (oy - ay) - (by - ay) * (ox - ax)
    return cross > zero(cross) ? -one(cross) : one(cross)
end

@inline _flat_point_segment_dist2(px, py, ax, ay, bx, by) =
    first(_flat_point_segment_closest(px, py, ax, ay, bx, by))

@inline function _flat_point_segment_closest(px, py, ax, ay, bx, by)
    sx = bx - ax
    sy = by - ay
    len2 = sx * sx + sy * sy
    # Only an exactly degenerate segment is a point: t is clamped below, and an
    # absolute floor on len2 would collapse every short segment in small-scale
    # (e.g. Float32) coordinates.
    if iszero(len2)
        dx = px - ax
        dy = py - ay
        return dx * dx + dy * dy, ax, ay
    end
    t = ((px - ax) * sx + (py - ay) * sy) / len2
    t <= zero(t) && return (px - ax)^2 + (py - ay)^2, ax, ay
    t >= one(t) && return (px - bx)^2 + (py - by)^2, bx, by
    cx = ax + t * sx
    cy = ay + t * sy
    # Evaluate the residual in the segment frame. The rounded global
    # closest point can be many gap widths away after a translation.
    dx = (px - ax) - t * sx
    dy = (py - ay) - t * sy
    return dx * dx + dy * dy, cx, cy
end

@inline function _flat_surgery_contact_distance2(ax1, ay1, bx1, by1, ax2, ay2, bx2, by2)
    d1 = _flat_point_segment_dist2(ax1, ay1, ax2, ay2, bx2, by2)
    d2 = _flat_point_segment_dist2(bx1, by1, ax2, ay2, bx2, by2)
    d3 = _flat_point_segment_dist2(ax2, ay2, ax1, ay1, bx1, by1)
    d4 = _flat_point_segment_dist2(bx2, by2, ax1, ay1, bx1, by1)
    return min(min(d1, d2), min(d3, d4))
end

# ── Stitch-node choice ───────────────────────────────────
#
# The stitch node of a reconnection is the endpoint with the smallest
# node-to-opposing-segment distance. The four candidate distances are computed
# from differences of coordinates, so each carries a rounding error of a few
# ulps of the local edge length; at (nearly) coincident nodes that noise,
# which differs between backends (periodic image arithmetic, FMA contraction
# on GPUs), would otherwise decide the winner. A later candidate therefore
# replaces the current best only when it is closer by more than this
# tolerance, so candidates tied within rounding resolve to the earliest in the
# fixed order (i, i+1, j, j+1) on every backend.
@inline function _flat_contact_tie_tolerance(ax1, ay1, bx1, by1, ax2, ay2, bx2, by2)
    scale = max(abs(bx1 - ax1), abs(by1 - ay1), abs(bx2 - ax2), abs(by2 - ay2))
    return 8 * eps(typeof(scale)) * scale
end

# At a closest endpoint/projection pair the displacement in each direction
# must be within a half-period. Otherwise shifting by one more period
# brings even that same pair closer. The extrema of the two segments give
# the entire range of possible nearest translations, even for long diagonals.
@inline function _contact_image_range(a, b, c, d, period)
    lo = round((min(a, b) - max(c, d)) / period)
    hi = round((max(a, b) - min(c, d)) / period)
    return lo, Int(hi - lo)
end

# Shift the second segment into the first one's frame. Discovery, PV-side
# tests, ranking and stitching all use the same ordering and distance.
@inline function _flat_merge_shift(ax, ay, bx, by, cx, cy, dx, dy, Lx, Ly)
    px, py = 2Lx, 2Ly
    ix, nx = _contact_image_range(ax, bx, cx, dx, px)
    iy, ny = _contact_image_range(ay, by, cy, dy, py)
    sx, sy = ix * px, iy * py
    nx == 0 && ny == 0 && return sx, sy

    best = oftype(ax, Inf)
    for i in 0:nx, j in 0:ny
        tx, ty = (ix + i) * px, (iy + j) * py
        d2 = _flat_surgery_contact_distance2(ax, ay, bx, by,
                                             cx + tx, cy + ty, dx + tx, dy + ty)
        if d2 < best
            best, sx, sy = d2, tx, ty
        end
    end
    return sx, sy
end

@inline function _flat_contact_image(ax, ay, bx, by, cx, cy, dx, dy, Lx, Ly)
    sx, sy = _flat_merge_shift(ax, ay, bx, by, cx, cy, dx, dy, Lx, Ly)
    return cx + sx, cy + sy, dx + sx, dy + sy
end

# Inputs are already in the contact image. Rewrapping individual endpoints
# could select a different image, including a rejected self-image contact.
# Preserve the first endpoint within the tie tolerance on both backends.
@inline function _flat_stitch_endpoint(ax1, ay1, bx1, by1, ax2, ay2, bx2, by2,
                                       cutoff2=oftype(ax1, Inf))
    tol = _flat_contact_tie_tolerance(ax1, ay1, bx1, by1, ax2, ay2, bx2, by2)
    d1 = _flat_point_segment_dist2(ax1, ay1, ax2, ay2, bx2, by2)
    d2 = _flat_point_segment_dist2(bx1, by1, ax2, ay2, bx2, by2)
    d3 = _flat_point_segment_dist2(ax2, ay2, ax1, ay1, bx1, by1)
    d4 = _flat_point_segment_dist2(bx2, by2, ax1, ay1, bx1, by1)
    nearest = min(d1, d2, d3, d4)
    nearest < cutoff2 || return 0
    # Break ties only among endpoints satisfying the same strict cutoff
    # as pair discovery, even if the two distances differ by a single ulp.
    limit = sqrt(nearest) + tol
    d1 < cutoff2 && sqrt(d1) <= limit && return 1
    d2 < cutoff2 && sqrt(d2) <= limit && return 2
    d3 < cutoff2 && sqrt(d3) <= limit && return 3
    return 4
end

# ── Stitch protection ────────────────────────────────────
#
# A reconnection leaves two labelled corner nodes at the same point (one per
# daughter after a split, both on the merged contour after a merge). The
# segments around that point are within δ of each other by construction, and
# reconnecting them again would undo the operation (split → merge → split …).
# A close pair is therefore left alone when a corner endpoint of one segment
# coincides with a node in the neighbourhood of the other segment: the pair
# is two parts of the same stitch. Corner segments whose corner has no such
# coincident partner (a promoted high-curvature corner, or a stitch corner
# approached by a distant part of a contour) take part in surgery like any
# other segment.
#
# The label that carries this protection must outlive the angle test that
# normally retires corners: the daughters of a split between blunt lobes have
# obtuse stitch corners, and demoting them would let the next iteration merge
# the daughters straight back into one contour pinched to zero width. Corner
# demotion therefore keeps a corner for as long as another node coincides with
# it (`_demote_obtuse_corners!` and its device kernel).
#
# During surgery the two copies of a stitch start at exactly the same
# point. Even a one-ulp gap may be a distinct contact after a translation,
# so the tolerance is a fixed fraction of the physical cutoff. Only the
# stand-alone angle test (δ = 0) has no such length scale.
@inline function _flat_stitch_tolerance(px, py, δ)
    return iszero(δ) ? 2 * eps(typeof(δ)) * max(abs(px), abs(py)) : δ / 1024
end

# Keep the side probe and the containment test in a frame anchored at the
# segment's first node. Adding a small normal offset to a large absolute
# coordinate can round it away, while increasing it can cross another patch.
@inline function _side_probe(ax, ay, bx, by, side, δ)
    dx, dy = bx - ax, by - ay
    len = sqrt(dx * dx + dy * dy)
    iszero(len) && return (ax, ay, zero(len), zero(len))
    distance = max(δ / 10, eps(typeof(δ)) * len)
    return (ax, ay, dx / 2 - side * distance * (dy / len),
                    dy / 2 + side * distance * (dx / len))
end

@inline function _probe_in_polygon(probe, n, getnode::F, periodic, Lx, Ly) where {F}
    ax, ay, px, py = probe
    relative = i -> begin
        x, y = getnode(i)
        (x - ax, y - ay)
    end
    return periodic ? _periodic_point_in_polygon(px, py, n, relative, Lx, Ly) :
                      _point_in_polygon(px, py, n, relative)
end

# A near-duplicate neighbour cannot define an angle at the scale of the
# other incident edge. Compare lengths to one another in the same units.
@inline function _resolved_corner_angle(l_prev, l_next)
    return min(l_prev, l_next) > eps(typeof(l_prev)) * max(l_prev, l_next)
end

# Whether a node displacement (dx, dy) is within √tol2, up to whole periods.
@inline function _flat_within_tolerance(dx, dy, tol2, periodic, Lx, Ly)
    if periodic
        dx -= round(dx / (2 * Lx)) * (2 * Lx)
        dy -= round(dy / (2 * Ly)) * (2 * Ly)
    end
    return dx * dx + dy * dy <= tol2
end

# Whether one of the six nodes j-2 … j+3 around segment j → j+1 of a closed
# n-node contour (read through `getnode`) lies within √tol2 of (px, py).
# `skip` is a local node index to ignore (the query node itself when both
# segments belong to the same contour), or 0.
@inline function _flat_node_in_segment_window(px, py, getnode::F, n, j, skip, tol2,
                                              periodic, Lx, Ly) where {F}
    hit = false
    for o in -2:3
        l = j + o
        l < 1 && (l += n)
        l > n && (l -= n)
        if l != skip
            qx, qy = getnode(l)
            hit |= _flat_within_tolerance(px - qx, py - qy, tol2, periodic, Lx, Ly)
        end
    end
    return hit
end

@inline function _flat_corner_meets_window(is_corner::Bool, getnode_p::FP, p,
                                           getnode_q::FQ, n_q, q, same_contour,
                                           δ, periodic, Lx, Ly) where {FP,FQ}
    is_corner || return false
    px, py = getnode_p(p)
    tol = _flat_stitch_tolerance(px, py, δ)
    return _flat_node_in_segment_window(px, py, getnode_q, n_q, q,
                                        same_contour ? p : zero(p), tol * tol,
                                        periodic, Lx, Ly)
end

# Stitch-protection predicate for segments i (contour of n_i nodes) and j
# (n_j nodes). `getnode_*` map a local node index to `(x, y)` and
# `corner_*` to a Bool. Shared verbatim by the CPU `find_close_segments` and
# the device candidate kernel so both apply the same rule to the same bits.
@inline function _flat_stitch_protected(getnode_i::FI, corner_i::CI, n_i, i,
                                        getnode_j::FJ, corner_j::CJ, n_j, j,
                                        same_contour, δ,
                                        periodic, Lx, Ly) where {FI,CI,FJ,CJ}
    i_end = i < n_i ? i + 1 : one(i)
    j_end = j < n_j ? j + 1 : one(j)
    return _flat_corner_meets_window(corner_i(i), getnode_i, i, getnode_j, n_j, j,
                                     same_contour, δ, periodic, Lx, Ly) ||
           _flat_corner_meets_window(corner_i(i_end), getnode_i, i_end, getnode_j, n_j, j,
                                     same_contour, δ, periodic, Lx, Ly) ||
           _flat_corner_meets_window(corner_j(j), getnode_j, j, getnode_i, n_i, i,
                                     same_contour, δ, periodic, Lx, Ly) ||
           _flat_corner_meets_window(corner_j(j_end), getnode_j, j_end, getnode_i, n_i, i,
                                     same_contour, δ, periodic, Lx, Ly)
end

@inline function _flat_ray_crosses_segment(px, py, ax, ay, bx, by)
    (ay > py) == (by > py) && return false
    x_cross = ax + (py - ay) * (bx - ax) / (by - ay)
    return px < x_cross
end

@inline function _point_in_polygon(px, py, n::Int, getnode::F) where {F}
    n < 3 && return false
    inside = false
    @inbounds for i in 1:n
        ax, ay = getnode(i)
        bx, by = getnode(i < n ? i + 1 : 1)
        inside = xor(inside, _flat_ray_crosses_segment(px, py, ax, ay, bx, by))
    end
    return inside
end

@inline function _periodic_point_in_polygon(px::T, py::T, n::Int, getnode::F,
                                            Lx::T, Ly::T) where {T,F}
    n < 3 && return false
    xmin, ymin = getnode(1)
    xmax, ymax = xmin, ymin
    @inbounds for i in 2:n
        x, y = getnode(i)
        xmin, xmax = min(xmin, x), max(xmax, x)
        ymin, ymax = min(ymin, y), max(ymax, y)
    end

    # Translate the query by whole periods, keeping the polygon closed in its
    # original coordinate frame. Only images inside its bounding box can be
    # contained. Enumerating them also supports contours wider than a half
    # period, for which choosing one nearest image is insufficient.
    period_x, period_y = T(2) * Lx, T(2) * Ly
    ixlo = ceil(Int, (xmin - px) / period_x)
    ixhi = floor(Int, (xmax - px) / period_x)
    iylo = ceil(Int, (ymin - py) / period_y)
    iyhi = floor(Int, (ymax - py) / period_y)
    for ix in ixlo:ixhi, iy in iylo:iyhi
        qx, qy = px + T(ix) * period_x, py + T(iy) * period_y
        _point_in_polygon(qx, qy, n, getnode) && return true
    end
    return false
end
