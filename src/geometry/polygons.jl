# geometry/polygons.jl — geometry and remeshing stage helpers.

function _raw_polygon_area(nodes::AbstractVector{SVector{2,T}},
                           wrap::SVector{2,T}=zero(SVector{2,T})) where {T}
    W = promote_type(T, Float64)
    return _polygon_area(nodes, 1, length(nodes), SVector{2,W}(wrap))
end

# The same area check runs on host point vectors and packed device coordinates.
@inline _polygon_node(nodes::AbstractVector, i) = @inbounds nodes[i]
@inline _polygon_node(xy::Tuple, i) = @inbounds SVector(xy[1][i], xy[2][i])
@inline _set_polygon_node!(nodes::AbstractVector, i, p) = (@inbounds nodes[i] = p)
@inline function _set_polygon_node!(xy::Tuple, i, p)
    @inbounds xy[1][i], xy[2][i] = p
    return p
end

@inline function _polygon_area(nodes, off, n, wrap::SVector{2,T}) where {T}
    n < 3 && return zero(T)
    origin = SVector{2,T}(_polygon_node(nodes, off))
    area = zero(T)
    last = off + n - 1
    @inbounds for i in off:last
        point = _polygon_node(nodes, i) - origin
        nxt = i < last ? _polygon_node(nodes, i + 1) - origin : wrap
        area += point[1] * nxt[2] - nxt[1] * point[2]
    end
    return area / 2
end

# Use the sizes of the actual products in the shoelace sum. A bound based
# on the longest axis squared can classify a well-resolved strip as a line
# merely because more vertices were inserted along one edge.
@inline _area_error_scale(x, y, nx, ny) = abs(x * ny) + abs(nx * y)
@inline _area_tolerance(scale::T) where {T} = 4eps(T) * scale

function _raw_polygon_mean(nodes::AbstractVector{SVector{2,T}}) where {T}
    isempty(nodes) && return zero(SVector{2,T})
    origin = nodes[1]
    relative_sum = zero(SVector{2,T})
    @inbounds for point in nodes
        relative_sum += point - origin
    end
    return origin + relative_sum / length(nodes)
end

function _polygon_first_moments(nodes::AbstractVector{SVector{2,T}}, ::Type{W},
                                wrap::SVector{2,T}=zero(SVector{2,T})) where {T,W}
    n = length(nodes)
    n < 3 && return zero(W), SVector{2,W}(_raw_polygon_mean(nodes)), zero(W)
    origin = SVector{2,W}(nodes[1])
    area2 = scale = zero(W)
    relative_moment = zero(SVector{2,W})
    @inbounds for i in 1:n
        point = nodes[i] - origin
        nxt = i < n ? nodes[i + 1] - origin : SVector{2,W}(wrap)
        cross = point[1] * nxt[2] - nxt[1] * point[2]
        area2 += cross
        scale += _area_error_scale(point[1], point[2], nxt[1], nxt[2])
        relative_moment += (point + nxt) * cross
    end
    area = area2 / 2
    tol = _area_tolerance(scale)
    ctr = abs(area) <= tol ? SVector{2,W}(_raw_polygon_mean(nodes)) :
                            origin + relative_moment / (6 * area)
    return area, ctr, tol
end

function _raw_polygon_centroid(nodes::AbstractVector{SVector{2,T}},
                               wrap::SVector{2,T}=zero(SVector{2,T})) where {T}
    _, ctr, _ = _polygon_first_moments(nodes, promote_type(T, Float64), wrap)
    return SVector{2,T}(ctr)
end

# Check the actual output polygon after the correction. Allow summation
# roundoff, but cap this allowance so even a long contour cannot accept
# order-one area changes. A zero target must stay zero.
@inline function _remesh_area_matches(target::W, actual::W, n::Int, ::Type{T}=W) where {W,T}
    rtol = min(sqrt(eps(T)), T(8) * T(max(n, 4)) * eps(T))
    return isfinite(target) && isfinite(actual) && abs(actual - target) <= rtol * abs(target)
end

# A centroid rescale can round away the last few bits of the area correction
# on a translated mesh. Area is linear in any one coordinate, with derivative
# (next_y - prev_y)/2 for x and (prev_x - next_x)/2 for y. Choose a free
# coordinate by the residual *after* rounding, then check the full polygon.
# Limit the move both to roundoff in the stored coordinates and to a small
# fraction of either adjoining edge. Infeasible meshes still fall back.
@inline function _accept_remesh_area!(nodes, corners, off, n, target::W, area::W) where {W}
    # Area is accumulated in W. Both the allowed roundoff and the proposed
    # replacement coordinates belong to the actual storage precision T.
    T = eltype(_polygon_node(nodes, off))
    _remesh_area_matches(target, area, n, T) && return true
    n >= 3 && isfinite(target) && isfinite(area) && !iszero(target) &&
        sign(target) == sign(area) || return false
    last = off + n - 1
    for _ in 1:2
        residual = target - area
        best_error, best_move = abs(residual), T(Inf)
        best_index = 0
        best_point = zero(SVector{2,T})
        @inbounds for i in off:last
            corners !== nothing && !iszero(corners[i]) && continue
            p = _polygon_node(nodes, i)
            a = _polygon_node(nodes, i == off ? last : i - 1)
            b = _polygon_node(nodes, i == last ? off : i + 1)
            before = max(abs(p[1] - a[1]), abs(p[2] - a[2]))
            after = max(abs(p[1] - b[1]), abs(p[2] - b[2]))
            scale = max(abs(p[1]), abs(p[2]), before, after)
            limit = min(32eps(T) * scale, min(before, after) / 8)
            for axis in 1:2
                slope = (axis == 1 ? W(b[2]) - a[2] : W(a[1]) - b[1]) / 2
                iszero(slope) && continue
                candidate = T(p[axis] + residual / slope)
                move = candidate - p[axis]
                zero(T) < abs(move) <= limit || continue
                err = abs(residual - slope * move)
                if err < best_error || (err == best_error && abs(move) < best_move)
                    best_error, best_move = err, abs(move)
                    best_index = i
                    best_point = axis == 1 ? SVector(candidate, p[2]) : SVector(p[1], candidate)
                end
            end
        end
        iszero(best_index) && return false
        _set_polygon_node!(nodes, best_index, best_point)
        area = _polygon_area(nodes, off, n, zero(SVector{2,W}))
        _remesh_area_matches(target, area, n, T) && return true
    end
    return false
end

function _preserve_closed_area!(nodes::Vector{SVector{2,T}}, target_area::Real) where {T}
    # Remeshing changes node locations slightly. For closed contours, apply a
    # uniform centroid-centered rescale so the signed polygon area is preserved.
    W = promote_type(T, Float64)
    new_area, ctr, area_tolerance = _polygon_first_moments(nodes, W)
    (abs(target_area) <= area_tolerance || abs(new_area) <= area_tolerance) && return nodes
    sign(target_area) == sign(new_area) || return nodes

    scale = sqrt(abs(target_area / new_area))
    abs(scale - one(W)) <= 4eps(W) && return nodes
    @inbounds for i in eachindex(nodes)
        nodes[i] = ctr + scale * (nodes[i] - ctr)
    end
    return nodes
end

@inline _cross2(a::SVector{2,T}, b::SVector{2,T}) where {T} = a[1] * b[2] - a[2] * b[1]
@inline _norm2(a::SVector{2,T}) where {T} = sqrt(a[1]^2 + a[2]^2)

# Smallest-magnitude real root of a t² + b t + c = 0, or `nothing` when there is
# no usable root. Uses the numerically stable form (compute the large root via
# the standard formula, the small one via c/q) so the near-zero root we want is
# not lost to cancellation when c is small.
@inline function _smallest_quadratic_root(a::T, b::T, c::T) where {T}
    coefficient_scale = max(abs(a), abs(b), abs(c))
    iszero(coefficient_scale) && return nothing
    a /= coefficient_scale
    b /= coefficient_scale
    c /= coefficient_scale
    if abs(a) <= eps(T)
        abs(b) <= eps(T) && return nothing
        return -c / b
    end
    disc = b * b - 4 * a * c
    disc < 0 && return nothing
    sd = sqrt(disc)
    q = -(b + (b >= 0 ? sd : -sd)) / 2
    r1 = q / a
    abs(q) <= eps(T) && return r1
    r2 = c / q
    return abs(r1) <= abs(r2) ? r1 : r2
end

function _preserve_closed_area_fixed_corners!(nodes::Vector{SVector{2,T}},
                                              corners::AbstractVector{Bool},
                                              target_area::Real) where {T}
    # Area-preserving rescale for contours with fixed surgery corners. The
    # corner-free path scales every node about the centroid, but that moves the
    # corners; here the corners must stay exactly put (they are reconnection
    # break points). So only the free (non-corner) nodes move, along
    # d_i = (p_i - centroid). The signed area is a quadratic A0 + B·t + C·t² in
    # the scalar step `t`; solve for the root nearest zero and apply it. Corners
    # keep d_i = 0 and therefore do not move at all.
    n = length(nodes)
    n < 3 && return nodes
    W = promote_type(T, Float64)
    A0, ctr, area_tolerance = _polygon_first_moments(nodes, W)
    abs(target_area) <= area_tolerance && return nodes
    abs(A0) <= area_tolerance && return nodes
    sign(target_area) == sign(A0) || return nodes

    rhs = target_area - A0
    abs(rhs) <= 8eps(W) * abs(target_area) && return nodes

    B = zero(W)
    C = zero(W)
    @inbounds for i in 1:n
        j = i < n ? i + 1 : 1
        pi = nodes[i]
        pj = nodes[j]
        di = corners[i] ? zero(SVector{2,W}) : pi - ctr
        dj = corners[j] ? zero(SVector{2,W}) : pj - ctr
        B += _cross2(pi - ctr, dj) + _cross2(di, pj - ctr)
        C += _cross2(di, dj)
    end
    B /= 2
    C /= 2

    t = _smallest_quadratic_root(C, B, -rhs)
    # Leave an ill-conditioned candidate alone. The caller checks its area
    # and can retain the original polygon without moving a fixed corner.
    (t === nothing || !isfinite(t) || abs(t) > T(1) / 2) && return nodes

    @inbounds for i in 1:n
        corners[i] && continue
        nodes[i] = nodes[i] + t * (nodes[i] - ctr)
    end
    return nodes
end

"""
    arc_lengths(c::PVContour)

Return a vector of segment lengths for each consecutive node pair in contour `c`.
"""
function arc_lengths(c::PVContour{T}) where {T}
    n = nnodes(c)
    n < 1 && return T[]
    lengths = Vector{T}(undef, n)
    return _arc_lengths!(lengths, c)
end

function _arc_lengths!(lengths::Vector{T}, c::PVContour{T}) where {T}
    n = nnodes(c)
    resize!(lengths, n)
    @inbounds for i in 1:n
        d = next_node(c, i) - c.nodes[i]
        lengths[i] = sqrt(d[1]^2 + d[2]^2)
    end
    return lengths
end
