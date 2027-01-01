# geometry/contacts.jl — CPU surgery stage.

# ── Contour Reconnection ────────────────────────────────

"""
    _segment_min_dist2(a1, b1, a2, b2)

Minimum squared distance between segments `a1→b1` and `a2→b2`.

Uses the full parametric closest-point algorithm (Ericson, "Real-Time Collision
Detection") to handle all cases: endpoint-to-segment, endpoint-to-endpoint,
and interior-to-interior closest points.
"""
function _segment_min_dist2(a1::SVector{2,T}, b1::SVector{2,T},
                        a2::SVector{2,T}, b2::SVector{2,T}) where {T}
    d1 = b1 - a1
    d2 = b2 - a2
    r = a1 - a2

    a = d1[1]^2 + d1[2]^2            # |d1|²
    e = d2[1]^2 + d2[2]^2            # |d2|²
    f = d2[1] * r[1] + d2[2] * r[2]  # d2 · r

    ε = eps(T)

    # Both segments degenerate to points. Only exact zeros count: an absolute
    # floor on squared lengths would treat every short segment as a point in
    # small-scale coordinates.
    if iszero(a) && iszero(e)
        return r[1]^2 + r[2]^2
    end

    local s::T, t::T

    if iszero(a)
        # First segment degenerates to a point
        s = zero(T)
        t = clamp(f / e, zero(T), one(T))
    else
        c = d1[1] * r[1] + d1[2] * r[2]  # d1 · r
        if iszero(e)
            # Second segment degenerates to a point
            t = zero(T)
            s = clamp(-c / a, zero(T), one(T))
        else
            # General non-degenerate case
            b_dot = d1[1] * d2[1] + d1[2] * d2[2]  # d1 · d2
            denom = a * e - b_dot * b_dot            # always >= 0

            # Closest point on the infinite lines
            if denom > ε * a * e
                s = clamp((b_dot * f - c * e) / denom, zero(T), one(T))
            else
                # Segments are nearly parallel
                s = zero(T)
            end

            # Optimal t from s
            t = (b_dot * s + f) / e

            # Clamp t and recompute s if needed
            if t < zero(T)
                t = zero(T)
                s = clamp(-c / a, zero(T), one(T))
            elseif t > one(T)
                t = one(T)
                s = clamp((b_dot - c) / a, zero(T), one(T))
            end
        end
    end

    diff = (a1 + s * d1) - (a2 + t * d2)
    return diff[1]^2 + diff[2]^2
end

function _point_segment_dist2(p::SVector{2,T}, a::SVector{2,T}, b::SVector{2,T}) where {T}
    return _flat_point_segment_dist2(p[1], p[2], a[1], a[2], b[1], b[2])
end

function _surgery_contact_distance2(a1::SVector{2,T}, b1::SVector{2,T},
                                    a2::SVector{2,T}, b2::SVector{2,T}) where {T}
    # Dritschel surgery uses node-to-segment proximity, not full line-segment
    # intersection. Check both endpoints of each segment against the other
    # segment and keep the nearest endpoint contact.
    return min(_point_segment_dist2(a1, a2, b2),
               _point_segment_dist2(b1, a2, b2),
               _point_segment_dist2(a2, a1, b1),
               _point_segment_dist2(b2, a1, b1))
end

# A split always uses the original contour, even when another image is also
# close. A merge returns the stitch in the first contour's coordinate frame.
function _best_node_segment_contact(c1::PVContour{T}, i1::Int,
                                    c2::PVContour{T}, i2::Int,
                                    domain::AbstractDomain=UnboundedDomain(),
                                    cutoff2=T(Inf)) where {T}
    shift = c1 === c2 ? zero(SVector{2,T}) : _periodic_merge_shift(c1, i1, c2, i2, domain)
    return _best_node_segment_contact(c1, i1, c2, i2, shift, cutoff2)
end

function _best_node_segment_contact(c1::PVContour{T}, i1::Int,
                                    c2::PVContour{T}, i2::Int, shift::SVector{2,T},
                                    cutoff2=T(Inf)) where {T}
    a1 = c1.nodes[i1]
    b1 = next_node(c1, i1)
    a2 = c2.nodes[i2] + shift
    b2 = next_node(c2, i2) + shift
    endpoint = _flat_stitch_endpoint(a1[1], a1[2], b1[1], b1[2],
                                     a2[1], a2[2], b2[1], b2[2], cutoff2)
    iszero(endpoint) && return nothing
    endpoint == 1 && return true, i1, i2, a1
    endpoint == 2 && return true, mod1(i1 + 1, nnodes(c1)), i2, b1
    endpoint == 3 && return false, i2, i1, a2
    return false, mod1(i2 + 1, nnodes(c2)), i1, b2
end
