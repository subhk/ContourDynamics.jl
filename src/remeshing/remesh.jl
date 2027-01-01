# remeshing/remesh.jl — geometry and remeshing stage helpers.

function _corner_span_nodes_and_densities(c::PVContour{T}, densities::Vector{T},
                                          first_idx::Int, last_idx::Int) where {T}
    nodes = c.nodes
    if first_idx < last_idx
        return nodes[first_idx:last_idx], densities[first_idx:(last_idx - 1)]
    end
    # The final span, including the whole path for a single corner,
    # continues in the next image after it passes the last stored node.
    tail = nodes[1:last_idx]
    is_spanning(c) && (tail .+= Ref(c.wrap))
    return vcat(nodes[first_idx:end], tail),
           vcat(densities[first_idx:end], densities[1:(last_idx - 1)])
end

function _remesh_with_fixed_corners(c::PVContour{T}, params::SurgeryParams,
                                    densities::Vector{T};
                                    _arc_buf::Union{Nothing,Vector{T}}=nothing) where {T}
    μ = T(params.μ)
    Δ_max = T(params.Δ_max)
    corner_idxs = corner_indices(c)
    isempty(corner_idxs) && return c

    new_nodes = SVector{2,T}[]
    new_corners = Bool[]
    for k in eachindex(corner_idxs)
        first_idx = corner_idxs[k]
        last_idx = corner_idxs[mod1(k + 1, length(corner_idxs))]
        path, span_densities = _corner_span_nodes_and_densities(c, densities, first_idx, last_idx)
        span_nodes, span_corners = _resample_fixed_corner_path(
            path, span_densities, μ, Δ_max; _arc_buf=_arc_buf)
        if k == firstindex(corner_idxs)
            append!(new_nodes, span_nodes)
            append!(new_corners, span_corners)
        else
            append!(new_nodes, @view span_nodes[2:end])
            append!(new_corners, @view span_corners[2:end])
        end
    end

    # The span endpoints are copied verbatim. The last one closes the loop.
    pop!(new_nodes)
    pop!(new_corners)

    length(new_nodes) < 3 && return c
    is_spanning(c) && return PVContour(new_nodes, c.pv, c.wrap, new_corners)

    # Redistributing interior nodes onto cubic arcs changes the enclosed area
    # even though the corners stay fixed. Restore the original polygon area by
    # moving only the free nodes (corners stay exactly put), so reconnection
    # cleanup does not accrue drift. (Non-spanning here, so `c.wrap` is zero and
    # the default-wrap area applies.)
    target = _raw_polygon_area(c.nodes)
    _preserve_closed_area_fixed_corners!(new_nodes, new_corners, target)
    _accept_remesh_area!(new_nodes, new_corners, 1, length(new_nodes),
                         target, _raw_polygon_area(new_nodes)) || return c

    return PVContour(new_nodes, c.pv, c.wrap, new_corners)
end

@inline _straight_intervals(ds, Δ_max) = max(1, Int(ceil(ds / Δ_max)))

# Two nodes define both straight pieces of a periodic front but do not
# determine any curvature. Keep the vertices and their original flags.
function _subdivide_front(c::PVContour{T}, Δ_max::T) where {T}
    counts = ntuple(i -> _straight_intervals(_norm2(next_node(c, i) - c.nodes[i]), Δ_max), 2)
    counts == (1, 1) && return c
    nodes = Vector{SVector{2,T}}(undef, sum(counts))
    flags = falses(length(nodes))
    for i in 1:2
        start = i == 1 ? 1 : counts[1] + 1
        a, b = c.nodes[i], next_node(c, i)
        flags[start] = c.corners[i]
        for j in 0:(counts[i] - 1)
            nodes[start + j] = a + (T(j) / counts[i]) * (b - a)
        end
    end
    return PVContour(nodes, c.pv, c.wrap, flags)
end

"""
    remesh(c::PVContour, params::SurgeryParams; domain=UnboundedDomain(), _buf=nothing, _arc_buf=nothing, _vnodes_buf=nothing)

Redistribute nodes along contour `c` with a Dritschel-style density that
increases with curvature and vorticity-weighted nonlocal curvature influence,
placing new nodes on cubic interpolation arcs with target spacings between
`params.μ` and `params.Δ_max`. These parameters are lengths; the dimensionless
density parameter is `params.μ/L` for the estimated large-scale length `L`.
An input edge longer than `params.Δ_max` is under-resolved for the cubic, so
its bulge is tapered linearly to zero at `2params.Δ_max`: coarse polygons are
resampled along their straight edges instead of being bent off them.
Closed contours preserve signed polygon area after redistribution. Corner nodes
are held fixed and divide the contour into independently remeshed spans, with
area correction applied only to free nodes. If the proposed mesh cannot
preserve area within rounding tolerance, the original contour is retained.
Interpolation and area correction can change the final chord lengths from
the target spacings.

For a periodic domain, pass `domain` to use minimum-image distances in the
nonlocal curvature weights and to subdivide two-node fronts along their
straight edges. [`surgery!`](@ref) supplies the domain automatically.

The optional `_buf`, `_arc_buf`, and `_vnodes_buf` keywords accept pre-allocated
vectors that are reused across calls to avoid repeated heap allocation (internal
optimisation used by [`surgery!`](@ref)).
"""
function remesh(c::PVContour{T}, params::SurgeryParams;
                domain::AbstractDomain=UnboundedDomain(),
                _buf::Union{Nothing, Vector{SVector{2,T}}}=nothing,
                _arc_buf::Union{Nothing, Vector{T}}=nothing,
                _vnodes_buf::Union{Nothing, Vector{SVector{2,T}}}=nothing,
                _density_sources=nothing,
                _density_source_data=nothing) where {T}
    nodes = c.nodes
    n = length(nodes)
    if n == 2 && is_spanning(c) && domain isa PeriodicDomain
        return _subdivide_front(c, T(params.Δ_max))
    end
    n < 3 && return c
    sources = _density_sources === nothing ? (c,) : _density_sources
    densities = _dritschel_segment_densities(
        c, params, sources; domain, _arc_buf, _source_data=_density_source_data)
    if any(c.corners)
        return _remesh_with_fixed_corners(c, params, densities; _arc_buf)
    end

    μ = T(params.μ)
    Δ_max = T(params.Δ_max)

    new_nodes = _resample_closed_weighted(c, densities, μ, Δ_max;
                                          _buf=_buf, _vnodes_buf=_vnodes_buf,
                                          _arc_buf=_arc_buf)

    if length(new_nodes) < 3
        return c
    end

    if !is_spanning(c)
        target = _raw_polygon_area(nodes)
        _preserve_closed_area!(new_nodes, target)
        _accept_remesh_area!(new_nodes, nothing, 1, length(new_nodes),
                             target, _raw_polygon_area(new_nodes)) || return c
    end

    # `_buf` is scratch storage owned by the caller. Never hand it back as the
    # contour's live node vector, or later remesh calls will mutate existing
    # contours in place through shared storage.
    out_nodes = _buf === nothing ? new_nodes : copy(new_nodes)
    return PVContour(out_nodes, c.pv, c.wrap, falses(length(out_nodes)))
end
