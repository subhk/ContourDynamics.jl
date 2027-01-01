# Pure cubic interpolation shared by host geometry and device kernels.

@inline function _cubic_point_tangent_scalar(ax::T, ay::T, bx::T, by::T,
                                             κa::T, κb::T, p::T) where {T}
    # Return both point and tangent on the cubic segment in scalar form, avoiding
    # SVector allocation inside GPU kernels.
    dsx = bx - ax
    dsy = by - ay
    ds_len = sqrt(dsx^2 + dsy^2)
    nx = -dsy
    ny = dsx
    α = -ds_len * (T(2) * κa + κb) / T(6)
    β = ds_len * κa / T(2)
    γ = ds_len * (κb - κa) / T(6)
    η = p * (α + p * (β + p * γ))
    η′ = α + T(2) * β * p + T(3) * γ * p^2
    return ax + p * dsx + η * nx,
           ay + p * dsy + η * ny,
           dsx + η′ * nx,
           dsy + η′ * ny
end

# Weight applied to the cubic bulge of a segment of chord length `e` during
# remeshing. The cubic correction is a small-angle expansion in e·κ and assumes
# the input already meets the remeshing target, i.e. e ≤ Δ_max. A coarse input
# polygon can carry an edge many times longer than Δ_max next to a sharp vertex;
# its three-point curvature then describes the corner, not the edge, and the
# bulge (which grows like e²κ) throws the new nodes far off the edge. Such an
# edge is resampled as the straight line the input describes: the weight is 1
# up to Δ_max (so every contour that meets its spacing target is unaffected) and
# tapers linearly to 0 at 2Δ_max, which keeps node positions continuous in `e`.
@inline function _remesh_cubic_bulge_weight(e::T, Δ_max::T) where {T}
    return clamp(T(2) - e / Δ_max, zero(T), one(T))
end

# Point on a segment for node redistribution: the shared cubic with its bulge
# limited by `_remesh_cubic_bulge_weight`. Host and device remeshing both call
# this, so they place nodes identically.
@inline function _remesh_cubic_point_scalar(ax::T, ay::T, bx::T, by::T,
                                            κa::T, κb::T, p::T, Δ_max::T) where {T}
    dx = bx - ax
    dy = by - ay
    e = sqrt(dx * dx + dy * dy)
    # The chord length has units. A short but resolved Float32 chord still
    # needs distinct interpolated nodes when its target spacing is smaller.
    iszero(e) && return ax, ay
    w = _remesh_cubic_bulge_weight(e, Δ_max)
    sx, sy, _, _ = _cubic_point_tangent_scalar(ax, ay, bx, by, w * κa, w * κb, p)
    return sx, sy
end
