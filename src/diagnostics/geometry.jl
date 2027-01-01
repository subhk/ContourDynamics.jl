# Minimum segment count to enable threading in energy pair loops.
# Below this threshold, thread spawn overhead dominates the computation.
const _THREADING_THRESHOLD = 64

"""
    @_energy_segment_loop partial workspace n for-loop

Reset `partial[1:n]`, run `for-loop` with the diagnostics threading policy,
and return `sum(partial[1:n])`.
"""
macro _energy_segment_loop(partial, workspace, n, loop)
    @assert loop.head === :for
    inbounds_loop = Expr(:for, loop.args[1], Expr(:macrocall, Symbol("@inbounds"), nothing, loop.args[2]))
    threaded = esc(:(Threads.@threads $inbounds_loop))
    serial = esc(inbounds_loop)
    quote
        local $(esc(partial)) = $(esc(workspace))
        @inbounds for k in 1:$(esc(n))
            $(esc(partial))[k] = zero(eltype($(esc(partial))))
        end
        # Match the velocity threading policy: only spawn tasks when more than one
        # thread is available. `Threads.@threads` allocates task/partition
        # machinery even at nthreads()==1, which is pure overhead repeated on
        # every contour-pair term of the O(C²) energy double sum.
        if Threads.nthreads() > 1 && $(esc(n)) >= _THREADING_THRESHOLD
            $threaded
        else
            $serial
        end
        # Reduce partial[1:n] without materializing a SubArray — `sum(@view ...)`
        # allocated ~600 B per term on the hot energy path.
        local _energy_acc = zero(eltype($(esc(partial))))
        @inbounds for k in 1:$(esc(n))
            _energy_acc += $(esc(partial))[k]
        end
        _energy_acc
    end
end

@inline _valid_energy_contour(n, wx, wy, pv) =
    n >= 3 && iszero(wx) && iszero(wy) && !iszero(pv)
@inline _valid_energy_contour(c) = _valid_energy_contour(nnodes(c), c.wrap[1], c.wrap[2], c.pv)

# Opposite sides of a thin strip make large contributions that cancel to
# second order in its width. Widen the sum if the squared ratio of area
# to squared extent falls below √eps, costing half the digits in Float32.
# Test this in local coordinates, independently of orientation and units.
@inline function _wide_energy_polygon(nodes, off, n, q)
    # The jump enters quadratically and the Euler/QG length scale to the
    # fourth power. Keep both intermediate scales in the normal range.
    lo, hi = Float64(floatmin(Float32)), Float64(floatmax(Float32))
    lo <= Float64(q)^2 <= hi || return true
    origin = SVector{2,Float64}(_polygon_node(nodes, off))
    prev = zero(origin)
    area2 = extent2 = 0.0
    for i in (off + 1):(off + n - 1)
        p = _polygon_node(nodes, i) - origin
        area2 += _cross2(prev, p)
        extent2 = max(extent2, dot(p, p))
        prev = p
    end
    return !(lo <= extent2^2 <= hi) ||
           abs(area2) <= 2sqrt(sqrt(eps(Float32))) * extent2
end

# Thin patches and shells bounded by several contours can lose the
# entire signal when their boundary integrals cancel in Float32.
@inline _needs_wide_energy(kernel, domain, cs) = false
@inline _needs_wide_energy(kernel, domain, cs::Vector{PVContour{Float32}}) =
    count(_valid_energy_contour, cs) > 1 ||
    any(c -> _valid_energy_contour(c) && _wide_energy_polygon(c.nodes, 1, nnodes(c), c.pv), cs)

# If both jumps scale in the same direction, apply them to the integral
# one at a time. A pair of opposite scales is safest combined first.
@inline function _weighted_pair_energy(a, b, integral)
    return (abs(a) >= 1) == (abs(b) >= 1) ? (integral * a) * b : (a * b) * integral
end

function _max_valid_energy_nnodes(contours)
    return maximum((nnodes(c) for c in contours if _valid_energy_contour(c)); init=0)
end

"""
    @_valid_contour_pairs ci cj mult partial contours scratch begin ... end

Loop over the unordered pairs of valid closed contours, each contour also
paired with itself, reusing the caller-owned `scratch` vector as the per-pair
workspace `partial`, resized to the largest valid contour. Pair integrands are
symmetric, so weighting each pair by `mult` (1 for a contour with itself, 2
otherwise) recovers the ordered double sum at half the cost.
"""
macro _valid_contour_pairs(ci, cj, mult, partial, contours, scratch, body)
    contours_var = gensym(:contours)
    a = gensym(:a)
    b = gensym(:b)
    quote
        local $contours_var = $(esc(contours))
        # Reuse the caller's scratch buffer instead of allocating a fresh
        # workspace on every energy() call.
        local $(esc(partial)) = $(esc(scratch))
        resize!($(esc(partial)), _max_valid_energy_nnodes($contours_var))
        for $a in eachindex($contours_var)
            local $(esc(ci)) = $contours_var[$a]
            _valid_energy_contour($(esc(ci))) || continue
            for $b in $a:lastindex($contours_var)
                local $(esc(cj)) = $contours_var[$b]
                _valid_energy_contour($(esc(cj))) || continue
                local $(esc(mult)) = $a == $b ? 1 : 2
                $(esc(body))
            end
        end
    end
end

"""
    _normalize_energy(raw)

Turn a raw double sum `Σ qᵢqⱼ ∮∮ Φ(r) ds·ds'` into an energy: `E = -(1/4π)·raw/2`.
The ½ is because the double sum counts both `(i,j)` and `(j,i)` for a symmetric
integrand. Shared by every kernel, domain, and backend — CPU and KA alike.
"""
@inline _normalize_energy(raw::T) where {T} = -(one(T) / (T(4) * T(π))) * raw / T(2)

# Contour potential for the unbounded Euler Hamiltonian.  If
# phi = r²(log(r) - 1)/4, then Δphi = log(r).  The shared energy
# normalization expects -2phi, which is the expression below.  Its r→0 limit
# is zero, so unlike the Green function itself it needs no singular self rule.
@inline function _euler_energy_potential_scalar(r2::T) where {T}
    iszero(r2) && return zero(T)
    return r2 * (T(2) - log(r2)) / T(4)
end

# A constant and a term linear in the separation integrate to zero over
# two closed boundaries. Remove both about the vector d between their
# first vertices. Otherwise the O(|d|² log |d|) potential can swamp the
# O(log |d|) interaction of two small patches.
struct _EulerEnergyPotential{I}
    first_nodes::I
end

@inline function _centered_euler_potential(x, d, d2::T, log_d2) where {T}
    x2 = dot(x, x)
    linear = 2dot(d, x)
    change = linear + x2
    t = change / d2
    if abs(t) < T(1/8)
        # d² [(1+t)log(1+t) - t]. At small t the first-order terms of
        # this expression cancel, so start the series at second order.
        residual = if abs(t) < T(1/128)
            change * t * evalpoly(t, (T(1/2), T(-1/6), T(1/12), T(-1/20),
                                      T(1/30), T(-1/42), T(1/56)))
        else
            d2 * ((1 + t) * log1p(t) - t)
        end
        return (x2 * (1 - log_d2) - residual) / 4
    end
    r = d + x
    return _euler_energy_potential_scalar(dot(r, r)) -
           (d2 * (2 - log_d2) + linear * (1 - log_d2)) / 4
end

# Contour potential for the QG Hamiltonian. Distributionally,
# Δ[K₀(r/Ld) + log(r)] = K₀(r/Ld)/Ld²: the logarithm cancels the
# δ singularity in K₀, leaving a smooth function at the origin. The
# factor two matches the shared -raw/(8π) energy normalization.
# The additive constant 2Ld²(log(2Ld) - γ) is dropped: it cancels in the
# closed-contour double integral, but for large Ld its rounding swamps the
# O(r²) variation that carries the energy (in Float32 already at Ld ~ 10³).
@inline function _qg_energy_potential_scalar(r2::T, Ld::T) where {T}
    iszero(r2) && return zero(T)
    # Factor out y = (r/(2Ld))² before evaluating the K₀ series,
    # cancelling Ld² analytically. Even if y underflows, log(r/(2Ld))
    # remains well defined for a positive separation.
    inv2Ld = inv(Ld) / 2
    y = (r2 * inv2Ld) * inv2Ld
    if y <= 1
        log_half = y < floatmin(T) ? log(r2) / 2 - log(Ld) - log(T(2)) : log(y) / 2
        return (r2 / 2) * _besselk0_correction_series(y, log_half)
    end
    rr = sqrt(r2) / Ld
    tail = rr > -log(eps(T)) ? zero(T) : _besselk0_scalar(rr)
    log_half = isfinite(rr) ? log(rr / 2) : log(r2) / 2 - log(2Ld)
    smooth = tail + log_half + T(Base.MathConstants.eulergamma)
    return T(2) * (Ld * (Ld * smooth))
end

# The constant Helmholtz mode is Γ²Ld²/(2A). Combine the signed circulation
# with the radius first. Either square alone can overflow or underflow even
# for a representable energy, including a zero-circulation pair of patches.
@inline function _qg_zero_mode_energy(Γ, Ld::T, area) where {T}
    W = promote_type(T, Float64)
    amplitude = W(Γ) * Ld / sqrt(W(2) * area)
    return T(amplitude^2)
end

# Keep the stored endpoint until after subtracting the two origins. Even
# when the endpoints are exact, adding quadrature offsets to large global
# coordinates can round several distinct points to the same location.
@inline function _energy_segment(a, b, origin=a)
    ds = b - a
    return (a=a, ds=ds, half_ds=ds / 2, origin=origin)
end

@inline _contour_energy_segment(c::PVContour, i::Int) =
    _energy_segment(c.nodes[i], next_node(c, i), c.nodes[1])

# Keep nearby coordinates in their original frame, including across a seam.
# For distant images, reduce each endpoint separately before subtracting so
# even a translation of many millions of periods preserves the local offset.
@inline function _energy_offset(a, b, period)
    L = period / 2
    abs(a - b) <= L && return a - b
    return _periodic_coordinate(_periodic_coordinate(a, L) - _periodic_coordinate(b, L), L)
end

@inline _energy_delta(a, b, ::Nothing) = a - b
@inline _energy_delta(a, b, period) = SVector(_energy_offset(a[1], b[1], period[1]),
                                             _energy_offset(a[2], b[2], period[2]))

@inline _energy_period(p) = nothing

@inline function _energy_node_weight(::Type{T}, order, i) where {T}
    if order == 5
        nodes, weights = _gl5_nodes_weights(T)
        @inbounds return nodes[i], weights[i]
    end
    nodes, weights = _gl3_nodes_weights(T)
    @inbounds return nodes[i], weights[i]
end

@inline _energy_sample(start, half_ds, part, count, node) =
    start + ((2part - 1 + node) / count) * half_ds

# Gauss–Legendre tensor rule on two straight segments. The potential
# takes a separation vector since periodic Green functions are directional.
@inline function _gauss_pair_quad(mid_diff::SVector{2,T}, half_dsi, half_dsj,
                                g_nodes, g_weights, Φ::F) where {T,F}
    return _gauss_pair_quad(mid_diff, half_dsi, half_dsj,
                            g_nodes, g_weights, g_nodes, g_weights, Φ)
end

@inline function _gauss_pair_quad(mid_diff::SVector{2,T}, half_dsi, half_dsj,
                                ni, wi, nj, wj, Φ::F) where {T,F}
    quad = zero(T)
    for qi in eachindex(ni)
        ti = ni[qi] * half_dsi
        for qj in eachindex(nj)
            rv = mid_diff + (ti - nj[qj] * half_dsj)
            quad += wi[qi] * wj[qj] * Φ(rv)
        end
    end
    return quad / 4
end

# ∫∫ Φ(r) ds·ds′ over a pair of segments. Shared by host and device.
@inline function _segment_pair_energy(si, sj, g_nodes, g_weights, Φ::F) where {F}
    dot_ds = si.ds[1] * sj.ds[1] + si.ds[2] * sj.ds[2]
    iszero(dot_ds) && return zero(dot_ds)
    return dot_ds * _segment_pair_average(si, sj, g_nodes, g_weights, Φ)
end

@inline function _segment_pair_average(si, sj, g_nodes, g_weights, Φ::F) where {F}
    mid_diff = _energy_delta(si.a, sj.a, _energy_period(Φ)) + (si.half_ds - sj.half_ds)
    return _energy_pair_average(mid_diff, si.half_ds, sj.half_ds, g_nodes, g_weights, Φ)
end

@inline function _segment_pair_average(si, sj, nodes, weights, ::_EulerEnergyPotential)
    d = si.origin - sj.origin
    d2 = dot(d, d)
    iszero(d2) && return _segment_pair_average(si, sj, nodes, weights, _EulerPanelPotential())
    a, b = si.half_ds, sj.half_ds
    local_diff = (si.a - si.origin) - (sj.a - sj.origin) + (a - b)
    log_d2 = log(d2)
    if d2 > 64 * (dot(local_diff, local_diff) + dot(a, a) + dot(b, b))
        return _gauss_pair_quad(local_diff, a, b, nodes, weights,
                                x -> _centered_euler_potential(x, d, d2, log_d2))
    end
    # The affine terms removed in the far field integrate exactly at the
    # midpoint. Subtract them here too, including for adjacent panels.
    correction = (d2*(2-log_d2) + 2dot(d, local_diff)*(1-log_d2)) / 4
    return _segment_pair_average(si, sj, nodes, weights, _EulerPanelPotential()) - correction
end

@inline _energy_pair_average(m, a, b, nodes, weights, Φ::F) where {F} =
    _gauss_pair_quad(m, a, b, nodes, weights, Φ)

"""
    _energy_contour_pair(ci, cj, Φ; _partial)

Double contour integral `∮∮ Φ(r) ds·ds'` over the segment pairs of `ci` and
`cj`, threaded over the outer segments. Every single-layer energy kernel is
this same O(N²) loop with a different integrand, so only `Φ` varies.
"""
function _energy_contour_pair(ci::PVContour{T}, cj::PVContour{T}, Φ::F;
                              _partial::Vector{T}=zeros(T, nnodes(ci))) where {T,F}
    ci === cj && return _energy_contour_self(ci, Φ, _partial)
    nci = nnodes(ci)
    ncj = nnodes(cj)
    # 3-point Gauss-Legendre nodes/weights on [-1,1]
    g_nodes, g_weights = _gl3_nodes_weights(T)
    # Thread over outer segments, each thread accumulates a partial sum.
    return @_energy_segment_loop partial _partial nci for i in 1:nci
        si = _contour_energy_segment(ci, i)
        local_s = zero(T)
        for j in 1:ncj
            local_s += _segment_pair_energy(
                si, _contour_energy_segment(cj, j), g_nodes, g_weights, Φ)
        end
        partial[i] = local_s
    end
end

# A contour with itself. The segment-pair integrand is symmetric, so row i
# takes its diagonal term, twice the terms at cyclic offsets 1…⌈n/2⌉-1, and,
# for even n, the opposite segment once: the ordered double sum at half the
# cost, with every row equally long so the threaded rows stay balanced.
function _energy_contour_self(c::PVContour{T}, Φ::F, _partial::Vector{T}) where {T,F}
    n = nnodes(c)
    doubled = cld(n, 2) - 1
    g_nodes, g_weights = _gl3_nodes_weights(T)
    return @_energy_segment_loop partial _partial n for i in 1:n
        si = _contour_energy_segment(c, i)
        local_s = _segment_pair_energy(si, si, g_nodes, g_weights, Φ)
        for d in 1:doubled
            j = i + d > n ? i + d - n : i + d
            local_s += 2 * _segment_pair_energy(
                si, _contour_energy_segment(c, j), g_nodes, g_weights, Φ)
        end
        if iseven(n)
            j = i + n ÷ 2 > n ? i - n ÷ 2 : i + n ÷ 2
            local_s += _segment_pair_energy(
                si, _contour_energy_segment(c, j), g_nodes, g_weights, Φ)
        end
        partial[i] = local_s
    end
end

"""
    vortex_area(c::PVContour)

Signed area enclosed by contour `c` using the shoelace formula.
"""
function vortex_area(c::PVContour{T}) where {T}
    nodes = c.nodes
    n = length(nodes)
    n < 3 && return zero(T)
    is_spanning(c) && return zero(T)  # area undefined for spanning contours
    # Rotating a thin Float32 strip can make each cross product the
    # difference of two nearly equal terms. Use the centroid's precision.
    return T(_raw_polygon_area(nodes))
end

"""
    centroid(c::PVContour)

Centroid of the region enclosed by contour `c`, via Green's theorem.
"""
function centroid(c::PVContour{T}) where {T}
    nodes = c.nodes
    n = length(nodes)
    n < 3 && return zero(SVector{2, T})
    is_spanning(c) && return _raw_polygon_mean(nodes)
    return _raw_polygon_centroid(nodes)
end

"""
    ellipse_moments(c::PVContour)

Second moments → (aspect_ratio, orientation_angle).
"""
function ellipse_moments(c::PVContour{T}) where {T}
    nodes = c.nodes
    n = length(nodes)
    (n < 3 || is_spanning(c)) && return (one(T), zero(T))

    # Preserve the small eigenvalue of a thin, rotated Float32 patch. Keep
    # the centroid in the working precision until all moments are formed.
    W = promote_type(T, Float64)
    A, ctr, tol = _polygon_first_moments(nodes, W)
    abs(A) <= tol && return (one(T), zero(T))
    Jxx = Jyy = Jxy = zero(W)

    @inbounds for i in 1:n
        nxt = next_node(c, i)
        xi, yi = nodes[i][1] - ctr[1], nodes[i][2] - ctr[2]
        xj, yj = nxt[1] - ctr[1], nxt[2] - ctr[2]
        cross = xi * yj - xj * yi
        Jxx += (xi^2 + xi * xj + xj^2) * cross
        Jyy += (yi^2 + yi * yj + yj^2) * cross
        Jxy += (xi * yj + 2 * xi * yi + 2 * xj * yj + xj * yi) * cross
    end

    Jxx /= 12
    Jyy /= 12
    Jxy /= 24

    # Use signed area so that CW contours (A < 0) produce positive moments
    Jxx /= A
    Jyy /= A
    Jxy /= A

    lambda1 = (Jxx + Jyy + hypot(Jxx - Jyy, 2 * Jxy)) / 2
    lambda1 > zero(W) || return (one(T), zero(T))
    # det / lambda1 avoids subtracting nearly equal eigenvalue terms.
    # Divide first so the determinant cannot overflow for a large patch.
    lambda2 = muladd(Jxx / lambda1, Jyy, -(Jxy / lambda1) * Jxy)
    lambda2 > zero(W) || return (one(T), zero(T))
    aspect_ratio = sqrt(max(one(W), lambda1 / lambda2))
    angle = atan(2 * Jxy, Jxx - Jyy) / 2
    return (T(aspect_ratio), T(angle))
end

"""
    circulation(prob)

Total circulation `Γ = ∑ qᵢ Aᵢ` of a `ContourProblem` or
`MultiLayerContourProblem`.

!!! warning
    Spanning contours have undefined area and are silently excluded.
    If your problem uses spanning contours (e.g. from `beta_staircase`),
    the returned circulation only reflects closed contours.
"""
function circulation(prob::ContourProblem{K, D, T}) where {K, D, T}
    return T(_contour_circulation(_host_contours(prob)))
end

function _contour_circulation(cs::Vector{PVContour{T}}) where {T}
    W = promote_type(T, Float64)
    s = zero(W)
    for c in cs
        is_spanning(c) && continue
        s += W(c.pv) * _raw_polygon_area(c.nodes)
    end
    return s
end

"""Return signed areas for every contour in a single-layer problem."""
vortex_area(prob::ContourProblem) = vortex_area.(_host_contours(prob))

"""Return one vector of signed contour areas per layer."""
function vortex_area(prob::MultiLayerContourProblem{N}) where {N}
    ntuple(i -> vortex_area.(_host_contours(prob)[i]), Val(N))
end

# A representable q² A/2 can have an unrepresentable q². Multiply by the
# signed area before the second jump and scale large jumps first.
@inline function _enstrophy_term(q, area)
    iszero(area) && return zero(area)
    return abs(q) > one(q) ? (area * (q / 2)) * q : ((area * q) * q) / 2
end

function _contour_enstrophy(cs::Vector{PVContour{T}}) where {T}
    W = promote_type(T, Float64)
    s = zero(W)
    for c in cs
        is_spanning(c) && continue
        s += _enstrophy_term(W(c.pv), _raw_polygon_area(c.nodes))
    end
    return s
end

"""
    enstrophy(prob)

Enstrophy `½ ∑ qᵢ² Aᵢ` of a `ContourProblem` or
`MultiLayerContourProblem`.

Uses signed area `Aᵢ` from the shoelace formula (positive for CCW, negative
for CW contours), so contributions from inner boundaries are subtracted.
Spanning contours are excluded (see `circulation`).

!!! warning
    This diagnostic is exact when contours encode disjoint PV regions through
    their signed areas, but it does not reconstruct the fully squared piecewise
    PV field for arbitrary nested multi-jump contour sets. In those cases the
    missing cross-terms make the result only approximate.
"""
function enstrophy(prob::ContourProblem{K, D, T}) where {K, D, T}
    return T(_contour_enstrophy(_host_contours(prob)))
end

"""
    angular_momentum(prob)

Angular momentum `∑ qᵢ ∫ r² dA` of a `ContourProblem`. For a
`MultiLayerContourProblem` each layer's moment is weighted by the kernel's
`layer_thicknesses` `Hₗ`, `∑ₗ Hₗ ∑ᵢ qᵢ ∫ r² dA`: layers exchange angular
momentum through the coupling, and only this depth-weighted sum is conserved.
"""
function angular_momentum(prob::ContourProblem{K, D, T}) where {K, D, T}
    return _angular_momentum((_host_contours(prob),), (one(T),), T)
end

# Store the origin, twice the area, six times the first moments and twelve
# times the second moment. Keep their common integer factors until the final
# reduction so translating a neutral group does not subtract large r² terms.
@inline function _shift_moments(m, x, y)
    ox, oy, a, mx, my, j = m
    dx, dy = ox - x, oy - y
    return SVector(x, y, a, mx + 3dx*a, my + 3dy*a,
                   j + 4*(dx*mx + dy*my) + 6*(dx*dx + dy*dy)*a)
end

@inline function _scale_moments(m, q)
    ox, oy, a, mx, my, j = m
    return SVector(ox, oy, q*a, q*mx, q*my, q*j)
end

@inline _world_moment(m::SVector{6,W}) where {W} =
    _shift_moments(m, zero(W), zero(W))[6] / 12

_second_moment_r2(c::PVContour{T}) where {T} = T(_world_moment(_local_moments(c)))

function _local_moments(c::PVContour{T}) where {T}
    # Green's-theorem polygon formula for ∫(x²+y²)dA. Inner boundaries keep
    # their signed orientation, matching the area convention used elsewhere.
    nodes = c.nodes
    n = length(nodes)
    W = promote_type(T, Float64)
    (n < 3 || is_spanning(c)) && return zero(SVector{6,W})
    origin = SVector{2,W}(nodes[1])
    area2 = zero(W)
    first_moment_x6 = zero(W)
    first_moment_y6 = zero(W)
    local_moment12 = zero(W)
    @inbounds for i in 1:n
        point = nodes[i] - origin
        nxt = next_node(c, i) - origin
        xi, yi = point[1], point[2]
        xj, yj = nxt[1], nxt[2]
        cross = xi * yj - xj * yi
        area2 += cross
        first_moment_x6 += (xi + xj) * cross
        first_moment_y6 += (yi + yj) * cross
        local_moment12 += (xi^2 + xi * xj + xj^2) * cross
        local_moment12 += (yi^2 + yi * yj + yj^2) * cross
    end
    return SVector(origin[1], origin[2], area2, first_moment_x6, first_moment_y6, local_moment12)
end

_weighted_moments(c::PVContour) = _scale_moments(_local_moments(c), c.pv)
_weighted_moments(m::SVector{6}) = m

function _angular_momentum(layers, thickness, ::Type{T}) where {T}
    W = promote_type(T, Float64)
    total = zero(SVector{6,W})
    for i in eachindex(layers), c in layers[i]
        m = _scale_moments(_weighted_moments(c), W(thickness[i]))
        iszero(m[3]) && iszero(m[4]) && iszero(m[5]) && iszero(m[6]) && continue
        # Use the nearer local origin to avoid magnifying roundoff when a
        # faraway, weak patch is encountered before one near the origin.
        if iszero(total) || max(abs(m[1]),abs(m[2])) < max(abs(total[1]),abs(total[2]))
            total, m = m, total
        end
        x, y = total[1], total[2]
        _, _, a, mx, my, j = _shift_moments(m, x, y)
        total += SVector(zero(W), zero(W), a, mx, my, j)
    end
    return T(_world_moment(total))
end

# Per-node partials of the polygon area and second moment, relative to the
# contour's first node; a segmented scan over `contour_of_node` reduces them.
@kernel function _state_area_moment_partials_kernel!(cross_part, fmx_part, fmy_part,
                                                     lm_part, x, y, wrapx, wrapy,
                                                     offsets, lengths,
                                                     contour_of_node, local_index,
                                                     total_nodes)
    g = @index(Global)
    if g <= total_nodes
        @inbounds begin
            ci = contour_of_node[g]
            li = local_index[g]
            n = lengths[ci]
            off = offsets[ci]
            # Widen the products before storing the much smaller partials.
            W = promote_type(eltype(x), Float64)
            ox = W(x[off])
            oy = W(y[off])
            xi = x[g] - ox
            yi = y[g] - oy
            xj = li < n ? x[g + 1] - ox : x[off] + wrapx[ci] - ox
            yj = li < n ? y[g + 1] - oy : y[off] + wrapy[ci] - oy
            cross = xi * yj - xj * yi
            cross_part[g] = cross
            fmx_part[g] = (xi + xj) * cross
            fmy_part[g] = (yi + yj) * cross
            lm_part[g] = (xi * xi + xi * xj + xj * xj) * cross +
                         (yi * yi + yi * yj + yj * yj) * cross
        end
    end
end

@kernel function _state_area_moment_kernel!(area, moment, cross_scan, fmx_scan,
                                            fmy_scan, lm_scan, x, y, wrapx, wrapy,
                                            offsets, lengths, pv, ncontours)
    ci = @index(Global)
    if ci <= ncontours
        T = eltype(area)
        n = lengths[ci]
        if n < 3 || !iszero(wrapx[ci]) || !iszero(wrapy[ci])
            area[ci] = zero(T)
            moment[ci] = zero(eltype(moment))
        else
            off = offsets[ci]
            last = off + n - 1
            @inbounds begin
                ox = eltype(cross_scan)(x[off])
                oy = eltype(cross_scan)(y[off])
                area2 = cross_scan[last]
                first_moment_x6 = fmx_scan[last]
                first_moment_y6 = fmy_scan[last]
                local_moment12 = lm_scan[last]
            end
            area[ci] = area2 / T(2)
            m = SVector(ox, oy, area2, first_moment_x6, first_moment_y6, local_moment12)
            if eltype(moment) <: SVector
                moment[ci] = _scale_moments(m, pv[ci])
            else
                moment[ci] = _world_moment(m)
            end
        end
    end
end

function _state_area_moment(state::DeviceContourState{T},
                            dev::AbstractDevice=CPU(), ::Type{W}=T,
                            ::Type{M}=W) where {T,W,M}
    ncontours = length(state.lengths)
    area = device_zeros(dev, W, ncontours)
    moment = device_zeros(dev, M, ncontours)
    if ncontours > 0
        total_nodes = length(state.x)
        parts = ntuple(_ -> device_zeros(dev, promote_type(T, Float64), total_nodes), 4)
        if total_nodes > 0
            @_ka_launch dev total_nodes _state_area_moment_partials_kernel!(
                parts..., state.x, state.y, state.wrapx, state.wrapy,
                state.offsets, state.lengths, state.contour_of_node,
                state.local_index, total_nodes)
        end
        scans = _device_segmented_scan(parts, state.contour_of_node, total_nodes,
                                       (+, +, +, +), dev)
        @_ka_launch dev ncontours _state_area_moment_kernel!(
            area, moment, scans..., state.x, state.y, state.wrapx, state.wrapy,
            state.offsets, state.lengths, state.pv, ncontours)
    end
    return area, moment
end

_state_vortex_area(state::DeviceContourState, dev::AbstractDevice=CPU()) =
    first(_state_area_moment(state, dev))

@kernel function _state_weighted_diagnostic_kernel!(partial, area, pv,
                                                    mode, ncontours)
    ci = @index(Global)
    if ci <= ncontours
        q = pv[ci]
        if mode == UInt8(1)
            partial[ci] = q * area[ci]
        else
            partial[ci] = _enstrophy_term(eltype(partial)(q), area[ci])
        end
    end
end

function _state_weighted_diagnostic(state::DeviceContourState{T}, mode::UInt8,
                                    dev::AbstractDevice=CPU(), ::Type{W}=T) where {T,W}
    area, _ = _state_area_moment(state, dev, W)
    ncontours = length(state.lengths)
    partial = device_zeros(dev, W, ncontours)
    if ncontours > 0
        @_ka_launch dev ncontours _state_weighted_diagnostic_kernel!(
            partial, area, state.pv, mode, ncontours)
    end
    return sum(to_cpu(partial))
end

_state_circulation(state::DeviceContourState{T}, dev::AbstractDevice=CPU()) where {T} =
    T(_state_weighted_diagnostic(state, UInt8(1), dev, promote_type(T, Float64)))

_state_enstrophy(state::DeviceContourState{T}, dev::AbstractDevice=CPU()) where {T} =
    T(_state_weighted_diagnostic(state, UInt8(2), dev, promote_type(T, Float64)))

function _state_moment_components(state::DeviceContourState{T}, dev) where {T}
    W = promote_type(T, Float64)
    return to_cpu(last(_state_area_moment(state, dev, W, SVector{6,W})))
end

_state_angular_momentum(state::DeviceContourState{T}, dev::AbstractDevice=CPU()) where {T} =
    _angular_momentum((_state_moment_components(state, dev),), (one(T),), T)

circulation(prob::ContourProblem{K,D,T,GPU,S}) where {
    K<:AbstractKernel, D<:AbstractDomain, T<:AbstractFloat, S} = _state_circulation(_device_state(prob), prob.dev)

vortex_area(prob::ContourProblem{K,D,T,GPU,S}) where {
    K<:AbstractKernel, D<:AbstractDomain, T<:AbstractFloat, S} = to_cpu(_state_vortex_area(_device_state(prob), prob.dev))

enstrophy(prob::ContourProblem{K,D,T,GPU,S}) where {
    K<:AbstractKernel, D<:AbstractDomain, T<:AbstractFloat, S} = _state_enstrophy(_device_state(prob), prob.dev)

angular_momentum(prob::ContourProblem{K,D,T,GPU,S}) where {
    K<:AbstractKernel, D<:AbstractDomain, T<:AbstractFloat, S} = _state_angular_momentum(_device_state(prob), prob.dev)

function circulation(prob::MultiLayerContourProblem{N,K,D,T,GPU,S}) where {
    N, K<:MultiLayerQGKernel{N}, D<:AbstractDomain, T<:AbstractFloat,S}
    W = promote_type(T, Float64)
    s = zero(W)
    for i in 1:N
        s += _state_weighted_diagnostic(_device_state(prob)[i], UInt8(1), prob.dev, W)
    end
    return T(s)
end

function vortex_area(prob::MultiLayerContourProblem{N,K,D,T,GPU,S}) where {
    N, K<:MultiLayerQGKernel{N}, D<:AbstractDomain, T<:AbstractFloat,S}
    ntuple(i -> to_cpu(_state_vortex_area(_device_state(prob)[i], prob.dev)), Val(N))
end

function enstrophy(prob::MultiLayerContourProblem{N,K,D,T,GPU,S}) where {
    N, K<:MultiLayerQGKernel{N}, D<:AbstractDomain, T<:AbstractFloat, S}
    W = promote_type(T, Float64)
    s = zero(W)
    for i in 1:N
        s += _state_weighted_diagnostic(_device_state(prob)[i], UInt8(2), prob.dev, W)
    end
    return T(s)
end

function angular_momentum(prob::MultiLayerContourProblem{N,K,D,T,GPU,S}) where {
    N, K<:MultiLayerQGKernel{N}, D<:AbstractDomain, T<:AbstractFloat, S}
    layers = map(s -> _state_moment_components(s, prob.dev), _device_state(prob))
    return _angular_momentum(layers, prob.kernel.layer_thicknesses, T)
end

# Fallback for unsupported kernel/domain combinations
"""
    energy(prob)

Energy diagnostic for a `ContourProblem` or
`MultiLayerContourProblem`.

Available implementations depend on the kernel/domain combination:

- Euler, QG, and SQG on [`UnboundedDomain`](@ref)
- Euler, QG, and SQG on [`PeriodicDomain`](@ref)
- multi-layer QG on unbounded and periodic domains

For periodic SQG with `δ ≥ min(Lx, Ly)/4`, energy uses the Fourier transform
of the closed polygons with an automatic cutoff independent of the Ewald
cache. At smaller `δ`, increase `n_images` to check convergence of the
algebraically decaying real-space contribution.

Unsupported combinations throw an `ArgumentError`.

!!! warning
    Only closed contours with at least three nodes enter the energy. Spanning
    contours (those that wrap the periodic domain, e.g. from
    [`beta_staircase`](@ref)) bound no finite area and are silently excluded,
    as in [`circulation`](@ref). For a problem with spanning contours the
    returned value is therefore the self-energy of the closed contours alone,
    without their interaction with the spanning ones, and it is **not** a
    conserved quantity of the flow: do not use it to monitor conservation on
    a `beta_staircase` background.
"""
function energy(prob::ContourProblem)
    throw(ArgumentError(
        "energy is not implemented for $(typeof(prob.kernel)) on $(typeof(prob.domain)). " *
        "Supported: EulerKernel/QGKernel/SQGKernel on UnboundedDomain or PeriodicDomain."))
end

function energy(prob::MultiLayerContourProblem{N, K, D, T, GPU}) where {N, K, D, T}
    throw(ArgumentError(
        "GPU multi-layer energy is implemented for UnboundedDomain and PeriodicDomain; " *
        "got $(D). Use dev=CPU() for this diagnostic."))
end

function energy(prob::MultiLayerContourProblem{N, K, UnboundedDomain, T, GPU}) where {N, K, T}
    return _ka_multilayer_energy_from_states(_device_state(prob), prob.kernel,
                                             prob.domain, prob.dev; workspace=execution_workspace(prob))
end

function energy(prob::MultiLayerContourProblem{N, K, PeriodicDomain{T}, T, GPU}) where {N, K, T}
    return _ka_multilayer_energy_from_states(_device_state(prob), prob.kernel,
                                             prob.domain, prob.dev; workspace=execution_workspace(prob))
end

function circulation(prob::MultiLayerContourProblem{N, K, D, T}) where {N, K, D, T}
    # Multi-layer scalar diagnostics are summed over all layers. Layer-resolved
    # values can be obtained by applying the single-contour diagnostics to
    # `_host_contours(prob)[i]` directly.
    return T(sum(_contour_circulation, _host_contours(prob)))
end

function enstrophy(prob::MultiLayerContourProblem{N, K, D, T}) where {N, K, D, T}
    return T(sum(_contour_enstrophy, _host_contours(prob)))
end

function angular_momentum(prob::MultiLayerContourProblem{N, K, D, T}) where {N, K, D, T}
    # Only the depth-weighted sum is invariant; see the docstring.
    return _angular_momentum(_host_contours(prob), prob.kernel.layer_thicknesses, T)
end
