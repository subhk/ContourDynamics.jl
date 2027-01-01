# The QG potential changes rapidly over distances of order Ld. On a long
# self-panel a tensor rule places a finite fraction of its weight at r=0.
# Keep the short-distance part separate so the same quadrature works in
# free space and inside the periodic Ewald split.
struct _QGEnergyPotential{T} <: _FreeEnergyPotential
    Ld::T
end

@inline (p::_QGEnergyPotential)(r) = _qg_energy_potential_scalar(dot(r, r), p.Ld)

# ∫₀¹ w(t) Φ(r + t v) dt for w(t) = 1-t or 1. Grade the closest point with
# a fourth power, resolving the narrow core with a fixed amount of work.
function _qg_weighted_line(r, v, Ld::T, taper=true; from_closest=false) where {T}
    v2 = dot(v, v)
    reach = -log(eps(T)) * Ld
    if from_closest && taper && sqrt(dot(r, r)) > reach
        # Here r is normal to v and K₀ is negligible throughout. Integrate
        # (1-t) log(h² + t²|v|²) exactly. Subtracting a self-panel integral
        # would introduce a narrow core into an otherwise smooth integral.
        h2, len = dot(r, r), sqrt(v2)
        h = sqrt(h2)
        z = v2 / h2
        ratio = iszero(z) ? one(T) : isinf(z) ? zero(T) : log1p(z) / z
        angle = iszero(len) ? one(T) : h * atan(len, h) / len
        smooth = log(h2 + v2) / 2 - T(1.5) + 2angle - ratio / 2
        return Ld^2 * (smooth - log(2Ld) + T(Base.MathConstants.eulergamma))
    end
    # On a long self-panel the upper limit can be extended to infinity
    # for K₀. Its zeroth and first moments are π/2 and 1. For a nearby
    # parallel panel use the same base and integrate only the difference,
    # so the two integrals agree as the gap tends to zero.
    long = from_closest && taper && sqrt(v2) > reach
    base = zero(T)
    if long
        ρ = Ld / sqrt(v2)
        log_ratio = iszero(ρ) ? log(v2) / 2 - log(2Ld) : -log(2ρ)
        base = Ld^2 * (T(π) * ρ - 2ρ^2 + log_ratio + T(Base.MathConstants.eulergamma) - T(1.5))
        iszero(r) && return base
    end
    t0 = from_closest || iszero(v2) ? zero(T) : clamp(-dot(r, v) / v2, zero(T), one(T))
    closest = r + t0 * v
    nodes, weights = _gl5_nodes_weights(T)
    acc = zero(T)
    if !from_closest && dot(closest, closest) > v2
        # Smooth throughout the interval.
        @inbounds for q in 1:5
            t = (one(T) + nodes[q]) / 2
            x = r + t * v
            w = taper ? one(T) - t : one(T)
            acc += weights[q] * w * _qg_energy_potential_scalar(dot(x, x), Ld)
        end
        return acc / 2
    end
    # A shared endpoint must always use the same rule, even when its
    # distance rounds to opposite sides of Ld in two adjacent panels.
    pieces = from_closest || sqrt(v2) > Ld ? 20 : 8
    for side in 1:2
        span = side == 1 ? -t0 : one(T) - t0
        iszero(span) && continue
        for j in 1:pieces
            @inbounds for q in 1:5
                u = (T(2j - 1) + nodes[q]) / T(2pieces)
                dt = span * u^4
                x = closest + dt * v
                height = taper ? (one(T) - t0) - dt : one(T)
                w = weights[q] * abs(span) * u^3 * height
                value = _qg_energy_potential_scalar(dot(x, x), Ld)
                long && (value -= _qg_energy_potential_scalar(dt^2 * v2, Ld))
                acc += w * value
            end
        end
    end
    return base + acc * T(2) / T(pieces)
end

# Close parallel panels. With m = h + t*a, h ⟂ a and b = β*a, the second
# primitive of Φ(h + z*a) is F(z) = z² ∫₀¹ (1-u) Φ(h + uz*a) du. Differences
# of F at the four ends integrate both parameters. Interior ends cancel
# when either edge is split, even if the opposite edge has no such split.
function _qg_parallel_average(m, a, β, Ld)
    t = dot(m, a) / dot(a, a)
    h = m - t * a
    F(z) = iszero(z) ? zero(z) : z^2 * _qg_weighted_line(h, z * a, Ld; from_closest=true)
    iszero(t) && β == 1 && return 2 * _qg_weighted_line(h, 2a, Ld; from_closest=true)
    wide, narrow = 1 + β, 1 - β
    return ((F(t + wide) + F(t - wide)) - (F(t + narrow) + F(t - narrow))) / (4β)
end

# Project the shorter half-vector b onto a. For two uniform points with
# parameters s,u ∈ [-1,1], the difference along a is z = s - βu.
# Its density is trapezoidal, with a flat middle |z| ≤ 1-β and two ramps
# to ±(1+β). At a fixed transverse quadrature node, the separation varies
# linearly on each piece. The transverse offset tapers to zero at the tips.
@inline function _qg_projected_line(m, center, ramp, offset, β, Ld)
    r = m + offset
    plus = _qg_weighted_line(r + center, ramp - offset, Ld)
    minus = _qg_weighted_line(r - center, -ramp - offset, Ld)
    total = β * (plus + minus)
    if β < 1
        total += (1 - β) * _qg_weighted_line(r - center, 2center, Ld, false)
    end
    return total
end

# For oblique panels the separation vectors fill a parallelogram. Write
# Φ = div(r G) where G(r) = ∫₀¹ t Φ(tr) dt. The divergence theorem reduces
# the double integral to four edges. Contributions on an internal edge
# then cancel when either input is subdivided, including at a sharp turn.
#
# Integrate each term of the small-argument K₀ series, including log(t).
const _QG_RADIAL_I = ntuple(k -> _K0_SERIES_I0[k] / (2k + 2), 13)
const _QG_RADIAL_K = ntuple(k -> (_K0_SERIES_K0[k] + _QG_RADIAL_I[k]) / (2k + 2), 13)

# Differentiate the existing Chebyshev polynomial for exp(x)√x K₀(x).
# Its derivative supplies K₁ = -K₀' on the same interval x > 2.
const _K0_CHEBYSHEV_DERIVATIVE = let
    c = _K0_CHEBYSHEV
    d = zeros(length(c) + 1)
    for k in (length(c) - 1):-1:1
        d[k] = 2k * c[k + 1] + d[k + 2]
    end
    d[1] /= 2
    Tuple(d[1:end-2])
end

@inline function _qg_k1_tail(x::T) where {T}
    t = 4 / x - 1
    p = _chebyshev_series(map(T, _K0_CHEBYSHEV), t)
    dp = _chebyshev_series(map(T, _K0_CHEBYSHEV_DERIVATIVE), t)
    return exp(-x) / sqrt(x) * ((1 + inv(2x)) * p + 4dp / (x * x))
end

@inline function _qg_radial_average(r2, Ld::T) where {T}
    iszero(r2) && return zero(T)
    inv2Ld = inv(Ld) / 2
    y = (r2 * inv2Ld) * inv2Ld
    if y <= 1
        log_half = y < floatmin(T) ? log(r2) / 2 - log(Ld) - log(T(2)) : log(y) / 2
        return r2 / 2 * (evalpoly(y, map(T, _QG_RADIAL_K)) -
                         log_half * evalpoly(y, map(T, _QG_RADIAL_I)))
    end
    x = sqrt(r2) / Ld
    # ∫₀ˣ s K₀(s) ds = 1 - x K₁(x).
    return Ld^2 * (log(x / 2) + T(Base.MathConstants.eulergamma) - T(0.5) +
                    2 * (inv(x) - _qg_k1_tail(x)) / x)
end

# Primitive of h G(hypot(t,h)) beyond the exponential tail of K₁.
@inline function _qg_outer_flux(t, h, Ld::T) where {T}
    angle = atan(t, h)
    smooth = log(t^2 + h^2) / 2 - log(2Ld) + T(Base.MathConstants.eulergamma) - T(1.5)
    return Ld^2 * (t * h * smooth + (h^2 + 2Ld^2) * angle)
end

# Positive half of the ten-point Gauss–Legendre rule.
const _QG_GL10_X = (0.1488743389816312, 0.4333953941292472, 0.6794095682990244,
                    0.8650633666889845, 0.9739065285171717)
const _QG_GL10_W = (0.29552422471475287, 0.26926671930999635, 0.21908636251598204,
                    0.1494513491505806, 0.06667134430868814)

# Signed integral from the perpendicular foot to one endpoint. Restrict
# graded quadrature to the core, even for panels many thousands of Ld long.
function _qg_endpoint_flux(t, h, Ld::T, reach) where {T}
    iszero(t) && return zero(T)
    h >= reach && return _qg_outer_flux(t, h, Ld)
    v = clamp(t, -reach, reach)
    tail = t == v ? zero(T) : _qg_outer_flux(t, h, Ld) - _qg_outer_flux(v, h, Ld)
    acc = zero(T)
    pieces = 4
    @inbounds for j in 1:pieces, q in 1:5, side in (-1, 1)
        u = (T(2j - 1) + side * T(_QG_GL10_X[q])) / T(2pieces)
        r2 = h^2 + (v * u^4)^2
        acc += T(_QG_GL10_W[q]) * u^3 * _qg_radial_average(r2, Ld)
    end
    return tail + acc * (2h * v / pieces)
end

@inline function _qg_edge_flux(m, a, Ld::T) where {T}
    len = sqrt(dot(a, a))
    h = _cross2(m, a) / len
    iszero(h) && return zero(T)
    t = dot(m, a) / len
    reach = -log(eps(T)) * Ld
    if abs(h) < reach && dot(m, m) > 9len^2
        # Away from the origin one smooth rule on the edge suffices.
        acc = zero(T)
        @inbounds for q in 1:5
            z = T(_QG_GL10_X[q]) * len
            acc += T(_QG_GL10_W[q]) * (_qg_radial_average((t + z)^2 + h^2, Ld) +
                                       _qg_radial_average((t - z)^2 + h^2, Ld))
        end
        return acc * len * h
    end
    return sign(h) * (_qg_endpoint_flux(t + len, abs(h), Ld, reach) -
                      _qg_endpoint_flux(t - len, abs(h), Ld, reach))
end

function _qg_oblique_average(m, a, b, Ld)
    along_a = _qg_edge_flux(m - b, a, Ld) - _qg_edge_flux(m + b, a, Ld)
    along_b = _qg_edge_flux(m + a, b, Ld) - _qg_edge_flux(m - a, b, Ld)
    return (along_a + along_b) / (4 * _cross2(a, b))
end

function _qg_near_average(m, a, b, Ld::T, use_endpoints::Bool) where {T}
    if dot(a, a) < dot(b, b)
        a, b = b, a
    end
    dot(a, b) < 0 && (b = -b)
    β = min(one(T), dot(a, b) / dot(a, a))
    center = (1 - β) * a
    ramp = β * a + b
    transverse = b - β * a
    ratio = dot(transverse, transverse) / dot(a, a)
    correction = zero(T)
    if use_endpoints
        # After a rotation, rounding the vertices can make subdivisions
        # of a straight edge slightly oblique. Use the endpoint rule on
        # the projection, then integrate the change due to the tilt.
        projected = _qg_parallel_average(m, a, β, Ld)
        ratio <= (8eps(T))^2 && return projected
        correction = projected - _qg_projected_line(m, center, 2β * a, zero(transverse), β, Ld)
    elseif ratio <= (8eps(T))^2
        return _qg_projected_line(m, center, ramp, zero(transverse), β, Ld)
    end
    # For oblique crossings and sharp corners, resolve the transverse
    # variation as well. Nearly parallel panels need only one short rule.
    nodes, weights = _gl3_nodes_weights(T)
    pieces = 1 + floor(Int, 16 * ratio)
    acc = zero(T)
    for j in 1:pieces
        @inbounds for q in 1:3
            ξ = (T(2j - 1 - pieces) + nodes[q]) / T(pieces)
            # A shared vertex can lie at either end of the transverse
            # interval. The cubic map clusters samples at both ends.
            z = pieces == 1 ? ξ : ξ * (3 - ξ^2) / 2
            jac = pieces == 1 ? one(T) : 3 * (1 - ξ^2) / 2
            acc += weights[q] * jac * _qg_projected_line(
                m, center, ramp, z * transverse, β, Ld)
        end
    end
    return correction + acc / T(2pieces)
end

# Use one endpoint primitive for parallel edges unless endpoint
# differences would lose more than half the available digits.
@inline function _qg_endpoint_rule(m, a, b, scale, m2)
    T = eltype(m)
    proj = abs(dot(a, b))
    return abs(_cross2(a, b)) <= cbrt(eps(T)) * proj &&
           sqrt(eps(T)) * max(m2, scale) < proj
end

@inline function _panel_rule(m, a, b, qg::_QGEnergyPotential, scale, m2)
    _qg_endpoint_rule(m, a, b, scale, m2) && return 0
    m2 > 512scale && qg.Ld >= 8sqrt(eps(eltype(m)) * scale) && return 3
    return m2 > 64scale ? 5 : 0
end

function _near_panel_average(m, a, b, qg::_QGEnergyPotential, scale, m2)
    T = eltype(m)
    if _qg_endpoint_rule(m, a, b, scale, m2)
        return _qg_near_average(m, a, b, qg.Ld, true)
    elseif abs(_cross2(a, b)) <= sqrt(eps(T)) * max(m2, scale) || !(T <: Union{Float32,Float64})
        return _qg_near_average(m, a, b, qg.Ld, false)
    end
    return _qg_oblique_average(m, a, b, qg.Ld)
end
