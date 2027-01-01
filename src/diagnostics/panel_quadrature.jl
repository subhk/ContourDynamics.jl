# Resolve the free-space potential where two straight panels meet. The
# smoother periodic correction and its Fourier sum use the same Gauss rule.
abstract type _FreeEnergyPotential end
struct _EulerPanelPotential <: _FreeEnergyPotential end
struct _SQGEnergyPotential{T} <: _FreeEnergyPotential
    δ::T
end
struct _PeriodicEnergyPotential{K,T,F}
    free::K
    period::SVector{2,T}
    f::F
end

@inline (::_EulerPanelPotential)(r) = _euler_energy_potential_scalar(dot(r, r))
@inline (p::_SQGEnergyPotential)(r) = _sqg_regularized_energy_potential_scalar(dot(r, r), p.δ)
@inline _energy_period(p::_PeriodicEnergyPotential) = p.period

# At normal distance h from a line, let f(z) = Φ(√(h²+z²)). Return
#   I(z) = ∫₀ᶻ f(t) dt, P(z) = ∫₀ᶻ I(t) dt (up to a constant),
#   H(z) = h ∫₀ᶻ G(√(h²+t²)) dt,  G(r) = ∫₀¹ u Φ(ur) du.
# P integrates parallel panels by endpoint differences. For oblique
# panels div(r G) = Φ, so H gives the flux through a parallelogram edge.
@inline function _panel_primitives(z::T, h::T, ::_EulerPanelPotential) where {T}
    z2, h2 = z*z, h*h
    r2 = z2 + h2
    iszero(r2) && return zero(T), zero(T), zero(T)
    l = log(r2)
    moment = z * (z2/3 + h2)
    I = ((2-l)*moment + z*(2z2/9 + 4h2/3) - (4h*h2/3)*atan(z, h)) / 4
    P = z*I - r2^2 * (T(2.5)-l) / 16
    H = h * (I/4 + moment/32)
    return I, P, H
end

# Inside a broad SQG core the elementary antiderivatives contain terms
# much larger than the integral. For x = r²/δ², Φ/δ has coefficients
# binomial(1/2,n)/n. Integrate the powers on the line using the recurrence
# for Mₙ = ∫₀¹ ((h² + z²t²)/δ²)ⁿ dt obtained by parts.
@inline function _sqg_core_primitives(z, h, δ::T, r2, x) where {T}
    h2 = (h/δ)^2
    moment = power = one(T)
    integral = flux = radial = zero(T)
    binom = T(0.5)
    for n in 1:precision(T)
        power *= x
        moment = (power + 2n*h2*moment) / (2n+1)
        c = binom/n
        integral += c*moment
        flux += c*moment/(2n+2)
        radial += c*power/(2n+2)
        abs(c*power) <= eps(T)*x && break
        binom *= (T(0.5)-n)/(n+1)
    end
    I = z * (δ * integral)
    return I, z*I - r2*(δ*radial), h*z*(δ*flux)
end

@inline function _panel_primitives(z::T, h::T, p::_SQGEnergyPotential) where {T}
    δ = p.δ
    z2, h2, δ2 = z*z, h*h, δ*δ
    r2 = z2 + h2
    r2 < δ2/8 && return _sqg_core_primitives(z, h, δ, r2, r2/δ2)
    a = hypot(h, δ)
    s = hypot(z, a)
    # The inverse hyperbolic and angular terms integrate log(s+δ).
    # Factor each ratio separately to avoid overflowing the products.
    gap = r2 / (s + δ)
    ratio_log = (gap / 2) / δ
    l = isfinite(ratio_log) ? log1p(ratio_log) : log(s + δ) - log(2δ)
    ratio = z / a
    u = isfinite(ratio) ? asinh(ratio) : copysign(log(abs(z)) + log(T(2)) - log(a), z)
    θ = atan((h / (a + δ)) * (z / (s + a)))
    I = z*(s - 2δ*l) + (h2 - δ2)*u - 4δ*h*θ
    # Fix the constant of the first radial moment at zero. Keeping a
    # common term proportional to δ³ would swamp the endpoint differences.
    G = gap * (4s + 5δ) / (6*(s + δ)) - δ*l
    P = z*I - r2*G
    H = h*(z*(s/3 + δ/2 - δ*l) + (h2/3 - δ2)*u) + 2δ*(δ2/3 - h2)*θ
    return I, P, H
end

# The projections of two uniform panels give a trapezoidal weight. Shared
# interior endpoints cancel algebraically, independent of subdivision.
@inline function _parallel_panel_average(m, a, b, free)
    len = sqrt(dot(a, a))
    width = abs(dot(a, b)) / len
    t = dot(m, a) / len
    h = abs(_cross2(m, a)) / len
    P(z) = _panel_primitives(z, h, free)[2]
    wide, narrow = len + width, len - width
    if iszero(t) && iszero(narrow)
        return (P(wide) - P(zero(t))) / (2len*width)
    end
    return ((P(t+wide) + P(t-wide)) - (P(t+narrow) + P(t-narrow))) / (4len*width)
end

@inline function _panel_edge_flux(m, a, free)
    len = sqrt(dot(a, a))
    h = _cross2(m, a) / len
    iszero(h) && return zero(h)
    t = dot(m, a) / len
    H(z) = _panel_primitives(z, abs(h), free)[3]
    return sign(h) * (H(t+len) - H(t-len))
end

# A very short panel or a small angle can make division by the area
# ill-conditioned. Integrate the longer panel analytically at each sample
# on the shorter one. A cubic map resolves shared endpoints.
function _projected_panel_average(m, a, b, free, use_projection)
    T = eltype(m)
    len = sqrt(dot(a, a))
    t0, dt = dot(m, a) / len, dot(b, a) / len
    h0, dh = _cross2(m, a) / len, _cross2(b, a) / len
    # A slightly tilted copy of a straight edge must approach the same
    # endpoint integral as the tilt vanishes. Quadrature of the difference
    # preserves that cancellation even when the two meshes differ.
    base = use_projection ? _parallel_panel_average(m, a, b, free) : zero(T)
    line(t, h) = _panel_primitives(t+len, h, free)[1] - _panel_primitives(t-len, h, free)[1]
    nodes, weights = _gl5_nodes_weights(T)
    total = zero(T)
    pieces = 8
    for j in 1:pieces
        @inbounds for q in 1:5
            ξ = (T(2j - 1 - pieces) + nodes[q]) / T(pieces)
            u = ξ * (3-ξ^2)/2
            t = t0 + u * dt
            value = line(t, abs(h0 + u * dh))
            use_projection && (value -= line(t, abs(h0)))
            total += weights[q] * (3*(1-ξ^2)/2) * value
        end
    end
    return base + total / (4pieces*len)
end

@inline _softening2(::_EulerPanelPotential, ::Type{T}) where {T} = zero(T)
@inline _softening2(p::_SQGEnergyPotential, ::Type{T}) where {T} = p.δ^2

@inline function _panel_rule(m, a, b, free, scale, m2)
    # Far apart, differences of endpoint primitives lose accuracy. A
    # regularized SQG core wider than both panels is equally smooth.
    δ2 = _softening2(free, eltype(m))
    # At the core the potential starts at second order in distance.
    # The relative error of the three-point rule then falls as (ℓ/δ)^4
    # instead of (ℓ/r)^6. Keep five points over the wider transition.
    (m2 > 64^2 * scale || δ2 > 512^2 * scale) && return 3
    return m2 > 128scale || δ2 > 512scale ? 5 : 0
end

# Endpoint differences and the area division can lose most of the
# precision in Float32. Widen the local calculation before either step.
@inline _wide_panel(k::_EulerPanelPotential) = k
@inline _wide_panel(k::_SQGEnergyPotential) = _SQGEnergyPotential(Float64(k.δ))

@inline function _near_panel_average(m::SVector{2,Float32}, a, b,
        free::Union{_EulerPanelPotential,_SQGEnergyPotential}, scale, m2)
    x, u, v = SVector{2,Float64}(m), SVector{2,Float64}(a), SVector{2,Float64}(b)
    return Float32(_near_panel_average(x, u, v, _wide_panel(free),
                                      dot(u, u) + dot(v, v), dot(x, x)))
end

function _near_panel_average(m, a, b, free, scale, m2)
    T = eltype(m)
    if dot(a,a) < dot(b,b)
        a, b = b, a
    end
    area = abs(_cross2(a, b))
    proj = abs(dot(a, b))
    small = sqrt(eps(T)) * max(m2, scale, _softening2(free, T))
    if area <= 8eps(T)*proj && proj > small
        return _parallel_panel_average(m, a, b, free)
    elseif area <= max(small, cbrt(eps(T))*proj)
        return _projected_panel_average(m, a, b, free, proj > small)
    end
    along_a = _panel_edge_flux(m-b, a, free) - _panel_edge_flux(m+b, a, free)
    along_b = _panel_edge_flux(m+a, b, free) - _panel_edge_flux(m-a, b, free)
    return (along_a + along_b) / (4 * _cross2(a, b))
end

# Limit the extent of a periodic panel to one eighth of the shorter
# period so the remainder after subtracting the local free-space kernel
# is smooth. Use the same subdivision in the Parseval structure factor.
@inline _energy_panels(kernel, a, period) =
    max(1, ceil(Int, 16 * (_panel_distance(a[1], a[2]) / min(period[1], period[2]))))
@inline _energy_order(kernel, a, period) =
    dot(a, a) >= (min(period[1], period[2]) / 128)^2 ? 5 : 3

@inline _energy_pair_average(m, a, b, nodes, weights, free::_FreeEnergyPotential) =
    _panel_average(m, a, b, nodes, weights, free, nothing, nothing)

@inline function _energy_pair_average(m, a, b, nodes, weights, p::_PeriodicEnergyPotential)
    na = _energy_panels(p.free, a, p.period)
    nb = _energy_panels(p.free, b, p.period)
    if na == 1 && nb == 1
        return _panel_average(m, a, b, nodes, weights, p.free, p.period, p.f)
    end
    u, v = a / na, b / nb
    total = zero(eltype(m))
    for i in 1:na, j in 1:nb
        offset = (2i - 1 - na) * u - (2j - 1 - nb) * v
        total += _panel_average(m + offset, u, v, nodes, weights, p.free, p.period, p.f)
    end
    return total / (na * nb)
end

function _panel_average(m, a, b, nodes, weights, free, period, periodic)
    if period !== nothing
        m = m - round.(m ./ period) .* period
    end
    scale, m2 = dot(a, a) + dot(b, b), dot(m, m)
    order = _panel_rule(m, a, b, free, scale, m2)
    x5, w5 = _gl5_nodes_weights(eltype(m))
    high_a = period !== nothing && _energy_order(free, a, period) == 5
    high_b = period !== nothing && _energy_order(free, b, period) == 5
    near = if order == 3
        periodic !== nothing && !high_a && !high_b &&
            return _gauss_pair_quad(m, a, b, nodes, weights, periodic)
        _gauss_pair_quad(m, a, b, nodes, weights, free)
    elseif order == 5
        high_a && high_b && return _gauss_pair_quad(m, a, b, x5, w5, periodic)
        _gauss_pair_quad(m, a, b, x5, w5, free)
    else
        _near_panel_average(m, a, b, free, scale, m2)
    end
    periodic === nothing && return near
    remainder = r -> periodic(r) - free(r)
    if high_a && high_b
        return near + _gauss_pair_quad(m, a, b, x5, w5, remainder)
    elseif high_a
        return near + _gauss_pair_quad(m, a, b, x5, w5, nodes, weights, remainder)
    elseif high_b
        return near + _gauss_pair_quad(m, a, b, nodes, weights, x5, w5, remainder)
    end
    return near + _gauss_pair_quad(m, a, b, nodes, weights, remainder)
end
