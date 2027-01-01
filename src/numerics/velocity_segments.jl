# Pure per-segment formulas shared by CPU adapters and KA kernels.
# These functions accept scalars and return tuples; they allocate no arrays.
#
# Degeneracy guards test for exactly zero length or separation, never against
# an absolute floor such as eps(T): the formulas are scale invariant, so a
# patch of radius 1e-6 must be treated like one of radius 1.

# The bend angle alone cannot bound the velocity error: even a shallow
# cubic may miss its chord by many SQG or QG kernel lengths. Use the chord
# shortcut only for a genuinely straight panel, including Fourier sampling.
@inline _straight_panel(κa, κb) = iszero(κa) && iszero(κb)

@inline function _straight_euler_contribution_scalar(xi::T, yi::T,
                                                     ax::T, ay::T, bx::T, by::T,
                                                     pv::T, inv4pi::T) where {T}
    # Rotate into segment-local tangent/normal coordinates and evaluate the
    # analytic antiderivative of log(r^2) along the straight segment.
    dsx = bx - ax
    dsy = by - ay
    ds_len_sq = dsx^2 + dsy^2
    ds_len = sqrt(ds_len_sq)
    iszero(ds_len) && return zero(T), zero(T)

    tx = dsx / ds_len
    ty = dsy / ds_len
    nx = -ty
    ny = tx

    r0x = xi - ax
    r0y = yi - ay
    u_a = r0x * tx + r0y * ty
    h = r0x * nx + r0y * ny
    integral = _euler_segment_log_integral(u_a, h, ds_len)
    contrib = -inv4pi * pv * integral
    return contrib * tx, contrib * ty
end

# Targets closer to a curved segment's chord than this fraction of its length
# take the near-field evaluations below. For a contour's own nodes these are
# the two adjacent segments; the non-adjacent ones lie about one segment
# length away and stay on the far path.
@inline _curved_near_field_fraction(::Type{T}) where {T} = T(3) / T(4)

# Target position relative to the chord a→b in units of the chord: `ur` along
# it (0 at a, 1 at b), `ui` normal to it, and the squared distance to the chord
# segment in the same units.
@inline function _chord_coordinates_scalar(xi::T, yi::T, ax::T, ay::T,
                                           dsx::T, dsy::T, ds_len::T) where {T}
    rx = xi - ax
    ry = yi - ay
    ur = ((rx * dsx + ry * dsy) / ds_len) / ds_len
    ui = ((ry * dsx - rx * dsy) / ds_len) / ds_len
    off = ur - clamp(ur, zero(T), one(T))
    return ur, ui, off * off + ui * ui
end

# Dimensionless normal displacement η(p) of the cubic segment and its three
# derivatives: in complex form the curve is a + (p + iη(p))·D, D = b - a.
@inline function _cubic_displacement_scalar(ds_len::T, κa::T, κb::T, p::T) where {T}
    α = -ds_len * (T(2) * κa + κb) / T(6)
    β = ds_len * κa / T(2)
    γ = ds_len * (κb - κa) / T(6)
    return p * (α + p * (β + p * γ)),
           α + p * (T(2) * β + T(3) * γ * p),
           T(2) * β + T(6) * γ * p,
           T(6) * γ
end

@inline _cmul(ar::T, ai::T, br::T, bi::T) where {T} =
    (ar * br - ai * bi, ar * bi + ai * br)

# φ(u) = u log u - u and ψ(u) = u²(log(u)/2 - 3/4): the first and second
# antiderivatives of log u. The branch cut of the logarithm lies on the
# imaginary half-axis of sign -s. Both vanish at u = 0.
@inline function _log_antiderivatives_scalar(ur::T, ui::T, s::T) where {T}
    r2 = ur * ur + ui * ui
    iszero(r2) && return zero(T), zero(T), zero(T), zero(T)
    lr = log(r2) / T(2)
    li = s * T(π) / T(2) + atan(-s * ur, s * ui)
    φr = ur * lr - ui * li - ur
    φi = ur * li + ui * lr - ui
    ψr, ψi = _cmul(ur * ur - ui * ui, T(2) * ur * ui,
                   lr / T(2) - T(3) / T(4), li / T(2))
    return φr, φi, ψr, ψi
end

# With v(p) = p + iη(p): g = conj(v′)/v′ (the turning of the tangent),
# h = g′/v′ and h′, from the first three derivatives of η.
@inline function _cubic_turning_scalar(η1::T, η2::T, η3::T) where {T}
    c = one(T) / (one(T) + η1 * η1)
    qr = c
    qi = -c * η1                               # 1/v′
    q2r, q2i = _cmul(qr, qi, qr, qi)
    q3r, q3i = _cmul(q2r, q2i, qr, qi)
    q4r, q4i = _cmul(q3r, q3i, qr, qi)
    gr = c * (one(T) - η1 * η1)
    gi = -T(2) * c * η1
    hr = T(2) * η2 * q3i                       # -2iη″/v′³
    hi = -T(2) * η2 * q3r
    dhr = T(2) * η3 * q3i - T(6) * η2 * η2 * q4r
    dhi = -T(2) * η3 * q3r - T(6) * η2 * η2 * q4i
    return gr, gi, hr, hi, dhr, dhi
end

# Euler contribution of a cubic segment for a target close to it, where the
# far path's quadrature of kernel(curve) - kernel(chord) cannot resolve the
# offset between the two logarithmic singularities (the chord sag, ≈ κ ds²/8).
# In complex form, with the curve ζ(p) = a + v(p)·D and u(p) = (x - ζ(p))/D,
#
#     ∫ log|x - ζ|² dζ = D [2 log|D| + ∫₀¹ (ℓ + conj ℓ) v′ dp],   ℓ = log u.
#
# The log|D| term is kept apart and exact, so that a change of length unit
# adds the same multiple of D to every segment and cancels around a closed
# contour. ∫ ℓ v′ dp = φ(u_a) - φ(u_b) is exact as well. The conjugate part
# is conj ∫ ℓ g v′ dp, with g the smooth turning of the tangent; two
# integrations by parts move the singularity into endpoint terms,
#
#     ∫ ℓ g v′ dp = [-gφ - hψ]₀¹ + ∫₀¹ ψ(u) h′ dp,
#
# and leave a remainder whose integrand ψ ~ u² log u is bounded and C¹ however
# close the target is, weighted by h′ = O((κ ds)²). The logarithm's branch cut
# is placed on the side of the target that faces away from the curve. Away
# from the segment this agrees with the far path to quadrature accuracy; it is
# not used there because φ(u_a) - φ(u_b) cancels for distant targets.
@inline function _curved_euler_near_scalar(ur::T, ui::T, dsx::T, dsy::T, ds_len::T,
                                           pv::T, κa::T, κb::T, inv4pi::T) where {T}
    pc = clamp(ur, zero(T), one(T))
    ηc, _, _, _ = _cubic_displacement_scalar(ds_len, κa, κb, pc)
    s = ui - ηc >= zero(T) ? one(T) : -one(T)

    ηa, ηa′, ηa″, η‴ = _cubic_displacement_scalar(ds_len, κa, κb, zero(T))
    ηb, ηb′, ηb″, _ = _cubic_displacement_scalar(ds_len, κa, κb, one(T))
    φar, φai, ψar, ψai = _log_antiderivatives_scalar(ur, ui - ηa, s)
    φbr, φbi, ψbr, ψbi = _log_antiderivatives_scalar(ur - one(T), ui - ηb, s)
    gar, gai, har, hai, _, _ = _cubic_turning_scalar(ηa′, ηa″, η‴)
    gbr, gbi, hbr, hbi, _, _ = _cubic_turning_scalar(ηb′, ηb″, η‴)

    # S = g_a φ_a - g_b φ_b + h_a ψ_a - h_b ψ_b + ∫ ψ h′ dp
    t1r, t1i = _cmul(gar, gai, φar, φai)
    t2r, t2i = _cmul(gbr, gbi, φbr, φbi)
    t3r, t3i = _cmul(har, hai, ψar, ψai)
    t4r, t4i = _cmul(hbr, hbi, ψbr, ψbi)
    Sr = t1r - t2r + t3r - t4r
    Si = t1i - t2i + t3i - t4i
    # Split at the projection so u² log u sits at the end of a rule for
    # a target on the curve. Subdivide strongly turning arcs as well:
    # h′ contains the inverse fourth power of the complex tangent.
    g_nodes, g_weights = _gl5_nodes_weights(T)
    turn = ds_len * max(abs(κa), abs(κb))
    for side in 1:2
        lo = side == 1 ? zero(T) : pc
        len = side == 1 ? pc : one(T) - pc
        len > zero(T) || continue
        pieces = ceil(Int, clamp(T(6) * turn * len, one(T), T(8)))
        width = len / T(pieces)
        @inbounds for k in 1:pieces, q in 1:5
            p = lo + width * ((T(2k - 1) + g_nodes[q]) / T(2))
            η, η′, η″, _ = _cubic_displacement_scalar(ds_len, κa, κb, p)
            _, _, ψr, ψi = _log_antiderivatives_scalar(ur - p, ui - η, s)
            _, _, _, _, dhr, dhi = _cubic_turning_scalar(η′, η″, η‴)
            rr, ri = _cmul(ψr, ψi, dhr, dhi)
            Sr += (g_weights[q] / T(2)) * width * rr
            Si += (g_weights[q] / T(2)) * width * ri
        end
    end

    Ir = T(2) * log(ds_len) + φar - φbr + Sr
    Ii = φai - φbi - Si
    coeff = -inv4pi * pv
    return coeff * (dsx * Ir - dsy * Ii), coeff * (dsx * Ii + dsy * Ir)
end

@inline function _curved_euler_contribution_scalar(xi::T, yi::T,
                                                   ax::T, ay::T, bx::T, by::T,
                                                   pv::T, κa::T, κb::T,
                                                   inv4pi::T) where {T}
    # Curved segments use Dritschel's cubic normal displacement.
    dsx = bx - ax
    dsy = by - ay
    ds_len = sqrt(dsx^2 + dsy^2)
    iszero(ds_len) && return zero(T), zero(T)

    _straight_panel(κa, κb) &&
        return _straight_euler_contribution_scalar(xi, yi, ax, ay, bx, by, pv, inv4pi)

    # Close to the segment the chord subtraction below is not smooth: the two
    # logarithmic singularities are offset by the chord sag, and even at the
    # segment's own nodes, where they coincide, the tangent-chord angle
    # leaves a log p term in the difference.
    ur, ui, dist2 = _chord_coordinates_scalar(xi, yi, ax, ay, dsx, dsy, ds_len)
    near = _curved_near_field_fraction(T)
    if dist2 < near * near
        xi == ax && yi == ay && (ur = zero(T); ui = zero(T))
        xi == bx && yi == by && (ur = one(T); ui = zero(T))
        return _curved_euler_near_scalar(ur, ui, dsx, dsy, ds_len, pv, κa, κb, inv4pi)
    end

    vx, vy = _straight_euler_contribution_scalar(
        xi, yi, ax, ay, bx, by, pv, inv4pi)
    g_nodes, g_weights = _gl5_nodes_weights(T)

    # Form displacements in panel coordinates so fractional samples survive
    # even if the endpoints are far from the origin.
    xi -= ax
    yi -= ay
    @inbounds for q in 1:5
        p = (one(T) + g_nodes[q]) / T(2)
        sx, sy, tangent_x, tangent_y = _cubic_point_tangent_scalar(
            zero(T), zero(T), dsx, dsy, κa, κb, p)
        line_x = p * dsx
        line_y = p * dsy
        rx_curve = xi - sx
        ry_curve = yi - sy
        rx_line = xi - line_x
        ry_line = yi - line_y
        log_curve = log(max(rx_curve * rx_curve + ry_curve * ry_curve, floatmin(T)))
        log_line = log(max(rx_line * rx_line + ry_line * ry_line, floatmin(T)))
        coeff = -inv4pi * pv * (g_weights[q] / T(2))
        vx += coeff * (log_curve * tangent_x - log_line * dsx)
        vy += coeff * (log_curve * tangent_y - log_line * dsy)
    end

    return vx, vy
end

@inline function _qg_smooth_correction_scalar(rr::T, r::T, Ld::T) where {T}
    # QG = Euler logarithmic kernel plus a smooth finite deformation-radius
    # correction K₀(r/Ld) + log r, summed as a series without cancellation
    # where K₀ is logarithmic.
    rr <= 2 && return _besselk0_correction(rr) + log(2 * Ld) - T(Base.MathConstants.eulergamma)
    return _besselk0_scalar(rr) + log(r)
end

# For long panels the separate Euler and smooth terms can both dwarf the
# answer. Instead integrate K₀ itself, in chord coordinates and units of Ld.
# The cubic is a graph over the chord, so every possible singularity lies
# at pc and |p - pc|·ds is a lower bound on the distance. The substitution
# |p - pc|·ds/Ld = span·t⁶ turns the logarithm into O(t⁵ log t), while
# keeping a fixed number of rules even when the panel is many Ld long.
@inline function _qg_local_integral_scalar(ur::T, ui::T, pc::T,
                                           dx::T, dy::T, ds::T,
                                           κa::T, κb::T, Ld::T) where {T}
    η, η1, η2, η3 = _cubic_displacement_scalar(ds, κa, κb, pc)
    pc == one(T) && (η = zero(T))
    λ = Ld / ds
    x, y = (ur - pc) / λ, (ui - η) / λ
    cutoff = -log(eps(T))
    # |η′| ≤ ds·max|κ|/2. Outside this strip the entire panel is
    # exponentially small, even allowing for the slope at the projection.
    slope = ds * max(abs(κa), abs(κb)) / 2
    (abs(x) > cutoff || y * y > cutoff^2 * (one(T) + slope^2)) &&
        return zero(T), zero(T)

    nodes, weights = _gl5_nodes_weights(T)
    along, normal = zero(T), zero(T)
    pieces = 10
    for side in 1:2
        span = min((side == 1 ? pc : one(T) - pc) / λ, cutoff)
        iszero(span) && continue
        dir = side == 1 ? -one(T) : one(T)
        for k in 1:pieces
            @inbounds for q in 1:5
                t = (T(2k - 1) + nodes[q]) / T(2pieces)
                t5 = span * t^5
                w = T(6) * t5
                u = dir * t5 * t
                dp = λ * u
                # Expand about pc so small offsets survive even in Float32.
                rx = x - u
                ry = y - u * (η1 + dp * (η2 / 2 + dp * η3 / 6))
                tangent = η1 + dp * (η2 + dp * η3 / 2)
                value = weights[q] * w * _besselk0_scalar(_panel_distance(rx, ry))
                along += value
                normal += value * tangent
            end
        end
    end
    scale = λ / T(2pieces)
    return scale * (dx * along - dy * normal), scale * (dy * along + dx * normal)
end

# ∫₀¹ [K₀(r/Ld) + log r] c′(p) dp. For short panels split at pc so that a
# target on the curve places the r² log r term at the end of each rule.
# With pc = 0 and refine = false this is the original periodic rule.
@inline function _qg_smooth_integral_scalar(xi::T, yi::T,
                                            ax::T, ay::T, bx::T, by::T,
                                            κa::T, κb::T, Ld::T, pc::T,
                                            refine::Bool=false) where {T}
    nodes, weights = _gl5_nodes_weights(T)
    dx, dy = bx - ax, by - ay
    xi -= ax
    yi -= ay
    cx, cy = zero(T), zero(T)
    for side in 1:2
        lo = side == 1 ? zero(T) : pc
        len = side == 1 ? pc : one(T) - pc
        iszero(len) && continue
        pieces = refine && len > T(0.5) ? 2 : 1
        width = len / T(pieces)
        @inbounds for k in 1:pieces, q in 1:5
            p = lo + width * ((T(2k - 1) + nodes[q]) / 2)
            sx, sy, tx, ty = _cubic_point_tangent_scalar(zero(T), zero(T), dx, dy, κa, κb, p)
            r = sqrt((sx - xi)^2 + (sy - yi)^2)
            w = weights[q] * (width / 2) * _qg_smooth_correction_scalar(r / Ld, r, Ld)
            cx += w * tx
            cy += w * ty
        end
    end
    return cx, cy
end

# Image offsets for which the interval [a,b] comes within reach of x.
@inline function _panel_image_range(x::T, a::T, b::T, reach::T, L::T) where {T}
    lo = (x - max(a, b) - reach) / (2 * L)
    hi = (x - min(a, b) + reach) / (2 * L)
    return ceil(Int, lo):floor(Int, hi)
end

# A sample this close to a noncentral image is inside both the Ewald
# block and the panel adjustment. Combine (erfc(αr) - 1)/r analytically
# in the Green function to avoid cancellation of two terms of order 1/δ.
@inline _sqg_combine_image(r2, ds2, α, Lx, Ly) =
    4r2 < ds2 && r2 < min(Lx, Ly)^2 && α^2 * r2 < 1

# The nearest image of the midpoint need not be the nearest image of
# every point on a long panel. Replace the five-point sample of each
# nearby image by its unbounded integral. This leaves the Fourier sources
# independent of the target for both CPU and KA bulk evaluation.
@inline function _periodic_panel_adjustment(kind::Val{K}, xi::T, yi::T,
                                             ax::T, ay::T, bx::T, by::T,
                                             κa::T, κb::T, scale::T, α::T,
                                             Lx::T, Ly::T, n_images::Int) where {K,T}
    if T === Float32 && K !== :sqg && (abs(bx - ax) > 2Lx || abs(by - ay) > 2Ly)
        # The long-panel residual subtracts large, nearly equal logarithms
        # over many images. Accumulate only this correction in wider precision.
        vx, vy = _periodic_image_adjustment(kind, Float64(xi), Float64(yi),
            Float64(ax), Float64(ay), Float64(bx), Float64(by), Float64(κa), Float64(κb),
            Float64(scale), Float64(α), Float64(Lx), Float64(Ly), n_images, T)
        return T(vx), T(vy)
    end
    return _periodic_image_adjustment(kind, xi, yi, ax, ay, bx, by, κa, κb, scale, α, Lx, Ly, n_images, T)
end

@inline function _periodic_image_adjustment(::Val{K}, xi::T, yi::T,
                                           ax::T, ay::T, bx::T, by::T,
                                           κa::T, κb::T, scale::T, α::T,
                                           Lx::T, Ly::T, n_images::Int,
                                           ::Type{S}) where {K,T,S}
    dx, dy = bx - ax, by - ay
    ds = sqrt(dx * dx + dy * dy)
    iszero(ds) && return zero(T), zero(T)
    straight = _straight_panel(κa, κb)
    sag = max(abs(κa), abs(κb)) * ds / 8
    # The correction is for the total periodic Green's function, including
    # the Fourier part. Its reach depends on the panel length, independently
    # of how many real-space image rings the Ewald split uses. Beyond this
    # distance the five-point error is small even for elongated boxes.
    radius = (T === Float32 ? one(T) : T(1.5)) + sag
    reach = ds * radius
    central_only = iszero(n_images) || reach + ds / 2 <= min(Lx, Ly)
    if K !== :qg && central_only
        return zero(T), zero(T)
    end
    mx, my = (ax + bx) / 2, (ay + by) / 2
    xs = central_only ? (0:0) : _panel_image_range(xi, ax, bx, reach, Lx)
    ys = central_only ? (0:0) : _panel_image_range(yi, ay, by, reach, Ly)
    inv2pi = one(T) / (T(2) * T(π))
    vx, vy = zero(T), zero(T)
    for i in xs, j in ys
        central = i == 0 && j == 0
        central && K !== :qg && continue
        shx, shy = T(2 * i) * Lx, T(2 * j) * Ly
        x, y = xi - shx, yi - shy
        ur, ui, dist2 = _chord_coordinates_scalar(x, y, ax, ay, dx, dy, ds)
        dist2 >= radius^2 && continue

        if K === :qg
            # Periodic Euler already integrates the logarithm for all
            # these images. Replace only the remaining QG − Euler part.
            x == bx && y == by && (ur = one(T); ui = zero(T))
            pc = clamp(ur, zero(T), one(T))
            Ld = scale
            if ds > Ld
                gx, gy = _qg_local_integral_scalar(ur, ui, pc, dx, dy, ds, κa, κb, Ld)
                ex, ey = _curved_euler_contribution_scalar(
                    x, y, ax, ay, bx, by, one(T), κa, κb, inv2pi / 2)
                vx -= ex
                vy -= ey
            else
                dist2 < _curved_near_field_fraction(T)^2 || continue
                refine = ds > Ld / 2
                refine || zero(T) < pc < one(T) || continue
                gx, gy = _qg_smooth_integral_scalar(x, y, ax, ay, bx, by, κa, κb, Ld, pc, refine)
            end
            sx, sy = _qg_smooth_integral_scalar(x, y, ax, ay, bx, by, κa, κb, Ld, zero(T))
            vx += inv2pi * (gx - sx)
            vy += inv2pi * (gy - sy)
            continue
        end

        if K === :euler
            ex, ey = _curved_euler_contribution_scalar(
                x, y, ax, ay, bx, by, one(T), κa, κb, inv2pi / 2)
        else
            ex, ey = _curved_sqg_contribution_scalar(
                x, y, ax, ay, bx, by, one(T), κa, κb, scale, inv2pi)
        end
        vx += ex
        vy += ey
        nodes, _ = _gl5_nodes_weights(S)
        _, weights = _gl5_nodes_weights(T)
        @inbounds for q in 1:5
            # Match the sample coordinates and subtraction order used in
            # the Ewald sum, including a possible coincidence at a node.
            if straight
                sx, sy = S(mx) + nodes[q] * (S(dx) / 2), S(my) + nodes[q] * (S(dy) / 2)
                tx, ty = dx, dy
            else
                p = (one(S) + nodes[q]) / 2
                sx, sy, tx, ty = _cubic_point_tangent_scalar(
                    S(ax), S(ay), S(bx), S(by), S(κa), S(κb), p)
            end
            r2 = T(((S(xi) - sx) - S(shx))^2 + ((S(yi) - sy) - S(shy))^2)
            if K === :euler
                # At coincidence the real sum omits E₁(0). Supply the
                # finite limit of E₁(α²r²) + log(r²) instead.
                lr2 = iszero(r2) ? -T(Base.MathConstants.eulergamma) - 2 * log(α) : log(r2)
                w = inv2pi * weights[q] * lr2 / 4
            else
                softened = r2 + scale^2
                _sqg_combine_image(softened, dx^2 + dy^2, α, Lx, Ly) && continue
                w = -inv2pi * (weights[q] / 2) / sqrt(softened)
            end
            vx += w * tx
            vy += w * ty
        end
    end
    return vx, vy
end

@inline function _curved_qg_contribution_scalar(xi::T, yi::T,
                                                ax::T, ay::T, bx::T, by::T,
                                                pv::T, κa::T, κb::T,
                                                Ld::T, inv2pi::T, inv4pi::T) where {T}
    dx, dy = bx - ax, by - ay
    ds = sqrt(dx * dx + dy * dy)
    iszero(ds) && return zero(T), zero(T)
    ur, ui, dist2 = _chord_coordinates_scalar(xi, yi, ax, ay, dx, dy, ds)
    xi == bx && yi == by && (ur = one(T); ui = zero(T))
    pc = clamp(ur, zero(T), one(T))
    sag = ds * max(abs(κa), abs(κb)) / 8
    if ds > Ld && dist2 < (one(T) + sag)^2
        cx, cy = _qg_local_integral_scalar(ur, ui, pc, dx, dy, ds, κa, κb, Ld)
        return inv2pi * pv * cx, inv2pi * pv * cy
    end

    # Far from the panel K₀ is smooth. Integrate it directly to avoid
    # cancelling the Euler logarithm against an almost equal correction.
    if ds > Ld || dist2 > (T(4) * Ld / ds + sag)^2
        nodes, weights = _gl5_nodes_weights(T)
        cx, cy = zero(T), zero(T)
        xi -= ax
        yi -= ay
        @inbounds for q in 1:5
            p = (one(T) + nodes[q]) / 2
            sx, sy, tx, ty = _cubic_point_tangent_scalar(zero(T), zero(T), dx, dy, κa, κb, p)
            r = sqrt((sx - xi)^2 + (sy - yi)^2)
            w = (weights[q] / 2) * _besselk0_scalar(r / Ld)
            cx += w * tx
            cy += w * ty
        end
        return inv2pi * pv * cx, inv2pi * pv * cy
    end

    # Short panels keep the analytic Euler singularity subtraction.
    vx, vy = _curved_euler_contribution_scalar(xi, yi, ax, ay, bx, by, pv, κa, κb, inv4pi)
    near = dist2 < _curved_near_field_fraction(T)^2
    cx, cy = _qg_smooth_integral_scalar(xi, yi, ax, ay, bx, by, κa, κb, Ld,
                                        near ? pc : zero(T), near && ds > Ld / 2)
    return vx + inv2pi * pv * cx, vy + inv2pi * pv * cy
end

# For a closed patch, a constant potential integrates to zero. When the
# whole loop is much closer than δ, subtract 1/δ analytically. The leading
# term is r² times a tangent (degree eight for a cubic), exact under GL5.
@inline _sqg_near(x, y, ax, ay, δ) = max(abs(x-ax), abs(y-ay)) <= δ / 64

@inline function _shifted_sqg_contribution_scalar(xi::T, yi::T, ax::T, ay::T,
                                                   bx::T, by::T, pv::T, κa::T, κb::T,
                                                   δ::T, inv2pi::T) where {T}
    nodes, weights = _gl5_nodes_weights(T)
    dx, dy = bx - ax, by - ay
    rx, ry = xi - ax, yi - ay
    vx = vy = zero(T)
    @inbounds for q in 1:5
        p = (one(T) + nodes[q]) / 2
        x, y, tx, ty = _cubic_point_tangent_scalar(zero(T), zero(T), dx, dy, κa, κb, p)
        u = ((rx - x) / δ)^2 + ((ry - y) / δ)^2
        r = sqrt(one(T) + u)
        # 1/r - 1, retaining the signal even when r rounds to one.
        w = -(weights[q] / 2) * u / (r * (one(T) + r))
        vx += w * tx
        vy += w * ty
    end
    scale = (pv * inv2pi) / δ
    return scale * vx, scale * vy
end

# Analytic integral along a line anchored at parameter pc. Measuring the
# target offset (rx, ry) from this anchor keeps an endpoint's distance
# exactly zero even for δ much smaller than a rounding error in the chord.
@inline function _sqg_line_contribution_scalar(rx::T, ry::T, dsx::T, dsy::T, pc::T,
                                               pv::T, δ::T, inv2pi::T) where {T}
    ds_len = _panel_distance(dsx, dsy)
    iszero(ds_len) && return zero(T), zero(T)
    tx = dsx / ds_len
    ty = dsy / ds_len
    u = rx * tx + ry * ty
    # Take the determinant before normalizing the chord. Compensate the
    # rounded product so an exactly collinear target has zero height even
    # when the regularization is much smaller than a chord ulp.
    # Outside the safe squaring range rescale the chord by an exact
    # power of two. This leaves its direction and the height unchanged.
    lo = sqrt(floatmin(T))
    hi = inv(lo)
    scale = ds_len < lo ? hi : ds_len > hi ? lo : one(T)
    sx, sy = scale * dsx, scale * dsy
    product = rx * sy
    det = fma(ry, sx, -product) + fma(-rx, sy, product)
    # A much more distant target can still overflow the raw products.
    h = isfinite(det) ? det / (scale * ds_len) : ry * tx - rx * ty
    h_eff = _panel_distance(h, δ)
    u_a = u + pc * ds_len
    u_b = u - (one(T) - pc) * ds_len
    F_diff = _sqg_asinh_difference(u_a, u_b, h_eff, ds_len)
    contrib = inv2pi * pv * F_diff
    return contrib * tx, contrib * ty
end

@inline function _straight_sqg_contribution_scalar(xi::T, yi::T,
                                                   ax::T, ay::T, bx::T, by::T,
                                                   pv::T, δ::T, inv2pi::T) where {T}
    dx, dy = bx - ax, by - ay
    if _panel_distance(xi - bx, yi - by) < _panel_distance(xi - ax, yi - ay)
        return _sqg_line_contribution_scalar(xi - bx, yi - by, dx, dy, one(T), pv, δ, inv2pi)
    end
    return _sqg_line_contribution_scalar(xi - ax, yi - ay, dx, dy, zero(T), pv, δ, inv2pi)
end

@inline function _curved_sqg_contribution_scalar(xi::T, yi::T,
                                                 ax::T, ay::T, bx::T, by::T,
                                                 pv::T, κa::T, κb::T,
                                                 δ::T, inv2pi::T) where {T}
    _straight_panel(κa, κb) &&
        return _straight_sqg_contribution_scalar(xi, yi, ax, ay, bx, by, pv, δ, inv2pi)

    dsx = bx - ax
    dsy = by - ay
    ds_len = sqrt(dsx^2 + dsy^2)
    iszero(ds_len) && return zero(T), zero(T)
    δ_sq = δ * δ

    # Build the tangent and cubic in panel-local coordinates. At large
    # absolute positions, rounding a quadrature point before subtracting
    # the target can otherwise lose offsets of order δ in Float32.
    xi -= ax
    yi -= ay
    ax, ay, bx, by = zero(T), zero(T), dsx, dsy

    # Singular subtraction: integrate a straight model panel m(p) analytically
    # and only the difference to the cubic c(p) with Gauss-Legendre quadrature.
    # Far from the segment the chord is the model. Close to it the model is
    # the tangent line at the point c(pc) nearest the target,
    # m(p) = c(pc) + (p - pc) c′(pc): the chord misses the curve there by up
    # to the sag κ ds²/8 and tilts against it by the tangent-chord angle θ,
    # leaving a remainder that varies on the scale of the target's distance
    # (and, at an endpoint, a θ/p term whose log(ds/δ) integral no quadrature
    # resolves). With the tangent model the remainder is bounded but its
    # normal part changes sign across pc, so the rule is split there.
    da2 = (xi - ax)^2 + (yi - ay)^2
    db2 = (xi - bx)^2 + (yi - by)^2
    ur, _, dist2 = _chord_coordinates_scalar(xi, yi, ax, ay, dsx, dsy, ds_len)
    near = _curved_near_field_fraction(T)
    tangent_model = dist2 < near * near || iszero(da2) || iszero(db2)
    pc = !tangent_model || iszero(da2) ? zero(T) :
         iszero(db2) ? one(T) : clamp(ur, zero(T), one(T))
    mcx, mcy, mtx, mty = if !tangent_model
        ax, ay, dsx, dsy
    elseif iszero(pc)
        _, _, t0x, t0y = _cubic_point_tangent_scalar(ax, ay, bx, by, κa, κb, zero(T))
        ax, ay, t0x, t0y
    elseif pc == one(T)
        _, _, t1x, t1y = _cubic_point_tangent_scalar(ax, ay, bx, by, κa, κb, one(T))
        bx, by, t1x, t1y
    else
        _cubic_point_tangent_scalar(ax, ay, bx, by, κa, κb, pc)
    end
    vx, vy = _sqg_line_contribution_scalar(
        xi - mcx, yi - mcy, mtx, mty, pc, pv, δ, inv2pi)

    g_nodes, g_weights = _gl5_nodes_weights(T)
    for side in 1:2
        lo = side == 1 ? zero(T) : pc
        len = side == 1 ? pc : one(T) - pc
        len > zero(T) || continue
        @inbounds for q in 1:5
            p = lo + len * ((one(T) + g_nodes[q]) / T(2))
            sx, sy, tx, ty = _cubic_point_tangent_scalar(ax, ay, bx, by, κa, κb, p)
            rx = xi - sx
            ry = yi - sy
            mx = (xi - mcx) - (p - pc) * mtx
            my = (yi - mcy) - (p - pc) * mty
            inv_curve = one(T) / sqrt(rx * rx + ry * ry + δ_sq)
            inv_model = one(T) / sqrt(mx * mx + my * my + δ_sq)
            coeff = inv2pi * pv * (g_weights[q] / T(2)) * len
            vx += coeff * (tx * inv_curve - mtx * inv_model)
            vy += coeff * (ty * inv_curve - mty * inv_model)
        end
    end
    return vx, vy
end

# Targets are reduced before aligning the segment. Even a single whole
# period added to a nearby source can round away a tiny normal offset.
# Keep the original endpoints of local segments to preserve their winding.
@inline function _local_periodic_endpoints(a, b, wrap, L)
    period = 2L
    max(abs(a), abs(b)) <= period && return a, b, wrap
    # Retain both residues and restore the relative winding. Reducing
    # endpoints independently without this step would shorten long panels.
    u, v = _periodic_coordinate(a, L), _periodic_coordinate(b, L)
    turns = round(((b - a) - (v - u)) / period)
    return u, v, wrap + turns * period
end

@inline function _nearest_periodic_segment_image_scalar(xi::T, yi::T,
                                                        ax::T, ay::T,
                                                        bx::T, by::T,
                                                        Lx::T, Ly::T,
                                                        wrap=zero(SVector{2,T})) where {T}
    Lx2 = T(2) * Lx
    Ly2 = T(2) * Ly
    ax, bx, wx = _local_periodic_endpoints(ax, bx, wrap[1], Lx)
    ay, by, wy = _local_periodic_endpoints(ay, by, wrap[2], Ly)
    midx = (ax + (bx + wx)) / T(2)
    midy = (ay + (by + wy)) / T(2)
    shiftx = round((xi - midx) / Lx2) * Lx2
    shifty = round((yi - midy) / Ly2) * Ly2
    # Combine shifts before touching the stored endpoint. A round trip
    # (b + wrap) - wrap can leave a gap larger than the kernel length.
    return ax + shiftx, ay + shifty, bx + (wx + shiftx), by + (wy + shifty)
end

@inline function _periodic_euler_zero_mode_scalar(α::T, Lx::T, Ly::T) where {T}
    area = T(4) * Lx * Ly
    return one(T) / (T(4) * α^2 * area)
end

@inline function _periodic_euler_green_correction_scalar(xi::T, yi::T, sx::T, sy::T,
                                                         α::T, Lx::T, Ly::T,
                                                         n_images::Int,
                                                         dkx::T, dky::T, fourier_table,
                                                         inv4pi::T,
                                                         γ_euler::T) where {T}
    r0x = xi - sx
    r0y = yi - sy
    cutoff = _ewald_real_cutoff(T)

    # Central image: E₁(α²r²) + log r², whose r → 0 limit is -γ - 2 log α.
    # The limit drops a term of relative size α²r², so the test is on that
    # dimensionless argument, not on r² in the domain's units.
    r2 = r0x * r0x + r0y * r0y
    G_corr = if α^2 * r2 <= eps(T)
        inv4pi * (-γ_euler - T(2) * log(α))
    elseif α^2 * r2 <= cutoff
        inv4pi * (_expint_e1(α^2 * r2) + log(r2))
    else
        inv4pi * log(r2)
    end

    reach = sqrt(cutoff) / α
    for px in _ewald_image_range(r0x, Lx, reach, n_images)
        rx = r0x - T(2) * Lx * T(px)
        for py in _ewald_image_range(r0y, Ly, reach, n_images)
            (px == 0 && py == 0) && continue
            ry = r0y - T(2) * Ly * T(py)
            r2 = rx * rx + ry * ry
            if α^2 * r2 > zero(T) && α^2 * r2 <= cutoff
                G_corr += inv4pi * _expint_e1(α^2 * r2)
            end
        end
    end

    G_corr += _ewald_cosine_sum(fourier_table, dkx, dky, r0x, r0y)
    return G_corr - _periodic_euler_zero_mode_scalar(α, Lx, Ly)
end

# Smooth periodic QG-minus-Euler correction G̃_QG - G̃_E = κ²Ĝ at one
# quadrature point, via the Ewald split of numerics/periodic_ewald.jl.
# `corr_table` is the cache's cosine table of κ²ĉ_k.
@inline function _periodic_qg_green_correction_scalar(xi::T, yi::T, sx::T, sy::T,
                                                      kappa2::T, α::T, Lx::T, Ly::T,
                                                      n_images::Int, dkx::T, dky::T,
                                                      corr_table) where {T}
    return _scaled_qg_correction_scalar(xi - sx, yi - sy, kappa2, α,
                                        _ewald_qg_x(kappa2, α), Lx, Ly,
                                        n_images, dkx, dky, corr_table)
end

# Periodic QG segment velocity by direct summation over periodic images, used
# when K₀ decays within a few periods. `a`/`b` must already be the segment's
# nearest image to the target. The zero-mean Green's function removes the
# k = 0 term 1/(Aκ²) of the image sum, which contributes along the chord.
@inline function _periodic_qg_direct_contribution_scalar(xi::T, yi::T,
                                                         ax::T, ay::T, bx::T, by::T,
                                                         pv::T, κa::T, κb::T,
                                                         Ld::T, Lx::T, Ly::T,
                                                         inv2pi::T, inv4pi::T) where {T}
    # A translated panel can enter the K₀ cutoff even when its midpoint
    # does not. The cubic displacement is -ds·p(1-p)·((2-p)κa + (1+p)κb)/6
    # times the rotated chord, bounded in magnitude by sag times that chord.
    dx, dy = bx - ax, by - ay
    sag = max(abs(κa), abs(κb)) * sqrt(dx * dx + dy * dy) / 8
    cutoff = -log(eps(T)) * Ld
    xs = _panel_image_range(xi, ax, bx, cutoff + sag * abs(dy), Lx)
    ys = _panel_image_range(yi, ay, by, cutoff + sag * abs(dx), Ly)
    vx = zero(T)
    vy = zero(T)
    for px in xs
        shx = 2 * Lx * T(px)
        for py in ys
            shy = 2 * Ly * T(py)
            dvx, dvy = _curved_qg_contribution_scalar(
                xi, yi, ax + shx, ay + shy, bx + shx, by + shy,
                pv, κa, κb, Ld, inv2pi, inv4pi)
            vx += dvx
            vy += dvy
        end
    end
    zero_mode = pv * Ld * Ld / (4 * Lx * Ly)
    return vx - zero_mode * (bx - ax), vy - zero_mode * (by - ay)
end

# Smooth periodic SQG correction G_per - G_unbounded at one quadrature point
# for the regularized kernel 1/(2π r_δ), r_δ = √(r² + δ²). The quasi-2-D Ewald
# split of 1/r_δ (the Coulomb potential of a charge at height δ) treats the
# softening exactly: real-space terms erfc(α r_δ)/r_δ and Fourier coefficients
# (`fourier_table`, see `_ewald_fourier_coefficient`) both decay like
# Gaussians. The zero-mean inversion removes the k = 0 content of the real-space
# sum, 2π[e^{-α²δ²}/(α√π) - δ erfc(αδ)]/A; without it spanning contours with
# Σ pv·wrap ≠ 0 drift with a uniform velocity that depends on α.
@inline function _periodic_sqg_green_correction_scalar(xi::T, yi::T, sx::T, sy::T,
                                                       α::T, δ_sq::T,
                                                       Lx::T, Ly::T, n_images::Int,
                                                       dkx::T, dky::T, fourier_table,
                                                       inv2pi::T, ds2::T=zero(T)) where {T}
    r0x = xi - sx
    r0y = yi - sy
    cutoff = _ewald_real_cutoff(T)

    # Central image: erfc(α r_δ)/r_δ - 1/r_δ, finite for δ = 0 as well.
    G_corr = -inv2pi * _sqg_erf_over_r(α, r0x * r0x + r0y * r0y + δ_sq)

    # Other images: erfc(α r_δ)/r_δ ≤ e^{-α²r_δ²}/(α√π r_δ²), negligible past
    # the cutoff.
    reach = sqrt(cutoff) / α
    for px in _ewald_image_range(r0x, Lx, reach, n_images)
        rx = r0x - T(2) * Lx * T(px)
        for py in _ewald_image_range(r0y, Ly, reach, n_images)
            (px == 0 && py == 0) && continue
            ry = r0y - T(2) * Ly * T(py)
            r2_δ = rx * rx + ry * ry + δ_sq
            if _sqg_combine_image(r2_δ, ds2, α, Lx, Ly)
                G_corr -= inv2pi * _sqg_erf_over_r(α, r2_δ)
            elseif α^2 * r2_δ <= cutoff
                r_δ = sqrt(r2_δ)
                G_corr += inv2pi * erfc(α * r_δ) / r_δ
            end
        end
    end

    G_corr += inv2pi * _ewald_cosine_sum(fourier_table, dkx, dky, r0x, r0y)
    δ = sqrt(δ_sq)
    area = T(4) * Lx * Ly
    zero_mode = (exp(-α * α * δ_sq) / (α * sqrt(T(π))) - δ * erfc(α * δ)) / area
    return G_corr - zero_mode
end
