# KernelAbstractions velocity loops. Scalar formulas live in numerics/velocity_segments.jl.

@kernel function _euler_velocity_ka!(vel_x, vel_y,
                                      target_x, target_y,
                                      seg_ax, seg_ay, seg_bx, seg_by, seg_pv,
                                      seg_ka, seg_kb,
                                      n_seg)
    i = @index(Global)
    T = _velocity_sum_type(eltype(vel_x))
    xi = T(target_x[i])
    yi = T(target_y[i])
    vx = zero(T)
    vy = zero(T)
    inv4pi = one(T) / (4 * T(π))

    @inbounds for j in 1:n_seg
        dvx, dvy = _curved_euler_contribution_scalar(
            xi, yi, T(seg_ax[j]), T(seg_ay[j]), T(seg_bx[j]), T(seg_by[j]),
            T(seg_pv[j]), T(seg_ka[j]), T(seg_kb[j]), inv4pi)
        vx += dvx
        vy += dvy
    end

    vel_x[i] = vx
    vel_y[i] = vy
end

@kernel function _periodic_euler_velocity_ka!(vel_x, vel_y,
                                              target_x, target_y,
                                              seg_ax, seg_ay, seg_bx, seg_by, seg_pv,
                                              seg_ka, seg_kb, seg_wrap,
                                              α, Lx, Ly, n_images,
                                              dkx, dky, fourier_table,
                                              n_seg)
    i = @index(Global)
    T = eltype(target_x)
    xi = _periodic_coordinate(target_x[i], Lx)
    yi = _periodic_coordinate(target_y[i], Ly)
    W = _velocity_sum_type(T)
    vx = zero(W)
    vy = zero(W)
    inv4pi = one(T) / (T(4) * T(pi))
    γ_euler = T(Base.MathConstants.eulergamma)
    g_nodes, g_weights = _gl5_nodes_weights(T)

    @inbounds for j in 1:n_seg
        ax, ay, bx, by = _nearest_periodic_segment_image_scalar(
            xi, yi, seg_ax[j], seg_ay[j], seg_bx[j], seg_by[j], Lx, Ly, seg_wrap[j])
        dsx = bx - ax
        dsy = by - ay
        ds_len_sq = dsx^2 + dsy^2
        ds_len = sqrt(ds_len_sq)
        iszero(ds_len) && continue

        adj_x, adj_y = _periodic_panel_adjustment(
            Val(:euler), xi, yi, ax, ay, bx, by, seg_ka[j], seg_kb[j],
            zero(T), α, Lx, Ly, n_images)
        vx += seg_pv[j] * adj_x
        vy += seg_pv[j] * adj_y
        if !_straight_panel(seg_ka[j], seg_kb[j])
            dvx, dvy = _curved_euler_contribution_scalar(
                xi, yi, ax, ay, bx, by,
                one(T), seg_ka[j], seg_kb[j], inv4pi)
            vx += seg_pv[j] * dvx
            vy += seg_pv[j] * dvy

            g5_nodes, g5_weights = _gl5_nodes_weights(T)
            @inbounds for q in 1:5
                p = (one(T) + g5_nodes[q]) / T(2)
                sx, sy, tx_curve, ty_curve = _cubic_point_tangent_scalar(
                    ax, ay, bx, by,
                    seg_ka[j], seg_kb[j], p)
                G_corr = _periodic_euler_green_correction_scalar(
                    xi, yi, sx, sy, α, Lx, Ly, n_images,
                    dkx, dky, fourier_table, inv4pi, γ_euler)
                coeff = seg_pv[j] * (g5_weights[q] / T(2)) * G_corr
                vx += coeff * tx_curve
                vy += coeff * ty_curve
            end
            continue
        end

        dvx, dvy = _straight_euler_contribution_scalar(
            xi, yi, ax, ay, bx, by, one(T), inv4pi)
        vx += seg_pv[j] * dvx
        vy += seg_pv[j] * dvy

        mid_x = (ax + bx) / T(2)
        mid_y = (ay + by) / T(2)
        half_dsx = dsx / T(2)
        half_dsy = dsy / T(2)
        corr_integral = zero(T)

        for q in eachindex(g_nodes)
            sx = mid_x + g_nodes[q] * half_dsx
            sy = mid_y + g_nodes[q] * half_dsy
            G_corr = _periodic_euler_green_correction_scalar(
                xi, yi, sx, sy, α, Lx, Ly, n_images,
                dkx, dky, fourier_table, inv4pi, γ_euler)
            corr_integral += g_weights[q] * G_corr
        end

        vx += seg_pv[j] * half_dsx * corr_integral
        vy += seg_pv[j] * half_dsy * corr_integral
    end

    vel_x[i] = vx
    vel_y[i] = vy
end

@kernel function _qg_velocity_ka!(vel_x, vel_y,
                                  target_x, target_y,
                                  seg_ax, seg_ay, seg_bx, seg_by, seg_pv,
                                  seg_ka, seg_kb,
                                  Ld, n_seg)
    i = @index(Global)
    T = _velocity_sum_type(eltype(vel_x))
    xi = T(target_x[i])
    yi = T(target_y[i])
    vx = zero(T)
    vy = zero(T)
    inv2pi = one(T) / (T(2) * T(pi))
    inv4pi = one(T) / (T(4) * T(pi))

    @inbounds for j in 1:n_seg
        dvx, dvy = _curved_qg_contribution_scalar(
            xi, yi, T(seg_ax[j]), T(seg_ay[j]), T(seg_bx[j]), T(seg_by[j]),
            T(seg_pv[j]), T(seg_ka[j]), T(seg_kb[j]), T(Ld), inv2pi, inv4pi)
        vx += dvx
        vy += dvy
    end

    vel_x[i] = vx
    vel_y[i] = vy
end

@kernel function _periodic_qg_correction_ka!(vel_x, vel_y,
                                             target_x, target_y,
                                             seg_ax, seg_ay, seg_bx, seg_by, seg_pv,
                                             seg_ka, seg_kb, seg_wrap,
                                             Ld, α, Lx, Ly, n_images,
                                             dkx, dky, corr_table,
                                             n_seg)
    i = @index(Global)
    T = eltype(target_x)
    xi = _periodic_coordinate(target_x[i], Lx)
    yi = _periodic_coordinate(target_y[i], Ly)
    kappa2 = one(T) / (Ld * Ld)
    g_nodes, g_weights = _gl5_nodes_weights(T)
    vx = vel_x[i]
    vy = vel_y[i]

    @inbounds for j in 1:n_seg
        ax, ay, bx, by = _nearest_periodic_segment_image_scalar(
            xi, yi, seg_ax[j], seg_ay[j], seg_bx[j], seg_by[j], Lx, Ly, seg_wrap[j])
        dsx = bx - ax
        dsy = by - ay
        ds_len_sq = dsx^2 + dsy^2
        ds_len = sqrt(ds_len_sq)
        iszero(ds_len) && continue

        adj_x, adj_y = _periodic_panel_adjustment(
            Val(:qg), xi, yi, ax, ay, bx, by, seg_ka[j], seg_kb[j],
            Ld, α, Lx, Ly, n_images)
        vx += seg_pv[j] * adj_x
        vy += seg_pv[j] * adj_y
        if !_straight_panel(seg_ka[j], seg_kb[j])
            g5_nodes, g5_weights = _gl5_nodes_weights(T)
            @inbounds for q in 1:5
                p = (one(T) + g5_nodes[q]) / T(2)
                sx, sy, tx_curve, ty_curve = _cubic_point_tangent_scalar(
                    ax, ay, bx, by,
                    seg_ka[j], seg_kb[j], p)
                G_corr = _periodic_qg_green_correction_scalar(
                    xi, yi, sx, sy, kappa2, α, Lx, Ly, n_images, dkx, dky, corr_table)
                coeff = seg_pv[j] * (g5_weights[q] / T(2)) * G_corr
                vx += coeff * tx_curve
                vy += coeff * ty_curve
            end
            continue
        end

        mid_x = (ax + bx) / T(2)
        mid_y = (ay + by) / T(2)
        half_dsx = dsx / T(2)
        half_dsy = dsy / T(2)
        corr_integral = zero(T)

        for q in eachindex(g_nodes)
            sx = mid_x + g_nodes[q] * half_dsx
            sy = mid_y + g_nodes[q] * half_dsy
            G_corr = _periodic_qg_green_correction_scalar(
                xi, yi, sx, sy, kappa2, α, Lx, Ly, n_images, dkx, dky, corr_table)
            corr_integral += g_weights[q] * G_corr
        end

        vx += seg_pv[j] * half_dsx * corr_integral
        vy += seg_pv[j] * half_dsy * corr_integral
    end

    vel_x[i] = vx
    vel_y[i] = vy
end

# Device twin of the direct periodic-image QG path (`_qg_uses_direct_images`).
@kernel function _periodic_qg_direct_velocity_ka!(vel_x, vel_y,
                                                  target_x, target_y,
                                                  seg_ax, seg_ay, seg_bx, seg_by, seg_pv,
                                                  seg_ka, seg_kb, seg_wrap,
                                                  Ld, Lx, Ly, n_seg)
    i = @index(Global)
    T = eltype(target_x)
    xi = _periodic_coordinate(target_x[i], Lx)
    yi = _periodic_coordinate(target_y[i], Ly)
    vx = zero(_velocity_sum_type(T))
    vy = zero(_velocity_sum_type(T))
    inv2pi = one(T) / (T(2) * T(pi))
    inv4pi = one(T) / (T(4) * T(pi))

    @inbounds for j in 1:n_seg
        ax, ay, bx, by = _nearest_periodic_segment_image_scalar(
            xi, yi, seg_ax[j], seg_ay[j], seg_bx[j], seg_by[j], Lx, Ly, seg_wrap[j])
        dvx, dvy = _periodic_qg_direct_contribution_scalar(
            xi, yi, ax, ay, bx, by, one(T), seg_ka[j], seg_kb[j],
            Ld, Lx, Ly, inv2pi, inv4pi)
        vx += seg_pv[j] * dvx
        vy += seg_pv[j] * dvy
    end

    vel_x[i] = vx
    vel_y[i] = vy
end

@kernel function _periodic_sqg_velocity_ka!(vel_x, vel_y,
                                            target_x, target_y,
                                            seg_ax, seg_ay, seg_bx, seg_by, seg_pv,
                                            seg_ka, seg_kb, seg_wrap,
                                            α, δ, Lx, Ly, n_images,
                                            dkx, dky, fourier_table,
                                            n_seg)
    i = @index(Global)
    T = eltype(target_x)
    xi = _periodic_coordinate(target_x[i], Lx)
    yi = _periodic_coordinate(target_y[i], Ly)
    δ_sq = δ * δ
    inv2pi = one(T) / (T(2) * T(pi))
    g_nodes, g_weights = _gl5_nodes_weights(T)
    vx = zero(T)
    vy = zero(T)

    @inbounds for j in 1:n_seg
        ax, ay, bx, by = _nearest_periodic_segment_image_scalar(
            xi, yi, seg_ax[j], seg_ay[j], seg_bx[j], seg_by[j], Lx, Ly, seg_wrap[j])
        dsx = bx - ax
        dsy = by - ay
        ds_len_sq = dsx^2 + dsy^2
        ds_len = sqrt(ds_len_sq)
        iszero(ds_len) && continue

        adj_x, adj_y = _periodic_panel_adjustment(
            Val(:sqg), xi, yi, ax, ay, bx, by, seg_ka[j], seg_kb[j],
            δ, α, Lx, Ly, n_images)
        vx += seg_pv[j] * adj_x
        vy += seg_pv[j] * adj_y
        if !_straight_panel(seg_ka[j], seg_kb[j])
            dvx, dvy = _curved_sqg_contribution_scalar(
                xi, yi, ax, ay, bx, by,
                seg_pv[j], seg_ka[j], seg_kb[j], δ, inv2pi)
            vx += dvx
            vy += dvy

            g5_nodes, g5_weights = _gl5_nodes_weights(T)
            @inbounds for q in 1:5
                p = (one(T) + g5_nodes[q]) / T(2)
                sx, sy, tx_curve, ty_curve = _cubic_point_tangent_scalar(
                    ax, ay, bx, by,
                    seg_ka[j], seg_kb[j], p)
                G_corr = _periodic_sqg_green_correction_scalar(
                    xi, yi, sx, sy, α, δ_sq, Lx, Ly, n_images,
                    dkx, dky, fourier_table, inv2pi, ds_len_sq)
                coeff = seg_pv[j] * (g5_weights[q] / T(2)) * G_corr
                vx += coeff * tx_curve
                vy += coeff * ty_curve
            end
            continue
        end

        dvx, dvy = _straight_sqg_contribution_scalar(
            xi, yi, ax, ay, bx, by, seg_pv[j], δ, inv2pi)
        vx += dvx
        vy += dvy

        mid_x = (ax + bx) / T(2)
        mid_y = (ay + by) / T(2)
        half_dsx = dsx / T(2)
        half_dsy = dsy / T(2)
        corr_integral = zero(T)

        for q in eachindex(g_nodes)
            sx = mid_x + g_nodes[q] * half_dsx
            sy = mid_y + g_nodes[q] * half_dsy
            G_corr = _periodic_sqg_green_correction_scalar(
                xi, yi, sx, sy, α, δ_sq, Lx, Ly, n_images,
                dkx, dky, fourier_table, inv2pi, ds_len_sq)
            corr_integral += g_weights[q] * G_corr
        end

        vx += seg_pv[j] * half_dsx * corr_integral
        vy += seg_pv[j] * half_dsy * corr_integral
    end

    vel_x[i] = vx
    vel_y[i] = vy
end

# The unbounded buffers contain contiguous closed loops. Stop at the first
# return to the initial vertex, so the constant is removed from a whole loop
# or from none of it. Ordinary small-δ targets fail the first distance test.
@inline function _shift_packed_sqg(x, y, ax, ay, bx, by, first, n, δ)
    @inbounds for j in first:n
        _sqg_near(x, y, ax[j], ay[j], δ) || return false
        bx[j] == ax[first] && by[j] == ay[first] && return true
    end
    return false
end

@kernel function _sqg_velocity_ka!(vel_x, vel_y,
                                   target_x, target_y,
                                   seg_ax, seg_ay, seg_bx, seg_by, seg_pv,
                                   seg_ka, seg_kb,
                                   δ, n_seg)
    i = @index(Global)
    T = _velocity_sum_type(eltype(vel_x))
    xi = T(target_x[i])
    yi = T(target_y[i])
    vx = zero(T)
    vy = zero(T)
    inv2pi = one(T) / (2 * T(pi))

    first = 1
    shifted = false
    @inbounds for j in 1:n_seg
        if j == first
            shifted = _shift_packed_sqg(xi, yi, seg_ax, seg_ay, seg_bx, seg_by, first, n_seg, δ)
        end
        if seg_bx[j] == seg_ax[first] && seg_by[j] == seg_ay[first]
            first = j + 1
        end
        args = (xi, yi, T(seg_ax[j]), T(seg_ay[j]), T(seg_bx[j]), T(seg_by[j]),
                T(seg_pv[j]), T(seg_ka[j]), T(seg_kb[j]), T(δ), inv2pi)
        dvx, dvy = shifted ? _shifted_sqg_contribution_scalar(args...) :
                             _curved_sqg_contribution_scalar(args...)
        vx += dvx
        vy += dvy
    end

    vel_x[i] = vx
    vel_y[i] = vy
end

# ── Structure-factor far field (velocity/periodic/far_field.jl) ────────────

# The five Gauss–Legendre points of each segment and their pv-weighted
# tangents: the sources of the structure factor, matching the pair kernels'
# straight or cubic quadrature.
@kernel function _ewald_sources_ka!(src_x, src_y, src_wx, src_wy,
                                    seg_ax, seg_ay, seg_bx, seg_by, seg_pv,
                                    seg_ka, seg_kb, seg_wrap, Lx, Ly, n_seg)
    j = @index(Global)
    if j <= n_seg
        T = eltype(src_x)
        ax = _periodic_coordinate(seg_ax[j], Lx)
        ay = _periodic_coordinate(seg_ay[j], Ly)
        wrap = seg_wrap[j]
        dsx = (seg_bx[j] - seg_ax[j]) + wrap[1]
        dsy = (seg_by[j] - seg_ay[j]) + wrap[2]
        bx, by = ax + dsx, ay + dsy
        κa = seg_ka[j]
        κb = seg_kb[j]
        ds_len = sqrt(dsx^2 + dsy^2)
        curved = !_straight_panel(κa, κb)
        pv = iszero(ds_len) ? zero(eltype(seg_pv)) : seg_pv[j]
        g_nodes, g_weights = _gl5_nodes_weights(T)
        @inbounds for q in 1:5
            p = (one(T) + g_nodes[q]) / T(2)
            sx, sy, tx, ty = curved ?
                _cubic_point_tangent_scalar(ax, ay, bx, by, κa, κb, p) :
                (ax + p * dsx, ay + p * dsy, dsx, dsy)
            w = pv * g_weights[q] / T(2)
            i = 5 * (j - 1) + q
            src_x[i] = sx
            src_y[i] = sy
            src_wx[i] = w * tx
            src_wy[i] = w * ty
        end
    end
end

# One work item per mode k = (m·dkx, n·dky), m = -Kx:Kx, n = 0:Ky:
# S(k) = Σ w e^{-ik·s} over all sources.
@kernel function _ewald_structure_factor_ka!(s_re_x, s_im_x, s_re_y, s_im_y,
                                             src_x, src_y, src_wx, src_wy,
                                             dkx, dky, Kx, Ky)
    idx = @index(Global)
    nm = 2 * Kx + 1
    if idx <= nm * (Ky + 1)
        T = eltype(s_re_x)
        mi = (idx - 1) % nm + 1
        ni = (idx - 1) ÷ nm + 1
        kx = T(mi - Kx - 1) * dkx
        ky = T(ni - 1) * dky
        # Opposite layers can cancel down to a weak baroclinic signal.
        W = _velocity_sum_type(T)
        re_x = zero(W)
        im_x = zero(W)
        re_y = zero(W)
        im_y = zero(W)
        # _prepare_device_far_field! sizes the sample buffers exactly. Derive
        # the count here to avoid boxing a redundant launch argument on CPU.
        @inbounds for i in 1:length(src_x)
            sn, cs = sincos(kx * src_x[i] + ky * src_y[i])
            re_x += src_wx[i] * cs
            im_x -= src_wx[i] * sn
            re_y += src_wy[i] * cs
            im_y -= src_wy[i] * sn
        end
        s_re_x[mi, ni] = re_x
        s_im_x[mi, ni] = im_x
        s_re_y[mi, ni] = re_y
        s_im_y[mi, ni] = im_y
    end
end

# Σ_k 2c_k Re[e^{ik·x} S(k)] over the half plane at (x, y).
@inline function _ka_far_field_at(x::T, y::T, coeff, s_re_x, s_im_x, s_re_y, s_im_y,
                                  dkx::T, dky::T, Kx, Ky) where {T}
    fx = zero(T)
    fy = zero(T)
    @inbounds for ni in 1:(Ky + 1), mi in 1:(2 * Kx + 1)
        c = coeff[mi, ni]
        iszero(c) && continue
        sn, cs = sincos(T(mi - Kx - 1) * dkx * x + T(ni - 1) * dky * y)
        fx += c * (cs * s_re_x[mi, ni] - sn * s_im_x[mi, ni])
        fy += c * (cs * s_re_y[mi, ni] - sn * s_im_y[mi, ni])
    end
    return fx, fy
end

# One work item per target: add the Fourier part of the velocity.
@kernel function _ewald_far_field_ka!(vel_x, vel_y, target_x, target_y, coeff,
                                      s_re_x, s_im_x, s_re_y, s_im_y,
                                      dkx, dky, Kx, Ky, Lx, Ly, n_targets)
    i = @index(Global)
    if i <= n_targets
        x = _periodic_coordinate(target_x[i], Lx)
        y = _periodic_coordinate(target_y[i], Ly)
        vx, vy = _ka_far_field_at(x, y, coeff,
                                  s_re_x, s_im_x, s_re_y, s_im_y, dkx, dky, Kx, Ky)
        vel_x[i] += vx
        vel_y[i] += vy
    end
end

@kernel function _beta_sawtooth_add_ka!(vel_x, y, beta, Ld, Ly, n_beta, total)
    # Analytic zonal velocity of `reference staircase - beta*y`, added on top
    # of the contour-integral velocity (mirrors _beta_plane_sawtooth_velocity).
    i = @index(Global)
    if i <= total
        vel_x[i] += _beta_sawtooth_u(beta, Ld, Ly, n_beta, y[i])
    end
end
