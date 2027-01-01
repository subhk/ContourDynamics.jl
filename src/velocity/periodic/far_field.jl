# Structure-factor far field for bulk periodic velocity evaluation.
#
# The Fourier part of every periodic Ewald kernel is linear in the sources:
#
#     Σ_j pv_j ∫_j Σ_k c_k cos(k·(x - s)) t ds = Σ_k c_k Re[e^{ik·x} S(k)],
#     S(k) = Σ_j pv_j ∫_j e^{-ik·s} t ds,
#
# so one pass over the segments builds S and each target then needs one sum
# over the modes: O(N·modes) in all, where the pairwise evaluation costs
# O(N²·modes). The pair loop keeps only the real-space part, through a cache
# with the same α and image block but no Fourier modes. S uses the pairwise
# correction's 5-point Gauss–Legendre points, and c_{-k} = c_k with
# S(-k) = conj S(k) restrict the sum to the half plane ky > 0 or ky = 0 < kx.
# The mode grid is m = -Kx:Kx, n = 0:Ky; the two axes carry their own mode
# counts (an elongated domain has more modes along its long axis).

mutable struct _EwaldFarField{T,W}
    domain::PeriodicDomain{T}
    cache::EwaldCache{T}          # full cache the coefficients come from
    near::EwaldCache{T}           # same α and image block, no Fourier modes
    coeff::Matrix{T}              # 2c_k on the half plane, (2Kx+1) × (Ky+1)
    sx::Matrix{Complex{W}}        # S(k), x and y components
    sy::Matrix{Complex{W}}
    ex::Vector{Complex{T}}        # e^{-imθx}, m = -Kx:Kx, for one source point
    ey::Vector{Complex{T}}        # e^{-inθy}, n = 0:Ky
end

# Fourier coefficient of the bulk velocity at full-table index (i, j): the
# Euler table, plus the QG-minus-Euler correction for QG, or the SQG table
# with its 1/(2π) velocity normalization.
@inline _far_field_coefficient(::EulerKernel, cache::EwaldCache, i, j) =
    cache.fourier_coeffs[i, j]
@inline _far_field_coefficient(::QGKernel, cache::EwaldCache, i, j) =
    cache.fourier_coeffs[i, j] + cache.corr_coeffs[i, j]
@inline _far_field_coefficient(::SQGKernel{T}, cache::EwaldCache{T}, i, j) where {T} =
    cache.fourier_coeffs[i, j] / (2 * T(π))

@inline _uses_far_field(::AbstractKernel, cache::EwaldCache) = true
@inline _uses_far_field(kernel::QGKernel, cache::EwaldCache) =
    !_qg_uses_direct_images(inv(kernel.Ld^2), cache.α)

# Mode counts (Kx, Ky) of a cache's wavenumber grid.
@inline _ewald_mode_counts(cache::EwaldCache) = (length(cache.kx) ÷ 2, length(cache.ky) ÷ 2)

# 2c_k over the half-plane mode grid m = -Kx:Kx, n = 0:Ky (zero for n = 0, m ≤ 0).
function _half_plane_coefficients(coefficient::F, cache::EwaldCache{T},
                                  kernel::AbstractKernel) where {F, T}
    Kx, Ky = _ewald_mode_counts(cache)
    coeff = zeros(T, 2Kx + 1, Ky + 1)
    for n in 0:Ky, m in -Kx:Kx
        (n > 0 || m > 0) || continue
        coeff[Kx + 1 + m, n + 1] = 2 * coefficient(kernel, cache, Kx + 1 + m, Ky + 1 + n)
    end
    return coeff
end

function _far_field_coefficients(cache::EwaldCache{T}, kernel::AbstractKernel) where {T}
    kernel isa QGKernel && _required_ewald_table(cache, cache.corr_cos, :corr_coeffs)
    return _half_plane_coefficients(_far_field_coefficient, cache, kernel)
end

# Cache with the α and image block of `cache` but no Fourier modes: its pair
# evaluations are the real-space part only.
_real_space_cache(cache::EwaldCache{T}) where {T} =
    EwaldCache(cache.α, T[], T[], zeros(T, 0, 0), cache.n_images, zeros(T, 0, 0), zeros(T, 0, 0))

function _EwaldFarField(cache::EwaldCache{T}, kernel::AbstractKernel, domain) where {T}
    Kx, Ky = _ewald_mode_counts(cache)
    W = _velocity_sum_type(T)
    return _EwaldFarField{T,W}(domain, cache, _real_space_cache(cache),
                             _far_field_coefficients(cache, kernel),
                             zeros(Complex{W}, 2Kx + 1, Ky + 1),
                             zeros(Complex{W}, 2Kx + 1, Ky + 1),
                             Vector{Complex{T}}(undef, 2Kx + 1),
                             Vector{Complex{T}}(undef, Ky + 1))
end

# Far fields kept per scratch; one per cache in use (a multi-layer problem
# alternates between its modes' caches).
const _MAX_FAR_FIELDS = 8

# The far field for `kernel` with the prefetched `ewald` cache, its structure
# factor cleared, or `nothing` when the pair loop needs no split (unbounded
# domains, and QG summed directly over images).
_prepare_far_field!(scratch, ::AbstractKernel, ::AbstractDomain, ::Nothing) = nothing

function _prepare_far_field!(scratch::_VelocityScratch{T}, kernel::AbstractKernel,
                             domain::PeriodicDomain{T}, cache::EwaldCache{T}) where {T}
    _uses_far_field(kernel, cache) || return nothing
    fields = scratch.ewald_far
    W = _velocity_sum_type(T)
    if !(fields isa Vector{_EwaldFarField{T,W}})
        fields = _EwaldFarField{T,W}[]
        scratch.ewald_far = fields
    end
    index = 0
    for (i, f) in pairs(fields)
        f.cache === cache && (index = i; break)
    end
    if index == 0
        length(fields) >= _MAX_FAR_FIELDS && popfirst!(fields)
        push!(fields, _EwaldFarField(cache, kernel, domain))
        index = length(fields)
    end
    far = fields[index]
    fill!(far.sx, zero(Complex{W}))
    fill!(far.sy, zero(Complex{W}))
    return far
end

# Cache for the pair loop: the full cache without a far field, else its
# real-space-only twin.
@inline _near_field_ewald(ewald, ::Nothing) = ewald
@inline _near_field_ewald(ewald, far::_EwaldFarField) = far.near

# Add `weight · pv`-weighted segments of `contours` to the structure factor,
# at the Gauss–Legendre points of the straight or cubic segment velocity.
function _accumulate_structure_factor!(far::_EwaldFarField{T,W},
                                       contours::Vector{PVContour{T}},
                                       curvatures, weight::T) where {T,W}
    Kx, Ky = length(far.ex) ÷ 2, length(far.ey) - 1
    dkx, dky = far.cache.dkx, far.cache.dky
    g_nodes, g_weights = _gl5_nodes_weights(T)
    for (ci, c) in pairs(contours)
        nc = nnodes(c)
        nc < 2 && continue
        pv = W(weight) * c.pv
        κ = curvatures[ci]
        @inbounds for j in 1:nc
            a = wrap_node(c.nodes[j], far.domain)
            ds = j == nc ? (c.nodes[1] - c.nodes[j]) + c.wrap : c.nodes[j + 1] - c.nodes[j]
            dsx, dsy = ds
            b = a + ds
            ds_len = sqrt(dsx^2 + dsy^2)
            iszero(ds_len) && continue
            κa = κ[j]
            κb = κ[mod1(j + 1, nc)]
            curved = !_straight_panel(κa, κb)
            for q in 1:5
                p = (one(T) + g_nodes[q]) / 2
                sx, sy, tx, ty = curved ?
                    _cubic_point_tangent_scalar(a[1], a[2], b[1], b[2], κa, κb, p) :
                    (a[1] + p * dsx, a[2] + p * dsy, dsx, dsy)
                w = pv * g_weights[q] / 2
                _add_structure_factor_point!(far.sx, far.sy, far.ex, far.ey, Kx, Ky,
                                             dkx * sx, dky * sy, w * tx, w * ty)
            end
        end
    end
    return far
end

# S(k) += (wx, wy) e^{-i(mθx + nθy)} over the (2Kx+1) × (Ky+1) mode grid, with
# the phases of both axes built by complex rotation in the scratch `ex`, `ey`.
@inline function _add_structure_factor_point!(sx::Matrix{Complex{W}}, sy::Matrix{Complex{W}},
                                              ex::Vector{Complex{T}}, ey::Vector{Complex{T}},
                                              Kx::Int, Ky::Int, θx::T, θy::T,
                                              wx, wy) where {T,W}
    rx = cis(-θx)
    ry = cis(-θy)
    @inbounds begin
        ex[Kx + 1] = one(Complex{T})
        for m in 1:Kx
            ex[Kx + 1 + m] = ex[Kx + m] * rx
            ex[Kx + 1 - m] = conj(ex[Kx + 1 + m])
        end
        ey[1] = one(Complex{T})
        for n in 1:Ky
            ey[n + 1] = ey[n] * ry
        end
        for n in 1:(Ky + 1)
            wxn = wx * ey[n]
            wyn = wy * ey[n]
            for m in 1:(2Kx + 1)
                sx[m, n] += ex[m] * wxn
                sy[m, n] += ex[m] * wyn
            end
        end
    end
    return nothing
end

# Σ_k 2c_k Re[e^{ik·x} S(k)] over the half plane: the Fourier part of the
# velocity at `x` from every accumulated source. Reads `far` only, so targets
# can be evaluated concurrently.
@inline _far_field_velocity(::Nothing, x::SVector{2,T}) where {T} = zero(SVector{2,T})

@inline function _far_field_velocity(far::_EwaldFarField{T,W}, x::SVector{2,T}) where {T,W}
    Kx, Ky = length(far.ex) ÷ 2, length(far.ey) - 1
    coeff, sx, sy = far.coeff, far.sx, far.sy
    x = wrap_node(x, far.domain)
    rx = cis(far.cache.dkx * x[1])
    ry = cis(far.cache.dky * x[2])
    gx_first = cis(-Kx * far.cache.dkx * x[1])
    gy = one(Complex{T})
    vx = zero(W)
    vy = zero(W)
    @inbounds for n in 1:(Ky + 1)
        row_x = zero(Complex{W})
        row_y = zero(Complex{W})
        gx = gx_first
        for m in 1:(2Kx + 1)
            cg = coeff[m, n] * gx
            row_x += cg * sx[m, n]
            row_y += cg * sy[m, n]
            gx *= rx
        end
        vx += real(gy * row_x)
        vy += real(gy * row_y)
        gy *= ry
    end
    return SVector{2,T}(vx, vy)
end

# ── Energy: Parseval ─────────────────────────────────────────────────────
#
# The Fourier part of a periodic contour-energy double sum is a sum over modes,
#
#     Σ_{i,j} q_i q_j ∫∫ Σ_{k≠0} c_k cos(k·(x - x')) dx·dx' = Σ_{k≠0} c_k |T(k)|²,
#     T(k) = Σ_j q_j ∫_j e^{-ik·s} ds,
#
# with T built from the energy's straight-segment Gauss–Legendre rule,
# so it equals the pairwise sum it replaces; the pair loop keeps the real-space
# part through a cache without Fourier modes.

# Energy-potential Fourier coefficient at full-table index (i, j): the energy
# table, or, for QG summed directly over images, the periodic Euler table the
# potential subtracts, scaled by -4π/κ².
@inline _energy_far_coefficient(::Union{EulerKernel, SQGKernel}, cache::EwaldCache, i, j) =
    cache.energy_coeffs[i, j]
@inline function _energy_far_coefficient(kernel::QGKernel{T}, cache::EwaldCache{T},
                                         i, j) where {T}
    kappa2 = inv(kernel.Ld^2)
    _qg_uses_direct_images(kappa2, cache.α) || return cache.energy_coeffs[i, j]
    return -4 * T(π) / kappa2 * cache.fourier_coeffs[i, j]
end

# 2c_k of the energy potential over the half-plane mode grid.
function _energy_far_coefficients(cache::EwaldCache{T}, kernel::AbstractKernel) where {T}
    _required_ewald_table(cache, cache.energy_cos, :energy_coeffs)
    return _half_plane_coefficients(_energy_far_coefficient, cache, kernel)
end

# Σ_k 2c_k |T(k)|² over the half plane for the valid closed contours of each
# `(contours, weight)` group, their PV jumps scaled by `weight`.
function _parseval_energy(cache::EwaldCache{T}, kernel, domain, groups) where {T}
    coeff = _energy_far_coefficients(cache, kernel)
    period = SVector(2domain.Lx, 2domain.Ly)
    Kx, Ky = size(coeff, 1) ÷ 2, size(coeff, 2) - 1
    tx = zeros(Complex{T}, 2Kx + 1, Ky + 1)
    ty = zeros(Complex{T}, 2Kx + 1, Ky + 1)
    ex = Vector{Complex{T}}(undef, 2Kx + 1)
    ey = Vector{Complex{T}}(undef, Ky + 1)
    # Parseval uses only the squared amplitude. A common phase cancels.
    origin = nothing
    for (contours, weight) in groups
        for c in contours
            _valid_energy_contour(c) || continue
            origin === nothing && (origin = c.nodes[1])
            q = weight * c.pv
            for j in 1:nnodes(c)
                seg = _contour_energy_segment(c, j)
                start = _energy_delta(seg.a, origin, period)
                count = _energy_panels(kernel, seg.half_ds, period)
                order = _energy_order(kernel, seg.half_ds, period)
                for part in 1:count, p in 1:order
                    node, weight_p = _energy_node_weight(T, order, p)
                    s = _energy_sample(start, seg.half_ds, part, count, node)
                    w = q * weight_p / (2count)
                    _add_structure_factor_point!(tx, ty, ex, ey, Kx, Ky,
                                                 cache.dkx * s[1], cache.dky * s[2],
                                                 w * seg.ds[1], w * seg.ds[2])
                end
            end
        end
    end
    energy = zero(T)
    @inbounds for i in eachindex(coeff)
        energy += coeff[i] * (abs2(tx[i]) + abs2(ty[i]))
    end
    return energy
end
