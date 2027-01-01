# Periodic-domain single-layer diagnostics.

# The Fourier part of a periodic energy double sum (by Parseval) and the
# real-space cache that the contour pairs then evaluate the rest with.
function _periodic_energy_split(prob::ContourProblem{K, PeriodicDomain{T}, T}) where {K, T}
    cache = _get_ewald_cache(prob.domain, prob.kernel)
    fourier = _parseval_energy(cache, prob.kernel, prob.domain,
                               ((_host_contours(prob), one(T)),))
    return fourier, _real_space_cache(cache)
end

function energy(prob::ContourProblem{EulerKernel, PeriodicDomain{T}, T}) where {T}
    prob.dev isa CPU || return _ka_energy(prob, prob.dev)
    contours = _host_contours(prob)
    _needs_wide_energy(prob.kernel, prob.domain, contours) &&
        return _wide_energy(contours, prob.kernel, prob.domain, prob.dev, execution_workspace(prob))
    E, near = _periodic_energy_split(prob)

    @_valid_contour_pairs ci cj mult partial contours prob.velocity_scratch.energy_partial begin
        pair = _energy_contour_pair_euler_periodic(ci, cj, near, prob.domain; _partial=partial)
        E += mult * _weighted_pair_energy(ci.pv, cj.pv, pair)
    end

    return _normalize_energy(E)
end

function energy(prob::ContourProblem{QGKernel{T}, PeriodicDomain{T}, T}) where {T}
    prob.dev isa CPU || return _ka_energy(prob, prob.dev)
    contours = _host_contours(prob)
    _needs_wide_energy(prob.kernel, prob.domain, contours) &&
        return _wide_energy(contours, prob.kernel, prob.domain, prob.dev, execution_workspace(prob))
    E, near = _periodic_energy_split(prob)

    @_valid_contour_pairs ci cj mult partial contours prob.velocity_scratch.energy_partial begin
        pair = _energy_contour_pair_qg_periodic(
            ci, cj, near, prob.domain, prob.kernel.Ld; _partial=partial)
        E += mult * _weighted_pair_energy(ci.pv, cj.pv, pair)
    end

    area = T(4) * prob.domain.Lx * prob.domain.Ly
    zero_mode = _qg_zero_mode_energy(circulation(prob), prob.kernel.Ld, area)

    return _normalize_energy(E) + zero_mode
end

function energy(prob::ContourProblem{SQGKernel{T}, PeriodicDomain{T}, T}) where {T}
    # The strong-softening Fourier sum uses a shared CPU/device kernel.
    if !(prob.dev isa CPU) || _sqg_spectral_energy_needed(prob.kernel, prob.domain)
        return _ka_energy(prob, prob.dev)
    end
    contours = _host_contours(prob)
    _needs_wide_energy(prob.kernel, prob.domain, contours) &&
        return _wide_energy(contours, prob.kernel, prob.domain, prob.dev, execution_workspace(prob))
    δ = prob.kernel.δ
    E, near = _periodic_energy_split(prob)

    # The potential is zero-mean (periodic SQG inversion acts on the mean-free
    # scalar), so no k = 0 term enters the Hamiltonian.
    @_valid_contour_pairs ci cj mult partial contours prob.velocity_scratch.energy_partial begin
        pair = _energy_contour_pair_sqg_periodic(ci, cj, near, prob.domain, δ; _partial=partial)
        E += mult * _weighted_pair_energy(ci.pv, cj.pv, pair)
    end

    return _normalize_energy(E)
end
