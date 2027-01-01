# Unbounded-domain single-layer diagnostics.

function energy(prob::ContourProblem{EulerKernel, UnboundedDomain, T}) where {T}
    prob.dev isa CPU || return _ka_energy(prob, prob.dev)
    contours = _host_contours(prob)
    _needs_wide_energy(prob.kernel, prob.domain, contours) &&
        return _wide_energy(contours, prob.kernel, prob.domain, prob.dev, execution_workspace(prob))
    E = zero(T)
    @_valid_contour_pairs ci cj mult partial contours prob.velocity_scratch.energy_partial begin
        pair = _energy_contour_pair_euler(ci, cj; _partial=partial)
        E += mult * _weighted_pair_energy(ci.pv, cj.pv, pair)
    end
    return _normalize_energy(E)
end

function _energy_contour_pair_euler(ci::PVContour{T}, cj::PVContour{T};
                                    _partial::Vector{T}=zeros(T, nnodes(ci))) where {T}
    # The Euler Hamiltonian is -(1/4π)∫∫ q(x)q(y)log|x-y| dxdy.
    # Two applications of Green's theorem convert this area integral to the
    # smooth contour potential r²(2-log(r²))/4 used here.
    Φ = _EulerEnergyPotential(nothing)
    return _energy_contour_pair(ci, cj, Φ; _partial=_partial)
end

function energy(prob::ContourProblem{SQGKernel{T}, UnboundedDomain, T}) where {T}
    prob.dev isa CPU || return _ka_energy(prob, prob.dev)
    contours = _host_contours(prob)
    _needs_wide_energy(prob.kernel, prob.domain, contours) &&
        return _wide_energy(contours, prob.kernel, prob.domain, prob.dev, execution_workspace(prob))
    δ = prob.kernel.δ
    E = zero(T)
    @_valid_contour_pairs ci cj mult partial contours prob.velocity_scratch.energy_partial begin
        pair = _energy_contour_pair_sqg(ci, cj, δ; _partial=partial)
        E += mult * _weighted_pair_energy(ci.pv, cj.pv, pair)
    end
    # φδ(r) = sqrt(r²+δ²) - δ log(δ + sqrt(r²+δ²)) satisfies
    # Δφδ = 1/sqrt(r²+δ²). The pair integrand is 2(φδ(r) - φδ(0)) so the shared
    # normalization returns the positive SQG Hamiltonian.
    return _normalize_energy(E)
end

function _energy_contour_pair_sqg(ci::PVContour{T}, cj::PVContour{T}, δ::T;
                                   _partial::Vector{T}=zeros(T, nnodes(ci))) where {T}
    Φ = _SQGEnergyPotential(δ)
    return _energy_contour_pair(ci, cj, Φ; _partial=_partial)
end

function energy(prob::ContourProblem{QGKernel{T}, UnboundedDomain, T}) where {T}
    prob.dev isa CPU || return _ka_energy(prob, prob.dev)
    contours = _host_contours(prob)
    _needs_wide_energy(prob.kernel, prob.domain, contours) &&
        return _wide_energy(contours, prob.kernel, prob.domain, prob.dev, execution_workspace(prob))
    Ld = prob.kernel.Ld
    E = zero(T)
    @_valid_contour_pairs ci cj mult partial contours prob.velocity_scratch.energy_partial begin
        pair = _energy_contour_pair_qg(ci, cj, Ld; _partial=partial)
        E += mult * _weighted_pair_energy(ci.pv, cj.pv, pair)
    end
    return _normalize_energy(E)
end

function _energy_contour_pair_qg(ci::PVContour{T}, cj::PVContour{T}, Ld::T;
                                  _partial::Vector{T}=zeros(T, nnodes(ci))) where {T}
    Φ = _QGEnergyPotential(Ld)
    return _energy_contour_pair(ci, cj, Φ; _partial=_partial)
end
