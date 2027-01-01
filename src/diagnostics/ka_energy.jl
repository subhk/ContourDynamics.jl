# KernelAbstractions-backed single-layer energy reductions.
#
# Energy diagnostics are double contour integrals. The accelerated path packs
# every valid contour segment into structure-of-arrays buffers, evaluates the
# pairwise Green's-function contribution on the selected backend, and reduces
# the result back to a scalar. The smooth energy potentials only need segment
# endpoints and PV jumps, including at coincident quadrature points.

function _valid_energy_segment_count(contours)
    # Spanning contours are excluded from scalar energy diagnostics; they have
    # zero enclosed area and do not represent closed vortex patches.
    n = 0
    for c in contours
        _valid_energy_contour(c) || continue
        n += nnodes(c)
    end
    return n
end

# Closed loops have no distinguished first vertex. Pack multilayer loops
# from their lexicographic minimum so cyclically shifted copies cancel
# before the quadratic sum. Never rotate the simulation's node arrays.
@inline function _energy_first_vertex(nodes, off, n)
    best = _polygon_node(nodes, off)
    first = 1
    for j in 2:n
        p = _polygon_node(nodes, off + j - 1)
        if p[1] < best[1] || (p[1] == best[1] && p[2] < best[2])
            best = p
            first = j
        end
    end
    return first
end

@inline _energy_vertex_offset(j, first, n) = j < first ? j - first + n : j - first

function _fill_energy_segment_bufs!(ax, ay, bx, by, pv, first_nodes, contours,
                                    offset=0, align=false)
    start = offset + 1
    for c in contours
        _valid_energy_contour(c) || continue
        nc = nnodes(c)
        first = align ? _energy_first_vertex(c.nodes, 1, nc) : 1
        @inbounds for j in 1:nc
            idx = start + _energy_vertex_offset(j, first, nc)
            a = c.nodes[j]
            b = next_node(c, j)
            ax[idx] = a[1]
            ay[idx] = a[2]
            bx[idx] = b[1]
            by[idx] = b[2]
            pv[idx] = c.pv
            first_nodes[idx] = start
        end
        start += nc
    end
    return start - 1 - offset
end

function _pack_energy_segments(contours, dev::AbstractDevice, ::Type{T}) where {T}
    # Build CPU buffers first, then move once to the requested device. This keeps
    # packing simple and avoids scalar mutation of device arrays.
    n = _valid_energy_segment_count(contours)
    ax = Vector{T}(undef, n)
    ay = Vector{T}(undef, n)
    bx = Vector{T}(undef, n)
    by = Vector{T}(undef, n)
    pv = Vector{T}(undef, n)
    first_nodes = Vector{Int}(undef, n)
    _fill_energy_segment_bufs!(ax, ay, bx, by, pv, first_nodes, contours)
    return (; ax=to_device(dev, ax), ay=to_device(dev, ay),
              bx=to_device(dev, bx), by=to_device(dev, by), pv=to_device(dev, pv),
              first_nodes=to_device(dev, first_nodes))
end

@kernel function _state_energy_valid_kernel!(valid, lengths, wrapx, wrapy, pv, ncontours)
    ci = @index(Global)
    if ci <= ncontours
        valid[ci] = _valid_energy_contour(lengths[ci], wrapx[ci], wrapy[ci], pv[ci])
    end
end

@kernel function _state_energy_lengths_kernel!(out_lengths, first_vertices,
                                               valid_slots, valid, lengths, offsets,
                                               x, y, align, ncontours)
    ci = @index(Global)
    if ci <= ncontours && !iszero(valid[ci])
        slot = valid_slots[ci]
        out_lengths[slot] = lengths[ci]
        first_vertices[slot] = align ? _energy_first_vertex((x, y), offsets[ci], lengths[ci]) : 1
    end
end

# Node-parallel packing: every input node of a valid contour writes its own
# output segment (endpoints and PV jump).
@kernel function _state_energy_segments_kernel!(ax, ay, bx, by, out_pv, first_nodes,
                                                out_offsets, valid, valid_slots, first_vertices,
                                                x, y, pv, wrapx, wrapy,
                                                in_offsets, in_lengths,
                                                contour_of_node, local_index,
                                                output_offset, total_nodes)
    in_g = @index(Global)
    if in_g <= total_nodes
        @inbounds begin
            ci = contour_of_node[in_g]
            if !iszero(valid[ci])
                li = local_index[in_g]
                n = in_lengths[ci]
                in_off = in_offsets[ci]
                slot = valid_slots[ci]
                start = output_offset + out_offsets[slot]
                out_g = start + _energy_vertex_offset(li, first_vertices[slot], n)
                first_nodes[out_g] = start
                ax[out_g] = x[in_g]
                ay[out_g] = y[in_g]
                if li < n
                    bx[out_g] = x[in_g + 1]
                    by[out_g] = y[in_g + 1]
                else
                    bx[out_g] = x[in_off] + wrapx[ci]
                    by[out_g] = y[in_off] + wrapy[ci]
                end
                out_pv[out_g] = pv[ci]
            end
        end
    end
end

# ExecutionWorkspace-owned buffers for repeated device energy diagnostics.
# The workspace is rebuilt only when surgery changes the number of contours or
# nodes; validity, compacted topology, segment geometry, reduction storage, and
# periodic Ewald tables are otherwise refilled/reused in place.
mutable struct _EnergyWorkspace{T, DA<:AbstractVector{T}, IA<:AbstractVector{Int},
                                BA<:AbstractVector{UInt8}, DMA<:AbstractMatrix{T}}
    valid::BA
    valid_slots::IA
    valid_count::IA
    scan_a::IA
    scan_b::IA
    out_lengths::IA
    out_offsets::IA
    first_vertices::IA
    total_store::IA
    first_nodes::IA
    ax::DA; ay::DA; bx::DA; by::DA; pv::DA
    partial::DA
    host_count::Vector{Int}
    host_partial::Vector{T}
    far::_DeviceFarField{T, DA, DMA, DA}   # periodic Parseval buffers
    ncontours::Int
    total_nodes::Int
end

function _create_energy_workspace(dev::AbstractDevice, ::Type{T},
                                  ncontours::Int, total_nodes::Int) where {T}
    da = device_zeros(dev, T, total_nodes)
    ia = device_zeros(dev, Int, ncontours)
    ba = device_zeros(dev, UInt8, ncontours)
    far = _DeviceFarField(dev, T)
    DA, IA, BA, DMA = typeof(da), typeof(ia), typeof(ba), typeof(far.empty)
    mk_t() = device_zeros(dev, T, total_nodes)
    mk_i_contours() = device_zeros(dev, Int, ncontours)
    _EnergyWorkspace{T,DA,IA,BA,DMA}(
        ba, ia, device_zeros(dev, Int, 1), mk_i_contours(), mk_i_contours(),
        mk_i_contours(), mk_i_contours(), mk_i_contours(),
        device_zeros(dev, Int, 1), device_zeros(dev, Int, total_nodes),
        da, mk_t(), mk_t(), mk_t(), mk_t(), mk_t(),
        zeros(Int, 1), Vector{T}(undef, total_nodes),
        far, ncontours, total_nodes)
end

const _ENERGY_WS_KEY = :contourdynamics_energy_workspace

function _get_energy_workspace(dev::AbstractDevice, ::Type{T},
                               ncontours::Int, total_nodes::Int;
                               workspace::ExecutionWorkspace=_default_execution_workspace(T)) where {T}
    store = workspace.buffers
    key = (_ENERGY_WS_KEY, T, typeof(dev))
    ws = get(store, key, nothing)
    if ws === nothing || (ws::_EnergyWorkspace).ncontours != ncontours ||
       ws.total_nodes != total_nodes
        ws = _create_energy_workspace(dev, T, ncontours, total_nodes)
        store[key] = ws
    end
    return ws
end

_energy_contour_count(cs::Vector) = length(cs)
_energy_contour_count(s::DeviceContourState) = length(s.lengths)
_energy_capacity(cs::Vector) = _valid_energy_segment_count(cs)
_energy_capacity(s::DeviceContourState) = length(s.x)

function _pack_energy_workspace!(ws::_EnergyWorkspace, cs::Vector, ::CPU;
                                 output_offset::Int=0, align=false)
    return _fill_energy_segment_bufs!(ws.ax, ws.ay, ws.bx, ws.by, ws.pv,
                                      ws.first_nodes, cs, output_offset, align)
end

function _pack_energy_workspace!(ws::_EnergyWorkspace,
                                 state::DeviceContourState,
                                 dev::AbstractDevice;
                                 output_offset::Int=0, align=false)
    ncontours = length(state.lengths)
    ncontours <= ws.ncontours || throw(DimensionMismatch(
        "energy workspace contour capacity ($(ws.ncontours)) < state contours ($ncontours)"))
    output_offset + length(state.x) <= ws.total_nodes || throw(DimensionMismatch(
        "energy workspace node capacity ($(ws.total_nodes)) < requested packed extent ($(output_offset + length(state.x)))"))
    ncontours == 0 && return 0
    @_ka_launch dev ncontours _state_energy_valid_kernel!(
        ws.valid, state.lengths, state.wrapx, state.wrapy, state.pv, ncontours)
    _device_compact_scan!(ws.valid_slots, ws.valid_count, ws.valid,
                          ncontours, dev, ws.scan_a, ws.scan_b)
    _device_synchronize(dev)
    copyto!(ws.host_count, ws.valid_count)
    nvalid = ws.host_count[1]
    nvalid == 0 && return 0

    @_ka_launch dev ncontours _state_energy_lengths_kernel!(
        ws.out_lengths, ws.first_vertices, ws.valid_slots, ws.valid,
        state.lengths, state.offsets, state.x, state.y, align, ncontours)
    @_ka_launch dev nvalid _prefix_lengths_kernel!(
        ws.out_offsets, ws.total_store, ws.out_lengths, nvalid)
    _device_synchronize(dev)
    copyto!(ws.host_count, ws.total_store)
    n = ws.host_count[1]
    n == 0 && return 0

    total_nodes = length(state.x)
    @_ka_launch dev total_nodes _state_energy_segments_kernel!(
        ws.ax, ws.ay, ws.bx, ws.by, ws.pv, ws.first_nodes, ws.out_offsets, ws.valid,
        ws.valid_slots, ws.first_vertices, state.x, state.y, state.pv, state.wrapx, state.wrapy,
        state.offsets, state.lengths, state.contour_of_node, state.local_index,
        output_offset, total_nodes)
    return n
end

@inline function _energy_segment_geometry(ax, ay, bx, by, i, potential=nothing)
    start = potential isa _EulerEnergyPotential ? potential.first_nodes[i] : i
    return _energy_segment(SVector(ax[i], ay[i]), SVector(bx[i], by[i]),
                           SVector(ax[start], ay[start]))
end

@inline function _sqg_regularized_energy_potential_scalar(r2::T, δ::T) where {T}
    # The constant Φ(0) integrates to zero around a closed contour but
    # overwhelms Φ(r) - Φ(0) when δ is large. Rationalize u = r_δ - δ
    # and evaluate the logarithm of the ratio without subtracting logs.
    iszero(r2) && return zero(T)
    r_δ = sqrt(r2 + δ * δ)
    u = if isfinite(r_δ)
        r2 / (r_δ + δ)
    else
        # A representable regularization length may overflow when squared.
        r = hypot(sqrt(r2), δ)
        (r2 / r) / (one(T) + δ / r)
    end
    ratio = (u / 2) / δ
    # At either extreme use the limiting form before an underflow in
    # the logarithm or an overflow in its argument can affect the result.
    ratio <= eps(T) && return u
    isinf(ratio) && return T(2) * u
    return T(2) * (u - δ * log1p(ratio))
end

@inline function _energy_segment_pair(gi, j, ax, ay, bx, by, pv, g_nodes, g_weights,
                                      potential::F) where {F}
    iszero(pv[j]) && return zero(eltype(pv))
    gj = _energy_segment_geometry(ax, ay, bx, by, j, potential)
    return pv[j] * _segment_pair_energy(gi, gj, g_nodes, g_weights, potential)
end

# Row i of the segment double sum. The pair integrand is symmetric, so the row
# takes its diagonal term, twice the terms at cyclic offsets 1…⌈n/2⌉-1, and,
# for even n, the opposite segment once: the rows still add up to the ordered
# double sum, at half the cost, and every work item does the same amount.
@inline function _energy_segment_sum(i, ax, ay, bx, by, pv, n_seg,
                                      potential::F) where {F}
    T = eltype(pv)
    iszero(pv[i]) && return zero(T)
    gi = _energy_segment_geometry(ax, ay, bx, by, i, potential)
    g_nodes, g_weights = _gl3_nodes_weights(T)
    local_s = _energy_segment_pair(gi, i, ax, ay, bx, by, pv, g_nodes, g_weights, potential)

    @inbounds for d in 1:(cld(n_seg, 2) - 1)
        j = i + d > n_seg ? i + d - n_seg : i + d
        local_s += 2 * _energy_segment_pair(gi, j, ax, ay, bx, by, pv,
                                            g_nodes, g_weights, potential)
    end
    if iseven(n_seg)
        half = n_seg ÷ 2
        j = i > half ? i - half : i + half
        local_s += _energy_segment_pair(gi, j, ax, ay, bx, by, pv,
                                        g_nodes, g_weights, potential)
    end

    return pv[i] * local_s
end

@kernel function _euler_energy_ka!(partial, ax, ay, bx, by, pv, first_nodes, n_seg)
    i = @index(Global)
    potential = _EulerEnergyPotential(first_nodes)
    partial[i] = _energy_segment_sum(i, ax, ay, bx, by, pv, n_seg, potential)
end

@kernel function _sqg_energy_ka!(partial, ax, ay, bx, by, pv, δ, n_seg)
    i = @index(Global)
    potential = _SQGEnergyPotential(δ)
    partial[i] = _energy_segment_sum(i, ax, ay, bx, by, pv, n_seg, potential)
end

@kernel function _qg_energy_ka!(partial, ax, ay, bx, by, pv, Ld, n_seg)
    i = @index(Global)
    potential = _QGEnergyPotential(Ld)
    partial[i] = _energy_segment_sum(i, ax, ay, bx, by, pv, n_seg, potential)
end

@kernel function _periodic_euler_energy_ka!(partial, ax, ay, bx, by, pv,
                                            α, Lx, Ly, n_images, dkx, dky,
                                            fourier_table, energy_table, n_seg)
    i = @index(Global)
    T = eltype(partial)
    periodic = rv -> _periodic_energy_potential_scalar(
        rv[1], rv[2], zero(T), α, Lx, Ly, n_images, dkx, dky, fourier_table, energy_table)
    potential = _PeriodicEnergyPotential(_EulerPanelPotential(), SVector(2Lx, 2Ly), periodic)
    partial[i] = _energy_segment_sum(i, ax, ay, bx, by, pv, n_seg, potential)
end

@kernel function _periodic_qg_energy_ka!(partial, ax, ay, bx, by, pv,
                                         Ld, α, Lx, Ly, n_images, dkx, dky,
                                         fourier_table, energy_table, n_seg)
    i = @index(Global)
    kappa2 = inv(Ld * Ld)
    periodic = rv -> _periodic_energy_potential_scalar(
        rv[1], rv[2], kappa2, α, Lx, Ly, n_images, dkx, dky, fourier_table, energy_table)
    potential = _PeriodicEnergyPotential(_QGEnergyPotential(Ld), SVector(2Lx, 2Ly), periodic)
    partial[i] = _energy_segment_sum(i, ax, ay, bx, by, pv, n_seg, potential)
end

@kernel function _periodic_sqg_energy_ka!(partial, ax, ay, bx, by, pv,
                                          α, δ, Lx, Ly, n_images,
                                          dkx, dky, energy_table, n_seg)
    i = @index(Global)
    periodic = rv -> _sqg_periodic_energy_potential_scalar(
        rv[1], rv[2], α, Lx, Ly, δ, n_images, dkx, dky, energy_table)
    potential = _PeriodicEnergyPotential(_SQGEnergyPotential(δ), SVector(2Lx, 2Ly), periodic)
    partial[i] = _energy_segment_sum(i, ax, ay, bx, by, pv, n_seg, potential)
end

# The softened SQG Ewald potential has an algebraic δ⁴/(24ρ³) image tail.
# At strong softening this truncation error can exceed the entire energy.
# The unsplit Fourier multiplier then decays rapidly: at the crossover we
# need at most 53 modes on the short axis in Float64.
@inline _sqg_spectral_energy_needed(::AbstractKernel, domain) = false
@inline _sqg_spectral_energy_needed(k::SQGKernel, d::PeriodicDomain) =
    k.δ >= min(d.Lx, d.Ly) / 4

# One work item per wavevector in the half plane. Integrating exp(-ik⋅x)
# exactly over each straight edge and applying Green's theorem gives the
# unnormalised area transform (up to a common phase). Pairing ±k absorbs
# the 1/2 in the energy, and the mean mode is omitted.
@kernel function _sqg_spectral_energy_ka!(modes, ax, ay, bx, by, pv, n,
                                          dkx, dky, Kx, δ, period)
    idx = @index(Global)
    T = eltype(modes)
    width = 2Kx + 1
    mx = (idx - 1) % width - Kx
    my = (idx - 1) ÷ width
    e = zero(T)
    if my > 0 || mx > 0
        kx, ky = T(mx) * dkx, T(my) * dky
        k2 = kx * kx + ky * ky
        k = sqrt(k2)
        re, im = zero(T), zero(T)
        @inbounds for j in 1:n
            dx, dy = bx[j] - ax[j], by[j] - ay[j]
            β = (kx * dx + ky * dy) / 2
            w = pv[j] * (kx * dy - ky * dx) * (iszero(β) ? one(T) : sin(β) / β)
            phase = kx * _energy_offset(ax[j], ax[1], period[1]) +
                    ky * _energy_offset(ay[j], ay[1], period[2]) + β
            s, c = sincos(phase)
            re += w * c
            im += w * s
        end
        e = exp(-δ * k) / k * ((re / k2)^2 + (im / k2)^2)
    end
    modes[idx] = e
end

function _sqg_spectral_energy(data, n, domain::PeriodicDomain{T}, δ, dev) where {T}
    n == 0 && return zero(T)
    dkx, dky = T(π) / domain.Lx, T(π) / domain.Ly
    # Truncate at exp(-δ|k|) below roundoff, retaining the fundamental on
    # each axis even when the entire spectrum is strongly suppressed.
    cutoff = _ewald_real_cutoff(T) / δ
    cap = T(_EWALD_MAX_AXIS_MODES)
    if cutoff > cap * min(dkx, dky)
        @warn "Periodic SQG energy reaches the $(_EWALD_MAX_AXIS_MODES)-mode axis limit. The long axis may be underresolved." maxlog=1
    end
    Kx = max(1, ceil(Int, min(cap, cutoff / dkx)))
    Ky = max(1, ceil(Int, min(cap, cutoff / dky)))
    count = (2Kx + 1) * (Ky + 1)
    modes = device_zeros(dev, T, count)
    @_ka_launch dev count _sqg_spectral_energy_ka!(
        modes, data.ax, data.ay, data.bx, data.by, data.pv, n, dkx, dky, Kx, δ,
        SVector(2domain.Lx, 2domain.Ly))
    return sum(modes) / (4 * domain.Lx * domain.Ly)
end

function _ka_energy_raw_with_segments!(kernel, data::NamedTuple, dev::AbstractDevice,
                                       ::Type{T}) where {T}
    # Launch one contribution per packed segment, then reduce on the host. This
    # avoids assuming a portable parallel reduction primitive across KA backends.
    n = length(data.ax)
    n == 0 && return zero(T)
    kernel!, args = _unbounded_energy_recipe(kernel, data.first_nodes)
    partial = device_zeros(dev, T, n)
    @_ka_launch dev n kernel!(partial, data.ax, data.ay, data.bx,
                              data.by, data.pv, args..., n)
    return sum(to_cpu(partial))
end

function _ka_energy_raw_with_workspace!(kernel, ws::_EnergyWorkspace{T}, n::Int,
                                        dev::AbstractDevice) where {T}
    n == 0 && return zero(T)
    kernel!, args = _unbounded_energy_recipe(kernel, ws.first_nodes)
    @_ka_launch dev n kernel!(ws.partial, ws.ax, ws.ay, ws.bx, ws.by, ws.pv, args..., n)
    return _reduce_energy_partials!(ws, n)
end

function _reduce_energy_partials!(ws::_EnergyWorkspace{T}, n::Int) where {T}
    KernelAbstractions.synchronize(KernelAbstractions.get_backend(ws.partial))
    copyto!(ws.host_partial, 1, ws.partial, 1, n)
    total = zero(T)
    @inbounds for i in 1:n
        total += ws.host_partial[i]
    end
    return total
end

# ── Periodic energy: real-space pairs plus Parseval ──────────────────────
# One work item per Fourier mode sums the same panel samples as the host.
# Squaring the structure factor directly avoids storing a variable number
# of sources for long edges or evaluating the field again at every sample.
@kernel function _energy_modes_ka!(modes, coeff, ax, ay, bx, by, pv, n, kernel,
                                   period, dkx, dky, Kx)
    idx = @index(Global)
    T = eltype(modes)
    c = coeff[idx]
    e = zero(T)
    if !iszero(c)
        width = 2Kx + 1
        kx = T((idx - 1) % width - Kx) * dkx
        ky = T((idx - 1) ÷ width) * dky
        origin = SVector(ax[1], ay[1])
        rx, ix, ry, iy = zero(T), zero(T), zero(T), zero(T)
        @inbounds for j in 1:n
            iszero(pv[j]) && continue
            seg = _energy_segment_geometry(ax, ay, bx, by, j)
            start = _energy_delta(seg.a, origin, period)
            count = _energy_panels(kernel, seg.half_ds, period)
            order = _energy_order(kernel, seg.half_ds, period)
            for part in 1:count, q in 1:order
                node, weight = _energy_node_weight(T, order, q)
                s = _energy_sample(start, seg.half_ds, part, count, node)
                w = pv[j] * weight / (2count)
                sn, cs = sincos(kx * s[1] + ky * s[2])
                rx += w * seg.ds[1] * cs
                ix += w * seg.ds[1] * sn
                ry += w * seg.ds[2] * cs
                iy += w * seg.ds[2] * sn
            end
        end
        e = c * ((rx^2 + ix^2) + (ry^2 + iy^2))
    end
    modes[idx] = e
end

# Fill the real-space partials and return the separate Fourier sum.
function _ka_periodic_energy_partials!(partial, ax, ay, bx, by, pv, n::Int,
                                       kernel, domain::PeriodicDomain{T},
                                       cache::EwaldCache{T}, far::_DeviceFarField{T},
                                       dev::AbstractDevice) where {T}
    kernel!, args = _periodic_energy_recipe(kernel, domain, cache, (far.empty, far.empty))
    @_ka_launch dev n kernel!(partial, ax, ay, bx, by, pv, args..., n)
    coeff = _prepare_device_far_field!(far, cache, kernel, 0, dev, _energy_far_coefficients)
    Kx, _ = _ewald_mode_counts(cache)
    period = SVector(2domain.Lx, 2domain.Ly)
    @_ka_launch dev length(coeff) _energy_modes_ka!(
        far.s_re_x, coeff, ax, ay, bx, by, pv, n, kernel, period, cache.dkx, cache.dky, Kx)
    return sum(far.s_re_x)
end

@inline function _energy_circulation(contours::Vector, dev, ::Type{T}) where {T}
    γ = zero(T)
    for c in contours
        _valid_energy_contour(c) || continue
        γ += T(c.pv) * T(_raw_polygon_area(c.nodes))
    end
    return γ
end

_energy_circulation(s::DeviceContourState, dev, ::Type{T}) where {T} =
    _state_weighted_diagnostic(s, UInt8(1), dev, T)

# GPU problems keep their nodes in `device_state`, CPU-device problems in the
# host `contours` vector. Each uses its corresponding packing path.
function _ka_energy(prob::ContourProblem, dev::AbstractDevice)
    return _ka_energy_from_state(_storage_data(_active_storage(prob)), prob.kernel,
                                prob.domain, dev; workspace=execution_workspace(prob))
end

# The kernel/domain-specific pieces of the single-layer device energy live in
# three small traits so the launch-argument lists are written exactly once and
# shared by both energy sources (host contours and device workspace):
#   * `_unbounded_energy_recipe(kernel, first_nodes)`  -> (kernel!, trailing args)
#   * `_periodic_energy_recipe(...)`      -> (kernel!, trailing args)
#   * `_periodic_energy_zero_mode(...)`   -> k=0 adjustment after normalization
@inline _unbounded_energy_recipe(::EulerKernel, first_nodes) = (_euler_energy_ka!, (first_nodes,))
@inline _unbounded_energy_recipe(kernel::QGKernel, _) = (_qg_energy_ka!, (kernel.Ld,))
@inline _unbounded_energy_recipe(kernel::SQGKernel, _) = (_sqg_energy_ka!, (kernel.δ,))

@inline _periodic_energy_recipe(::EulerKernel, domain::PeriodicDomain{T},
                                cache::EwaldCache{T}, tables) where {T} =
    (_periodic_euler_energy_ka!, (cache.α, domain.Lx, domain.Ly, cache.n_images,
                                  cache.dkx, cache.dky, tables[1], tables[2]))
@inline function _periodic_energy_recipe(kernel::QGKernel{T}, domain::PeriodicDomain{T},
                                         cache::EwaldCache{T}, tables) where {T}
    return (_periodic_qg_energy_ka!, (kernel.Ld, cache.α, domain.Lx, domain.Ly,
                                      cache.n_images, cache.dkx, cache.dky,
                                      tables[1], tables[2]))
end
@inline _periodic_energy_recipe(kernel::SQGKernel{T}, domain::PeriodicDomain{T},
                                cache::EwaldCache{T}, tables) where {T} =
    (_periodic_sqg_energy_ka!, (cache.α, kernel.δ, domain.Lx, domain.Ly,
                                cache.n_images, cache.dkx, cache.dky, tables[2]))

# `circulation_fn` is a thunk so only the kernels whose zero mode needs the
# circulation pay for it (on the GPU path it is a device reduction).
@inline _periodic_energy_zero_mode(::EulerKernel, domain::PeriodicDomain{T},
                                   cache, circulation_fn::F) where {T, F} = zero(T)
@inline function _periodic_energy_zero_mode(kernel::QGKernel{T},
                                            domain::PeriodicDomain{T},
                                            cache, circulation_fn::F) where {T, F}
    area = T(4) * domain.Lx * domain.Ly
    return _qg_zero_mode_energy(circulation_fn(), kernel.Ld, area)
end
# The periodic SQG potential is zero-mean: no k = 0 energy.
@inline _periodic_energy_zero_mode(::SQGKernel, domain::PeriodicDomain{T},
                                   cache, circulation_fn::F) where {T, F} = zero(T)

function _ka_energy_from_state(src::Vector{PVContour{T}},
                               kernel::_PeriodicPointKernel{T},
                               ::UnboundedDomain, dev::AbstractDevice; workspace::ExecutionWorkspace{T}=_default_execution_workspace(T)) where {T}
    _needs_wide_energy(kernel, UnboundedDomain(), src) &&
        return _wide_energy(src, kernel, UnboundedDomain(), dev, workspace)
    data = _pack_energy_segments(src, dev, T)
    return _normalize_energy(_ka_energy_raw_with_segments!(kernel, data, dev, T))
end

function _ka_energy_from_state(src::Vector{PVContour{T}},
                               kernel::_PeriodicPointKernel{T},
                               domain::PeriodicDomain{T},
                               dev::AbstractDevice; workspace::ExecutionWorkspace{T}=_default_execution_workspace(T)) where {T}
    _needs_wide_energy(kernel, domain, src) &&
        return _wide_energy(src, kernel, domain, dev, workspace)
    data = _pack_energy_segments(src, dev, T)
    n = length(data.ax)
    n == 0 && return zero(T)
    _sqg_spectral_energy_needed(kernel, domain) &&
        return _sqg_spectral_energy(data, n, domain, kernel.δ, dev)
    cache = _get_ewald_cache(domain, kernel)
    partial = device_zeros(dev, T, n)
    fourier = _ka_periodic_energy_partials!(
        partial, data.ax, data.ay, data.bx, data.by, data.pv, n,
        kernel, domain, cache, _DeviceFarField(dev, T), dev)
    raw = fourier + sum(to_cpu(partial))
    return _normalize_energy(raw) + _periodic_energy_zero_mode(
        kernel, domain, cache, () -> _energy_circulation(src, dev, T))
end

@kernel function _wide_energy_flags!(flags, x, y, offsets, lengths, wrapx, wrapy, pv)
    i = @index(Global)
    valid = _valid_energy_contour(lengths[i], wrapx[i], wrapy[i], pv[i])
    wide = valid && _wide_energy_polygon((x, y), offsets[i], lengths[i], pv[i])
    flags[i] = UInt8(valid) + UInt8(wide)
end

function _ka_energy_from_state(state::DeviceContourState{T}, kernel,
                               domain::AbstractDomain,
                               dev::AbstractDevice; workspace::ExecutionWorkspace{T}=_default_execution_workspace(T)) where {T}
    ws = _get_energy_workspace(dev, T, length(state.lengths), length(state.x); workspace=workspace)
    if T === Float32 && !isempty(state.lengths)
        # Count each active patch once and a range-sensitive patch twice. Reuse the
        # validity buffer before the normal packing pass overwrites it.
        @_ka_launch dev length(state.lengths) _wide_energy_flags!(
            ws.valid, state.x, state.y, state.offsets, state.lengths, state.wrapx, state.wrapy,
            state.pv)
        sum(ws.valid) > 1 && return _wide_energy(state, kernel, domain, dev, workspace)
    end
    n = _pack_energy_workspace!(ws, state, dev)
    return _ka_packed_energy(state, kernel, domain, dev, ws, n)
end


function _energy_parameters(kernel, domain::PeriodicDomain{T}, ::Type{W}) where {T,W}
    # Preserve a user-configured truncation when switching precision.
    original = _get_ewald_cache(domain, kernel)
    T === W && return kernel, domain, original
    k = _kernel_precision(kernel, W)
    d = PeriodicDomain(W(domain.Lx), W(domain.Ly))
    cache = _get_ewald_cache(d, k)
    modes = min(_ewald_mode_counts(original)...)
    if modes != min(_ewald_mode_counts(cache)...) || cache.n_images != original.n_images
        cache = build_ewald_cache(d, k; n_fourier=modes, n_images=original.n_images)
    end
    return k, d, cache
end

# Only the diagnostic scratch changes precision. Pack directly into the
# wider buffers on the active backend without migrating the simulation.
function _wide_energy(src, kernel, domain, dev, workspace)
    if src isa Vector && !(dev isa CPU)
        return _wide_energy(DeviceContourState(src, dev), kernel, domain, dev, workspace)
    end
    ws = _get_energy_workspace(dev, Float64, _energy_contour_count(src), _energy_capacity(src); workspace)
    n = _pack_energy_workspace!(ws, src, dev)
    if domain isa UnboundedDomain
        k = _kernel_precision(kernel, Float64)
        return Float32(_ka_packed_energy(src, k, domain, dev, ws, n))
    end
    k, d, cache = _energy_parameters(kernel, domain, Float64)
    return Float32(_ka_packed_energy(src, k, d, dev, ws, n, cache))
end

function _ka_packed_energy(src, kernel::_PeriodicPointKernel{T},
                            ::UnboundedDomain, dev::AbstractDevice,
                            ws::_EnergyWorkspace{T}, n) where {T}
    return _normalize_energy(_ka_energy_raw_with_workspace!(kernel, ws, n, dev))
end

function _ka_packed_energy(src, kernel::_PeriodicPointKernel{T},
                            domain::PeriodicDomain{T}, dev::AbstractDevice,
                            ws::_EnergyWorkspace{T}, n, cache=nothing) where {T}
    n == 0 && return zero(T)
    _sqg_spectral_energy_needed(kernel, domain) &&
        return _sqg_spectral_energy(ws, n, domain, kernel.δ, dev)
    cache === nothing && (cache = _get_ewald_cache(domain, kernel))
    fourier = _ka_periodic_energy_partials!(
        ws.partial, ws.ax, ws.ay, ws.bx, ws.by, ws.pv, n,
        kernel, domain, cache, ws.far, dev)
    raw = fourier + _reduce_energy_partials!(ws, n)
    return _normalize_energy(raw) + _periodic_energy_zero_mode(
        kernel, domain, cache, () -> _energy_circulation(src, dev, T))
end

# ── Multi-layer modal energy ─────────────────────────────────────────────

mutable struct _MultilayerEnergyWorkspace{
        T, EW<:_EnergyWorkspace{T}, DA<:AbstractVector{T}}
    energy::EW
    base_pv::DA
end

const _MULTILAYER_ENERGY_WS_KEY = :contourdynamics_multilayer_energy_workspace

function _create_multilayer_energy_workspace(dev::AbstractDevice, ::Type{T},
                                             max_contours::Int,
                                             total_nodes::Int) where {T}
    energy = _create_energy_workspace(dev, T, max_contours, total_nodes)
    base_pv = device_zeros(dev, T, total_nodes)
    return _MultilayerEnergyWorkspace{T,typeof(energy),typeof(base_pv)}(
        energy, base_pv)
end

function _get_multilayer_energy_workspace(states, dev::AbstractDevice,
                                          ::Type{T}, workspace) where {T}
    max_contours = maximum(_energy_contour_count, states; init=0)
    total_nodes = sum(_energy_capacity, states; init=0)
    store = workspace.buffers
    key = (_MULTILAYER_ENERGY_WS_KEY, T, typeof(dev))
    ws = get(store, key, nothing)
    if ws === nothing ||
       (ws::_MultilayerEnergyWorkspace).energy.ncontours != max_contours ||
       ws.energy.total_nodes != total_nodes
        ws = _create_multilayer_energy_workspace(
            dev, T, max_contours, total_nodes)
        store[key] = ws
    end
    return ws
end

@kernel function _copy_multilayer_base_pv_kernel!(base_pv, pv, output_offset, n)
    i = @index(Global)
    if i <= n
        g = output_offset + i
        base_pv[g] = pv[g]
    end
end

# Packed loops start at their lexicographic minimum. A reverse traversal
# still starts there, then visits the last vertex and works backwards.
@inline function _energy_walk_node(nodes, first, last, i, backwards)
    j = backwards && i != first ? last - (i - first - 1) : i
    return _polygon_node(nodes, j)
end

# Ignore only repeated vertices and exact subdivisions of a straight edge.
# A backtrack is a turn even on a line.
@inline function _next_energy_turn(nodes, first, last, i, backwards)
    a = _energy_walk_node(nodes, first, last, i, backwards)
    j = i + 1
    while j <= last
        b = _energy_walk_node(nodes, first, last, j, backwards)
        c = _energy_walk_node(nodes, first, last, j == last ? first : j + 1, backwards)
        u, v = b - a, c - b
        (!iszero(_cross2(u, v)) || dot(u, v) < 0) && break
        j += 1
    end
    return j
end

@inline function _same_energy_boundary(nodes, start1, end1, start2, end2,
                                       shift=zero(_polygon_node(nodes, start1)), backwards=false)
    i, j = start1, start2
    while i <= end1 && j <= end2
        a = _polygon_node(nodes, i)
        b = _energy_walk_node(nodes, start2, end2, j, backwards)
        # Require the same lattice shift on every edge, in both directions.
        # Rounding a nearby vertex onto its translated image is insufficient.
        (a == b + shift && a - shift == b) || return false
        i = _next_energy_turn(nodes, start1, end1, i, false)
        j = _next_energy_turn(nodes, start2, end2, j, backwards)
    end
    return i > end1 && j > end2
end

@inline function _energy_orientation(nodes, start, stop, first, last, domain)
    first == start && return 1
    shift = _polygon_node(nodes, start) - _polygon_node(nodes, first)
    iszero(wrap_node(shift, domain)) || return 0
    _same_energy_boundary(nodes, start, stop, first, last, shift, false) && return 1
    _same_energy_boundary(nodes, start, stop, first, last, shift, true) && return -1
    return 0
end

# first_nodes[last] lets us visit the loops of a layer backwards without
# a second index or an all-segment search. The earliest copy carries the
# combined jump. Only the immutable base strengths enter this reduction.
@inline function _modal_loop_jump(nodes, first_nodes, base_pv, start, stop,
                                  layer_lengths, weights, domain)
    value = zero(eltype(base_pv))
    offset = 0
    for layer in eachindex(weights)
        last = offset + layer_lengths[layer]
        while last > offset
            first = first_nodes[last]
            sign = _energy_orientation(nodes, start, stop, first, last, domain)
            if !iszero(sign)
                first < start && return zero(value)
                value += sign * weights[layer] * base_pv[first]
            end
            last = first - 1
        end
        offset += layer_lengths[layer]
    end
    return value
end

@kernel function _apply_multilayer_modal_pv_kernel!(pv, base_pv, ax, ay, first_nodes,
                                                    layer_lengths, weights, domain, n)
    i = @index(Global)
    if i <= n && (i == n || first_nodes[i] != first_nodes[i+1])
        start = first_nodes[i]
        value = _modal_loop_jump((ax, ay), first_nodes, base_pv, start, i,
                                 layer_lengths, weights, domain)
        @inbounds for j in start:i
            pv[j] = value
        end
    end
end

function _pack_multilayer_energy_workspace!(
        ws::_MultilayerEnergyWorkspace, states::NTuple{N},
        dev::AbstractDevice) where {N}
    layer_lengths = MVector{N,Int}(undef)
    output_offset = 0
    for layer in 1:N
        state = states[layer]
        n = _pack_energy_workspace!(
            ws.energy, state, dev;
            output_offset, align=true)
        layer_lengths[layer] = n
        if n > 0
            @_ka_launch dev n _copy_multilayer_base_pv_kernel!(
                ws.base_pv, ws.energy.pv, output_offset, n)
        end
        output_offset += n
    end
    return SVector{N,Int}(layer_lengths), output_offset
end

function _apply_multilayer_modal_pv!(
        ws::_MultilayerEnergyWorkspace{T}, layer_lengths::SVector{N,Int},
        weights::NTuple{N,T}, domain, dev::AbstractDevice) where {N,T}
    data = ws.energy
    total = sum(layer_lengths)
    @_ka_launch dev total _apply_multilayer_modal_pv_kernel!(
        data.pv, ws.base_pv, data.ax, data.ay, data.first_nodes,
        layer_lengths, weights, domain, total)
    return data
end

# An identical boundary has the same minimum vertex, regardless of the
# order of the patches or any straight-edge subdivision. This inexpensive
# host filter only selects the packed path. It checks the *whole* boundary
# before merging any jumps, including when just some of the patches match.
function _may_share_energy_mesh(layers::Tuple{Vector{PVContour{T}},Vararg},
                                domain=UnboundedDomain()) where {T}
    seen = Set{SVector{2,T}}()
    for layer in layers, c in layer
        _valid_energy_contour(c) || continue
        # Set uses isequal. Give signed zeros the same key as in the
        # componentwise equality test on the packed coordinates.
        p = c.nodes[_energy_first_vertex(c.nodes, 1, nnodes(c))]
        start = wrap_node(p, domain) + zero(SVector{2,T})
        start in seen && return true
        push!(seen, start)
    end
    return false
end

function _packed_multilayer_energy(prob::MultiLayerContourProblem)
    return _ka_multilayer_energy_from_states(_host_contours(prob), prob.kernel,
        prob.domain, prob.dev; workspace=execution_workspace(prob))
end

"""
    _ka_multilayer_energy_from_states(states, kernel, domain, dev)

Device-resident multi-layer QG energy: diagonalize the vertical coupling and
evaluate energy mode-by-mode, exactly mirroring the CPU modal decomposition.
The barotropic (λ≈0) mode uses the Euler energy kernel; nonzero modes use the
QG kernel with modal deformation radius 1/√|λ|.
"""
function _ka_multilayer_energy_from_states(states::NTuple{N},
                                           kernel::MultiLayerQGKernel{N,M,T},
                                           domain::Union{UnboundedDomain,PeriodicDomain{T}},
                                           dev::AbstractDevice;
                                           workspace::ExecutionWorkspace{T}=_default_execution_workspace(T)) where {N,M,T}
    W = T === Float32 ? Float64 : T
    ws = _get_multilayer_energy_workspace(states, dev, W, workspace)
    return T(_ka_multilayer_energy_with_ws(states, kernel, domain, dev, ws))
end

@inline function _modal_energy_weights(kernel::MultiLayerQGKernel{N}, mode, ::Type{T}) where {N,T}
    if _is_barotropic_mode(kernel, kernel.eigenvalues[mode])
        h, scale = _scaled_depths(SVector{N,T}(kernel.layer_thicknesses))
        # Squared normalization of the combined jump (H ⋅ q) / √sum(H).
        return Tuple(h), scale / sum(h)
    end
    weights = ntuple(layer -> T(kernel.physical_to_modal[mode, layer]), Val(N))
    return weights, one(T)
end

@inline function _ka_unbounded_modal_energy(mode_kernel, energy_ws, total, dev)
    k = _kernel_precision(mode_kernel, eltype(energy_ws.pv))
    return _ka_energy_raw_with_workspace!(k, energy_ws, total, dev)
end

function _ka_multilayer_energy_with_ws(
        states::NTuple{N},
        kernel::MultiLayerQGKernel{N}, domain::UnboundedDomain,
        dev::AbstractDevice,
        ws::_MultilayerEnergyWorkspace{T}) where {N,T}
    evals = kernel.eigenvalues
    layer_lengths, total = _pack_multilayer_energy_workspace!(ws, states, dev)
    total == 0 && return zero(T)
    raw = zero(T)
    for mode in 1:N
        weights, normalization = _modal_energy_weights(kernel, mode, T)
        energy_ws = _apply_multilayer_modal_pv!(ws, layer_lengths, weights, domain, dev)
        lam = evals[mode]
        raw += normalization * _dispatch_qg_mode(
            _ka_unbounded_modal_energy, kernel, lam, energy_ws, total, dev)
    end
    return _normalize_energy(raw)
end

# Each vertical mode reads its own Ewald cache (the barotropic mode the Euler
# one), matching the CPU `_modal_energy_cache` and the device velocity path.
@inline function _ka_periodic_modal_energy(
        mode_kernel::Union{EulerKernel, QGKernel}, energy_ws, total, dev, domain,
        to_modal, mode, layer_circulation, area)
    k, d, cache = _energy_parameters(mode_kernel, domain, eltype(energy_ws.pv))
    fourier = _ka_periodic_energy_partials!(
        energy_ws.partial, energy_ws.ax, energy_ws.ay, energy_ws.bx, energy_ws.by,
        energy_ws.pv, total, k, d, cache, energy_ws.far, dev)
    raw = fourier + _reduce_energy_partials!(energy_ws, total)
    zero_energy = _periodic_modal_zero_energy(
        k, to_modal, mode, layer_circulation, area)
    return raw, zero_energy
end

function _ka_multilayer_energy_with_ws(
        states::NTuple{N},
        kernel::MultiLayerQGKernel{N}, domain::PeriodicDomain,
        dev::AbstractDevice,
        ws::_MultilayerEnergyWorkspace{T}) where {N,T}
    evals = kernel.eigenvalues
    to_modal = kernel.physical_to_modal
    area = T(4) * domain.Lx * domain.Ly
    layer_lengths, total = _pack_multilayer_energy_workspace!(ws, states, dev)
    total == 0 && return zero(T)
    raw = zero(T)
    zero_energy = zero(T)
    layer_circulation = ntuple(
        layer -> _energy_circulation(states[layer], dev, T), Val(N))
    for mode in 1:N
        weights, normalization = _modal_energy_weights(kernel, mode, T)
        energy_ws = _apply_multilayer_modal_pv!(ws, layer_lengths, weights, domain, dev)
        lam = evals[mode]
        raw_mode, mode_zero = _dispatch_qg_mode(
            _ka_periodic_modal_energy, kernel, lam, energy_ws, total, dev,
            domain, to_modal, mode, layer_circulation, area)
        raw += normalization * raw_mode
        zero_energy += mode_zero
    end
    return _normalize_energy(raw) + zero_energy
end
