# Shared velocity helpers and dispatch policies.
#
# Sign convention: positive PV induces counterclockwise circulation.
# For a vortex patch with uniform vorticity q bounded by contour C,
# the velocity is obtained by converting the area integral of the
# Green's function to a contour integral via Green's theorem:
#
#   u(x) = -(q/(4π)) ∮_C log|x-x'|² dx'
#   v(x) = -(q/(4π)) ∮_C log|x-x'|² dy'
#
# i.e.  (u, v) = -(q/(4π)) ∮_C log|x-x'|²  ds'
#
# Straight Euler segments are integrated analytically; curved Euler segments use
# cubic interpolation with fixed Gauss-Legendre quadrature, with the logarithmic
# singularity removed analytically for targets on or close to the segment
# (numerics/velocity_segments.jl).

"""Minimum target count before CPU velocity loops use `Threads.@threads`."""
const _VELOCITY_THREADING_THRESHOLD = 128

@inline _should_thread_velocity(n::Integer) =
    Threads.nthreads() > 1 && n >= _VELOCITY_THREADING_THRESHOLD

# 5-point Gauss-Legendre nodes and weights on [-1,1].
# Precomputed for Float64 and Float32 to avoid repeated sqrt/division in
# the innermost velocity loop. Generic fallback for BigFloat etc.
let
    _n2_64 = sqrt((5.0 - 2.0 * sqrt(10.0/7.0)) / 9.0)
    _n3_64 = sqrt((5.0 + 2.0 * sqrt(10.0/7.0)) / 9.0)
    _w1_64 = 128.0 / 225.0
    _w2_64 = (322.0 + 13.0 * sqrt(70.0)) / 900.0
    _w3_64 = (322.0 - 13.0 * sqrt(70.0)) / 900.0
    global const _GL5_NODES_F64   = SVector{5,Float64}(-_n3_64, -_n2_64, 0.0, _n2_64, _n3_64)
    global const _GL5_WEIGHTS_F64 = SVector{5,Float64}(_w3_64, _w2_64, _w1_64, _w2_64, _w3_64)
    global const _GL5_NODES_F32   = SVector{5,Float32}(Float32.(_GL5_NODES_F64)...)
    global const _GL5_WEIGHTS_F32 = SVector{5,Float32}(Float32.(_GL5_WEIGHTS_F64)...)

    _n1_64 = sqrt(3.0/5.0)
    global const _GL3_NODES_F64   = SVector{3,Float64}(-_n1_64, 0.0, _n1_64)
    global const _GL3_WEIGHTS_F64 = SVector{3,Float64}(5.0/9.0, 8.0/9.0, 5.0/9.0)
    global const _GL3_NODES_F32   = SVector{3,Float32}(Float32.(_GL3_NODES_F64)...)
    global const _GL3_WEIGHTS_F32 = SVector{3,Float32}(Float32.(_GL3_WEIGHTS_F64)...)
end

@inline _gl5_nodes_weights(::Type{Float64}) = (_GL5_NODES_F64, _GL5_WEIGHTS_F64)

@inline _gl5_nodes_weights(::Type{Float32}) = (_GL5_NODES_F32, _GL5_WEIGHTS_F32)

@inline function _gl5_nodes_weights(::Type{T}) where {T<:AbstractFloat}
    # Generic construction keeps high-precision scalar types working while the
    # Float32/Float64 methods above avoid recomputing constants in hot loops.
    n2 = sqrt((T(5) - T(2) * sqrt(T(10)/T(7))) / T(9))
    n3 = sqrt((T(5) + T(2) * sqrt(T(10)/T(7))) / T(9))

    w1 = T(128) / T(225)
    w2 = (T(322) + T(13) * sqrt(T(70))) / T(900)
    w3 = (T(322) - T(13) * sqrt(T(70))) / T(900)
    
    nodes = SVector{5,T}(-n3, -n2, zero(T), n2, n3)
    weights = SVector{5,T}(w3, w2, w1, w2, w3)
    
    return (nodes, weights)
end

@inline _gl3_nodes_weights(::Type{Float64}) = (_GL3_NODES_F64, _GL3_WEIGHTS_F64)

@inline _gl3_nodes_weights(::Type{Float32}) = (_GL3_NODES_F32, _GL3_WEIGHTS_F32)

@inline function _gl3_nodes_weights(::Type{T}) where {T<:AbstractFloat}
    # 3-point quadrature is used by energy diagnostics where the integrand is
    # smoother after singular subtraction.
    n1 = sqrt(T(3)/T(5))
    nodes = SVector{3,T}(-n1, zero(T), n1)
    weights = SVector{3,T}(T(5)/T(9), T(8)/T(9), T(5)/T(9))
    return (nodes, weights)
end

function _prepare_curvature_buffers!(buffers::Vector{Vector{T}},
                                     contours::Vector{PVContour{T}}) where {T}
    while length(buffers) < length(contours)
        push!(buffers, T[])
    end
    resize!(buffers, length(contours))
    @inbounds for i in eachindex(contours)
        resize!(buffers[i], nnodes(contours[i]))
        _signed_node_curvatures!(buffers[i], contours[i])
    end
    return buffers
end

function _prepare_layer_curvature_buffers!(buffers::Vector{Vector{Vector{T}}},
                                           layers::NTuple{N, Vector{PVContour{T}}}) where {N, T}
    while length(buffers) < N
        push!(buffers, Vector{T}[])
    end
    resize!(buffers, N)
    @inbounds for i in 1:N
        _prepare_curvature_buffers!(buffers[i], layers[i])
    end
    return buffers
end

function _prepare_contour_offsets!(offsets::Vector{Int},
                                   contours::Vector{PVContour{T}}) where {T}
    resize!(offsets, length(contours) + 1)
    offsets[1] = 0
    @inbounds for ci in eachindex(contours)
        offsets[ci + 1] = offsets[ci] + nnodes(contours[ci])
    end
    return offsets
end

_max_layer_node_count(prob::MultiLayerContourProblem) =
    maximum(_layer_node_count, _host_contours(prob); init=0)

# A velocity depends only on the product of the two transforms. Use the
# physical depth weights for the uniform mode and put its normalization
# entirely in the projection. This preserves an exact zero weighted jump.
function _velocity_transforms(kernel::MultiLayerQGKernel{N,M,T}) where {N,M,T}
    W = _velocity_sum_type(T)
    h, _ = _scaled_depths(kernel.layer_thicknesses)
    inverse_depth = inv(sum(W, h))
    bt = argmin(abs.(kernel.eigenvalues))
    # The stored SMatrix fields omit their length parameter. Recover it
    # here to keep the small projections inferred and allocation-free.
    to_modal = kernel.physical_to_modal::SMatrix{N,N,T,N*N}
    to_physical = SMatrix{N,N,W,N*N}(kernel.modal_to_physical::SMatrix{N,N,T,N*N})
    for i in 1:N
        to_modal = Base.setindex(to_modal, h[i], bt, i)
        to_physical = Base.setindex(to_physical, inverse_depth, i, bt)
    end
    if N == 2
        # The other projector is I minus the uniform projector. Scale the
        # PV difference by a power of two so both modes share the same
        # normalization, even when their velocities nearly cancel.
        bc = 3 - bt
        scale = _depth_scale(minimum(kernel.layer_thicknesses))
        for i in 1:2
            w = i == 1 ? scale : -scale
            to_modal = Base.setindex(to_modal, w, bc, i)
            to_physical = Base.setindex(to_physical, inverse_depth * h[3-i] / w, i, bc)
        end
    end
    return to_physical, to_modal
end

@inline function _velocity_endpoints(c, j, x, domain)
    a = c.nodes[j]
    if domain isa PeriodicDomain && j == nnodes(c) && is_spanning(c)
        b = c.nodes[1]
        x = wrap_node(x, domain)
        ax, ay, bx, by = _nearest_periodic_segment_image_scalar(
            x[1], x[2], a[1], a[2], b[1], b[2], domain.Lx, domain.Ly, c.wrap)
        return SVector(ax, ay), SVector(bx, by)
    end
    return a, next_node(c, j)
end

# Individual panel contributions to a closed patch can be many orders of
# magnitude larger than the residual velocity. Use the same working type
# for point, node and device sums, retaining the problem's storage type.
@inline _velocity_sum_type(::Type{Float32}) = Float64
@inline _velocity_sum_type(::Type{T}) where {T} = T

# Rounding each unbounded panel integral before summation can erase the
# signal of a dipole or of a strongly softened SQG patch.
@inline function _segment_velocity_with_geometry(kernel::Union{EulerKernel,QGKernel{Float32},SQGKernel{Float32}},
                                                 domain::UnboundedDomain,
                                                 x::SVector{2,Float32}, a::SVector{2,Float32},
                                                 b::SVector{2,Float32}, κa::Float32,
                                                 κb::Float32, ewald)
    return curved_segment_velocity(_kernel_precision(kernel, Float64), domain, SVector{2,Float64}(x),
        SVector{2,Float64}(a), SVector{2,Float64}(b), Float64(κa), Float64(κb))
end

@inline function _segment_velocity_with_geometry(kernel::AbstractKernel,
                                                 domain::AbstractDomain,
                                                 x::SVector{2,T},
                                                 a::SVector{2,T},
                                                 b::SVector{2,T},
                                                 κa::T, κb::T,
                                                 ewald) where {T}
    ds = b - a
    ds_len = sqrt(ds[1]^2 + ds[2]^2)
    # Only a zero-length segment is degenerate; an absolute floor would drop
    # real segments of contours whose coordinates are small.
    iszero(ds_len) && return zero(SVector{2,T})
    _straight_panel(κa, κb) &&
        return segment_velocity(kernel, domain, x, a, b, ewald)
    return curved_segment_velocity(kernel, domain, x, a, b, κa, κb, ewald)
end

@inline function _shift_sqg_potential(k::SQGKernel, ::UnboundedDomain, x, c)
    is_spanning(c) && return false
    for a in c.nodes
        _sqg_near(x[1], x[2], a[1], a[2], k.δ) || return false
    end
    return true
end
@inline _shift_sqg_potential(kernel, domain, x, c) = false

@inline function _shifted_sqg_velocity(k::SQGKernel{T}, x, a, b, κa, κb) where {T}
    W = _velocity_sum_type(T)
    return SVector{2,W}(_shifted_sqg_contribution_scalar(
        W(x[1]), W(x[2]), W(a[1]), W(a[2]), W(b[1]), W(b[2]),
        one(W), W(κa), W(κb), W(k.δ), inv(W(2) * W(π))))
end

@inline _source_curvature(::Nothing, c, j) = _signed_node_curvature(c, j)
@inline _source_curvature(κ, c, j) = @inbounds κ[j]

# Sum the velocity at one target point `xi` from every source segment of every
# contour. Shared by the threaded and serial branches of _direct_velocity! so the
# inner loop lives in one place. @inline + concrete kernel/domain keep it
# allocation-free and fully specialized.
@inline function _accumulate_node_velocity(kernel, domain,
                                           contours::Vector{PVContour{T}},
                                           source_curvatures,
                                           ewald, xi::SVector{2,T}) where {T}
    W = _velocity_sum_type(T)
    v = zero(SVector{2,W})
    for (source_ci, c) in pairs(contours)
        nc = nnodes(c)
        nc < 2 && continue
        pv = c.pv
        κ = source_curvatures === nothing ? nothing : source_curvatures[source_ci]
        shifted = _shift_sqg_potential(kernel, domain, xi, c)
        @inbounds for j in 1:nc
            a, b = _velocity_endpoints(c, j, xi, domain)
            κa = _source_curvature(κ, c, j)
            κb = _source_curvature(κ, c, mod1(j + 1, nc))
            panel = shifted ? _shifted_sqg_velocity(kernel, xi, a, b, κa, κb) :
                _segment_velocity_with_geometry(kernel, domain, xi, a, b, κa, κb, ewald)
            v += pv * panel
        end
    end
    return SVector{2,T}(v)
end

# Shared threaded/serial driver for direct O(N²) single-layer velocity loops:
# evaluate `eval_node(xi)` at every contour node of `prob`, writing into `vel`.
# The beta-plane path reuses this driver with its own node evaluator, so the
# threading/index bookkeeping has exactly one home. `eval_node` must only
# capture read-only state so the closure stays an unboxed immutable and the
# serial path remains allocation-free.
function _direct_velocity_loop!(vel::Vector{SVector{2,T}}, prob, N::Int,
                                eval_node::F) where {T, F}
    contours = _host_contours(prob)
    # Thread over target nodes only once the workload is large enough to pay for it.
    if _should_thread_velocity(N)
        n_contours = length(contours)
        offsets = _prepare_contour_offsets!(prob.velocity_scratch.offsets, contours)
        Threads.@threads for i in 1:N
            ci = searchsortedlast(offsets, i - 1, 1, n_contours + 1, Base.Order.Forward)
            ci = clamp(ci, 1, n_contours)
            local_i = i - offsets[ci]
            (1 <= local_i <= nnodes(contours[ci])) || throw(BoundsError(contours[ci].nodes, local_i))
            vel[i] = eval_node(contours[ci].nodes[local_i])
        end
    else
        idx = 1
        for target_contour in contours
            @inbounds for local_i in 1:nnodes(target_contour)
                vel[idx] = eval_node(target_contour.nodes[local_i])
                idx += 1
            end
        end
    end

    return vel
end

"""
    _direct_velocity!(vel, prob::ContourProblem)

Direct O(N²) velocity computation at every contour node of `prob`, storing
results in `vel`. This is the brute-force reference implementation.
"""
function _direct_velocity!(vel::Vector{SVector{2,T}}, prob::ContourProblem) where {T}
    kernel = prob.kernel
    domain = prob.domain
    contours = _host_contours(prob)
    N = _validate_velocity_buffer!(vel, prob)

    # Pre-fetch Ewald cache once (returns `nothing` for unbounded domains)
    ewald = _prefetch_ewald(domain, kernel)
    source_curvatures = _prepare_curvature_buffers!(
        prob.velocity_scratch.contour_curvatures, contours)
    far = _prepare_far_field!(prob.velocity_scratch, kernel, domain, ewald)
    far === nothing ||
        _accumulate_structure_factor!(far, contours, source_curvatures, one(T))
    return _direct_velocity_split!(vel, prob, N, kernel, domain, contours,
                                   source_curvatures, _near_field_ewald(ewald, far), far)
end

# Function barrier: `far` is `nothing` or a far field, known only at run time.
function _direct_velocity_split!(vel::Vector{SVector{2,T}}, prob, N::Int, kernel, domain,
                                 contours, source_curvatures, near, far) where {T}
    return _direct_velocity_loop!(vel, prob, N,
        xi -> _accumulate_node_velocity(kernel, domain, contours,
                                        source_curvatures, near, xi) +
              _far_field_velocity(far, xi))
end

@inline function _validate_velocity_buffer!(vel::Vector{SVector{2,T}},
                                            prob::ContourProblem) where {T}
    # Public velocity! accepts oversized reusable buffers; only the prefix
    # containing current nodes is written (single- and multi-layer alike).
    N = total_nodes(prob)
    length(vel) >= N || throw(DimensionMismatch("vel length ($(length(vel))) must be >= total nodes ($N)"))
    return N
end

@inline function _validate_velocity_buffer!(vel::NTuple{N, Vector{SVector{2,T}}},
                                            prob::MultiLayerContourProblem{N,<:Any,<:Any,T}) where {N, T}
    for i in 1:N
        n_layer = sum(nnodes(c) for c in _host_contours(prob)[i]; init=0)
        length(vel[i]) >= n_layer || throw(DimensionMismatch("vel[$i] length ($(length(vel[i]))) must be >= layer $i nodes ($n_layer)"))
    end
    return total_nodes(prob)
end

@inline function _validate_multilayer_state_velocity_buffer!(
        vel::NTuple{N, <:Vector{<:SVector{2}}},
        states::NTuple{N, <:DeviceContourState}) where {N}
    for layer in 1:N
        required = _device_state_nnodes(states[layer])
        length(vel[layer]) >= required || throw(DimensionMismatch(
            "vel[$layer] length ($(length(vel[layer]))) must be >= layer $layer nodes ($required)"))
    end
    return vel
end

"""
    _small_velocity!(vel, prob::ContourProblem)

The CPU/GPU seam for single-layer velocity. This is the **only** place the device
is branched on: dispatch picks the method by the `CPU`/`GPU` type parameter of
`prob`, so every layer above (`velocity!`, [`_velocity_policy!`](@ref)) stays
device-agnostic.

- **CPU** — a single method for all kernels (Euler/QG/SQG, unbounded or periodic):
  the direct evaluator [`_direct_velocity!`](@ref), which reuses scratch buffers
  and is allocation-free.
- **GPU** — the KernelAbstractions path in `src/accel/ka/`.
"""
@inline _small_velocity!(vel::Vector{SVector{2,T}},
                         prob::ContourProblem{<:AbstractKernel, <:AbstractDomain, T, CPU}) where {T} =
    _direct_velocity!(vel, prob)

@inline _small_velocity!(vel::Vector{SVector{2,T}},
                         prob::ContourProblem{K, D, T, GPU}) where {K<:Union{EulerKernel,QGKernel,SQGKernel,BetaPlaneQGKernel}, D<:AbstractDomain, T} =
    _ka_velocity!(vel, prob, prob.dev)

"""
    _velocity_policy!(vel, prob::ContourProblem)

Validate-then-compute skeleton shared by the CPU and GPU `velocity!` methods.
Both public methods are one line because the common work — buffer validation
([`_validate_velocity_buffer!`](@ref)) followed by the device dispatch
([`_small_velocity!`](@ref)) — lives here once.
"""
function _velocity_policy!(vel::Vector{SVector{2,T}},
                           prob::ContourProblem{<:AbstractKernel, <:AbstractDomain, T}) where {T}
    _validate_velocity_buffer!(vel, prob)
    _small_velocity!(vel, prob)
    return vel
end

@inline _small_multilayer_velocity!(vel::NTuple{N, Vector{SVector{2,T}}},
                                    prob::MultiLayerContourProblem{N, <:Any, <:Any, T, CPU}) where {N, T} =
    _direct_velocity!(vel, prob)

function _multilayer_velocity_policy!(vel::NTuple{N, Vector{SVector{2,T}}},
                                      prob::MultiLayerContourProblem{N, <:Any, <:Any, T}) where {N, T}
    _validate_velocity_buffer!(vel, prob)
    _small_multilayer_velocity!(vel, prob)
    return vel
end

"""
    velocity!(vel, prob::ContourProblem)

Compute velocity at every contour node of `prob`, storing results in `vel`.

The dispatcher uses the direct reference evaluator on CPU and the
KernelAbstractions direct evaluator for supported GPU-tagged problems.
"""
function velocity!(vel::Vector{SVector{2,T}},
                   prob::ContourProblem{<:AbstractKernel, <:AbstractDomain, T, CPU}) where {T}
    return _velocity_policy!(vel, prob)
end

"""
    velocity(prob::ContourProblem, x::SVector{2,T})

Compute velocity at a single point `x` from all contours in `prob`.
"""
function velocity(prob::ContourProblem{<:AbstractKernel,<:AbstractDomain,T,CPU},
                  x::SVector{2,S}) where {T,S}
    # Keep point queries independent of the mutable bulk curvature scratch.
    ewald = _prefetch_ewald(prob.domain, prob.kernel)
    return _accumulate_node_velocity(prob.kernel, prob.domain, _host_contours(prob),
                                     nothing, ewald, SVector{2,T}(x))
end

function velocity(prob::ContourProblem{K,D,T,GPU},
                  x::SVector{2,S}) where {K,D,T,S}
    return _ka_velocity_at_state(_device_state(prob), prob.kernel,
                                 prob.domain, SVector{2,T}(x), prob.dev; workspace=execution_workspace(prob))
end

"""
    velocity(prob::MultiLayerContourProblem, x)

Compute the velocity induced at point `x` in each layer of a multi-layer
problem. Returns an `NTuple` with one velocity vector per target layer.
"""
function velocity(prob::MultiLayerContourProblem{N,<:Any,<:Any,T,CPU},
                  x::SVector{2,S}) where {N,T,S}
    # Single-point multilayer velocity is evaluated in vertical modes, then
    # projected back to physical layers. Each mode behaves like an Euler or QG
    # single-layer problem depending on its eigenvalue. Point queries keep
    # their curvatures and result in call-local storage (not the problem's
    # velocity scratch), so concurrent queries on one problem are safe.
    kernel = prob.kernel
    domain = prob.domain
    xT = SVector{2,T}(x)
    evals = kernel.eigenvalues
    layers = _host_contours(prob)
    to_physical, to_modal = _velocity_transforms(kernel)
    source_curvatures = ntuple(
        layer -> [_signed_node_curvatures(c) for c in layers[layer]], Val(N))

    W = _velocity_sum_type(T)
    vel = ntuple(_ -> zero(SVector{2,W}), Val(N))

    for mode in 1:N
        lam = evals[mode]
        # Resolve a concrete mode kernel via a function barrier so the inner
        # segment_velocity is fully specialised (no Union-typed dynamic
        # dispatch per segment). Each mode fetches its own cache: QG modes need
        # their Ld-specific correction coefficients, the Euler mode does not.
        v_mode = _dispatch_qg_mode(
            _accumulate_mode_node_velocity, kernel, lam, domain, layers,
            source_curvatures, to_modal, mode, xT)

        # A common scaling of H multiplies source and projection weights by
        # reciprocal factors. Only an exact zero can drop a contribution.
        vel = ntuple(Val(N)) do target_layer
            projection_weight = to_physical[target_layer, mode]
            iszero(projection_weight) ? vel[target_layer] :
                vel[target_layer] + projection_weight * v_mode
        end
    end

    return map(SVector{2,T}, vel)
end

function velocity(prob::MultiLayerContourProblem{N,K,D,T,GPU},
                  x::SVector{2,S}) where {N,K,D,T,S}
    return _ka_multilayer_velocity_at_states(_device_state(prob), prob.kernel,
                                             prob.domain, SVector{2,T}(x), prob.dev; workspace=execution_workspace(prob))
end

"""
    velocity(prob, points::AbstractVector{<:SVector{2}})

Batched point probe: evaluate the velocity induced by all contours of `prob` at
every target in `points`. For a `ContourProblem` the result is a
`Vector{SVector{2,T}}`; for a `MultiLayerContourProblem` it is a
`Vector{NTuple{N,SVector{2,T}}}` with one velocity per layer at each point.
Entries equal the single-point `velocity(prob, x)` for each `x in points`.

On a `GPU()` problem the contour segments are packed once and all targets are
evaluated in a single kernel launch (one work-item per point), instead of a
full pack-and-launch per point. On `CPU()` this maps the single-point probe.
"""
function velocity(prob::ContourProblem{<:AbstractKernel,<:AbstractDomain,T,CPU},
                  points::AbstractVector{SVector{2,S}}) where {T,S<:Real}
    out = Vector{SVector{2,T}}(undef, length(points))
    for (i, x) in enumerate(points)
        out[i] = velocity(prob, x)
    end
    return out
end

function velocity(prob::ContourProblem{K,D,T,GPU},
                  points::AbstractVector{SVector{2,S}}) where {K,D,T,S<:Real}
    targets = S === T ? points : SVector{2,T}.(to_cpu(points))
    return _ka_velocity_at_state(_device_state(prob), prob.kernel, prob.domain,
                                 targets, prob.dev; workspace=execution_workspace(prob))
end

function velocity(prob::MultiLayerContourProblem{N,<:Any,<:Any,T,CPU},
                  points::AbstractVector{SVector{2,S}}) where {N,T,S<:Real}
    out = Vector{NTuple{N,SVector{2,T}}}(undef, length(points))
    for (i, x) in enumerate(points)
        out[i] = velocity(prob, x)
    end
    return out
end

function velocity(prob::MultiLayerContourProblem{N,K,D,T,GPU},
                  points::AbstractVector{SVector{2,S}}) where {N,K,D,T,S<:Real}
    targets = S === T ? points : SVector{2,T}.(to_cpu(points))
    return _ka_multilayer_velocity_at_states(_device_state(prob), prob.kernel, prob.domain,
                                             targets, prob.dev; workspace=execution_workspace(prob))
end

# Sum the modal velocity at one target point `x` from every source layer/segment,
# weighted by the physical-to-modal transform. Shared by the threaded and serial
# branches of _multilayer_mode_velocity!. Concrete mode_kernel type K keeps
# segment_velocity fully specialized inside the loop.
@inline function _accumulate_mode_node_velocity(
        mode_kernel::K, domain, layers::NTuple{N, Vector{PVContour{T}}},
        source_curvatures, to_modal::AbstractMatrix{T}, mode::Int,
        x::SVector{2,T}) where {N,T,K}
    ewald = _prefetch_ewald(domain, mode_kernel)
    return _accumulate_mode_node_velocity_cached(
        mode_kernel, domain, layers, source_curvatures, ewald,
        to_modal, mode, x)
end

@inline function _accumulate_mode_node_velocity_cached(
        mode_kernel::K, domain, layers::NTuple{N, Vector{PVContour{T}}},
        source_curvatures, ewald, to_modal::AbstractMatrix{T}, mode::Int,
        x::SVector{2,T}) where {N,T,K}
    W = _velocity_sum_type(T)
    v_mode = zero(SVector{2,W})
    for source_layer in 1:N
        source_weight = W(to_modal[mode, source_layer])
        iszero(source_weight) && continue
        for (sci, sc) in pairs(layers[source_layer])
            nsc = nnodes(sc)
            nsc < 2 && continue
            κ = source_curvatures[source_layer][sci]
            jump = source_weight * sc.pv
            for sj in 1:nsc
                a, b = _velocity_endpoints(sc, sj, x, domain)
                v_mode += jump *
                    _segment_velocity_with_geometry(
                        mode_kernel, domain, x, a, b,
                        κ[sj], κ[mod1(sj + 1, nsc)], ewald)
            end
        end
    end
    return v_mode
end

# Function barrier: the concrete kernel type is resolved here so that
# segment_velocity is fully specialised inside the @threads loop.
function _multilayer_mode_velocity!(mode_kernel::K,
                                    vel::NTuple{N, Vector{SVector{2,W}}},
                                    prob::MultiLayerContourProblem{N},
                                    mode::Int,
                                    target_nodes::Vector{SVector{2,T}},
                                    source_curvatures,
                                    to_physical::AbstractMatrix{W},
                                    to_modal::AbstractMatrix{T}) where {N, T, W, K}
    domain = prob.domain
    ewald = _prefetch_ewald(domain, mode_kernel)
    far = _prepare_far_field!(prob.velocity_scratch, mode_kernel, domain, ewald)
    if far !== nothing
        for source_layer in 1:N
            source_weight = to_modal[mode, source_layer]
            iszero(source_weight) && continue
            _accumulate_structure_factor!(far, _host_contours(prob)[source_layer],
                                          source_curvatures[source_layer], source_weight)
        end
    end
    _multilayer_mode_velocity_split!(mode_kernel, vel, prob, mode, target_nodes,
                                     source_curvatures, to_physical, to_modal,
                                     _near_field_ewald(ewald, far), far)
end

# Function barrier for the modal pair loop once the far field is known.
function _multilayer_mode_velocity_split!(mode_kernel::K,
                                          vel::NTuple{N, Vector{SVector{2,W}}},
                                          prob::MultiLayerContourProblem{N},
                                          mode::Int,
                                          target_nodes::Vector{SVector{2,T}},
                                          source_curvatures,
                                          to_physical::AbstractMatrix{W},
                                          to_modal::AbstractMatrix{T},
                                          ewald, far) where {N, T, W, K}
    domain = prob.domain
    for target_layer in 1:N
        target_contours = _host_contours(prob)[target_layer]
        projection_weight = to_physical[target_layer, mode]
        iszero(projection_weight) && continue

        n_target = sum(nnodes(tc) for tc in target_contours; init=0)
        n_target == 0 && continue

        # Flatten target nodes for this layer once so threaded and serial loops
        # share the same indexing and write to disjoint output entries.
        idx = 0
        for tc in target_contours
            for ti in 1:nnodes(tc)
                idx += 1
                target_nodes[idx] = tc.nodes[ti]
            end
        end

        output = vel[target_layer]
        if _should_thread_velocity(n_target)
            @inbounds Threads.@threads for ti in 1:n_target
                v_mode = _accumulate_mode_node_velocity_cached(
                    mode_kernel, domain, _host_contours(prob), source_curvatures, ewald,
                    to_modal, mode, target_nodes[ti]) +
                    _far_field_velocity(far, target_nodes[ti])
                output[ti] += projection_weight * v_mode
            end
        else
            @inbounds for ti in 1:n_target
                v_mode = _accumulate_mode_node_velocity_cached(
                    mode_kernel, domain, _host_contours(prob), source_curvatures, ewald,
                    to_modal, mode, target_nodes[ti]) +
                    _far_field_velocity(far, target_nodes[ti])
                output[ti] += projection_weight * v_mode
            end
        end
    end
end

# Round once after summing all modes. Reuse one wide output per layer on
# Float32 problems. Other precisions can accumulate in the caller's buffer.
_modal_output(scratch, vel, layers) = vel
function _modal_output(scratch::_VelocityScratch{Float32}, vel::NTuple{N}, layers) where {N}
    buffers = scratch.wide_layer_velocity
    while length(buffers) < N
        push!(buffers, SVector{2,Float64}[])
    end
    return ntuple(i -> resize!(buffers[i], _layer_node_count(layers[i])), Val(N))
end

"""
    _direct_velocity!(vel, prob::MultiLayerContourProblem)

Direct O(N^2) velocity computation at every contour node across all layers of
`prob`, storing results in `vel`. Uses modal decomposition with direct summation.
"""
function _direct_velocity!(vel::NTuple{N, Vector{SVector{2,T}}},
                           prob::MultiLayerContourProblem{N,<:Any,<:Any,T}) where {N, T}
    kernel = prob.kernel
    scratch = prob.velocity_scratch
    output = _modal_output(scratch, vel, _host_contours(prob))

    # As for single-layer problems, an oversized reusable buffer keeps its
    # entries beyond the current node count: only the node prefix is zeroed
    # (the modal sums accumulate into it) and written.
    for i in 1:N
        n_layer = sum(nnodes(c) for c in _host_contours(prob)[i]; init=0)
        length(vel[i]) >= n_layer || throw(DimensionMismatch("vel[$i] length ($(length(vel[i]))) must be >= layer $i nodes ($n_layer)"))
        @inbounds for k in 1:n_layer
            output[i][k] = zero(eltype(output[i]))
        end
    end

    evals = kernel.eigenvalues

    to_physical, to_modal = _velocity_transforms(kernel)
    max_nodes = _max_layer_node_count(prob)
    target_nodes = resize!(scratch.target_nodes, max_nodes)

    source_curvatures = _prepare_layer_curvature_buffers!(
        scratch.layer_curvatures, _host_contours(prob))
    for mode in 1:N
        lam = evals[mode]

        _dispatch_qg_mode(
            _multilayer_mode_velocity!, kernel, lam, output, prob, mode,
            target_nodes, source_curvatures, to_physical, to_modal)
    end

    if output !== vel
        for i in 1:N
            copyto!(vel[i], output[i])
        end
    end
    return vel
end


"""
    velocity!(vel, prob::MultiLayerContourProblem)

Compute velocity at all nodes across all layers using modal decomposition.

The dispatcher uses direct modal decomposition on CPU and the direct
KernelAbstractions modal path for supported GPU-tagged problems.
"""
function velocity!(vel::NTuple{N, Vector{SVector{2,T}}},
                   prob::MultiLayerContourProblem{N, <:Any, <:Any, T, CPU}) where {N, T}
    return _multilayer_velocity_policy!(vel, prob)
end

# GPU host-output dispatch — velocity is computed in SoA layout via
# KernelAbstractions from the device-resident contour state, then copied into
# the explicitly requested CPU output buffer.
function velocity!(vel::Vector{SVector{2,T}},
                   prob::ContourProblem{K, D, T, GPU}) where {T, K<:Union{EulerKernel,QGKernel,SQGKernel,BetaPlaneQGKernel{T}}, D<:Union{UnboundedDomain, PeriodicDomain{T}}}
    return _velocity_policy!(vel, prob)
end

function velocity!(vel::AbstractVector{SVector{2,T}},
                   prob::ContourProblem{K, D, T, GPU}) where {T, K<:Union{EulerKernel,QGKernel,SQGKernel,BetaPlaneQGKernel{T}}, D<:Union{UnboundedDomain, PeriodicDomain{T}}}
    return _ka_velocity!(vel, prob, prob.dev)
end

# GPU host-output adapter for multi-layer problems.
function velocity!(vel::NTuple{N, Vector{SVector{2,T}}},
                   prob::MultiLayerContourProblem{N, <:Any, <:Any, T, GPU}) where {N, T}
    _validate_multilayer_state_velocity_buffer!(vel, _device_state(prob))
    return _ka_multilayer_velocity_to_host!(vel, _device_state(prob), prob.kernel,
                                            prob.domain, prob.dev; workspace=execution_workspace(prob))
end
