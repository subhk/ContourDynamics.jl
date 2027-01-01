# OrdinaryDiffEq integration extension.
#
# ContourDynamics stores nodes inside contour structs, while OrdinaryDiffEq
# expects a flat mutable state vector. This extension provides the reversible
# flatten/unflatten bridge and a mutation-aware RHS wrapper.
module ContourDynamicsDiffEqExt

using ContourDynamics
using OrdinaryDiffEq
using StaticArrays

const _GPU_ODE_MSG = "OrdinaryDiffEq integration uses a CPU vector state and mutates live CPU contours. Construct the problem with dev=CPU(), or use ContourDynamics timesteppers for GPU() problems."

"""
    flatten_nodes(prob::ContourProblem)

Flatten contour node coordinates into OrdinaryDiffEq state order:
`[x1, y1, x2, y2, ...]` following the current contour ordering.
"""
ContourDynamics.flatten_nodes(::ContourProblem{<:Any,<:Any,<:Any,GPU}) =
    throw(ArgumentError(_GPU_ODE_MSG))

function ContourDynamics.flatten_nodes(prob::ContourProblem{K,D,T}) where {K,D,T}
    # State layout is [x1, y1, x2, y2, ...] in contour order. The same ordering
    # is used by `unflatten_nodes!`, so callbacks can resize state after surgery.
    N = total_nodes(prob)
    u = Vector{T}(undef, 2N)
    idx = 1
    for c in ContourDynamics._host_contours(prob)
        for node in c.nodes
            u[idx] = node[1]
            u[idx+1] = node[2]
            idx += 2
        end
    end
    return u
end

"""
    unflatten_nodes!(prob::ContourProblem, u)

Update contour nodes in place from a flat OrdinaryDiffEq state vector using the
ordering produced by [`flatten_nodes`](@ref).
"""
ContourDynamics.unflatten_nodes!(::ContourProblem{<:Any,<:Any,<:Any,GPU},
                                 ::AbstractVector) = throw(ArgumentError(_GPU_ODE_MSG))

function ContourDynamics.unflatten_nodes!(prob::ContourProblem{K,D,Tc}, u::AbstractVector) where {K,D,Tc}
    # Convert back to the contour element type; solvers may pass views or arrays
    # whose element type differs from the problem's coordinate type. A length
    # mismatch means the state belongs to a different contour topology (for
    # example one from before a surgery pass), so it is never silently truncated.
    expected = 2 * total_nodes(prob)
    length(u) == expected || throw(DimensionMismatch(
        "u length ($(length(u))) must equal 2 * total_nodes ($(expected)); " *
        "the state does not match the problem's current contours"))
    idx = 1
    for c in ContourDynamics._host_contours(prob)
        for i in 1:nnodes(c)
            c.nodes[i] = SVector{2,Tc}(Tc(u[idx]), Tc(u[idx+1]))
            idx += 2
        end
    end
end

# A remade ODE can share its RHS with other trajectories. Keep scratch
# alongside the live geometry in the trajectory's own workspace.
function _ode_rhs!(du, u, p::ContourProblem{K,D,T}, t) where {K,D,T}
    ContourDynamics.unflatten_nodes!(p, u)
    n = total_nodes(p)
    length(du) == 2 * n || throw(DimensionMismatch(
        "du length ($(length(du))) does not match $n nodes (need $(2*n))"))
    buffers = ContourDynamics.execution_workspace(p).buffers
    vel = get!(() -> Vector{SVector{2,T}}(undef, n), buffers,
               (:ode_velocity, T, CPU))::Vector{SVector{2,T}}
    resize!(vel, n)
    velocity!(vel, p)
    for i in 1:n
        du[2i - 1] = vel[i][1]
        du[2i] = vel[i][2]
    end
    return nothing
end

mutable struct _SurgeryClock{T,I}
    start::T
    grid_start::T
    grid_iter::Int
    step_size::T
    last_interval::I
end

# Warn (once) if the integrator uses adaptive stepping. The mutation-based RHS is
# unsafe with step rejection: a rejected trial step's mutations to CPU contours
# survive into the next attempt. Checked at solver initialization so the warning
# fires even when no surgery callback is attached.
function _warn_if_adaptive(integrator)
    opts = integrator.opts
    if hasfield(typeof(opts), :adaptive) && opts.adaptive
        @warn "to_ode_problem: adaptive solver detected — unsafe with the mutation-based RHS. Use adaptive=false or a fixed-step solver." maxlog=1
    end
    return nothing
end

# Callback `initialize` hook: warn on adaptive stepping, then restore the
# unmodified-state reset that the default initializer performs. A custom
# `initialize` replaces that default, and omitting the reset leaves the
# integrator's modified flag set at t0 — forcing a spurious save of a duplicate
# initial point into the solution.
_guard_initialize(c, u, t, integrator) =
    (_warn_if_adaptive(integrator); OrdinaryDiffEq.SciMLBase.u_modified!(integrator, false))

# Callback `finalize` hook: the RHS leaves the contours at whatever state its
# last evaluation saw, which equals the solution only for FSAL solvers. Write
# the accepted final state back so `prob` matches `sol.u[end]` for every solver.
function _sync_final_state(c, u, t, integrator)
    p = integrator.p
    p isa ContourProblem && length(u) == 2 * total_nodes(p) &&
        ContourDynamics.unflatten_nodes!(p, u)
    return nothing
end

# A callback that never triggers an effect; it exists only to run the
# adaptive-solver guard at initialization for the no-surgery code path.
_adaptive_guard_callback() = DiscreteCallback(
    (u, t, integrator) -> false,
    integrator -> nothing;
    initialize = _guard_initialize,
    finalize = _sync_final_state,
    save_positions = (false, false))

"""
    to_ode_problem(prob::ContourProblem, tspan; surgery_params=nothing, surgery_dt=nothing)

Wrap a `ContourProblem` as an `ODEProblem` for use with OrdinaryDiffEq solvers.

Returns an `ODEProblem` when no surgery is requested.  When `surgery_params` is
provided, returns a `NamedTuple` `(ode_prob, callback)` — pass the callback to
`solve`:

```julia
result = to_ode_problem(prob, tspan; surgery_params=sp)
sol = solve(result.ode_prob, Tsit5(); dt=0.01, adaptive=false, callback=result.callback)
```

The surgery interval is determined by:
- `surgery_dt`: explicit time interval between surgery passes.
- If `surgery_dt` is not given, defaults to `surgery_params.n_surgery * dt` where
  `dt = (tspan[2] - tspan[1]) / 1000`. For fixed-step solvers, prefer setting
  `surgery_dt` explicitly to match your step size.

!!! warning "Solver compatibility"
    This bridge is CPU-only because the RHS mutates live CPU contours
    in-place on every evaluation.  It is **only safe** with fixed-step,
    non-adaptive integration (e.g. `Tsit5()` with `adaptive=false`).  With
    adaptivity enabled, solvers evaluate the RHS at multiple trial points with
    step rejection, causing rejected-step state to overwrite accepted-step
    state.  Always pass `adaptive=false`.

For parallel ensembles, give each trajectory an independent contour problem
and workspace, for example by copying the ODE problem before any solve.
Trajectories can share the callback. Each integrator has its own schedule.
An independent copy retains its own initial topology from its first solve.

With surgery, each `solve` starts from the contours `prob` held when
`to_ode_problem` was called: the callback restores them, and resets the surgery
schedule, at initialization. Surgery during a solve still changes `prob` in
place. The final accepted state is written back when the solve finishes,
including when the solver is configured to omit the last state from `sol.u`.

!!! warning "Dense output"
    Do not evaluate the solution between saved points (`sol(t)`) with solvers
    that use lazy interpolants (e.g. the `Vern` family): they re-call the RHS,
    which writes an old state into the live `prob`, and after a surgery pass has
    changed the node count this throws a `DimensionMismatch`. Use the saved
    states `sol.u` (optionally with `saveat`) instead.
"""
function ContourDynamics.to_ode_problem(prob::ContourProblem, tspan;
                                         surgery_params::Union{Nothing,SurgeryParams}=nothing,
                                         surgery_dt::Union{Nothing,Real}=nothing)
    u0 = ContourDynamics.flatten_nodes(prob)

    if surgery_params === nothing
        # Embed the adaptive-solver guard so `solve(ode_prob, Tsit5())` still
        # warns even though no surgery callback is supplied.
        return ODEProblem(_ode_rhs!, u0, tspan, prob; callback=_adaptive_guard_callback())
    end

    t_start, t_stop = tspan[1], tspan[2]
    (isfinite(t_start) && isfinite(t_stop) && t_stop > t_start) ||
        throw(ArgumentError(
            "surgery callbacks require a finite, forward tspan; got $tspan"))

    # Determine surgery time interval
    dt_surgery = if surgery_dt !== nothing
        surgery_dt
    else
        # Fallback: estimate from tspan. It is unrelated to the solver's step,
        # so say what was chosen instead of silently picking a cadence.
        fallback = (tspan[2] - tspan[1]) / 1000 * surgery_params.n_surgery
        @warn "to_ode_problem: surgery_dt not given; defaulting to n_surgery * (tspan length)/1000 = $fallback, which is unrelated to the solver step. Pass surgery_dt = n_surgery * dt to match evolve!."
        fallback
    end
    (isfinite(dt_surgery) && dt_surgery > zero(dt_surgery)) ||
        throw(ArgumentError(
            "surgery_dt must be finite and positive; got $dt_surgery"))
    t_start + dt_surgery > t_start || throw(ArgumentError(
        "surgery_dt=$dt_surgery is too small to advance time from t=$(t_start)"))

    # Each trajectory may have its own PV values, corners and contour layout.
    # Keep the topology matching its u0 for re-solves. Weak storage keys let
    # completed ensemble trajectories be collected while the callback lives.
    initial = WeakKeyDict{Any,typeof(ContourDynamics._host_contours(prob))}()
    initial[ContourDynamics._active_storage(prob)] = snapshot_contours(prob)

    # Count elapsed intervals from the start of each solve. Adding the interval
    # repeatedly can put even the final surgery past the end of the solve.
    # A callback may be shared across interleaved and threaded solves. The
    # synchronized weak dictionary also releases abandoned integrators that
    # never reach finalize. Only the owning integrator mutates its clock.
    # The solver can promote the original tspan. Each shared callback may
    # see several time types, and its grid must keep the accepted precision.
    clocks = WeakKeyDict{Any,_SurgeryClock}()
    interval_eps = eps(one(float(dt_surgery)))
    # Specialize the arithmetic on the actual grid type after lookup.
    function surgery_due!(clock, t, integrator)
        # Count uniform steps from the last grid change. Near a tstop the
        # solver can snap the accepted time to the stop while keeping dt.
        if t != integrator.tprev + integrator.dt
            clock.grid_start = t
            clock.grid_iter = integrator.iter
            clock.step_size = integrator.dt
        elseif integrator.dt != clock.step_size
            clock.grid_start = integrator.tprev
            clock.grid_iter = integrator.iter - 1
            clock.step_size = integrator.dt
        end
        elapsed = integrator.opts.adaptive ? t - clock.start :
            (clock.grid_start - clock.start) + (integrator.iter - clock.grid_iter) * clock.step_size
        intervals = elapsed / dt_surgery
        # The solver clock and surgery interval may have different precisions.
        # A Float32 interval still carries Float32 rounding on a Float64 clock.
        # On a uniform grid the step count is independent of the absolute
        # clock. After a tstop the new grid origin is a rounded timestamp.
        # Allow its half-ulp error once, without scaling it by the step count.
        tol = 2 * max(interval_eps * intervals, eps(intervals))
        if integrator.opts.adaptive || clock.grid_iter > 0
            anchor = integrator.opts.adaptive ? t : clock.grid_start
            tol += (eps(anchor) / 2) / dt_surgery
        end
        step_fraction = abs(integrator.dt / dt_surgery)
        due = floor(intervals + min(tol, min(one(intervals), step_fraction) / 4))
        due > clock.last_interval || return false
        clock.last_interval = due
        return true
    end
    condition(u, t, integrator) = surgery_due!(clocks[integrator], t, integrator)

    function affect!(integrator)
        ContourDynamics.unflatten_nodes!(integrator.p, integrator.u)
        surgery!(integrator.p, surgery_params)
        new_u = ContourDynamics.flatten_nodes(integrator.p)
        if length(new_u) != length(integrator.u)
            resize!(integrator, length(new_u))
        end
        copyto!(integrator.u, new_u)  # overwrites all elements; no zero-fill needed
    end
    # Every solve (re-solves and ensemble trajectories included) must start
    # from the topology `u0` was flattened from and from a fresh surgery
    # schedule; a previous solve's surgery changed both.
    function initialize(c, u, t, integrator)
        p = integrator.p
        saved = get!(initial, ContourDynamics._active_storage(p)) do
            snapshot_contours(p)
        end
        n = ContourDynamics._layer_node_count(saved)
        length(u) == 2 * n || throw(DimensionMismatch(
            "initial state length $(length(u)) does not match the $n " *
            "nodes of the problem; build a new ODE problem with to_ode_problem"))
        contours = ContourDynamics._host_contours(p)
        empty!(contours)
        append!(contours, deepcopy(saved))
        ContourDynamics.unflatten_nodes!(p, u)
        start, dt = promote(float(t), float(integrator.dt))
        clocks[integrator] = _SurgeryClock(start, start, 0, zero(dt), zero(start + float(dt_surgery)))
        # Guard adaptivity (fires regardless of whether/when the surgery
        # condition triggers); `_guard_initialize` also preserves the default
        # `u_modified!(false)` so the initial point is not double-saved.
        return _guard_initialize(c, u, t, integrator)
    end
    function finish(c, u, t, integrator)
        delete!(clocks, integrator)
        return _sync_final_state(c, u, t, integrator)
    end
    cb = DiscreteCallback(condition, affect!; initialize, finalize=finish)

    return (ode_prob=ODEProblem(_ode_rhs!, u0, tspan, prob), callback=cb)
end

function ContourDynamics.to_ode_problem(::ContourProblem{<:Any,<:Any,<:Any,GPU},
                                         args...; kwargs...)
    throw(ArgumentError(_GPU_ODE_MSG))
end

"""
    to_ode_problem(prob::Problem, tspan; surgery_params=prob.surgery_params, surgery_dt=nothing)

Wrap the contour problem of a [`Problem`](@ref). Like `evolve!(prob)`, it uses
the bundled `SurgeryParams` (pass `surgery_params=nothing` to integrate without
surgery), and by default schedules surgery every `n_surgery` steps of the
bundled stepper, `surgery_dt = n_surgery * prob.stepper.dt`.
"""
function ContourDynamics.to_ode_problem(prob::ContourDynamics.Problem, tspan;
                                         surgery_params::Union{Nothing,SurgeryParams}=prob.surgery_params,
                                         surgery_dt::Union{Nothing,Real}=nothing)
    if surgery_params !== nothing && surgery_dt === nothing &&
       hasproperty(prob.stepper, :dt)
        surgery_dt = surgery_params.n_surgery * prob.stepper.dt
    end
    return ContourDynamics.to_ode_problem(prob.contour_problem, tspan;
                                          surgery_params=surgery_params,
                                          surgery_dt=surgery_dt)
end

# Informative errors for unsupported multi-layer problems
const _MULTILAYER_MSG = "MultiLayerContourProblem is not yet supported by the OrdinaryDiffEq extension. Use evolve!() with the built-in time steppers instead."

ContourDynamics.flatten_nodes(::MultiLayerContourProblem) =
    throw(ArgumentError(_MULTILAYER_MSG))

ContourDynamics.unflatten_nodes!(::MultiLayerContourProblem, ::AbstractVector) =
    throw(ArgumentError(_MULTILAYER_MSG))

ContourDynamics.to_ode_problem(::MultiLayerContourProblem, args...; kwargs...) =
    throw(ArgumentError(_MULTILAYER_MSG))

end # module
