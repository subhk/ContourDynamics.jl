# API Reference: Extensions

These entry points are exported by `ContourDynamics.jl`, but become usable only
after loading the corresponding optional package extension.

## Available Extensions

- `OrdinaryDiffEq` extension: `to_ode_problem`, plus the low-level
  `flatten_nodes` and `unflatten_nodes!` helpers used by the ODE bridge
- `RecordedArrays` extension: `recorded_diagnostics`
- `JLD2` extension: `save_snapshot`, `load_snapshot`, `jld2_recorder`,
  `load_simulation`, `load_problem`
- `Makie` extension: `record_evolution`

```@docs
flatten_nodes
unflatten_nodes!
to_ode_problem
record_evolution
recorded_diagnostics
save_snapshot
load_snapshot
jld2_recorder
load_simulation
load_problem
```

## OrdinaryDiffEq Bridge

`to_ode_problem(prob::ContourProblem, tspan; surgery_params=nothing, surgery_dt=nothing)`
wraps a single-layer contour problem as an OrdinaryDiffEq `ODEProblem`. When
`surgery_params` is provided, it returns a named tuple containing both the ODE
problem and the surgery callback. Every `solve` with that callback starts from
the contours held when the bridge was built, so the pair can be solved again.
For a [`Problem`](@ref) wrapper the bundled `SurgeryParams` are used by default,
applied every `n_surgery` steps of the bundled stepper, as in `evolve!`.
The callback measures each interval from the start of the solve. If a
scheduled time falls between two steps, surgery runs at the next accepted
step. A step that crosses several intervals triggers a single pass.
After the solve, `timestep!(prob)` resizes the bundled RK4 buffers to the
current node count before advancing the remeshed contours.

Independent integrators can share the surgery callback. Give each parallel
trajectory its own contour problem and workspace, for example by using
`deepcopy(result.ode_prob)` in the ensemble problem factory before solving.
On its first solve, each copy records its own contour layout, PV jumps and
corners. Re-solving the copy restores that topology and uses its initial
coordinate vector, even if the preceding surgery changed the node count.

The ODE bridge is CPU-only: it flattens contours to a CPU vector and mutates
`prob.contours` inside the RHS. Passing a `GPU()` problem throws an
`ArgumentError` instead of materializing device state implicitly.

`flatten_nodes` and `unflatten_nodes!` are also exported for advanced users who
need the contour-state packing used by the ODE bridge.

## Recorded Diagnostics

`recorded_diagnostics(prob; dt, nsteps, record_every=1)` creates RecordedArrays
recorders for energy, enstrophy, circulation, angular momentum, a shared clock,
and an `evolve!` callback. The clock uses at least Float64 precision, even for
Float32 fields. For a resumed run, include the starting `step_offset` in the
total `nsteps` supplied to the recorder.

## Snapshots and Checkpointing

`save_snapshot(filename, prob, step; dt=nothing, diagnostics=true)` writes a
single simulation snapshot to a JLD2 file. Steps must be nonnegative. A
supplied `dt` must be positive and finite, and the resulting timestamp must
be finite. Appending rejects a negative or nonfinite checkpoint time.

Replacing a saved step or starting over in an existing file uses a temporary
file in the same directory. If serialization fails, the old snapshots remain
available. Allow space for a second copy of the file during replacement.
New steps in a continued run are written directly.

For `GPU()` problems, this is an
explicit output boundary: contour geometry is copied back with
`materialize_contours(prob)` immediately before writing. Beta-plane snapshots
also store the complete frozen reference staircase separately from the live
contours, so the inversion can be reproduced after the live staircase evolves.

`load_snapshot(filename, step)` loads one stored snapshot as a named tuple.

`load_problem(filename, step; dev=CPU())` reconstructs a runnable single-layer
Euler, QG, SQG, or beta-plane QG problem. Passing `dev=GPU()` restores directly
to the CUDA-backed device state after `using CUDA`. Legacy beta-plane snapshots
written without frozen reference geometry remain readable with `load_snapshot`,
but cannot be reconstructed automatically.

`jld2_recorder(filename; save_every=nothing, save_dt=nothing, dt=nothing, diagnostics=true, append=false)`
creates an `evolve!` callback that periodically writes JLD2 snapshots.
By default, a new recorder clears prior snapshots at the first successful write. To
continue a file, pass `append=true` and set `step_offset` to the latest saved
step. When you pass the recorder directly, `evolve!` checks the starting
offset before advancing the contours or calling any callbacks, even with
`run_initial_callbacks=false`. An earlier offset raises an error and leaves
both the file and the contours intact. Direct calls and wrappers also check
the latest checkpoint before writing, but a wrapper can first run after the
contours have advanced. Use a
separate file for a branch from an older checkpoint. If the checkpoint
has a saved time, the recorder adds the elapsed steps times the new `dt`
to that time. For example, continuing from step 4 at time 0.4 with
`dt=0.01` puts step 5 at 0.41. If `dt` is omitted, new snapshots have no
timestamp and the boundary snapshot keeps its recorded time. You can add
`dt` to a wholly untimed file to start recording `step * dt`. If the latest
snapshot is untimed but an earlier one has a time, the recorder cannot
infer the elapsed time. Continue without `dt` or start a separate file.

`load_simulation(filename)` loads all snapshots from a JLD2 file, sorted by step.

## Makie Recording

`record_evolution` writes a simple animation by advancing the built-in time
steppers and capturing contour geometry with Makie. Load `Makie` before calling
it. Makie frames are explicit output boundaries and materialize GPU contours
only for drawing. A spanning front ends at its first point plus its wrap
vector, so the recording includes the last physical segment.
Callbacks run once at step zero before the initial frame, including when
`nsteps=0`. Frame skipping changes only which frames are drawn.
The recording reuses the same callback instances across frames, including
when the caller supplies a generator or a single-pass iterator.
