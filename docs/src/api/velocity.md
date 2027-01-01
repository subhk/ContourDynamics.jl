# API Reference: Velocity & Acceleration

## Velocity Computation

```@docs
velocity!
velocity
segment_velocity
```

Float32 problems return Float32 velocities. Unbounded Euler, QG and SQG
panels and the accumulation of modal velocities use Float64 intermediates
to resolve small differences between opposing contributions. Periodic
Ewald caches are keyed by the exact domain dimensions and kernel parameters.

## Accelerator Status

Current large-problem behavior is:

- single-layer CPU: direct reference evaluation
- periodic single-layer CPU: direct reference evaluation with Ewald corrections
- multi-layer CPU: direct modal decomposition
- beta-plane QG: direct CPU evaluation with analytic beta-plane correction
- GPU velocity: direct KernelAbstractions evaluation for single-layer Euler, QG, and SQG on unbounded or periodic domains, periodic beta-plane QG, and multi-layer QG through modal single-layer KA calls

The production velocity path is intentionally direct at the moment. This keeps
the contour surgery and curved-segment geometry coupled to one reference
implementation instead of maintaining a separate approximate accelerator.
Curved-segment geometry is used for the single-layer Euler, QG, and SQG kernels
on both unbounded and periodic domains; exactly straight segments still use the
analytic straight-segment formulas.

For `Float32` problems, the solver accumulates Euler velocities and
periodic Fourier structure factors in `Float64`. It also evaluates the
unbounded Euler panel integral in `Float64`. This preserves the weak
residual flow of distant dipoles and nearly cancelling layers. The stored
coordinates and returned velocities retain the problem's precision.

Multi-layer `GPU()` problems keep their authoritative state on the device.
Modal velocity, RK4 timestepping, periodic wrapping, and diagnostics
read the per-layer `DeviceContourState` directly. Unbounded surgery also runs on
that state. Periodic surgery uses the same device pipeline with minimum-image
pair detection and cross-seam topology translations.

`BetaPlaneQGKernel` also has a device path. The frozen reference staircase is
packed once, with negated PV, into the tail of a cached segment buffer, so a
single periodic-QG kernel launch over the concatenated segments yields
`current − reference`; the analytic sawtooth zonal jet is then added per target.
For a GPU problem, the single-point `velocity(prob, x)` probe uploads one target,
runs the applicable KA segment kernels against authoritative device state, and
copies back only the returned velocity scalars. Multi-layer probes perform the
modal projection on-device.

To probe many points, pass them as a vector: `velocity(prob, points)` with
`points::AbstractVector{<:SVector{2}}` packs the segments once and evaluates
every target in a single launch (one work-item per point), returning a
`Vector{SVector{2,T}}` (single-layer) or `Vector{NTuple{N,SVector{2,T}}}`
(multi-layer). This is the right call for sampling a velocity field on a grid or
along a set of tracers; the single-point probe is its one-element case. On CPU
problems the batched form simply maps the single-point probe.
