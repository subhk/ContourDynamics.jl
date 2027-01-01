# API Reference: Diagnostics

`energy(prob)` is available for single-layer Euler, QG, and SQG problems on
unbounded and periodic domains, and for multi-layer QG problems.

Like `circulation`, `energy` sums over closed contours only: spanning contours
are skipped. On a problem with a [`beta_staircase`](@ref) background it
therefore omits the staircase self-energy and the vortex–staircase interaction
and is not a conserved quantity.

For each closed contour ``i``, let ``A_i`` be its signed area and ``q_i`` its
stored PV jump. The scalar diagnostics use

```math
\Gamma=\sum_i q_iA_i,
\qquad
Z=\frac12\sum_i q_i^2A_i,
\qquad
I=\sum_i q_i\int_{A_i}|\mathbf{x}|^2\,dA.
```

Here ``\Gamma`` is circulation, ``Z`` is the package's contour-wise enstrophy,
``I`` is angular momentum, ``\mathbf{x}=(x,y)`` is position relative to the
origin, and ``dA`` is an area element inside contour ``i``. Counterclockwise
boundaries have positive ``A_i`` and clockwise inner boundaries have negative
``A_i``. Spanning contours are excluded because they do not enclose a finite
area. For arbitrary nested multi-jump contours, `enstrophy` omits cross-terms
from squaring the reconstructed piecewise PV field; see its docstring below.
Multi-layer problems sum ``\Gamma`` and ``Z`` over layers and weight each
layer's ``I`` by its thickness ``H_l``: layers exchange angular momentum through
the coupling, and only ``\sum_l H_l I_l`` is conserved.

`energy` evaluates the kernel- and domain-specific symmetric double contour
integral. Its normalization, Green's function, and regularization therefore
follow the selected Euler, QG, SQG, or multi-layer kernel rather than a single
universal scalar formula. See [Contour Dynamics](../theory/contour_dynamics.md)
and the [notation glossary](../theory/notation.md).

Both CPU and GPU energy paths join the stored nodes with **straight segments**.
The solver visits each unordered segment pair once. Well-separated pairs
use three- or five-point Gauss–Legendre rules along each edge. For nearby
Euler and SQG panels the solver integrates the free-space potential using
endpoint formulas. Shared endpoints cancel when a straight edge is split,
even if the opposite edge has a different mesh. For nearly parallel edges
the calculation integrates the change due to their small angle separately.
Strongly softened periodic SQG uses exact Fourier integrals along the
straight segments. Velocity evaluation generally uses cubic Dritschel
arcs. When assessing conservation of the
polygonal energy, check convergence with node resolution, timestep and periodic
truncation. Account for changes introduced by remeshing and reconnection.

For two widely separated Euler patches in free space, the boundary potential
grows as the separation squared times its logarithm. The constant and linear
terms about the separation of the first vertices integrate to zero around
the two closed boundaries. The solver removes these terms before summation
so that the smaller interaction energy retains its significant digits.

For single-layer QG, with ``\kappa=1/L_d`` and
``q=(\nabla^2-\kappa^2)\psi``, the reported positive Hamiltonian is

```math
H=-\frac12\int q\psi\,dA.
```

When a segment is long compared with ``L_d``, the QG potential changes sharply
near coincident points. For a segment of length ``d`` paired with itself, the
average of the free-space potential reduces to
``2\int_0^1(1-t)\Phi(dt)\,dt``. The solver concentrates quadrature points near
the closest approach. For parallel segments, the solver
evaluates the integral at the four endpoint differences. This lets the
contributions from shared endpoints cancel when one edge is subdivided.
For two oblique segments, the separation vectors fill a parallelogram.
The divergence theorem converts the integral over this region to four
edge integrals. The method integrates the tail analytically and concentrates
quadrature points near the origin.

Periodic energy calculations reduce segment origins by whole periods before
adding local offsets, preserving the unwrapped edge vectors. The Ewald
calculation divides long segments into panels no longer than one eighth of
the shorter period. This keeps each pair close to a single image for the
free-space correction. The smooth real-space and Fourier
terms use matching three- or five-point rules on the same panels. These
subdivisions are local to the diagnostic and leave the stored mesh unchanged.

Refinement adds work for coarse meshes. For very thin patches, opposing
edges can contribute much more than the net energy. For `Float32` simulations,
the energy calculation uses `Float64` working buffers for thin polygons,
extreme patch sizes or PV jumps, multiple active patches and multi-layer QG.
It returns a `Float32` result. Matching boundaries combine their signed
modal jumps before integration, accounting for reversed traversal, different
starting vertices and straight-edge subdivisions. Periodic copies must
differ by one common lattice translation. Check convergence under subdivision when
cancellation is severe, especially if a patch width is close to the coordinate
spacing.

On a periodic domain of area ``A``, this includes the spatially constant
Helmholtz mode ``\Gamma^2/(2A\kappa^2)``. Multi-layer QG energy applies the
same formula independently to each orthonormal vertical mode, omitting only
the non-invertible constant barotropic Euler mode.

For SQG, the unregularized lower-boundary convention is
``\theta=-(-\nabla^2)^{1/2}\psi``. The implementation uses a softened kernel
with ``\delta>0``, giving a regularized streamfunction ``\psi_\delta`` whose
nonzero Fourier modes satisfy

```math
\widehat{\psi_\delta}(\mathbf{k})
=-\frac{e^{-\delta|\mathbf{k}|}}{|\mathbf{k}|}\widehat\theta(\mathbf{k}),
\qquad \mathbf{k}\ne0.
```

Thus finite ``\delta`` changes the inversion as described in
[Contour Dynamics](../theory/contour_dynamics.md). In unbounded space, the
regularized Hamiltonian approximated by `energy` is

```math
H_\delta=-\frac12\int \theta\psi_\delta\,dA
 =\frac{1}{4\pi}\iint
 \frac{\theta(\mathbf{x})\theta(\mathbf{x}')}
 {\sqrt{|\mathbf{x}-\mathbf{x}'|^2+\delta^2}}\,dA\,dA'.
```

For closed unbounded contours the code subtracts the boundary potential's
value at zero separation before summation. That constant integrates to
zero. Removing it preserves precision when ``\delta`` is much larger than
the patch.

On a periodic domain the kernel is periodized and the spatially constant mode
is excluded. The inversion acts on the mean-free part of ``\theta`` and retains
the same ``e^{-\delta|\mathbf{k}|}`` softening factor for nonzero modes.
For ``\delta \ge \min(L_x,L_y)/4``, where ``L_x,L_y`` are the domain half-widths,
`energy` sums these modes directly with an automatic cutoff. In this regime
`n_images` and `n_fourier` still control the Ewald velocity calculation but
do not affect the energy. For smaller ``\delta``, check energy convergence
by increasing `n_images` as well as `n_fourier`. See
[Periodic Energy Potentials](../theory/ewald_summation.md#Periodic-Energy-Potentials).

```@docs
vortex_area
centroid
ellipse_moments
energy
enstrophy
circulation
angular_momentum
```
