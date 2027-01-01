# API Reference: Periodic & Ewald

## Ewald Summation

`n_fourier` and `n_images` are truncation counts and must be non-negative.
Passing a negative value to `build_ewald_cache` or `setup_ewald_cache!` throws
`ArgumentError`; zero is valid and is useful for deliberately minimal caches in
tests or controlled approximations.

With a positive image count, each quadrature sample uses the image block
around its nearest periodic copy. A long panel can cross several periods
even when its midpoint is in the central cell. Keeping the image indices
relative to the original panel lets the solver match the local singular
correction to the same images in the real-space sum.

`n_fourier` counts the Fourier modes along the shorter axis of the domain. The
longer axis keeps proportionally more (`ceil(n_fourier * L_max / L_min)`, at
most 1024), so that both axes are truncated at the same wavenumber and the
default `n_fourier = 16`, `n_images = 2` stays accurate to rounding on
elongated domains; on a square domain both axes have `n_fourier` modes. If the
requested truncation cannot reach rounding accuracy for the domain (too few
modes or images, or an aspect ratio beyond the mode cap), building the cache
emits a one-time warning with the expected truncation error.

This estimate covers the Gaussian terms. The periodic SQG energy also has
an algebraically decaying image contribution for small softening. Check its
convergence by increasing `n_images`. For ``\delta \ge \min(L_x,L_y)/4``,
the energy uses a separate Fourier sum with an automatic cutoff of at most
1024 modes per axis, independent of the Ewald cache. See
[Periodic Energy Potentials](../theory/ewald_summation.md#Periodic-Energy-Potentials).

For definitions of ``L_x``, ``L_y``, ``A``, ``\alpha``, image indices, and
Fourier wavevectors, see the [notation and parameter
glossary](../theory/notation.md).

```@docs
EwaldCache
build_ewald_cache
setup_ewald_cache!
clear_ewald_cache!
```

## Periodic Domains

```@docs
wrap_nodes!
```
