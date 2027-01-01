using SpecialFunctions: besselix, besselk, besselkx

# ── Closed patches and time integration ──

# The continuum solutions provide an independent check on the sign, strength
# and near-boundary quadrature. Scaled Bessel functions also work for small Ld.
qg_speed(r, Ld) = besselix(1, min(r, 1) / Ld) * besselkx(1, max(r, 1) / Ld) *
                  exp(-abs(r - 1) / Ld)

@testset "Circular patch velocity and Hamiltonian" begin
    p = ContourProblem(EulerKernel(), UnboundedDomain(), [circular_patch(1, 64, 1)])
    @test velocity(p, SVector(0.3, 0.0)) ≈ SVector(0.0, 0.15) atol=2e-12
    @test velocity(p, SVector(2.0, 0.0)) ≈ SVector(0.0, 0.25) atol=4e-7
    for T in (Float32, Float64)
        c = circular_patch(1, 128, 1; T)
        k, d, x = EulerKernel(), UnboundedDomain(), SVector{2,T}(1000, 0)
        ref = SVector(0.0, 0.0005)
        @test velocity(ContourProblem(k, d, [c]), x) ≈ ref rtol=0.01
        @test CD._ka_velocity_at_state(DeviceContourState([c]), k, d, x, CPU()) ≈ ref rtol=0.01
    end
    # Independent composite quadrature for this particular 64-sided polygon.
    @test energy(p) ≈ 0.19634832981768227 atol=3e-12

    # SQG energy integrates the overlap of two disks at separation r.
    R, q, δ = 0.8, 1.2, 0.3
    integral(f, b) = (b / 32768) * sum(f(b * (j - 0.5)/32768) for j in 1:32768)
    overlap(r) = 2R^2 * acos(r / (2R)) - r/2 * sqrt(4R^2 - r^2)
    sqg_energy = q^2 / 2 * integral(r -> r * overlap(r) / hypot(r, δ), 2R)
    sqg_speed = q * R / (2π) * integral(φ -> cos(φ) / sqrt(2R^2 * (1-cos(φ)) + δ^2), 2π)
    cases = ((EulerKernel(), 1.0, 1.0, 0.5, π/16, 5e-7, 15),
             (QGKernel(1.0), 1.0, 1.0, qg_speed(1, 1.0), π*(0.5-qg_speed(1, 1.0)), 6e-4, 3.9),
             (SQGKernel(δ), R, q, sqg_speed, sqg_energy, 7e-4, 3.9))
    for (k, radius, jump, speed, H, tol, ratio) in cases
        errors = map((64, 128)) do n
            c = circular_patch(radius, n, jump)
            prob = ContourProblem(k, UnboundedDomain(), [c])
            v = velocity!(similar(c.nodes), prob)
            @test maximum(abs(norm(u) - speed) for u in v) < (n == 64 ? 5e-7 : 2e-8)
            @test v[1] ≈ SVector(0.0, speed) atol=(n == 64 ? 5e-7 : 2e-8)
            abs(energy(prob)/H - 1)
        end
        @test errors[2] < tol
        @test errors[1] > ratio * errors[2]
    end

    # Resolve both sides of a curved panel, including the near-singular limit.
    for (n, tol) in ((128, 2e-7), (32, 3e-5))
        c = circular_patch(1, n, 1)
        euler = ContourProblem(EulerKernel(), UnboundedDomain(), [c])
        qg = ContourProblem(QGKernel(0.5), UnboundedDomain(), [c])
        for θ in (π/n, 0.6π/n, 0.0), gap in (1e-3, 1e-7, 1e-9), side in (-1, 1)
            r = 1 + side*gap
            x, tangent = r * SVector(cos(θ), sin(θ)), SVector(-sin(θ), cos(θ))
            @test velocity(euler, x) ≈ min(r, 1/r)/2 * tangent atol=tol
            @test velocity(qg, x) ≈ qg_speed(r, 0.5) * tangent atol=tol
        end
    end
    for (n, ld, tol) in ((64, 0.005, 2e-5), (256, 0.001, 2e-5), (64, 0.001, 1e-4))
        c = circular_patch(1, n, 1)
        prob = ContourProblem(QGKernel(ld), UnboundedDomain(), [c])
        v = velocity!(similar(c.nodes), prob)
        exact = qg_speed(1, ld)
        @test maximum(abs(norm(u)-exact) for u in v) < tol*exact
        for r in (1 - ld/2, 1 + ld/2)
            θ = 0.6π/n
            u = velocity(prob, r * SVector(cos(θ), sin(θ)))
            @test abs(dot(u, SVector(-sin(θ), cos(θ))) - qg_speed(r, ld)) < 10tol*exact
        end
    end
end

@testset "RK4 rotation and conservation" begin
    # A Kirchhoff ellipse has angular speed q*a*b/(a+b)^2.
    n, steps = EXTENDED ? (64, 500) : (32, 100)
    c = elliptical_patch(2, 1, n, 1)
    initial = copy(c.nodes)
    p = Problem(; contours=[c], dt=2π/(2/9)/steps, surgery=:none)
    Γ = circulation(p)
    evolve!(p; nsteps=steps)
    @test circulation(p) ≈ Γ rtol=1e-4
    @test first(ellipse_moments(c)) ≈ 2 rtol=0.05
    @test maximum(norm, c.nodes - initial) < (EXTENDED ? 0.08 : 0.10)

    for k in (EulerKernel(), QGKernel(1.0))
        patch = circular_patch(1, n, 1)
        prob = ContourProblem(k, UnboundedDomain(), [patch])
        before = (energy(prob), circulation(prob), angular_momentum(prob))
        evolve!(prob, RK4Stepper(0.01, n), nothing; nsteps=EXTENDED ? 100 : 25)
        after = (energy(prob), circulation(prob), angular_momentum(prob))
        @test all(isapprox.(before, after; rtol=EXTENDED ? 1e-5 : 1e-4))
        @test norm(centroid(patch)) < 1e-10
    end
end

# ── Panel integration ──

@testset "QG Green function near the branch point and in the tail" begin
    xs = [1e-12, 1e-6, 1.0, prevfloat(2.0), 2.0, nextfloat(2.0), 3.0, 30.0, 600.0]
    @test all(isapprox.(CD._besselk0_scalar.(xs), besselk.(0, xs); rtol=5e-14))
    @test isinf(CD._besselk0_scalar(0.0))
    # K₀(3) = ∫ exp(-3 cosh(t)) dt from zero to infinity.
    setprecision(256) do
        h = BigFloat(1)/200
        ref = h * (sum(exp(-3cosh(j*h)) for j in 1:2000) + exp(BigFloat(-3))/2)
        @test CD._besselk0_scalar(BigFloat(3)) ≈ ref rtol=big"1e-60"
    end
end

@testset "Single-panel accuracy near endpoints and far away" begin
    a, b = SVector(0.0, 0.0), SVector(1.0, 0.0)
    d = UnboundedDomain()
    u, h = big"1e14", BigFloat(0.37)
    F(z) = z*log(z*z + h*h) - 2z + 2h*atan(z/h)
    expected = -Float64(F(u)-F(u-1))/(4π)
    @test segment_velocity(EulerKernel(), d, SVector(1e14, 0.37), a, b) ≈
          SVector(expected, 0.0) rtol=8eps()
    expected = Float64(asinh(10u)-asinh(10(u-1)))/(2π)
    @test segment_velocity(SQGKernel(0.1), d, SVector(1e14, 0.0), a, b) ≈
          SVector(expected, 0.0) rtol=1e-12

    # Integrate K₀ independently with a composite Simpson rule.
    g(t) = besselk(0, hypot(30-t, 0.3))
    s = g(0.0) + g(1.0) + sum((isodd(i) ? 4 : 2)*g(i/4000) for i in 1:3999)
    @test segment_velocity(QGKernel(1.0), d, SVector(30.0, 0.3), a, b) ≈
          SVector(s/(24000π), 0.0) rtol=1e-12

    @testset "Endpoint velocity is independent of panel direction" begin
        a, b = SVector(0f0, 0f0), SVector(1f0, 0.1f0)
        k, d = SQGKernel(1f-8), UnboundedDomain()
        expected = normalize(b - a) * (asinh(norm(b - a) / k.δ) / (2π))
        for x in (a, b)
            @test segment_velocity(k, d, x, a, b) ≈ expected rtol=1e-6
            @test segment_velocity(k, d, x, b, a) ≈ -expected rtol=1e-6
        end
        tiny = nextfloat(0f0)
        ref = normalize(b - a) * (asinh(norm(b - a) / Float64(tiny)) / (2π))
        @test segment_velocity(SQGKernel(tiny), d, b, a, b) ≈ ref rtol=1e-6
        @test segment_velocity(SQGKernel(tiny), d, b, b, a) ≈ -ref rtol=1e-6
        # The tangent model at the end of a curved panel must also anchor
        # its analytic integral at that endpoint.
        c = circular_patch(1, 64, 1; T=Float32)
        reversed = PVContour(reverse(c.nodes), -c.pv)
        v = velocity(ContourProblem(k, d, [c]), c.nodes)
        vr = velocity(ContourProblem(k, d, [reversed]), c.nodes)
        @test maximum(norm, v - vr) < 3f-6 * maximum(norm, v)
    end
end

@testset "A shallow arc is resolved at the interaction scale" begin
    # At the midpoint the arc passes through x, while the chord is over
    # fifteen kernel lengths away. The local tangent gives the integral.
    h, scale = 2f0^-13, 1f-6
    a, b, x = SVector(0f0, 0f0), SVector(1f0, 0f0), SVector(0.5f0, -h/8)
    for (k, ref) in ((QGKernel(scale), scale/2), (SQGKernel(scale), asinh(0.5/scale)/π))
        u = CD.curved_segment_velocity(k, UnboundedDomain(), x, a, b, h, h)
        @test u[1] ≈ ref rtol=1e-4
    end
end

@testset "QG resolves the actual cubic on long panels" begin
    # κa = κb = 1 gives c(p) = (p, (p²-p)/2). Independently integrate
    # K₀ along that same curve with a cubic substitution on each side
    # of the target and a composite midpoint rule.
    function reference(pc, offset, Ld, n)
        v = zero(SVector{2,Float64})
        for span in (-pc, 1 - pc)
            iszero(span) && continue
            for i in 1:n
                t = (i - 0.5) / n
                h = span * t^3
                r = hypot(h, h * (pc - 0.5 + h / 2) - offset)
                v += 3abs(span) * t^2 * besselk(0, r / Ld) * SVector(1., pc + h - 0.5)
            end
        end
        return v / (2π * n)
    end
    a, b = SVector(0., 0.), SVector(1., 0.)
    # At one deformation radius the Euler remainder must also resolve
    # the turning tangent, including the endpoint and asymmetric cases.
    for pc in (0., 0.25, 0.5, 0.875)
        x = SVector(pc, (pc^2 - pc) / 2)
        ref = reference(pc, 0., 1., 8192)
        @test CD.curved_segment_velocity(QGKernel(1.), UnboundedDomain(),
                                         x, a, b, 1., 1.) ≈ ref rtol=1e-6
    end
    for pc in (0., 0.25, 0.5, 0.875), Ld in (0.01, 0.08), offset in (0., Ld / 4)
        x = SVector(pc, (pc^2 - pc) / 2 + offset)
        k = QGKernel(Ld)
        ref = reference(pc, offset, Ld, 8192)
        @test reference(pc, offset, Ld, 4096) ≈ ref rtol=2e-8
        @test CD.curved_segment_velocity(k, UnboundedDomain(), x, a, b, 1., 1.) ≈ ref rtol=1e-6
        @test CD.curved_segment_velocity(QGKernel(Float32(Ld)), UnboundedDomain(),
                  Float32.(x), Float32.(a), Float32.(b), 1f0, 1f0) ≈ ref rtol=1e-5
        # Direct images and the Ewald split should both resolve this
        # interior target. Include the missing zero mode and nearest copies.
        images = sum(CD.curved_segment_velocity(k, UnboundedDomain(),
                         x + SVector(2.0i, 2.0j), a, b, 1., 1.)
                     for i in -1:1, j in -1:1 if !iszero(i) || !iszero(j))
        expected = ref + images - (Ld^2 / 4) * (b - a)
        @test CD.curved_segment_velocity(k, PeriodicDomain(1.), x, a, b, 1., 1.) ≈
              expected rtol=1e-5
    end

    # The midpoint of this cubic is 9/32 to the right of its chord.
    # A target at x = 1/32 lies on the next image of the arc even though
    # the entire translated chord is outside the direct K₀ cutoff.
    for T in (Float32, Float64)
        box = PeriodicDomain(T(1/8), one(T))
        a = SVector(zero(T), T(-3/4))
        b = -a
        x = SVector(T(1/32), zero(T))
        k = QGKernel(T(0.002))
        shifted = x + SVector(2box.Lx, zero(T))
        image = CD.curved_segment_velocity(k, UnboundedDomain(), shifted, a, b, one(T), one(T))
        expected = image - (k.Ld^2 / (4box.Lx * box.Ly)) * (b - a)
        @test expected[2] > T(0.00098)
        @test CD.curved_segment_velocity(k, box, x, a, b, one(T), one(T)) ≈
              expected rtol=2e-6
    end
end

# ── Periodic reference solutions ──

@testset "Periodic cache settings persist under reuse" begin
    d = PeriodicDomain(2.0)
    for k in (EulerKernel(), QGKernel(1.2), SQGKernel(0.03))
        @test_throws ArgumentError build_ewald_cache(d, k; n_fourier=-1)
        @test_throws ArgumentError setup_ewald_cache!(d, k; n_images=-1)
    end
    try
        # Equal physical cutoffs need more modes along the long axis.
        box = PeriodicDomain(big"2.0", big"3.0")
        @test_logs (:warn, r"Ewald truncation") setup_ewald_cache!(
            box, EulerKernel(); n_fourier=1, n_images=0)
        cache = CD._get_ewald_cache(box, EulerKernel())
        @test (length(cache.kx), length(cache.ky)) == (3, 5)
        a, b = 1f0, 1f0 + 500eps(Float32)
        setup_ewald_cache!(PeriodicDomain(a), EulerKernel(); n_fourier=18, n_images=3)
        setup_ewald_cache!(PeriodicDomain(b), EulerKernel(); n_fourier=12, n_images=2)
        cache = CD._get_ewald_cache(PeriodicDomain(a), EulerKernel())
        @test (length(cache.kx), cache.n_images) == (37, 3)
        for K in (QGKernel, SQGKernel)
            @test CD._get_ewald_cache(PeriodicDomain(a), K(a)) !==
                  CD._get_ewald_cache(PeriodicDomain(a), K(b))
        end
        setup_ewald_cache!(d, two_layer_kernel(); n_fourier=12, n_images=3)
        for i in 1:(CD._EWALD_CACHE_MAX + 5)
            CD._get_ewald_cache(d, QGKernel(0.5 + i/100))
        end
        for k in (EulerKernel(), QGKernel(1.0))
            cache = CD._get_ewald_cache(d, k)
            @test length(cache.kx) == 25
            @test cache.n_images == 3
        end
    finally
        clear_ewald_cache!()
    end
end

# Exact Fourier integral of the directed straight edges, evaluated at
# their midpoints using sinc. No Ewald tables or modal transforms enter.
function edge_spectrum(cs, wave)
    flux = zero(SVector{2,ComplexF64})
    for c in cs, i in eachindex(c.nodes)
        a, b = c.nodes[i], next_node(c, i)
        edge = b - a
        phase = cis(-dot(wave, (a+b)/2))
        flux += (c.pv * phase * sinc(dot(wave, edge)/(2π))) * edge
    end
    return flux
end

fourier_weight(::EulerKernel, k2) = inv(k2)
fourier_weight(k::QGKernel, k2) = inv(k2 + inv(k.Ld^2))
fourier_weight(k::SQGKernel, k2) = exp(-k.δ * sqrt(k2)) / sqrt(k2)
polygon_mode(w, flux) = im * (w[1]*flux[2] - w[2]*flux[1]) / dot(w,w)

function fourier_reference(k, d, cs, x, modes)
    area = 4d.Lx*d.Ly
    # QG retains the constant mode in the Hamiltonian.
    H = k isa QGKernel ? (k.Ld * sum(c.pv * vortex_area(c) for c in cs))^2 : 0.0
    v = zero(SVector{2,Float64})
    for m in -modes:modes, n in -modes:modes
        m == n == 0 && continue
        w = SVector(π*m/d.Lx, π*n/d.Ly)
        flux = edge_spectrum(cs, w)
        weight = fourier_weight(k, dot(w,w))
        v += weight * real.(cis(dot(w,x)) * flux)
        H += weight * abs2(polygon_mode(w, flux))
    end
    return (velocity=v/area, energy=H/(2area))
end

@testset "Independent periodic velocities and energies" begin
    d = PeriodicDomain(1.7, 1.2)
    straight(v, q) = PVContour(SVector{2,Float64}.(v), q, SVector(0.0, 0.0), trues(length(v)))
    cs = [straight([(-0.31,-0.18), (-0.08,-0.22), (0.04,0.02), (-0.18,0.21), (-0.38,0.06)], 1.0),
          straight([(0.52,0.30), (0.73,0.34), (0.68,0.51), (0.49,0.47)], -0.35)]
    x = SVector(0.42, -0.47)
    for k in (EulerKernel(), QGKernel(0.9), SQGKernel(0.2))
        p = ContourProblem(k, d, cs)
        ref = fourier_reference(k, d, cs, x, 160)
        @test velocity(p, x) ≈ ref.velocity rtol=1e-5
        if k isa SQGKernel
            @test energy(p) ≈ ref.energy rtol=1e-5
        end
    end

    # Strong softening selects the spectral energy path on the packed backend.
    for T in (Float32, Float64)
        box, k = PeriodicDomain(one(T), T(2)), SQGKernel(T(0.75))
        patches = [circular_patch(0.4, 32, 1; T), circular_patch(0.15, 8, -0.7; cx=0.6, T)]
        ref = fourier_reference(k, box, patches, x, 80).energy
        @test ref > 0
        for H in (energy(ContourProblem(k, box, patches)),
                  CD._ka_energy_from_state(DeviceContourState(patches), k, box, CPU()))
            @test H ≈ ref rtol=(T === Float32 ? 1e-5 : 1e-11)
        end
    end

    d = PeriodicDomain(3.0, 2.0)
    cs = [circular_patch(0.5, 64, 1.0; cx=0.31, cy=-0.27)]
    for k in (EulerKernel(), QGKernel(1.0))
        p = ContourProblem(k, d, cs)
        # Extrapolate the leading 1/K² tail for the unsoftened spectrum.
        coarse = fourier_reference(k, d, cs, x, 100).energy
        fine = fourier_reference(k, d, cs, x, 200).energy
        H = energy(p)
        @test H ≈ (4fine - coarse)/3 rtol=2e-6
        @test CD._ka_energy(p, CPU()) ≈ H rtol=1e-13
        try
            setup_ewald_cache!(d, k; n_fourier=16, n_images=3)
            @test energy(p) ≈ H rtol=1e-12
        finally
            clear_ewald_cache!()
        end
    end

    # Sum free-space copies. Neutral quadrupoles make the Euler and SQG tails small.
    box = PeriodicDomain(2.0)
    quad = [circular_patch(0.3, 64, i*j; cx=0.6i, cy=0.6j) for i in (-1,1) for j in (-1,1)]
    for (k, input, M, tol) in ((QGKernel(0.3), [circular_patch(0.5, 64, 1)], 3, 1e-10),
                                (EulerKernel(), quad, 40, 5e-5), (SQGKernel(0.02), quad, 20, 1e-6))
        p = ContourProblem(k, box, input)
        free = ContourProblem(k, UnboundedDomain(), input)
        for point in (SVector(0.9, 0.3), SVector(-0.7, 1.1))
            ref = sum(velocity(free, point - SVector(4i,4j)) for i in -M:M, j in -M:M)
            @test velocity(p, point) ≈ ref rtol=tol
        end
    end
end

# Directly invert the physical two-layer matrix, including the depth
# weighting. The energy fixture has zero circulation in each layer.
function layer_reference(d, layers, C, depths, x, modes)
    H = 0.0
    v = zero(SMatrix{2,2,Float64})
    for m in -modes:modes, n in -modes:modes
        m == n == 0 && continue
        w = SVector(π*m/d.Lx, π*n/d.Ly)
        flux = map(cs -> edge_spectrum(cs, w), layers)
        green = inv(dot(w,w)*I - C)
        q = SVector(map(f -> polygon_mode(w, f), flux))
        H += real(dot(q, depths .* (green*q)))
        v += real.(cis(dot(w,x)) .* hcat(flux...)) * transpose(green)
    end
    area = 4d.Lx*d.Ly
    return (velocity=(v[:,1]/area, v[:,2]/area), energy=H/(2area))
end

@testset "Unequal-depth QG agrees with physical-layer inversion" begin
    H = SVector(1.0, 3.0)
    C = SMatrix{2,2}(-0.6, 0.2, 0.6, -0.2)
    radii = SVector(inv(sqrt(0.8)))
    k = MultiLayerQGKernel(radii, C, H)
    @test k.modal_to_physical * Diagonal(k.eigenvalues) * k.physical_to_modal ≈ C
    @test k.physical_to_modal * k.modal_to_physical ≈ I
    @test_throws ArgumentError MultiLayerQGKernel(radii, C, SVector(1.0, 1.0))
    @test_throws ArgumentError MultiLayerQGKernel(radii, SMatrix{2,2}(-0.6, 0.0, 0.6, 0.0))

    d, x = PeriodicDomain(2.3, 1.7), SVector(0.27, -0.41)
    straight(v,q) = PVContour(SVector{2,Float64}.(v), q, SVector(0.0, 0.0), trues(length(v)))
    layers = ([straight([(-0.42,-0.18), (-0.08,-0.25), (0.09,0.05), (-0.19,0.24)], 0.9)],
              [straight([(0.38,0.16), (0.69,0.12), (0.62,0.43), (0.35,0.39)], -0.55)])
    ref = layer_reference(d, layers, C, H, x, 120).velocity
    @test all(isapprox.(velocity(MultiLayerContourProblem(k, d, layers), x), ref; rtol=2e-5))
    @test all(isapprox.(CD._ka_multilayer_velocity_at_states(
        map(DeviceContourState, layers), k, d, x, CPU()), ref; rtol=2e-5))

    neutral = ([circular_patch(0.18, 24, 0.9; cx=-0.42, cy=0.12),
                circular_patch(0.18, 24, -0.9; cx=0.08, cy=-0.31)],
               [circular_patch(0.15, 20, 0.55; cx=0.47, cy=0.28),
                circular_patch(0.15, 20, -0.55; cx=0.14, cy=0.04)])
    @test all(abs(sum(c.pv * vortex_area(c) for c in cs)) < 2e-16 for cs in neutral)
    coarse = layer_reference(d, neutral, C, H, x, 120).energy
    fine = layer_reference(d, neutral, C, H, x, 240).energy
    p = MultiLayerContourProblem(k, d, neutral)
    @test energy(p) ≈ (4fine - coarse)/3 rtol=1e-5
    scaled = MultiLayerContourProblem(MultiLayerQGKernel(radii, C), d, neutral)
    @test energy(scaled) ≈ energy(p)/2 rtol=1e-13
    @test all(isapprox.(velocity(scaled, x), velocity(p, x); rtol=2e-13))
end

# ── Beta-plane and multilayer dynamics ──

# Analytic zonal velocity across a single staircase step. Use BigFloat
# because the two terms cancel for large deformation radii.
function jet(beta, ld, d, n, x)
    dy = 2d.Ly / n
    ξ = mod(x[2] + d.Ly + dy/2, dy) - dy/2
    b, κ, D, X = BigFloat(beta), inv(BigFloat(ld)), BigFloat(dy), BigFloat(ξ)
    u = -b/κ^2 + b * D * cosh(κ*X) / (2κ * sinh(κ*D/2))
    return SVector(Float64(u), 0.0)
end

@testset "Beta-plane staircase, deformation and sign" begin
    d = PeriodicDomain(1.0, 2.0)
    for beta in (1.3, -1.3)
        cs = beta_staircase(beta, d, 4; nodes_per_contour=4)
        for ld in (1e9, 1e4, 1.0, 0.01, 0.0005)
            k = BetaPlaneQGKernel(beta, ld, cs)
            @test k.reference_contours[1].nodes !== cs[1].nodes
            # Sample one tread and one riser.
            for x in (SVector(0.0, -1.0), cs[1].nodes[1])
                got = CD._beta_plane_sawtooth_velocity(k, d, x)
                @test got ≈ jet(beta, ld, d, 4, x) rtol=1e-9 atol=1e-14
            end
        end
    end

    @testset "PV validation is independent of physical units" begin
        for T in (Float32, Float64), scale in (T(1), T(1e-6))
            d = PeriodicDomain(scale)
            b = T(1e-6)
            reference = beta_staircase(b, d, 2)
            for other in (-b, zero(T), b * T(1.01))
                invalid = BetaPlaneQGKernel(other, one(T), reference)
                @test_throws ArgumentError ContourProblem(invalid, d, reference)
            end
            valid = BetaPlaneQGKernel(b, one(T), reference)
            @test ContourProblem(valid, d, reference) isa ContourProblem
        end
    end

    beta, ld = 0.7, 0.85
    d = PeriodicDomain(2.2, 1.7)
    ref = beta_staircase(beta, d, 4; nodes_per_contour=10)
    single = [PVContour(c.nodes[1:1], c.pv, c.wrap) for c in ref]
    @test_throws ArgumentError ContourProblem(BetaPlaneQGKernel(beta, ld, single), d, ref)
    options = (; dt=0.01, kernel=:beta_plane_qg, beta, Ld=ld,
               domain=:periodic, Lx=d.Lx, Ly=d.Ly, surgery=:none)
    p = Problem(; options..., contours=deepcopy(ref))
    @test kernel(p) isa BetaPlaneQGKernel
    @test_throws ArgumentError Problem(; options..., contours=[circular_patch(0.3, 16, 1)])
    @test_throws ArgumentError Problem(; options..., contours=beta_staircase(2beta, d, 4))

    # Use straight segments for both inversions. Compare the transported
    # staircase minus its frozen reference, plus the exact zonal flow.
    for c in ref
        c.corners .= true
    end
    live = deepcopy(ref)
    for (j, c) in pairs(live)
        c.nodes .= [SVector(x, y + 0.055cos(π*x/d.Lx + 0.4j)) for (x,y) in c.nodes]
    end
    nodes = SVector{2,Float64}[(-.48,-.24), (-.12,-.31), (.08,-.04), (-.15,.19), (-.53,.07)]
    push!(live, PVContour(nodes, -0.43, zero(first(nodes)), trues(length(nodes))))
    k = BetaPlaneQGKernel(beta, ld, ref)
    x = SVector(0.63, 0.02)
    spectral(cs) = fourier_reference(QGKernel(ld), d, cs, x, 240).velocity
    expected = spectral(live) - spectral(ref) + jet(beta, ld, d, 4, x)
    actual = velocity(ContourProblem(k, d, live), x)
    @test actual ≈ expected rtol=1e-4
    @test CD._ka_velocity_at_state(DeviceContourState(live), k, d, x, CPU()) ≈ actual atol=2e-12
end

@testset "Float32 staircase risers and periodic copies" begin
    # Rounding the levels after construction and before construction
    # can move a riser by more than the deformation radius.
    ref64 = beta_staircase(1.0, PeriodicDomain(1.0), 3; nodes_per_contour=4)
    p = Problem(; contours=ref64, dt=0.01, T=Float32, domain=:periodic, Lx=1, Ly=1,
                kernel=:beta_plane_qg, beta=1, Ld=1f-8, surgery=:none)
    speeds = first.(velocity(p, [c.nodes[1] for c in contours(p)]))
    @test speeds ≈ fill(1f-8 / 3, 3) rtol=2e-4

    d = PeriodicDomain(1f0)
    n = 5
    cs = beta_staircase(1f0, d, n; nodes_per_contour=4)
    pts = [SVector(0f0, y) for y in (0f0, 2f0^22, -2f0^22)]
    for ld in (1f0, 1f-8)
        k = BetaPlaneQGKernel(1f0, ld, cs)
        exact = Float64(ld) * (coth(1 / (n * Float64(ld))) / n - Float64(ld))
        p = ContourProblem(k, d, cs)
        ka = CD._ka_velocity_at_state(DeviceContourState(cs), k, d, pts, CPU())
        for v in (velocity(p, pts), ka)
            @test first.(v) ≈ fill(exact, length(pts)) rtol=5e-5
        end
        for c in cs
            at_riser = CD._beta_plane_sawtooth_velocity(k, d, c.nodes[1])
            @test at_riser[1] ≈ exact rtol=5e-5
        end
    end
end

@testset "Multilayer coupling and normalization" begin
    @testset "Modal radius validation is relative to the radius" begin
        for T in (Float32, Float64), Ld in (T(1e-5), T(1), T(1e5))
            F = inv(T(2) * Ld^2)
            C = SMatrix{2,2,T}(-F, F, F, -F)
            @test MultiLayerQGKernel(SVector(Ld), C).Ld[1] == Ld
            @test_throws ArgumentError MultiLayerQGKernel(SVector(T(1.01) * Ld), C)
            @test_throws ArgumentError MultiLayerQGKernel(SVector(Ld / T(10)), C)
        end
    end

    @testset "Float32 resolves small layer-depth differences" begin
        C = @SMatrix [-1f0 1f0; 0.97f0 -0.97f0]
        radii = SVector(inv(sqrt(1.97f0)))
        k = MultiLayerQGKernel(radii, C)
        @test k.layer_thicknesses ≈ SVector(0.97f0, 1f0) / 0.985f0 rtol=1f-6
        @test k.modal_to_physical * Diagonal(k.eigenvalues) *
              k.physical_to_modal ≈ C rtol=1f-6
        @test_throws ArgumentError MultiLayerQGKernel(radii, C, SVector(1f0, 1f0))
        # Identical PV in both layers excites only the barotropic mode.
        layers = ntuple(_ -> [circular_patch(1, 32, 1; T=Float32)], 2)
        p = MultiLayerContourProblem(k, UnboundedDomain(), layers)
        v1, v2 = velocity(p, SVector(2f0, 0f0))
        @test v1 ≈ v2 rtol=1f-5
    end

    @testset "Extreme deformation radii preserve pure modes" begin
        d = PeriodicDomain(2f0)
        a = rectangle_patch(-0.5, 0.5, -0.5, 0.5, 4, 1; T=Float32)
        a.corners .= true
        ld = 2f0^27
        k = MultiLayerQGKernel(SVector(ld), (@SMatrix [-0.75f0 0.75f0; 0.25f0 -0.25f0]) / ld^2,
                               SVector(0.5f0, 1.5f0))
        @test energy(MultiLayerContourProblem(k, d, ([a],[a]))) ≈
              2energy(ContourProblem(EulerKernel(), d, [a])) rtol=1e-5

        # A depth-weighted mean of zero excites only modes with radius ld.
        for (H, q) in ((SVector(7f0,12f0), SVector(12f0,-7f0)),
                       (SVector(1f0,2f0,5f0), SVector(3f0,1f0,-1f0)))
            ld = inv(sqrt(sum(H) * 2f0^52))
            A = (ones(typeof(H)) * H' - sum(H)*I) * 2f0^52
            radii = SVector(ntuple(_ -> ld, length(H)-1))
            k = MultiLayerQGKernel(radii, A, H)
            layers = map(v -> [PVContour(copy(a.nodes), v, a.wrap, copy(a.corners))], Tuple(q))
            p = MultiLayerContourProblem(k, d, layers)
            @test energy(p) ≈ dot(H, q.^2) * ld^2 / 2 rtol=1e-5
            ref = SVector(q[1]*ld/2, 0f0)
            @test first(velocity(p, a.nodes[2])) ≈ ref rtol=1e-5
            @test first(velocity!(map(_ -> similar(a.nodes), layers), p))[2] ≈ ref rtol=1e-5
            ka = CD._ka_multilayer_velocity_at_states(map(DeviceContourState, layers), k, d, a.nodes[2], CPU())
            @test first(ka) ≈ ref rtol=1e-5
        end
    end

    @testset "Resolved weak multilayer modes" begin
        coupling64 = SMatrix{3,3,Float64}([-1 1 0; 1 -1.01 .01; 0 .01 -.01])
        radii64 = SVector{2,Float64}(1 ./ sqrt.(abs.(eigvals(Symmetric(Matrix(coupling64)))[1:2])))
        for T in (Float32, Float64)
            coupling = T.(coupling64)
            kernel = MultiLayerQGKernel(T.(radii64), coupling)
            @test count(λ -> CD._is_barotropic_mode(kernel, λ), kernel.eigenvalues) == 1
            # Compare modal inversion to a direct physical-layer solve, including
            # the weak mode whose deformation radius is much larger than the first.
            k2 = T(0.01)
            modal_inverse = kernel.modal_to_physical *
                            Diagonal(inv.(k2 .- kernel.eigenvalues)) * kernel.physical_to_modal
            @test modal_inverse ≈ inv(k2 * I - coupling) rtol=(T === Float32 ? 1e-4 : 1e-12)
        end
    end

    @testset "Mixed coupling scales preserve the uniform mode" begin
        A = 1e6
        radii = SVector(inv(sqrt(2A + 2)), inv(sqrt(3.)))
        # Same spectrum. Only the first has the uniform null vector.
        valid = @SMatrix [-A-1.5 A+0.5 1.; A+0.5 -A-1.5 1.; 1. 1. -2.]
        rotated = @SMatrix [-A-2. A 1.; A -A-2. 1.; 1. 1. -1.]
        k = MultiLayerQGKernel(radii, valid)
        @test count(iszero, k.eigenvalues) == 1
        @test_throws ArgumentError MultiLayerQGKernel(radii, rotated)

        # Two strongly coupled pairs make every row large enough to hide
        # the weak mode's rotation. Both matrices have spectrum (-A,-A,-2.5,0).
        blocks = -A/2 * @SMatrix [1 -1 0 0; -1 1 0 0; 0 0 1 -1; 0 0 -1 1]
        radii4 = SVector(inv(sqrt(A)), inv(sqrt(A)), inv(sqrt(2.5)))
        u = sqrt(2.5)/2 * SVector(1., 1., -1., -1.)
        v = SVector(1., 1., -0.5, -0.5)
        @test count(iszero, MultiLayerQGKernel(radii4, blocks - u*u').eigenvalues) == 1
        @test_throws ArgumentError MultiLayerQGKernel(radii4, blocks - v*v')
    end

    @testset "Depth-weighted angular momentum is conserved" begin
        # With unequal depths only Σ H_l ∫ q r² dA is invariant.
        H = SVector(0.3, 1.7)
        F1 = 2.0
        F2 = F1 * H[1] / H[2]
        coupling = SMatrix{2,2}(-F1, F2, F1, -F2)
        kernel = MultiLayerQGKernel(SVector(1 / sqrt(F1 + F2)), coupling, H)
        layers = ([circular_patch(0.4, 64, 1.0; cx=0.5)],
                  [circular_patch(0.3, 64, -1.5; cx=-0.4, cy=0.3)])
        prob = MultiLayerContourProblem(kernel, UnboundedDomain(), deepcopy(layers))
        moments(p) = [sum(c.pv * CD._second_moment_r2(c) for c in layer)
                      for layer in contours(p)]
        M0 = moments(prob)
        @test angular_momentum(prob) ≈ H[1] * M0[1] + H[2] * M0[2] rtol=1e-14
        L0 = angular_momentum(prob)
        stepper = RK4Stepper(0.02, total_nodes(prob))
        evolve!(prob, stepper, nothing; nsteps=40)
        M1 = moments(prob)
        # The layers exchange angular momentum ...
        @test abs(sum(M1) - sum(M0)) > 1e-4 * abs(sum(M0))
        # ... while the depth-weighted sum is conserved by the dynamics.
        @test angular_momentum(prob) ≈ L0 rtol=1e-6
    end
end

# ── Energy for thin, distant and overlapping contours ──

function check_energy(k, d, cs, reference; rtol)
    p = ContourProblem(k, d, cs)
    state = DeviceContourState(cs)
    results = (energy(p), CD._ka_energy(p, CPU()), CD._ka_energy_from_state(state, k, d, CPU()))
    @test results isa NTuple{3,typeof(first(cs).pv)}
    @test all(isapprox.(results, reference; rtol))
end

@testset "Distant Euler patches and large coordinate offsets" begin
    k, d = EulerKernel(), UnboundedDomain()
    # Subtract the two unit-square self energies to isolate the interaction.
    for (T, D, n) in ((Float32, 8192, 16), (Float32, 2^23, 1), (Float64, 2^32, 1))
        a = rectangle_patch(0, 1, 0, 1, n, 1; T)
        b = PVContour(a.nodes .+ Ref(SVector{2,T}(D, 0)), -one(T))
        self = 2energy(ContourProblem(k, d, [a]))
        @test self ≈ (25/12 - log(2)/3 - π/3)/(2π) atol=(n == 1 ? 6e-4 : 2e-7)
        check_energy(k, d, [a, b], self + log(D)/(2π); rtol=5e-7)
    end

    # Both offsets are whole numbers of periods, with exactly representable
    # vertices. Moving either the whole system or just one patch is valid.
    box = PeriodicDomain(2f0)
    a = rectangle_patch(0, 1, 0, 1, 1, 1; T=Float32)
    b = PVContour(a.nodes .- Ref(SVector(2f0, 0f0)), -1f0)
    for k in (EulerKernel(), QGKernel(0.01f0), SQGKernel(1f-4)), d in (UnboundedDomain(), box)
        base = ContourProblem(k, d, [a])
        ref = velocity!(similar(a.nodes), base)
        for shift in (2f0^20, 2f0^23)
            moved = PVContour(a.nodes .+ Ref(SVector(shift, shift)), a.pv)
            p = ContourProblem(k, d, [moved])
            @test velocity!(similar(ref), p) ≈ ref rtol=1e-5
            @test CD._ka_velocity!(similar(ref), p, CPU()) ≈ ref rtol=1e-5
            check_energy(k, d, [moved], energy(base); rtol=1e-5)
            if d isa PeriodicDomain
                H = energy(ContourProblem(k, d, [a, b]))
                check_energy(k, d, [moved, b], H; rtol=1e-5)
                check_energy(k, d, [b, moved], H; rtol=1e-5)
            end
        end
    end
end

@testset "Euler and SQG energy on a thin rectangle" begin
    # Reference values for a 1 × h rectangle. In free space integrate the
    # overlap (1-|x|)(h-|y|) against the Green function. In a side-4 box
    # sum the squared coefficients h² sinc²(m/4) sinc²(nh/4) through mode
    # 8192 on each axis, excluding (0,0). The Euler tail is O(1/N²).
    references = (
        (1e-2, (1.1854174489e-5, 8.7945477135e-5), (1.2588919754e-5, 8.0237428891e-5)),
        (1e-4, (1.1935787548e-9, 1.0505931381e-8), (1.2669949254e-9, 9.7351258524e-9)),
    )
    meshes = EXTENDED ? ((1,1), (1,2), (3,7), (16,16)) : ((1,1), (3,7))
    for T in (Float32, Float64), (h, free, box) in references
        for (d, ref) in ((UnboundedDomain(), free), (PeriodicDomain(T(2)), box))
            for (n,m) in meshes
                pts = vcat([SVector{2,T}(i/n,0) for i in 0:n],
                           [SVector{2,T}(1-j/m,h) for j in 0:m])
                cs = [PVContour(pts, one(T))]
                for (k, e) in zip((EulerKernel(), SQGKernel(T(0.001))), ref)
                    check_energy(k, d, cs, e; rtol=T === Float32 ? 1e-3 : 8e-5)
                end
            end
        end
    end
end

@testset "Thin SQG strips retain the parallel-panel limit" begin
    # For a rectangle of unit length and vanishing width, the energy
    # divided by area² tends to the 1D overlap integral of (1-x)/rδ.
    density(δ) = (asinh(1/δ) - 1/(hypot(1,δ)+δ)) / (2π)
    softenings = EXTENDED ? (2.0, 6.0, 8.0, 16.0, 320.0) : (2.0, 8.0, 320.0)
    for T in (Float32, Float64), δ in softenings, m in (1, 3, 16)
        h = T(1e-6)
        top = [SVector{2,T}(1-i/m, h) for i in 0:m]
        c = PVContour(vcat(SVector{2,T}[(0,0), (1,0)], top), one(T))
        p = ContourProblem(SQGKernel(T(δ)), UnboundedDomain(), [c])
        ref = Float64(h)^2 * density(δ)
        @test energy(p) ≈ ref rtol=0.002
        @test CD._ka_energy(p, CPU()) ≈ ref rtol=0.002
    end

    # Rounding these five vertices to Float32 tilts one side by a few
    # ulps. Account for the small change in the stored area.
    u = SVector(cos(0.9), sin(0.9))
    v = 1e-6 * SVector(-u[2], u[1])
    nodes = SVector{2,Float32}.([zero(u), u, u+v, u/2+v, v])
    c = PVContour(nodes, 1f0)
    p = ContourProblem(SQGKernel(0.001f0), UnboundedDomain(), [c])
    ref = Float64(vortex_area(c))^2 * density(0.001)
    @test energy(p) ≈ ref rtol=0.005
    @test CD._ka_energy(p, CPU()) ≈ ref rtol=0.005
end

@testset "Energy is quadratic in the PV jump" begin
    for (q, r) in ((1f20, 1f-4), (1f-24, 1f5), (1e160, 1e-10), (1e-167, 1e12))
        T = typeof(q)
        for d in (UnboundedDomain(), PeriodicDomain(4r)), k in (EulerKernel(), QGKernel(r), SQGKernel(r))
            problem(jump) = ContourProblem(k, d, [rectangle_patch(0, r, 0, r, 1, jump; T)])
            ref = T(BigFloat(energy(problem(one(T)))) * BigFloat(q)^2)
            @test isfinite(ref) && !iszero(ref)
            @test energy(problem(q)) ≈ ref rtol=1e-4
        end
    end
end

@testset "Strong softening retains the positive Hamiltonian" begin
    # Every pair of points in the patch is within one diameter.
    for T in (Float32, Float64), radius in (0.1, 1.0), δ in (T(1000), T(1e21))
        c = circular_patch(radius, 64, 1; T)
        p = ContourProblem(SQGKernel(δ), UnboundedDomain(), [c])
        factor = Float64(vortex_area(c))^2 / (4π)
        lo, hi = factor / hypot(2radius, δ), factor / δ
        for H in (energy(p), CD._ka_energy(p, CPU()))
            @test lo * (1 - 100eps(T)) <= H <= hi * (1 + 100eps(T))
        end
    end
    for T in (Float32, Float64)
        tiny = nextfloat(zero(T))
        @test iszero(CD._sqg_regularized_energy_potential_scalar(zero(T), tiny))
        @test CD._sqg_regularized_energy_potential_scalar(one(T), tiny) == T(2)
    end
end

@testset "Short deformation radii and mismatched panel lengths" begin
    # For a unit square convolve the two triangular overlap functions
    # with K₀. The omitted tails are exponentially small at Ld = 0.01.
    for T in (Float32, Float64), d in (UnboundedDomain(), PeriodicDomain(T(2)))
        ld = T(0.01)
        ref = ld^2/2 - ld^3 + 2ld^4/π
        for n in (1, 8)
            c = rectangle_patch(0, 1, 0, 1, n, 1; T)
            check_energy(QGKernel(ld), d, [c], ref; rtol=T === Float32 ? 5e-5 : 5e-6)
        end
    end
    # Split just one of two opposing edges. Correcting only diagonal
    # panel pairs can give a negative answer for this thin strip.
    k = QGKernel(0.01)
    for d in (UnboundedDomain(), PeriodicDomain(2.0)), h in (1e-3, 1e-5)
        strip(n) = PVContour(vcat([SVector(0.,0.), SVector(1.,0.)],
                                   [SVector(j/n, h) for j in n:-1:0]), 1.)
        ref = energy(ContourProblem(k, d, [strip(1)]))
        @test 0 < ref < k.Ld^2 * h / 2
        for n in (2, 3, 5, 7)
            p = ContourProblem(k, d, [strip(n)])
            @test energy(p) ≈ ref rtol=5e-4
            @test CD._ka_energy(p, CPU()) ≈ ref rtol=5e-4
        end
    end
end

@testset "Periodic panels crossing several images" begin
    d, k = PeriodicDomain(1.0), QGKernel(0.01)
    t, h = 0.775 * SVector(3.,1.), 0.095 * SVector(-1.,3.)
    function ribbon(n)
        v = vcat([-t - h + (2i/n) * t for i in 0:n],
                 [ t + h - (2i/n) * t for i in 0:n])
        return PVContour(v, 1.0, zero(t), trues(length(v)))
    end
    # The exact Fourier integral over the rectangle factors into two
    # sinc functions. Include k=0 and fold the negative-y half plane.
    A = 4 * 0.775 * 0.95
    reference = 0.0
    for j in 0:512, i in -512:512
        z = sinc(0.775 * (3i + j)) * sinc(0.095 * (3j - i))
        reference += (iszero(j) ? 1 : 2) * z^2 / (π^2 * (i^2 + j^2) + inv(k.Ld^2))
    end
    reference *= A^2 / 8
    lower, upper = A^2 * k.Ld^2 / 8, A * k.Ld^2 / 2
    @test lower < reference < upper
    try
        for (n, larger_cache) in ((1, false), (4, false), (64, false), (1, true))
            larger_cache && setup_ewald_cache!(d, k; n_fourier=64, n_images=5)
            p = ContourProblem(k, d, [ribbon(n)])
            for e in (energy(p), CD._ka_energy(p, CPU()))
                @test lower <= e <= upper
                @test e ≈ reference rtol=1e-5
            end
        end
    finally
        clear_ewald_cache!()
    end
end

@testset "Thin shells tolerate different subdivisions on each boundary" begin
    function shell(T, sides, radius, n, q)
        vertices = [SVector{2,T}(cospi(2i/sides + 0.12), sinpi(2i/sides + 0.12)) *
                    T(radius) for i in 1:sides]
        v = [a + T(j/n) * (b-a) for (a,b) in zip(vertices, circshift(vertices, -1)) for j in 0:n-1]
        return PVContour(v, T(q))
    end
    for d in (UnboundedDomain(), PeriodicDomain(1.0))
        h = d isa UnboundedDomain ? 1e-5 : 1e-4
        square(s, n, q) = rectangle_patch(-s/2, s/2, -s/2, s/2, n, q)
        k = QGKernel(1.0)
        ref = energy(ContourProblem(k, d, [square(1., 16, 1.), square(1 - 2h, 16, -1.)]))
        area = 1 - (1 - 2h)^2
        @test (d isa UnboundedDomain ? 0.0 : area^2 / 8) < ref < area / 2
        for n in (1, 2, 4, 7)
            p = ContourProblem(k, d, [square(1., 1, 1.), square(1 - 2h, n, -1.)])
            @test energy(p) ≈ ref rtol=2e-4
            @test CD._ka_energy(p, CPU()) ≈ ref rtol=2e-4
        end
        for sides in (3, 6), ld in (0.01, 1.0)
            polygon(n) = [shell(Float64, sides, 0.7, 1, 1), shell(Float64, sides, 0.7 - 1e-5, n, -1)]
            k = QGKernel(ld)
            ref = energy(ContourProblem(k, d, polygon(1)))
            @test ref > 0
            p = ContourProblem(k, d, polygon(5))
            @test energy(p) ≈ ref rtol=1e-3
            @test CD._ka_energy(p, CPU()) ≈ ref rtol=1e-3
        end
    end
    for d in (UnboundedDomain(), PeriodicDomain(1f0))
        cs = [shell(Float32, 4, 0.7, 1, 1), shell(Float32, 4, 0.7 - 1e-4, 4, -1)]
        d64 = d isa UnboundedDomain ? d : PeriodicDomain(1.0)
        wide = [PVContour(SVector{2,Float64}.(c.nodes), Float64(c.pv)) for c in cs]
        ref = energy(ContourProblem(QGKernel(1.0), d64, wide))
        p = ContourProblem(QGKernel(1f0), d, cs)
        @test ref > 0
        @test energy(p) ≈ ref rtol=1e-4
        @test CD._ka_energy_from_state(
            DeviceContourState(cs), p.kernel, d, CPU()) ≈ ref rtol=1e-4
    end
end

@testset "QG energy keeps precision in Float32 for large deformation radii" begin
    # The potential's additive constant grows like Ld²log(Ld). It cancels
    # in the closed-contour integral but its rounding must not swamp it.
    for Ld in (10.0, 1000.0, 1e19, 1e20, 1e35)
        c64 = elliptical_patch(0.5, 0.3, 64, 1.0)
        c32 = elliptical_patch(0.5, 0.3, 64, 1.0; T=Float32)
        E64 = energy(ContourProblem(QGKernel(Ld), UnboundedDomain(), [c64]))
        prob = ContourProblem(QGKernel(Float32(Ld)), UnboundedDomain(), [c32])
        @test energy(prob) ≈ E64 rtol=1e-4
        @test CD._ka_energy(prob, CPU()) ≈ E64 rtol=1e-4
    end

    # In a 4 × 4 periodic cell the constant mode is (Γ Ld)²/32.
    # Γ² can underflow at the same time as Ld² overflows.
    d = PeriodicDomain(2f0)
    square = SVector{2,Float32}[(0,0), (1,0), (1,1), (0,1)]
    for Ld in (1f20, 1f35)
        k = QGKernel(Ld)
        for pv in (Ld == 1f20 ? (1f0, inv(Ld)) : (inv(Ld),))
            p = ContourProblem(k, d, [PVContour(square, pv)])
            expected = Float32((Float64(pv) * Ld)^2 / 32)
            @test energy(p) ≈ expected rtol=1f-5
            @test CD._ka_energy(p, CPU()) ≈ expected rtol=1f-5
        end
        neutral = [PVContour(square, 1f0),
                   PVContour(square .- Ref(SVector(1.25f0, 0f0)), -1f0)]
        p = ContourProblem(k, d, neutral)
        @test iszero(circulation(p))
        reference = energy(ContourProblem(QGKernel(1f10), d, neutral))
        @test energy(p) ≈ reference rtol=1f-4
        @test CD._ka_energy(p, CPU()) ≈ reference rtol=1f-4
    end
end

@testset "Equivalent active boundaries combine before modal energy" begin
    for T in (Float32, Float64), d in (UnboundedDomain(), PeriodicDomain(T(2)))
        square(n,q) = rectangle_patch(-0.5, 0.5, -0.5, 0.5, n, q; T)
        circle = circular_patch(0.3, 32, 1.; cx=0.5, T)
        ellipse = elliptical_patch(0.24, 0.17, 16, 2.; cx=-0.5, T)
        flipped(c) = PVContour(circshift(c.nodes, 3), -c.pv)
        inactive = PVContour(copy(circle.nodes), zero(T))
        offset = d isa PeriodicDomain ? SVector(T(4), T(-4)) : zero(SVector{2,T})
        reversed = PVContour(reverse(square(2,1).nodes) .+ Ref(offset), one(T))
        for (layers, ld) in ((([square(1,1)], [square(2,-1)]), T(0.001)),
                             (([square(1,1)], [inactive, square(4,-1)]), T(1e-9)),
                             (([square(1,1)], [reversed]), T(1e-9)),
                             (([circle,ellipse], [flipped(ellipse),flipped(circle)]), T(1e-9)))
            k = two_layer_kernel(ld)
            ref = 2energy(ContourProblem(QGKernel(ld), d, layers[1]))
            @test ref > 0
            p = MultiLayerContourProblem(k, d, layers)
            @test energy(p) ≈ ref rtol=1e-4
            @test CD._ka_multilayer_energy_from_states(
                map(DeviceContourState, layers), k, d, CPU()) ≈ ref rtol=1e-4
        end
        # A shared starting vertex alone is insufficient. A bend of one
        # representable unit or a reversal changes the directed boundary.
        coarse, fine = square(1,1), square(2,-1)
        pts = vcat(coarse.nodes, fine.nodes)
        @test CD._same_energy_boundary(pts, 1, 4, 5, 12)
        pts[6] = SVector(zero(T), nextfloat(T(-0.5)))
        @test !CD._same_energy_boundary(pts, 1, 4, 5, 12)
        pts[6] = SVector(T(-0.625), T(-0.5))
        @test !CD._same_energy_boundary(pts, 1, 4, 5, 12)
    end
end

# ── Velocity near periodic images and in nearly cancelling fields ──

@testset "Periodic SQG closes at the stored endpoint" begin
    for (y, δ) in ((-0.9995f0, 1f-8), (0.35, 1e-16))
        T = typeof(y)
        c = PVContour([SVector(zero(T), y + T(j)/4) for j in 0:7], one(T), SVector{2,T}(0, 2))
        p = ContourProblem(SQGKernel(δ), PeriodicDomain(one(T)), [c])
        speed = -log(-expm1(-π * Float64(δ))) / π
        for vs in (velocity!(similar(c.nodes), p), CD._ka_velocity!(similar(c.nodes), p, CPU()))
            @test all(v -> isapprox(v[2], speed; rtol=1e-4), vs)
        end
    end
end

@testset "A translated vertical front has the same periodic potential" begin
    for (T,L,e,δ) in ((Float32,0.7,8,1e-6), (Float32,0.75,24,0.02), (Float64,0.75,53,0.02))
        d = PeriodicDomain(T(L), one(T))
        k = SQGKernel(T(δ))
        x = T(2)^e
        r = T(mod(BigFloat(x)+BigFloat(d.Lx), 2BigFloat(d.Lx))-BigFloat(d.Lx))
        points = [SVector(s,T(0.25)) for s in (x,r)]
        @test all(p -> CD.wrap_node(p, d)[1] == r, points)
        # For this straight spanning front the horizontal Fourier modes
        # sum to -log(1-exp(-πδ/L))/π.
        ref = -log(-expm1(-π*Float64(k.δ)/Float64(d.Lx))) / π
        for src in (r, x)
            c = PVContour([SVector(src, T(y)) for y in (-0.5,0,0.5)], one(T), SVector(T(0),T(2)))
            p = ContourProblem(k, d, [c])
            state = DeviceContourState([c])
            for vs in (velocity(p, points), CD._ka_velocity_at_state(state, k, d, points, CPU()))
                @test all(v -> isapprox(v, SVector(0.0, ref); rtol=2e-4), vs)
            end
        end
    end
end

@testset "A one-period shift preserves a sub-ulp front offset" begin
    for δ in (1f-8, 1e-16)
        T = typeof(δ)
        d = PeriodicDomain(T(0.7), one(T))
        k = SQGKernel(δ)
        c = PVContour([SVector(4δ, T(y)) for y in (-0.5, 0, 0.5)],
                      one(T), SVector(T(0), T(2)))
        p = ContourProblem(k, d, [c])
        xs = [SVector(x,T(0.25)) for x in (zero(T), -2d.Lx, 2d.Lx)]
        # Sum the horizontal Fourier modes at a normal offset of 4δ.
        z = π*Float64(δ)/d.Lx
        ref = -log(hypot(-expm1(-z), 2exp(-z/2)*sin(2z))) / π
        for vs in (velocity(p, xs), CD._ka_velocity_at_state(DeviceContourState([c]), k, d, xs, CPU()))
            @test all(v -> isapprox(v[2], ref; rtol=2e-5), vs)
        end
    end
end

@testset "Float32 dipoles retain their far-field direction" begin
    function patch(n, q)
        c = rectangle_patch(q-0.5, q+0.5, -0.5, 0.5, n, q; T=Float32)
        c.corners .= true
        return c
    end
    # Exact log integral on the vertical sides of a unit square. Evaluate
    # the difference of the opposite patches in high precision.
    F(x) = log(x*x + big"0.25") - 2 + 4x*atan(big"0.5"/x)
    V(x) = (F(x+0.5)-F(x-0.5))/(4big(π))
    xs = [SVector(Float32(x),0f0) for x in (32,512,2048)]
    reference = [SVector(0.0,Float64(V(x-1)-V(x+1))) for x in BigFloat.(first.(xs))]
    for n in (32,128)
        cs = [patch(n, 1f0), patch(n,-1f0)]
        k, d = EulerKernel(), UnboundedDomain()
        prob = ContourProblem(k, d, cs)
        for field in (velocity(prob, xs), CD._ka_velocity_at_state(DeviceContourState(cs), k, d, xs, CPU()))
            @test eltype(field) == SVector{2,Float32}
            @test all(isapprox.(field, reference; rtol=2e-5))
        end
    end
    cs = [patch(64, 1f0), patch(64, -1f0)]
    # On the midline only the two vertical sides contribute. Integrate
    # them directly, independently of the panel antiderivatives.
    for (k, G) in ((QGKernel(1f3), r -> besselk(0, r/1000)),
                   (SQGKernel(0.01f0), r -> inv(hypot(r, 0.01))))
        speed(x) = sum(G(hypot(x-0.5,y)) - G(hypot(x+0.5,y))
                       for y in range(-0.5, 0.5; length=256)) / (2π * 256)
        ref = SVector(0.0, speed(2047.0) - speed(2049.0))
        p = ContourProblem(k, UnboundedDomain(), cs)
        @test velocity(p, last(xs)) ≈ ref rtol=1e-4
        @test CD._ka_velocity_at_state(DeviceContourState(cs), k, p.domain, last(xs), CPU()) ≈ ref rtol=1e-4
    end
end

@testset "Strong SQG softening retains weak velocities" begin
    for T in (Float32, Float64)
        d, k = PeriodicDomain(one(T)), SQGKernel(T(8))
        front = PVContour(SVector{2,T}[(-1,0), (0,0)], one(T), SVector{2,T}(2,0))
        pts = SVector{2,T}[(0,0), (0.25,0), (0.75,0)]
        ref = fill(SVector(-log1p(-exp(-8π))/π, 0.0), length(pts))
        @test velocity(ContourProblem(k,d,[front]), pts) ≈ ref rtol=1e-5
        @test CD._ka_velocity_at_state(DeviceContourState([front]),k,d,pts,CPU()) ≈ ref rtol=1e-5

        a = rectangle_patch(-0.5, 0.5, -0.5, 0.5, 16, 1; T)
        a.corners .= true
        d, k, x = UnboundedDomain(), SQGKernel(T(1e10)), SVector{2,T}(0.75,0)
        # Leading term of the unit square's two vertical edge integrals.
        ref = SVector(0.0, 0.75/(2π * Float64(k.δ)^3))
        @test velocity(ContourProblem(k,d,[a]), x) ≈ ref rtol=1e-5
        @test CD._ka_velocity_at_state(DeviceContourState([a]),k,d,x,CPU()) ≈ ref rtol=1e-5
    end
end

@testset "Weak velocities between Float32 layers" begin
    # The inactive layer receives half the difference of the two modes.
    a = rectangle_patch(-0.5, 0.5, -0.5, 0.5, 32, 1; T=Float32)
    a.corners .= true
    x = SVector(0.75f0, 0f0)
    layers = ([a], [PVContour([x], 0f0)])
    k, d = two_layer_kernel(1f3), UnboundedDomain()
    p = MultiLayerContourProblem(k, d, layers)
    rectangle64 = PVContour(SVector{2,Float64}.(a.nodes), 1.0)
    rectangle64.corners .= true
    modes = (EulerKernel(), QGKernel(1e3))
    vs = map(mode -> velocity(ContourProblem(mode, d, [rectangle64]), Float64.(x)), modes)
    ref = (vs[1] - vs[2]) / 2
    @test velocity(p, x)[2] ≈ ref rtol=1e-4
    @test velocity!((similar(a.nodes), [x]), p)[2][1] ≈ ref rtol=1e-4
    @test CD._ka_multilayer_velocity_at_states(map(DeviceContourState, layers), k, d, x, CPU())[2] ≈ ref rtol=1e-4

    a = elliptical_patch(1., 0.5, 128, 1.; T=Float32)
    layers = ([a], [PVContour(copy(a.nodes), -1f0)])
    states = map(DeviceContourState, layers)
    for d in (UnboundedDomain(), PeriodicDomain(2f0)), ld in (1f-6, 1f-8)
        k = two_layer_kernel(ld)
        p = MultiLayerContourProblem(k, d, layers)
        ref = velocity(ContourProblem(QGKernel(ld), d, [a]), a.nodes)
        bulk = velocity!(map(_ -> similar(a.nodes), layers), p)
        packed = map(_ -> similar(a.nodes), layers)
        CD._ka_multilayer_velocity_to_host!(packed, states, k, d, CPU())
        host = velocity(p, a.nodes)
        ka = CD._ka_multilayer_velocity_at_states(states, k, d, a.nodes, CPU())
        # Barotropic velocity vanishes. A unit half-plane gives the speed
        # bound Ld/2 for the remaining mode.
        @test 0 < maximum(norm, ref) <= 1.005ld/2
        for (top, bottom) in (bulk, packed, (first.(host),last.(host)), (first.(ka),last.(ka)))
            @test max(maximum(norm, top-ref), maximum(norm, bottom+ref)) < 5e-4ld
        end
    end
end

@testset "Multiple windings in one periodic panel" begin
    clear_ewald_cache!()
    t = SVector(1.0, 6.0)
    a = -(31/32) * t
    x = SVector(0.875, -0.75)  # 7t/8 reduced modulo the period
    box = PeriodicDomain(1.0)
    # The surviving Fourier modes are multiples of (-6,1), making the
    # transverse half-width 1/√37 even though the box has half-width 1.
    L = inv(norm(t))
    for nodes in ([a, -a, t], [a, zero(a), -a, t])
        c = PVContour(nodes, 1.0, 2t)
        for k in (EulerKernel(), QGKernel(1.0), SQGKernel(1e-4))
            speed = k isa EulerKernel ? L/6 : k isa QGKernel ?
                (coth(L) - 1/L)/2 : -log(-expm1(-π*k.δ/L))/π
            ref = speed * L * t
            prob = ContourProblem(k, box, [c, PVContour([x], 0.0)])
            @test velocity(prob, x) ≈ ref rtol=2e-6
            vel = similar(nodes, total_nodes(prob))
            @test last(velocity!(vel, prob)) ≈ ref rtol=2e-6
            @test last(CD._ka_velocity!(vel, prob, CPU())) ≈ ref rtol=2e-6
            @test CD._ka_velocity_at_state(DeviceContourState([c]), k, box, x, CPU()) ≈
                  ref rtol=2e-6
        end
    end
    # Place the target exactly on the periodic image of a Gauss point.
    # The subtraction must use the same rounded coordinates as the sum,
    # even if it accumulates the many image terms in higher precision.
    for (T, winding) in ((Float32, 6), (Float32, 12), (Float64, 6))
        tangent = SVector(one(T), T(winding))
        start = -T(31/32) * tangent
        front = PVContour([start, -start, tangent], one(T), 2tangent)
        @test all(iszero, CD._signed_node_curvatures(front))
        state = DeviceContourState([front])
        @test all(iszero, CD._state_segment_data(state, CPU()).ka)
        sample = -CD._gl5_nodes_weights(T)[1][2] * start
        point = sample - 2round.(sample / 2)
        halfwidth = inv(hypot(1.0, winding))
        δ = T === Float32 ? 1f-4 : 1e-12
        tol = T === Float32 ? 0.002 : 2e-6
        for k in (EulerKernel(), QGKernel(one(T)), SQGKernel(δ))
            speed = k isa EulerKernel ? halfwidth/6 : k isa QGKernel ?
                (coth(halfwidth) - 1/halfwidth)/2 : -log(-expm1(-π*δ/halfwidth))/π
            ref = speed * halfwidth * tangent
            p = ContourProblem(k, PeriodicDomain(one(T)), [front, PVContour([point], zero(T))])
            vel = similar(front.nodes, total_nodes(p))
            @test velocity(p, point) ≈ ref rtol=tol
            @test last(velocity!(vel, p)) ≈ ref rtol=tol
            @test last(CD._ka_velocity!(vel, p, CPU())) ≈ ref rtol=tol
        end
    end
    clear_ewald_cache!()
end

@testset "Periodic QG resolves long panels near the target" begin
    clear_ewald_cache!()
    domain = PeriodicDomain(1., 2.)
    kernel = QGKernel(0.0625)
    a = SVector(0., -0.95)
    b = -a
    # The panel spans 30.4 deformation radii. At the midpoint a single
    # five-point rule for the correction used to reverse the velocity.
    for x in (SVector(0., 0.), SVector(0., 0.532), a)
        fine = sum(segment_velocity(kernel, domain, x, a + i/256 * (b-a),
                                    a + (i+1)/256 * (b-a)) for i in 0:255)
        @test segment_velocity(kernel, domain, x, a, b) ≈ fine rtol=1e-5

        # For a curved panel compare to a converged periodic image sum of
        # the unbounded kernel, including the mean removed by the inversion.
        κ = 0.1
        images = sum(CD.curved_segment_velocity(kernel, UnboundedDomain(),
                         x + SVector(2.0i, 4.0j), a, b, κ, κ) for i in -1:1, j in -1:1)
        reference = images - kernel.Ld^2 / (4 * domain.Lx * domain.Ly) * (b-a)
        @test CD.curved_segment_velocity(kernel, domain, x, a, b, κ, κ) ≈ reference rtol=1e-5
    end

    # In the square box the opposite endpoint also approaches an image
    # of the target. That image needs its own logarithmic subtraction.
    square = PeriodicDomain(1.)
    fine = sum(segment_velocity(kernel, square, a, a + i/256 * (b-a),
                                a + (i+1)/256 * (b-a)) for i in 0:255)
    @test segment_velocity(kernel, square, a, a, b) ≈ fine rtol=1e-5

    # Bulk CPU and KA hold the Fourier sources fixed as the real-space
    # correction varies with each target. A passive probe samples the edge.
    offset = SVector(-0.4, 0.)
    for straight in (false, true), box in (domain, square)
        source = PVContour([a, b, b+offset, a+offset], 1., zero(a), fill(straight, 4))
        probe = PVContour([SVector(0., 0.5)], 0.)
        prob = ContourProblem(kernel, box, [source, probe])
        reference = velocity(prob, vcat(source.nodes, probe.nodes))
        bulk = velocity!(similar(reference), prob)
        device = CD._ka_velocity!(similar(reference), prob, CPU())
        @test bulk ≈ reference rtol=1e-12
        @test device ≈ reference rtol=1e-12
    end
    clear_ewald_cache!()
end

@testset "SQG height vanishes at an exact diagonal midpoint" begin
    for (T, δ) in ((Float32, 1f-8), (Float64, 1e-17))
        a = SVector(zero(T), zero(T))
        b = SVector(T(1), T(6))
        x = b / 2
        k = SQGKernel(δ)
        exact = asinh(sqrt(37.) / (2Float64(δ))) / π
        v = segment_velocity(k, UnboundedDomain(), x, a, b)
        @test norm(v) ≈ exact rtol=2e-6
        @test segment_velocity(k, UnboundedDomain(), x, b, a) ≈ -v rtol=2e-6
        # Changing the length unit leaves both integrals unchanged, even
        # when the squared chord overflows or underflows.
        endpoint = asinh(sqrt(37.) / Float64(δ)) / (2π)
        for e in (T === Float32 ? (-80, 70) : (-550, 550))
            s = T(2)^e
            scaled = SQGKernel(s * δ)
            @test segment_velocity(scaled, UnboundedDomain(), s*x, a, s*b) ≈ v rtol=2e-6
            @test norm(segment_velocity(scaled, UnboundedDomain(), s*b, a, s*b)) ≈ endpoint rtol=2e-6
        end
        d = PeriodicDomain(one(T))
        cs = [PVContour([a, b], one(T), 2b)]
        p = ContourProblem(k, d, cs)
        expected = -log(-expm1(-π * Float64(δ) * sqrt(37.))) / π
        @test norm(velocity(p, x)) ≈ expected rtol=2e-5
        ka = CD._ka_velocity_at_state(DeviceContourState(cs), k, d, [x], CPU())
        @test norm(only(ka)) ≈ expected rtol=2e-5
    end
end
