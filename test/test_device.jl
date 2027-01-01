# The CPU backend exercises the same packed kernels as CUDA. Compare both
# with the direct contour solver, including after changes to the host copy.
function check_contours(actual, expected; tol=1e-10)
    @test length(actual) == length(expected)
    for (a, b) in zip(actual, expected)
        @test (a.pv, a.wrap, a.corners) == (b.pv, b.wrap, b.corners)
        @test length(a.nodes) == length(b.nodes) &&
              all(isapprox.(a.nodes, b.nodes; rtol=tol, atol=tol))
    end
end

function check_fields(cs::Vector{PVContour{T}}, k, d, dev) where {T}
    p = ContourProblem(k, d, deepcopy(cs))
    n = total_nodes(p)
    expected = velocity!(zeros(SVector{2,T}, n), p)
    points = SVector{2,T}[(0.13, -0.17), (-0.42, 0.33), (0.61, 0.05)]
    probes = [velocity(p, x) for x in points]
    @test velocity(p, points) ≈ probes
    tol = T === Float32 ? 1e-4 : (dev isa CPU ? 1e-12 : 1e-8)
    if dev isa CPU
        state = DeviceContourState(cs, dev)
        actual = similar(expected)
        CD._ka_velocity_from_state!(actual, state, k, d, dev)
        batch = CD._ka_velocity_at_state(state, k, d, points, dev)
        @test CD._ka_velocity_at_state(state, k, d, first(points), dev) ≈
              first(batch) rtol=tol atol=tol
    else
        gpu = ContourProblem(k, d, deepcopy(cs); dev)
        gpu.contours[1].nodes[1] = SVector{2,T}(99, 99)
        buf = device_zeros(dev, SVector{2,T}, n)
        @test !(buf isa Vector)
        velocity!(buf, gpu)
        actual = to_cpu(buf)
        batch = velocity(gpu, points)
        mixed = T === Float64 ? Float32.(first(points)) : Float64.(first(points))
        @test velocity(gpu, mixed) ≈ velocity(p, mixed) rtol=tol atol=tol
        @test only(velocity(gpu, [mixed])) ≈ velocity(p, mixed) rtol=tol atol=tol
        @test isempty(velocity(gpu, empty(points)))
        if !(k isa BetaPlaneQGKernel)
            atol, rtol = T === Float32 ? (1e-5, 1e-4) : (1e-10, 1e-10)
            @test energy(gpu) ≈ energy(p) rtol=max(1e-7, rtol) atol=atol
            for diagnostic in (vortex_area, circulation, enstrophy, angular_momentum)
                @test diagnostic(gpu) ≈ diagnostic(p) rtol=rtol atol=atol
            end
        end
    end
    @test all(isapprox.(actual, expected; rtol=tol, atol=tol))
    @test batch isa Vector{SVector{2,T}}
    @test all(isapprox.(batch, probes; rtol=tol, atol=tol))
end

function check_kernels(dev)
    @testset "Node and point velocity ($dev, $T)" for T in (Float32, Float64)
        cs = [circular_patch(0.35, 24, 1.0; T), circular_patch(0.18, 16, -0.4; cx=0.9, cy=-0.35, T)]
        box = PeriodicDomain(T(2))
        for k in (EulerKernel(), QGKernel(T(1.25)), SQGKernel(T(0.02))),
            d in (UnboundedDomain(), box)
            check_fields(cs, k, d, dev)
        end
        check_fields(cs, SQGKernel(one(T)), PeriodicDomain(T(2), T(3)), dev)
        stairs = beta_staircase(T(0.4), box, 4; nodes_per_contour=8)
        k = BetaPlaneQGKernel(T(0.4), one(T), stairs)
        check_fields([deepcopy(stairs); cs[1]], k, box, dev)
    end
end

function check_layers(k, d, layers, dev)
    p = MultiLayerContourProblem(k, d, deepcopy(layers))
    expected = map(cs -> zeros(SVector{2,Float64}, sum(nnodes, cs; init=0)), layers)
    velocity!(expected, p)
    actual = map(similar, expected)
    xs = [SVector(0.1, -0.15), SVector(-0.42, 0.33)]
    dt = 0.001
    stepper = RK4Stepper(dt, total_nodes(p); dev)
    if dev isa CPU
        states = map(cs -> DeviceContourState(cs, dev), layers)
        CD._ka_multilayer_velocity_to_host!(actual, states, k, d, dev)
        bad = (actual[1][2:end], Base.tail(actual)...)
        @test_throws DimensionMismatch CD._ka_multilayer_velocity_to_host!(bad, states, k, d, dev)
        batch = CD._ka_multilayer_velocity_at_states(states, k, d, xs, dev)
        H = CD._ka_multilayer_energy_from_states(states, k, d, dev)
        CD._rk4_multilayer_state_step!(states, k, d, stepper, dev)
        stepped = map(materialize_contours, states)
    else
        gpu = MultiLayerContourProblem(k, d, deepcopy(layers); dev)
        gpu.layers[1][1].nodes[1] = SVector(99.0, 99.0)
        velocity!(actual, gpu)
        batch = velocity(gpu, xs)
        H = energy(gpu)
        mixed = Float32.(first(xs))
        @test all(isapprox.(velocity(gpu, mixed), velocity(p, mixed); rtol=1e-8, atol=1e-8))
        @test all(isapprox.(vortex_area(gpu), vortex_area(p); rtol=1e-10, atol=1e-10))
        for diagnostic in (circulation, enstrophy, angular_momentum)
            @test diagnostic(gpu) ≈ diagnostic(p) rtol=1e-10 atol=1e-10
        end
        timestep!(gpu, stepper)
        stepped = materialize_contours(gpu)
    end
    @test H ≈ energy(p) rtol=1e-7 atol=1e-10
    @test length(batch) == length(xs)
    for (v, x) in zip(batch, xs)
        @test all(isapprox.(v, velocity(p, x); rtol=1e-8, atol=1e-8))
    end
    timestep!(p, RK4Stepper(dt, total_nodes(p)))
    for i in eachindex(layers)
        @test all(isapprox.(actual[i], expected[i]; rtol=1e-8, atol=1e-8))
        check_contours(stepped[i], p.layers[i]; tol=1e-8)
    end
end

function check_multilayer(dev)
    @testset "Multilayer velocity, energy, stepping and surgery ($dev)" begin
        a = [circular_patch(0.3, 16, 1.0)]
        b = [circular_patch(0.2, 12, -0.5; cx=0.6)]
        d = PeriodicDomain(2.0)
        k = two_layer_kernel()
        check_layers(k, d, (a, b), dev)
        check_layers(k, UnboundedDomain(), (a, b), dev)
        if dev isa CPU
            # Unequal couplings distinguish the mode transform from its transpose.
            f, g = (2.5 + sqrt(11/12)) / 2, (2.5 - sqrt(11/12)) / 2
            C = SMatrix{3,3}(-f, f, 0.0, f, -(f+g), g, 0.0, g, -g)
            k3 = MultiLayerQGKernel(SVector(1.0, 0.5), C)
            check_layers(k3, UnboundedDomain(), (a, PVContour{Float64}[], b), dev)
        end

        seam = [rectangle_patch(1.2, 1.99, -0.5, 0.5, 8, 1.0),
                rectangle_patch(-1.99, -1.2, -0.5, 0.5, 8, 1.0)]
        params = SurgeryParams(0.03, 0.12, 0.25, 1e-8, 10)
        p = MultiLayerContourProblem(k, d, deepcopy((seam, b)))
        surgery!(p, params)
        @test length(p.layers[1]) == 1
        if dev isa CPU
            states = map(cs -> DeviceContourState(cs, dev), (seam, b))
            CD._device_multilayer_surgery!(states, params, d, dev)
            actual = map(materialize_contours, states)
        else
            gpu = MultiLayerContourProblem(k, d, deepcopy((seam, b)); dev)
            surgery!(gpu, params)
            actual = materialize_contours(gpu)
        end
        for i in 1:2
            check_contours(actual[i], p.layers[i]; tol=1e-8)
        end
    end
end

if selected("device")
    @testset "Packed topology and diagnostics" begin
        if Base.get_extension(CD, :ContourDynamicsCUDAExt) === nothing
            @test_throws "CUDA.jl" device_array(GPU())
        end
        d = PeriodicDomain(1.0)
        shifted = circular_patch(0.2, 12, 1.0; cx=2.2, cy=-2.1)
        front = PVContour(SVector{2,Float64}[(-1, 0), (0, 0.1), (0.5, 0.2)],
                          -0.5, SVector(2.0, 0.0), Bool[1, 0, 1])
        cs = [shifted, front]
        p = ContourProblem(EulerKernel(), d, deepcopy(cs))
        state = DeviceContourState(cs, CPU())
        pop!(shifted.nodes)
        @test state.offsets == [1, 13]
        @test state.lengths == [12, 3]
        check_contours(materialize_contours(state), p.contours)
        @test CD._state_vortex_area(state) ≈ vortex_area(p)
        @test CD._state_circulation(state) ≈ circulation(p)
        @test CD._state_enstrophy(state) ≈ enstrophy(p)
        @test CD._state_angular_momentum(state) ≈ angular_momentum(p)
        wrap_nodes!(p)
        CD._wrap_state_nodes!(state, d, CPU())
        check_contours(materialize_contours(state), p.contours)
    end

    @testset "Energy ignores open, degenerate and empty inputs" for T in (Float32, Float64)
        patch = circular_patch(0.25, 6, one(T); T)
        short = PVContour(patch.nodes[1:2], T(3))
        front = PVContour(copy(patch.nodes), T(2), SVector{2,T}(4, 0))
        workspace = ExecutionWorkspace(T)
        tol = T === Float32 ? 2e-5 : 1e-7
        for d in (UnboundedDomain(), PeriodicDomain(T(2))),
            k in (EulerKernel(), QGKernel(T(1.25)), SQGKernel(T(0.02)))
            H = energy(ContourProblem(k, d, [patch]))
            for (cs, ref) in (([short, patch, front], H), ([short, front], zero(T)),
                              (PVContour{T}[], zero(T)))
                for source in (cs, DeviceContourState(cs, CPU()))
                    @test CD._ka_energy_from_state(source, k, d, CPU(); workspace) ≈
                          ref rtol=tol atol=eps(T)
                end
            end
        end
    end

    @testset "Packed RK4 agrees with CPU stepping" begin
        cs = [circular_patch(0.35, 18, 1.0), circular_patch(0.18, 12, -0.4; cx=0.7)]
        k, d = EulerKernel(), UnboundedDomain()
        p = ContourProblem(k, d, deepcopy(cs))
        state = DeviceContourState(cs, CPU())
        timestep!(p, RK4Stepper(0.002, total_nodes(p)))
        CD._rk4_state_step!(state, k, d, RK4Stepper(0.002, total_nodes(p)), CPU())
        check_contours(materialize_contours(state), p.contours)
    end
    check_kernels(CPU())
    check_multilayer(CPU())
end

if selected("hardware")
    Base.find_package("CUDA") === nothing && error("hardware tests require CUDA.jl")
    import CUDA
    CUDA.functional() || error("hardware tests require a functional CUDA device")
    CUDA.allowscalar(false)
    if Base.find_package("JLD2") !== nothing
        import JLD2
    end

    check_kernels(GPU())
    check_multilayer(GPU())
    @testset "CUDA evolution keeps authoritative state on the device" begin
        cs = [circular_patch(0.5, 64, 1.0), circular_patch(0.2, 32, -0.6; cx=0.9, cy=-0.3)]
        params = SurgeryParams(0.002, 0.01, 0.2, 1e-8, 1)
        cpu = ContourProblem(EulerKernel(), UnboundedDomain(), deepcopy(cs))
        gpu = ContourProblem(EulerKernel(), UnboundedDomain(), deepcopy(cs); dev=GPU())
        n = total_nodes(cpu)
        pop!(gpu.contours[1].nodes)
        @test total_nodes(gpu) == n
        @test_throws ErrorException contours(gpu)
        stepper = RK4Stepper(0.01, n; dev=GPU())
        evolve!(cpu, RK4Stepper(0.01, n), params; nsteps=10)
        evolve!(gpu, stepper, params; nsteps=10)
        @test !(stepper.k1 isa Vector)
        @test length(stepper.k1) == total_nodes(gpu) == total_nodes(cpu)
        @test circulation(gpu) ≈ circulation(cpu) rtol=1e-6
        check_contours(materialize_contours(gpu), cpu.contours; tol=1e-6)
        if Base.get_extension(CD, :ContourDynamicsJLD2Ext) !== nothing
            mktempdir() do dir
                path = joinpath(dir, "gpu.jld2")
                save_snapshot(path, gpu, 10; diagnostics=false)
                check_contours(load_snapshot(path, 10).contours, materialize_contours(gpu))
            end
        end
    end
end

if selected("performance")
    function allocation_bytes(f)
        f()
        f()
        return @allocated f()
    end

    @testset "Steady-state allocations and type inference" begin
        c = circular_patch(0.5, 64, 2π)
        d = UnboundedDomain()
        v = similar(c.nodes)
        for k in (EulerKernel(), QGKernel(1.0))
            p = ContourProblem(k, d, [c])
            @test @inferred(velocity!(v, p)) === v
            @test allocation_bytes(() -> velocity!(v, p)) <= 128
            @test allocation_bytes(() -> velocity(p, SVector(0.1, 0.2))) <= 64
        end
        # Stay below the threaded diagnostic threshold to isolate solver allocations.
        qg = ContourProblem(QGKernel(1.0), d, [circular_patch(0.5, 32, 2π)])
        @test allocation_bytes(() -> energy(qg)) <= 64
        periodic = ContourProblem(EulerKernel(), PeriodicDomain(4.0), [c])
        # Julia 1.12 and later elide a 64-byte box on a cache hit.
        @test allocation_bytes(() -> velocity!(v, periodic)) <= (VERSION >= v"1.12" ? 16 : 64)
        p2 = MultiLayerContourProblem(two_layer_kernel(), d,
                                      ([c], [circular_patch(0.3, 64, -1.0; cy=1.0)]))
        v2 = (v, similar(v))
        @test @inferred(velocity!(v2, p2)) === v2
        @test allocation_bytes(() -> velocity!(v2, p2)) <= 32
    end

    @testset "Packed workspace reuse as node count grows" begin
        function workspace_bytes(n)
            d, k = UnboundedDomain(), two_layer_kernel()
            a = DeviceContourState([circular_patch(0.3, n, 1.0)])
            b = DeviceContourState([circular_patch(0.2, n, -0.5; cx=0.6)])
            v = ntuple(_ -> zeros(SVector{2,Float64}, n), 2)
            return (
                allocation_bytes(() -> CD._ka_energy_from_state(a, EulerKernel(), d, CPU())),
                allocation_bytes(() -> CD._ka_multilayer_energy_from_states((a, b), k, d, CPU())),
                allocation_bytes(() -> CD._ka_multilayer_velocity_to_host!(v, (a, b), k, d, CPU())),
            )
        end
        small, large = workspace_bytes(16), workspace_bytes(128)
        # Above the threading threshold the CPU backend may spawn one task per thread.
        slack = Threads.nthreads() == 1 ? 0 : 2048 * Threads.nthreads()
        for i in eachindex(small)
            @test small[i] <= 16_384
            @test large[i] <= small[i] + 512 + slack
        end

        # A boxed launch argument used to increase allocations even in serial.
        function beta_bytes(n)
            d = PeriodicDomain(2.0)
            stairs = beta_staircase(0.4, d, 4; nodes_per_contour=8)
            k = BetaPlaneQGKernel(0.4, 1.0, stairs)
            state = DeviceContourState([stairs; circular_patch(0.25, n, 2π)])
            v = zeros(SVector{2,Float64}, length(state.x))
            allocation_bytes(() -> CD._ka_velocity_from_state!(v, state, k, d, CPU()))
        end
        base = beta_bytes(16)
        @test base <= 4096
        @test beta_bytes(256) <= base + slack
    end
end
