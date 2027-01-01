@testset "Problem construction and validation" begin
    c = circular_patch(0.5, 32, 1.0)
    make(; kwargs...) = Problem(; contours=[c], dt=0.01, kwargs...)
    p = make()
    @test kernel(p) isa EulerKernel
    @test domain(p) isa UnboundedDomain
    @test p.stepper isa RK4Stepper
    @test occursin("EulerKernel", repr("text/plain", p.contour_problem))
    @test total_nodes(p) == nnodes(c) == 32
    @test_throws ArgumentError Problem(p.contour_problem, RK4Stepper(0.01f0, 32), nothing)
    @test kernel(make(kernel=:qg, Ld=0.25)) == QGKernel(0.25)
    @test kernel(make(kernel=:sqg, δ_sqg=0.01)) == SQGKernel(0.01)
    @test domain(make(domain=:periodic, Lx=2, Ly=3)) == PeriodicDomain(2.0, 3.0)
    for (preset, interval) in ((:standard, 5), (:conservative, 10), (:aggressive, 3))
        @test make(surgery=preset).surgery_params.n_surgery == interval
    end
    @test_throws ArgumentError surgery!(make(surgery=:none))

    sp = SurgeryParams(0.002, 0.01, 0.2, 1e-6, 5)
    p32 = make(T=Float32, surgery=sp)
    @test p32.surgery_params isa SurgeryParams{Float32}
    @test only(contours(p32)) isa PVContour{Float32}
    @test_throws ArgumentError ContourProblem(EulerKernel(), PeriodicDomain(1.0), contours(p32))
    @test_throws ArgumentError ContourProblem(two_layer_kernel(), UnboundedDomain(), [c])
    @test_throws ArgumentError MultiLayerContourProblem(two_layer_kernel(), UnboundedDomain(), ([c],))

    layers = ([c], PVContour{Float64}[])
    coupling = SMatrix{2,2}(-0.6, 0.2, 0.6, -0.2)
    options = (; kernel=:multilayer_qg, Ld=SVector(1/sqrt(0.8)), coupling, dt=0.01)
    m = Problem(; options..., layers, T=Float32)
    explicit = Problem(; options..., layers, layer_thicknesses=[0.5, 1.5])
    @test kernel(explicit).layer_thicknesses == SVector(0.5, 1.5)
    @test_throws ArgumentError Problem(; options..., layers, layer_thicknesses=[1.0])
    @test nlayers(m) == 2
    @test kernel(m).layer_thicknesses ≈ SVector(0.5f0, 1.5f0)
    @test contours(m) isa NTuple{2,Vector{PVContour{Float32}}}
    @test contours(m)[1][1].nodes !== c.nodes
    timestep!(m)
    @test isempty(contours(m)[2])
    @test occursin("Layer 2", repr("text/plain", m.contour_problem))
    @test_throws ArgumentError Problem(; options..., layers, contours=[c])
    @test_throws ArgumentError Problem(; options..., layers=[[c], [c]])
    @test_throws ArgumentError Problem(; options..., layers=([c],))

    # Missing parameters, unused options and mismatched storage must fail early.
    for opts in ((; kernel=:qg), (; kernel=:sqg), (; kernel=:unknown), (; Ld=1.0),
                 (; domain=:periodic), (; domain=:unknown), (; Lx=2, Ly=2),
                 (; kernel=:qg, Ld=1, beta=1), (; stepper=:unknown),
                 (; coupling), (; δ_sqg=0.01), (; dev=:gpu), (; stepper=:leapfrog))
        @test_throws ArgumentError make(; opts...)
    end
    @test_throws ArgumentError Problem(; contours=c, dt=0.01)
    @test_throws ArgumentError Problem(; dt=0.01)
    @test_throws ArgumentError circular_patch(1, 16, NaN)
    @test_throws ArgumentError rankine_vortex(1, 16, Inf)
    @test_throws ArgumentError LeapfrogStepper(0.01, 16)
    @test_throws ArgumentError RK4Stepper(0.01, -1)
    @test_throws ArgumentError SurgeryParams(0.01, 0.1, 0.05, 1e-6, 10)
    @test_throws ArgumentError SurgeryParams(0.01, 0.05, 0.1, 1e-6, 0)
    for x in (-1.0, 0.0, NaN, Inf)
        @test_throws ArgumentError QGKernel(x)
        @test_throws ArgumentError SQGKernel(x)
        @test_throws ArgumentError PeriodicDomain(1.0, x)
    end
    for ctor in (PVContour, PVContour{Float64}), flags in (falses(1), [false])
        @test_throws DimensionMismatch ctor(c.nodes, c.pv, c.wrap, flags)
    end
    c.nodes[1] = SVector(0.0, NaN)
    @test_throws ArgumentError make()
end

@testset "Snapshots and independent RK4 storage" begin
    cs = [circular_patch(1.0, 16, 1.0)]
    p = Problem(; contours=cs, dt=0.01)
    @test contours(p) === materialize_contours(p) === cs
    saved = only(snapshot_contours(p))
    cs[1].nodes[1] = SVector(2.0, 0.0)
    cs[1].corners[1] = true
    @test saved.nodes[1] == SVector(1.0, 0.0)
    @test !saved.corners[1]

    # reshape can give different Vector objects the same backing memory.
    for alias in (:both, :nodes, :corners)
        a = elliptical_patch(1.0, 0.5, 32, 1.0)
        nodes = alias == :corners ? copy(a.nodes) : vec(reshape(a.nodes, 4, 8))
        flags = alias == :nodes ? falses(32) : vec(reshape(a.corners, 4, 8))
        b = PVContour(nodes, -1.0, a.wrap, flags)
        inputs = ([a], [b])
        m = MultiLayerContourProblem(two_layer_kernel(), UnboundedDomain(), inputs)
        left, right = map(only, contours(m))
        @test contours(m)[1] === inputs[1]
        @test contours(m)[2] !== inputs[2]
        @test !Base.mightalias(left.nodes, right.nodes)
        snapshot = snapshot_contours(m)
        timestep!(m, RK4Stepper(0.05, total_nodes(m)))
        y1, y2 = left.nodes[1][2], right.nodes[1][2]
        @test y1 > 0 > y2
        @test y1 ≈ -y2
        @test all(iszero(only(layer).nodes[1][2]) for layer in snapshot)
        # mightalias can miss shared BitVector storage on older Julia releases.
        right.corners[1] = true
        @test !left.corners[1]
    end
    layers = (cs, cs)
    m = MultiLayerContourProblem(two_layer_kernel(), UnboundedDomain(), layers)
    @test contours(m)[1] !== contours(m)[2]
    q = ContourProblem(EulerKernel(), UnboundedDomain(), [saved, saved])
    @test !Base.mightalias(contours(q)[1].nodes, contours(q)[2].nodes)

    d = PeriodicDomain(1.0)
    k = BetaPlaneQGKernel(1.0, 0.3, beta_staircase(1.0, d, 3; nodes_per_contour=8))
    ref = k.reference_contours
    before = deepcopy(ref)
    patch = circular_patch(0.16, 16, 2.0; cx=0.2, cy=0.25)
    live = ContourProblem(k, d, [ref; patch])
    @test last(contours(live)).nodes === patch.nodes
    @test contours(live)[1].corners !== ref[1].corners
    evolve!(live, RK4Stepper(0.01, total_nodes(live)), nothing; nsteps=2)
    @test all(a.nodes == b.nodes for (a,b) in zip(ref, before))
    @test contours(live)[1].nodes != ref[1].nodes
end

@testset "Geometric diagnostics" begin
    disk = Problem(; contours=rankine_vortex(1.0, 128, 2π), dt=0.01)
    @test energy(disk) ≈ π/4 rtol=1e-6   # Γ = 2π, so the PV jump is 2.
    @test circulation(disk) ≈ 2π rtol=5e-4
    @test enstrophy(disk) ≈ 2π rtol=5e-4
    @test angular_momentum(disk) ≈ π rtol=1e-3
    @test only(vortex_area(disk)) ≈ π rtol=5e-4
    for (s, shift) in ((1e-9, 0.0), (1.0, 1e8))
        offset = SVector(shift, -shift)
        v = SVector{2,Float64}[(0,0), (2,0), (1,1), (0,1)]
        c = PVContour([offset + s*x for x in v], 1.0)
        @test vortex_area(c) ≈ 1.5s^2 rtol=10eps()
        @test (centroid(c) - offset)/s ≈ SVector(7/9, 4/9) atol=2e-8
        @test all(isapprox.(ellipse_moments(c), ellipse_moments(PVContour(v, 1.0)); rtol=1e-7))
    end
    point = PVContour(fill(SVector(1.0, 1.0), 3), 1.0)
    @test iszero(vortex_area(point))
    @test centroid(point) == point.nodes[1]
    @test ellipse_moments(point) == (1.0, 0.0)

    @testset "Float32 thin polygons keep their moments under refinement" begin
        for n in (128, 8192), theta in (0, π / 4)
            c = elliptical_patch(1, 0.001, n, 1; θ=theta, T=Float32)
            ratio, angle = ellipse_moments(c)
            @test ratio isa Float32
            @test ratio ≈ 1000 rtol=2e-5
            @test angle ≈ theta atol=1e-6
        end
        h = 1f-4
        for n in (2, 1024)
            # Extra vertices on part of one edge change the mean of the
            # vertices but leave the enclosed region and its centroid fixed.
            nodes = [SVector(Float32(j / (4n)), 0f0) for j in 0:n-1]
            append!(nodes, [SVector(1f0, 0f0), SVector(1f0, h), SVector(0f0, h)])
            c = PVContour(nodes, 1f0)
            @test all(isapprox.(centroid(c), SVector(0.5f0, h / 2); rtol=1f-5))
            @test ellipse_moments(c)[1] ≈ 1/h rtol=1e-5
        end
    end
end

@testset "Signed moments survive translation and extreme scales" begin
    # Net circulation and first moment vanish. Only the two outer
    # squares' squared offsets contribute, regardless of the origin.
    for (T, x) in ((Float32, 2^14), (Float64, 10^9))
        cs = [rectangle_patch(x+i, x+i+1, 0, 1, 1, q; T) for (i,q) in ((-2,1),(0,-2),(2,1))]
        p = ContourProblem(EulerKernel(), UnboundedDomain(), cs)
        @test angular_momentum(p) == CD._state_angular_momentum(DeviceContourState(cs)) == 8
    end
    for (s,q) in ((1f20,1f-25), (1f-24,1f24), (1f10,1f-12), (1f-12,1f12))
        cs = [rectangle_patch(0, s, 0, s, 1, q; T=Float32)]
        p, state = ContourProblem(EulerKernel(), UnboundedDomain(), cs), DeviceContourState(cs)
        Γ = Float64(q) * Float64(s)^2
        @test circulation(p) == CD._state_circulation(state) ≈ Γ
        moment = 2Γ * Float64(s)^2 / 3
        if floatmin(Float32) <= moment <= floatmax(Float32)
            @test angular_momentum(p) == CD._state_angular_momentum(state) ≈ moment
        end
    end
end

@testset "Enstrophy avoids intermediate exponent overflow and underflow" begin
    for (q, s) in ((1f20, 1f-10), (1f-25, 1f10), (1e160, 1e-12))
        T = typeof(q)
        v = SVector{2,T}[(0,0), (s,0), (s,s), (0,s)]
        front = PVContour(SVector{2,T}[(-1,0), (0,0)], q, SVector{2,T}(2,0))
        d = PeriodicDomain(one(T))
        k = two_layer_kernel(one(T))
        @test iszero(enstrophy(ContourProblem(EulerKernel(),d,[front])))
        for (sign, vertices) in ((1,v), (-1,reverse(v)))
            patch = PVContour(vertices, q)
            expected = T(sign * (BigFloat(q)*s)^2/2)
            @test isfinite(expected) && !iszero(expected)
            p = ContourProblem(EulerKernel(), UnboundedDomain(), [patch])
            @test enstrophy(p) ≈ expected rtol=10eps(T)
            @test enstrophy(MultiLayerContourProblem(k,d,([patch],[front]))) ≈ expected rtol=10eps(T)
            state = DeviceContourState([patch,front])
            @test CD._state_enstrophy(state) ≈ expected rtol=10eps(T)
        end
    end
end

@testset "Periodic wrapping and valid windings" begin
    for T in (Float32, Float64)
        d = PeriodicDomain(one(T))
        c = circular_patch(0.2, 32, 1; cx=1.9, cy=-2.25, T)
        original = copy(c.nodes)
        wrap_nodes!(ContourProblem(EulerKernel(), d, [c]))
        @test c.nodes ≈ [x + SVector{2,T}(-2, 2) for x in original]

        shifted = circular_patch(0.2, 32, 1; cx=1.9, cy=-2.25, T)
        layers = ([shifted], PVContour{T}[])
        m = MultiLayerContourProblem(two_layer_kernel(one(T)), d, layers)
        wrap_nodes!(m)
        @test shifted.nodes ≈ c.nodes
        @test only(vortex_area(m)[1]) ≈ vortex_area(c)

        # Folding a wide patch relative to its first node can nearly cancel its area.
        for dx in (zero(T), 12eps(T))
            v = SVector{2,T}[(-.625,-.25), (.125,-.25), (.625+dx,.253), (-.625,.253)]
            patch = PVContour(copy(v), one(T))
            p = ContourProblem(EulerKernel(), d, [patch])
            state = DeviceContourState([patch])
            for _ in 1:2
                wrap_nodes!(p)
                CD._wrap_state_nodes!(state, d, CPU())
                @test patch.nodes == v == only(materialize_contours(state)).nodes
            end
        end

        front = PVContour(c.nodes[1:2], one(T), SVector{2,T}(2, 0))
        @test is_spanning(front)
        @test next_node(front, 2) == front.nodes[1] + front.wrap
        @test_throws ArgumentError ContourProblem(EulerKernel(), UnboundedDomain(), [front])
        @test_throws ArgumentError ContourProblem(EulerKernel(), PeriodicDomain(T(1.3)), [front])
        fractional = T === Float32 ? T(5e-4) : T(1e-8)
        for wrap in (SVector(fractional, zero(T)), SVector(T(2000), T(2) + fractional))
            bad = PVContour(c.nodes, one(T), wrap)
            @test_throws ArgumentError ContourProblem(EulerKernel(), d, [bad])
        end
        single = PVContour(c.nodes[1:1], one(T), front.wrap)
        @test_throws ArgumentError ContourProblem(EulerKernel(), d, [single])
    end
end

@testset "Evolution, callback schedules and buffer growth" begin
    p = Problem(; contours=[elliptical_patch(1, 0.5, 16, 1)], dt=0.001, surgery=:none)
    steps = Int[]
    function sample(prob, i)
        @test kernel(prob) === kernel(p) && domain(prob) === domain(p)
        push!(steps, i)
        if i == 1
            c = only(contours(prob))
            insert!(c.nodes, 2, (c.nodes[1] + c.nodes[2])/2)
            insert!(c.corners, 2, false)
        end
    end
    evolve!(p; nsteps=3, callbacks=Iterators.Stateful([sample]))
    evolve!(p; nsteps=2, callbacks=sample, step_offset=3, run_initial_callbacks=false)
    @test steps == collect(0:5)
    @test total_nodes(p) == length(p.stepper.k1) == length(p.stepper.nodes_buf) == 17
    @test_throws ArgumentError evolve!(p; nsteps=-1)
    @test_throws ArgumentError evolve!(p; nsteps=1, step_offset=-1)
    @test_throws ArgumentError evolve!(p; nsteps=1, step_offset=typemax(Int))
end

@testset "Threaded velocity and workspace isolation" begin
    cs = [circular_patch(1, 96, 1), elliptical_patch(0.8, 0.4, 96, -0.75; cx=2.5)]
    ws = ExecutionWorkspace()
    p = Problem(; contours=cs, dt=0.01, workspace=ws)
    @test execution_workspace(p) === ws
    xs = vcat((c.nodes for c in cs)...)
    reference = [velocity(p, x) for x in xs]
    @test velocity!(similar(xs), p) ≈ reference
    state = DeviceContourState(cs)
    buf = similar(xs)
    CD._ka_velocity_from_state!(buf, state, kernel(p), domain(p), CPU(); workspace=ws)
    @test buf ≈ reference
    @test !isempty(ws.buffers)
    clear_state_workspace_cache!(p)
    @test isempty(ws.buffers)
    @test velocity!(buf, p) ≈ reference

    layers = ([cs[1]], [cs[2]])
    k = MultiLayerQGKernel(SVector(1.0), SMatrix{2,2}(-0.75, 0.25, 0.75, -0.25))
    first = MultiLayerContourProblem(two_layer_kernel(), UnboundedDomain(), layers; workspace=ws)
    second = MultiLayerContourProblem(k, UnboundedDomain(), layers; workspace=ws)
    ref = MultiLayerContourProblem(k, UnboundedDomain(), layers)
    @test execution_workspace(ref) !== ws
    # Reusing a workspace must invalidate the previous modal transforms.
    velocity(first, xs[1])
    @test all(isapprox.(velocity(second, xs[1]), velocity(ref, xs[1]); rtol=1e-12))
    # Reusable buffers may have spare capacity after a topology change.
    marker = SVector(123.0, -456.0)
    bulk = map(c -> fill(marker, nnodes(c) + 1), Tuple(cs))
    @test velocity!(bulk, second) === bulk
    for i in 1:2
        @test bulk[i][1:end-1] ≈ [velocity(ref, x)[i] for x in cs[i].nodes]
        @test last(bulk[i]) == marker
    end
    @test_throws DimensionMismatch velocity!((bulk[1][3:end], bulk[2]), second)

    d = PeriodicDomain(3.0)
    stairs = beta_staircase(1.0, d, 6; nodes_per_contour=8)
    beta = ContourProblem(BetaPlaneQGKernel(1.0, 1.0, stairs), d, [deepcopy(stairs); cs[1]])
    for prob in (second, beta)
        points = xs[1:32]
        expected = [velocity(prob, x) for x in points]
        actual = similar(expected)
        Threads.@threads for i in eachindex(points)
            actual[i] = velocity(prob, points[i])
        end
        @test actual == expected
    end
end
