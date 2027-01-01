# Dependencies are optional for the default run. An explicitly selected
# integration must load its extension and exercise the public entry points.
if test_extension("jld2", "JLD2")
    using JLD2
    struct UnserializableKernel <: CD.AbstractKernel end

    @testset "JLD2 snapshots and restarts" begin
        @test Base.get_extension(CD, :ContourDynamicsJLD2Ext) !== nothing
        same(a, b) = a.nodes == b.nodes && a.pv == b.pv && a.wrap == b.wrap && a.corners == b.corners
        for opts in ((;), (; save_every=10, save_dt=0.1, dt=0.01),
                     (; save_every=1, dt=Inf), (; save_dt=1e308, dt=1e-308))
            @test_throws ArgumentError jld2_recorder("unused.jld2"; opts...)
        end

        mktempdir() do dir
            file = joinpath(dir, "layers.jld2")
            c = circular_patch(0.4, 32, 1.0)
            c.corners[3] = true
            p = ContourProblem(EulerKernel(), UnboundedDomain(), [c])
            @test_throws ArgumentError save_snapshot(file, p, -1)
            save_snapshot(file, p, 3; dt=0.02)
            saved = load_snapshot(file, 3)
            @test saved.time ≈ 0.06
            @test same(only(saved.contours), c)
            @test saved.diagnostics.circulation ≈ circulation(p)
            @test saved.diagnostics.enstrophy ≈ enstrophy(p)

            for k in (QGKernel(0.8), SQGKernel(0.03))
                p = ContourProblem(k, PeriodicDomain(2.0), [c])
                save_snapshot(file, p, 3; diagnostics=false)
                q = load_problem(file, 3)
                @test kernel(q) == k && domain(q) == domain(p)
                @test same(only(contours(q)), c)
            end

            # Overwrite the same step with different topology.
            H = SVector(0.3, 1.7)
            f, g = 2.0, 2H[1]/H[2]
            k = MultiLayerQGKernel(SVector(1/sqrt(f+g)), SMatrix{2,2}(-f,g,f,-g), H)
            layers = ([c], [circular_patch(0.3, 16, -1.0; cx=0.5)])
            multi = MultiLayerContourProblem(k, UnboundedDomain(), layers)
            save_snapshot(file, multi, 3)
            data = only(load_simulation(file))
            @test all(same.(only.(data.layers), only.(layers)))
            @test JLD2.load(file, "step_000003/metadata/kernel_layer_thicknesses") == collect(H)
            @test_throws ArgumentError load_problem(file, 3)
        end

        for T in (Float32, Float64)
            mktempdir() do dir
                file = joinpath(dir, "beta.jld2")
                d = PeriodicDomain(T(2.5), T(1.5))
                ref = beta_staircase(T(0.4), d, 4; nodes_per_contour=8)
                k = BetaPlaneQGKernel(T(0.4), T(0.9), ref)
                live = deepcopy(ref)
                live[1].nodes[2] += SVector{2,T}(0, 0.025)
                push!(live, circular_patch(0.2, 12, 0.7; cx=0.3, cy=0.4, T))
                p = ContourProblem(k, d, live)
                save_snapshot(file, p, 7; diagnostics=false)
                q = load_problem(file, 7)
                @test kernel(q) isa BetaPlaneQGKernel{T}
                @test domain(q) == d
                @test all(same.(kernel(q).reference_contours, ref))
                @test all(same.(contours(q), live))
                for prob in (p, q)
                    timestep!(prob, RK4Stepper(T(0.0005), total_nodes(prob)))
                end
                @test all(same.(contours(q), contours(p)))

                # Legacy snapshots can recover live geometry but lack the frozen staircase.
                jldopen(file, "r+") do f
                    delete!(f["step_000007/metadata"], "kernel_reference_geometry")
                end
                @test length(load_snapshot(file, 7).contours) == length(live)
                @test_throws ArgumentError load_problem(file, 7)
            end
        end
    end

    @testset "Recorders preserve checkpoint history" begin
        mktempdir() do dir
            file = joinpath(dir, "batched.jld2")
            p = Problem(; contours=[circular_patch(1, 8, 1)], dt=0.01, surgery=:none)
            rec = jld2_recorder(file; save_dt=0.02, dt=0.01)
            evolve!(p; nsteps=4, callbacks=rec)
            evolve!(p; nsteps=4, callbacks=rec, step_offset=4)
            @test [s.step for s in load_simulation(file)] == collect(0:2:8)
            jldopen(file, "a+") do f
                f["step_size"] = 0.01
            end
            evolve!(p; nsteps=2, callbacks=rec)
            @test [s.step for s in load_simulation(file)] == [0, 2]
            @test JLD2.load(file, "step_size") == 0.01
        end

        for mode in (:direct, :wrapped, :batch)
            mktempdir() do dir
                file = joinpath(dir, "continued.jld2")
                p = Problem(; contours=[elliptical_patch(1, 0.5, 16, 1)], dt=0.1, surgery=:none)
                recorder(dt; every=1) = jld2_recorder(file; save_every=every, dt,
                                                       append=true, diagnostics=false)
                old = recorder(0.1)
                evolve!(p; nsteps=1, callbacks=old)
                q = load_problem(file, 1)
                evolve!(q, RK4Stepper(0.01, 16), nothing; nsteps=3, step_offset=1,
                        callbacks=recorder(0.01))
                original = read(file)
                if mode == :direct
                    @test_throws ArgumentError old(p, 2)
                elseif mode == :wrapped
                    @test_throws ArgumentError evolve!(p; nsteps=1, step_offset=1,
                        run_initial_callbacks=false, callbacks=(p,i) -> old(p,i))
                else
                    seen = Int[]
                    actions = Iterators.Stateful(((p,i) -> push!(seen, i), old))
                    nodes = copy(only(contours(p)).nodes)
                    @test_throws ArgumentError evolve!(p; nsteps=1, step_offset=1,
                        run_initial_callbacks=false, callbacks=actions)
                    @test isempty(seen)
                    @test only(contours(p)).nodes == nodes
                end
                @test read(file) == original
                old(q, 5)
                @test [s.time for s in load_simulation(file)] ≈ [0, 0.1, 0.11, 0.12, 0.13, 0.23]
                save_snapshot(file, q, 5; dt=0.08)
                old(q, 6)
                @test load_snapshot(file, 6).time ≈ 0.5
                sparse = recorder(0.01; every=2)
                sparse(q, 8)
                old(q, 10)
                @test_throws ArgumentError sparse(q, 9)
            end
        end
    end

    @testset "Rejected snapshots preserve the previous run" begin
        mktempdir() do dir
            file = joinpath(dir, "previous.jld2")
            run(k) = ContourProblem(k, UnboundedDomain(), [circular_patch(1, 8, 1)])
            p, bad = run(EulerKernel()), run(UnserializableKernel())
            rec = jld2_recorder(file; save_every=1, dt=0.5, diagnostics=false)
            save_snapshot(file, p, 0; dt=0.5)
            save_snapshot(file, p, 1; dt=0.5)
            original = read(file)
            @test_throws ArgumentError rec(p, -1)
            @test_throws ArgumentError rec(bad, 1)
            @test_throws ArgumentError save_snapshot(file, bad, 1; diagnostics=false)
            # Simulate a failure after a serializer has already written data.
            ext = Base.get_extension(CD, :ContourDynamicsJLD2Ext)
            for fresh in (false, true)
                @test_throws ErrorException ext._commit_snapshot(file, "step_000001", fresh) do g
                    g["step"] = 1
                    error("incomplete snapshot")
                end
            end
            for dt in (NaN, -1.0, floatmax(Float64))
                @test_throws ArgumentError save_snapshot(file, p, 2; dt)
            end
            @test_throws OverflowError save_snapshot(file, p, 2; dt=typemax(Int))
            @test read(file) == original
            rec(p, Int32(2))
            @test [(s.step, s.time) for s in load_simulation(file)] == [(2, 1.0)]
            jldopen(file, "a+") do f
                g = JLD2.Group(f, "step_000003")
                g["step"], g["time"] = 3, NaN
            end
            @test_throws ArgumentError jld2_recorder(file; save_every=1, dt=0.5, append=true)(p, 4)
        end
    end

    @testset "Continuation times start at the saved checkpoint" begin
        for initial in (true, false), new_dt in (0.01, nothing)
            mktempdir() do dir
                file = joinpath(dir, "restart.jld2")
                p = ContourProblem(EulerKernel(), UnboundedDomain(), [circular_patch(1, 8, 1)])
                rec = jld2_recorder(file; save_every=1, dt=0.1, diagnostics=false)
                evolve!(p, RK4Stepper(0.1, 8), nothing; nsteps=4, callbacks=rec)
                resumed = load_problem(file, 4)
                cont = jld2_recorder(file; save_every=1, dt=new_dt, append=true, diagnostics=false)
                evolve!(resumed, RK4Stepper(0.01, 8), nothing; nsteps=2, step_offset=4,
                        run_initial_callbacks=initial, callbacks=cont)
                times = [s.time for s in load_simulation(file)]
                @test times[1:5] == [i * 0.1 for i in 0:4]
                if new_dt === nothing
                    @test all(isnothing, times[6:7])
                    before = read(file)
                    later = jld2_recorder(file; save_every=1, dt=0.01, append=true, diagnostics=false)
                    @test_throws ArgumentError later(resumed, initial ? 6 : 7)
                    @test read(file) == before
                else
                    @test times[6:7] ≈ [0.41, 0.42]
                    # A second restart has a new origin and a different cadence.
                    next = jld2_recorder(file; save_every=4, dt=0.025, append=true, diagnostics=false)
                    next(resumed, 7)
                    next(resumed, 8)
                    @test load_snapshot(file, 8).time ≈ 0.47
                end
            end
        end
    end

    if Base.find_package("CairoMakie") !== nothing
        import CairoMakie
        @testset "Video batches retain callbacks and checkpoints" begin
            ext = Base.get_extension(CD, :ContourDynamicsMakieExt)
            @test ext !== nothing
            # A spanning contour ends one period away from its starting node.
            front = PVContour(SVector{2,Float64}[(-1, 0), (0, 0)], 1.0, SVector(2.0, 0.0))
            xs, ys = ext._contour_line(front)
            @test SVector(last(xs), last(ys)) == next_node(front, nnodes(front))
            @test sum(hypot.(diff(xs), diff(ys))) ≈ sum(arc_lengths(front))
            p = Problem(; contours=[circular_patch(1, 8, 1)], dt=0.01, surgery=:none)
            events = Any[]
            advance! = ext._frame_advancer(p.contour_problem, p.stepper, nothing,
                                           (p, i) -> push!(events, i))
            for frame in ext._frame_schedule(3, 2)
                advance!(frame)
                push!(events, :frame)
            end
            @test events == Any[0, :frame, 1, 2, :frame, 3, :frame]
            for (stateful, nsteps) in ((true, 5), (false, 5), (false, 0))
                mktempdir() do dir
                    file = joinpath(dir, "frames.jld2")
                    filename = joinpath(dir, "frames.mp4")
                    p = Problem(; contours=[elliptical_patch(1, 0.5, 16, 1)], dt=0.01, surgery=:none)
                    recorders = (jld2_recorder(f; save_every=1, dt=0.01) for f in [file])
                    callbacks = stateful ? Iterators.Stateful(recorders) : recorders
                    record_evolution(p; nsteps, frameskip=2, callbacks, filename)
                    @test filesize(filename) > 0
                    @test [s.step for s in load_simulation(file)] == collect(0:nsteps)
                end
            end
        end
    end
end

if test_extension("diffeq", "OrdinaryDiffEq")
    using OrdinaryDiffEq

    @testset "ODE integration and topology changes" begin
        @test Base.get_extension(CD, :ContourDynamicsDiffEqExt) !== nothing
        p = ContourProblem(EulerKernel(), UnboundedDomain(), [elliptical_patch(1.5, 1, 48, 1)])
        shifted = flatten_nodes(p) .+ 0.125
        unflatten_nodes!(p, shifted)
        @test flatten_nodes(p) == shifted
        @test_throws DimensionMismatch unflatten_nodes!(p, shifted[1:end-1])
        @test_throws DimensionMismatch unflatten_nodes!(p, [shifted; 0.0; 0.0])
        sol = solve(to_ode_problem(p, (0.0, 0.2)), Vern7(); dt=0.05, adaptive=false)
        @test flatten_nodes(p) == sol.u[end]

        sp = SurgeryParams(0.01, 0.08, 0.3, 1e-6, 5)
        for (span, dt) in (((0.0, 1.0), 0.0), ((0.0, 1.0), Inf),
                           ((1.0, 0.0), 0.1), ((1e20, 2e20), 1.0))
            @test_throws ArgumentError to_ode_problem(p, span; surgery_params=sp, surgery_dt=dt)
        end
        @test_logs (:warn, r"surgery_dt not given") to_ode_problem(p, (0.0, 1.0); surgery_params=sp)
        for n in (8, 128)
            q = Problem(; contours=[circular_patch(1, n, 1)], dt=0.01, surgery=sp)
            @test to_ode_problem(q, (0.0, 0.05); surgery_params=nothing) isa ODEProblem
            w = to_ode_problem(q, (0.0, 0.05))
            solve_once() = solve(w.ode_prob, Tsit5(); dt=0.01, adaptive=false, callback=w.callback)
            final = copy(solve_once().u[end])
            @test solve_once().u[end] == final
            @test n == 8 ? total_nodes(q) > n : total_nodes(q) < n
            @test timestep!(q) === q
            @test length(q.stepper.k1) == total_nodes(q)
            @test all(isfinite, flatten_nodes(q.contour_problem))
        end
    end

    @testset "Surgery cadence survives long solves and shortened steps" begin
        function surgery_solution(dt, every, tspan; interval=nothing, tstops=Float64[])
            T = typeof(dt)
            p = Problem(; contours=[circular_patch(0.1, 8, 1.0; T)], dt, T,
                        surgery=SurgeryParams(0.0002, 0.01, 0.1, 1e-7, every))
            wrapped = to_ode_problem(p, tspan; surgery_dt=interval)
            return solve(wrapped.ode_prob, Tsit5(); dt, adaptive=false, tstops,
                         callback=wrapped.callback)
        end
        function surgery_times(args...; kwargs...)
            sol = surgery_solution(args...; kwargs...)
            # Each surgery saves both the pre- and post-surgery state.
            return sol.t[findall(iszero, diff(sol.t))]
        end
        for t in (0f0, 2f0^20)
            @test surgery_times(0.01, 10, (t, t + 2f0)) ==
                  surgery_times(0.01, 10, (Float64(t), Float64(t) + 2))
        end
        @test surgery_times(0.001, 5, (0.0, 1.0)) ≈ collect(0.005:0.005:1.0)
        @test surgery_times(0.001f0, 5, (0.0, 1.0)) ≈ collect(0.005:0.005:1.0) rtol=1e-6
        @test surgery_times(0.001, 5, (0.0, 1.0); interval=0.005) ≈ collect(0.005:0.005:1.0)
        @test surgery_times(0.1, 3, (0.0, 10.0)) ≈ collect(0.3:0.3:9.9)
        @test surgery_times(0.125, 2, (1.0, 1.45)) ≈ [1.25]
        @test surgery_times(0.125, 2, (1.0, 1.5); tstops=[1.0625]) ≈ [1.3125, 1.5]
        shifted = surgery_times(0.001, 5, (1.0, 2.0); tstops=[1.0045, 1.011])
        @test shifted ≈ [1.0055; 1.0105; collect(1.015:0.005:2.0)]
        @test surgery_times(0.125, 2, (1.0, 1.5); interval=0.2) ≈ [1.25, 1.5]
        # A large time origin does not change the exactly representable
        # accepted grid. Stay far from the solver's final shortened step.
        for start in (8192f0, 2.0^42), (m,extra) in ((2,0), (64,1))
            dt = m * eps(start)
            interval = 8dt + extra * eps(start)
            times = surgery_times(dt, 8, (start, start + 256dt); interval)
            @test (times[1:3] .- start) ./ dt == [cld(i*(8m+extra),m) for i in 1:3]

            # Near a stop the solver may snap forward by more than dt.
            # Compare with the interval crossings on its accepted grid.
            tstops = [start + 5dt + eps(start), start + 23dt - eps(start)]
            sol = surgery_solution(dt, 8, (start, start + 128dt); interval, tstops)
            ticks = round.(Int, (sol.t .- start) ./ eps(start))
            grid = unique(ticks)
            index(t) = div(t, 8m + extra)
            due = [b for (a,b) in zip(grid, grid[2:end]) if index(b) > index(a)]
            @test ticks[findall(iszero, diff(ticks))] == due
        end
    end

    @testset "Independent integrators can share a surgery callback" begin
        p = ContourProblem(EulerKernel(), UnboundedDomain(), [circular_patch(1, 8, 1)])
        w = to_ode_problem(p, (0.0, 0.05);
            surgery_params=SurgeryParams(0.001, 0.01, 0.1, 1e-8, 1), surgery_dt=0.01)
        opts = (; adaptive=false, dt=0.01, callback=w.callback)
        # A copied trajectory retains its own topology and PV on re-solve.
        trajectory = deepcopy(w.ode_prob)
        c = only(trajectory.p.contours)
        trajectory.p.contours[1] = PVContour(c.nodes, -0.5)
        first_run = solve(trajectory, Tsit5(); opts...)
        final = copy(first_run.u[end])
        @test length(final) > length(trajectory.u0)
        second_run = solve(trajectory, Tsit5(); opts...)
        @test second_run.t == first_run.t
        @test second_run.u[end] == final
        @test only(trajectory.p.contours).pv == -0.5
        @test only(p.contours).pv == 1.0

        # Interleave in a fixed order so the regression also runs with a single thread.
        a = init(deepcopy(w.ode_prob), Tsit5(); opts...)
        b = init(deepcopy(w.ode_prob), Tsit5(); opts...)
        for _ in 1:3
            step!(a)
            step!(b)
            @test total_nodes(a.p) == total_nodes(b.p) > 8
            @test a.u == b.u
        end

        sb = OrdinaryDiffEq.SciMLBase
        ep = sb.EnsembleProblem(w.ode_prob; prob_func=(prob, args...) -> deepcopy(prob))
        for alg in (sb.EnsembleSerial(), sb.EnsembleThreads())
            sol = solve(ep, Tsit5(), alg; trajectories=4, opts...)
            @test all(s -> count(iszero, diff(s.t)) == 5, sol.u)
            @test all(s -> s.u[end] == first(sol.u).u[end], sol.u)
        end
    end
end

if test_extension("recorded", "RecordedArrays")
    using RecordedArrays

    @testset "Recorded diagnostic timestamps and values" begin
        @test Base.get_extension(CD, :ContourDynamicsRecordedArraysExt) !== nothing
        p = ContourProblem(EulerKernel(), UnboundedDomain(), [circular_patch(0.25, 16, 1)])
        @test_throws ArgumentError recorded_diagnostics(p; dt=0.0, nsteps=2)
        @test_throws ArgumentError recorded_diagnostics(p; dt=0.01, nsteps=-1)
        @test_throws ArgumentError recorded_diagnostics(p; dt=0.01, nsteps=2, record_every=0)
        rec = recorded_diagnostics(p; dt=0.01, nsteps=2, record_every=1)
        rec.callback(p, 0)
        rec.callback(p, 1)
        entries = record(rec.energy)
        @test length(entries) == 2
        @test getts(entries[1]) == [0.0, 0.01]
        @test getts(entries[2]) == [0.01, 0.01]
        @test all(e -> only(unique(getvs(e))) == energy(p), entries)

        start, dt = 2^24, 0.125
        resumed = Problem(; contours=[circular_patch(1, 8, 1)], T=Float32, dt, surgery=:none)
        r = recorded_diagnostics(resumed; dt, nsteps=start+2)
        evolve!(resumed; nsteps=2, step_offset=start, callbacks=r.callback)
        @test [first(getts(e)) for e in record(r.circulation)] == collect(start:start+2) .* dt
    end
end
