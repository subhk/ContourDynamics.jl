# Exercise the same physical cases through the host implementation and
# the flat, device-resident pipeline on the KernelAbstractions CPU backend.
function surgery_paths(cs, params, domain=UnboundedDomain(); passes=1)
    p = ContourProblem(EulerKernel(), domain, deepcopy(cs))
    state = DeviceContourState(cs, CPU())
    for _ in 1:passes
        surgery!(p, params)
        CD._device_surgery_pipeline!(state, params, domain, CPU())
    end
    return contours(p), materialize_contours(state)
end

function host_pairs(cs, δ, domain=UnboundedDomain(); width=δ)
    idx = CD.build_spatial_index(cs, width, domain)
    return sort(CD.find_close_segments(cs, idx, δ, domain))
end

function packed_pairs(cs, δ, domain=UnboundedDomain())
    buf = CD._device_admissible_close_segment_buffer(cs, δ, domain, CPU())
    return sort(CD._unpack_close_pair_candidates(buf))
end

@testset "Remeshing preserves area, corners and scale" begin
    params = SurgeryParams(0.001, 0.02, 0.4, 1e-8, 10)
    c = elliptical_patch(2.0, 0.5, 64, 1.0)
    r = remesh(c, params)
    lengths = arc_lengths(r)
    xs = [abs((r.nodes[i] + next_node(r, i))[1]/2) for i in 1:nnodes(r)]
    tips, sides = lengths[xs .> 1.5], lengths[xs .< 0.5]
    @test sum(tips)/length(tips) < sum(sides)/length(sides)
    @test vortex_area(r) ≈ vortex_area(c) rtol=1e-12
    p = Problem(; contours=[deepcopy(c)], dt=0.01, surgery=params)
    @test surgery!(p) === p
    @test total_nodes(p) == length(p.stepper.k1) == nnodes(r)

    # Coincident fixed corners create a zero-length span. A fully collapsed
    # contour has no spans to redistribute and should pass through unchanged.
    nodes = copy(c.nodes)
    insert!(nodes, 11, nodes[10])
    flags = falses(length(nodes))
    flags[[10, 11, 31]] .= true
    fixed = PVContour(nodes, 1.0, c.wrap, flags)
    point = PVContour(fill(SVector(0.3, -0.2), 4), 1.0)
    for input in (fixed, point)
        host = remesh(input, params; _density_sources=[input])
        packed = only(CD._device_remesh_contours([input], params, CPU()))
        @test packed.corners == host.corners
        @test packed.nodes ≈ host.nodes rtol=1e-10
        @test host.nodes[corner_indices(host)] == input.nodes[corner_indices(input)]
    end
    @test remesh(point, params).nodes == point.nodes

    # Stored coordinates can round differently after translating the same rectangle.
    params = SurgeryParams(0.0025, 0.02, 0.19, 1e-8, 1)
    for x in (0.0, -8192.0), direction in (1, -1)
        rect = rectangle_patch(x, x+2, 0, 1, 1, 1)
        direction < 0 && reverse!(rect.nodes)
        for out in (remesh(rect, params), only.(surgery_paths([rect], params))...)
            @test nnodes(out) == 32
            @test maximum(arc_lengths(out)) <= params.Δ_max
            @test vortex_area(out) ≈ 2direction rtol=1e-13
        end
    end

    @testset "Resolved Float32 edges and spans below machine epsilon" begin
        # At radius 1e-6 all chords are shorter than eps(Float32). At 1e-8
        # even the whole perimeter is shorter. Both meshes remain resolved.
        for fixed in (false, true)
            unit = circular_patch(1, 64, 1; T=Float32)
            fixed && (unit.corners[1:16:end] .= true)
            params = SurgeryParams(0.01f0, 0.04f0, 0.065f0, 1f-6, 1)
            reference = remesh(unit, params)
            @test nnodes(reference) > nnodes(unit)
            for s in (1f-6, 1f-8)
                c = PVContour([s * x for x in unit.nodes], unit.pv, unit.wrap, copy(unit.corners))
                scaled = SurgeryParams(s * params.δ, s * params.μ, s * params.Δ_max,
                                       s^2 * params.area_min, 1)
                device = only(CD._device_remesh_contours([c], scaled, CPU()))
                for out in (remesh(c, scaled), device)
                    @test all(>(0), arc_lengths(out))
                    @test out.corners == reference.corners
                    @test out.nodes ./ s ≈ reference.nodes rtol=2f-5
                end
            end
        end
    end

    @testset "An infeasible fixed-corner remesh preserves only the affected input" begin
        for T in (Float32, Float64), direction in (1, -1)
            # Each two-edge span collapses to one interval, leaving only the
            # fixed outer tips. No free vertex can restore the original area.
            nodes = [SVector{2,T}(cospi(j / 6), direction * sinpi(j / 6)) *
                     (iseven(j) ? one(T) : T(0.5)) for j in 0:11]
            star = PVContour(nodes, T(1), zero(nodes[1]), isodd.(1:12))
            params = SurgeryParams(T(0.01), T(0.65), T(1.5), T(1e-8), 5)
            @test remesh(star, params).nodes == nodes
            near = circular_patch(2, 8, 1; cx=-6, T)
            far = circular_patch(2, 64, 1; cx=6, T)
            before = [near, star, far]
            for cs in surgery_paths(before, params)
                @test length(cs) == 3
                @test cs[2].nodes == nodes
                @test cs[2].corners == star.corners
                @test nnodes(cs[1]) > nnodes(near)
                @test nnodes(cs[3]) < nnodes(far)
                @test vortex_area.(cs) ≈ vortex_area.(before) rtol=100eps(T)
            end
        end
    end
end

@testset "Float32 area checks use the stored coordinates" begin
    function rotated_strip(h, θ)
        rot = @SMatrix [cos(θ) -sin(θ); sin(θ) cos(θ)]
        nodes = [SVector(0f0, 0f0), SVector(1f0, 0f0)]
        append!(nodes, (SVector(j/32f0, h) for j in 32:-1:0))
        return PVContour([rot * p for p in nodes], 1f0)
    end
    function area64(c)
        v = SVector{2,Float64}.(c.nodes)
        return sum(p[1]*q[2] - p[2]*q[1] for (p,q) in zip(v, circshift(v,-1))) / 2
    end
    for h in (1f-4, 1f-5)
        c = rotated_strip(h, 0.90625f0)
        params = SurgeryParams(1f-7, 0.01f0, 0.2f0, h/2, 1)
        device = only(CD._device_remesh_contours([c], params, CPU()))
        for out in (remesh(c, params), device)
            rtol = min(sqrt(eps(Float32)), 8max(nnodes(out), 4) * eps(Float32))
            @test area64(out) ≈ area64(c) rtol=rtol
            @test vortex_area(out) == Float32(area64(out))
        end
    end
    c = rotated_strip(1f-6, 0.5546875f0)
    params = SurgeryParams(1f-7, 0.01f0, 0.2f0, 9.8f-7, 1)
    @test area64(c) > params.area_min
    @test !isempty(CD.remove_filaments!([c], params.area_min, params.μ, params.Δ_max))
    @test !only(CD._device_filament_flags([c], params, CPU()))
end

@testset "Fixed corners and short fronts across the periodic seam" begin
    d = PeriodicDomain(1.0)
    params = SurgeryParams(0.001, 0.01, 0.125, 1e-9, 1)
    front = PVContour(SVector{2,Float64}[(-1,0), (0,0)], 1.0, SVector(2.0, 0.0))
    near = circular_patch(0.1, 12, 1.0; cx=1.0, cy=0.105)
    far = circular_patch(0.1, 12, 1.0; cy=0.8)
    @test_logs (:warn, r"spanning contour") CD._check_spanning_proximity([front, near], 0.05, d)
    @test_logs min_level=Logging.Warn CD._check_spanning_proximity([front, far], 0.05, d)

    pts = SVector{2,Float64}[(-1,0), (-0.4,0), (-0.1,0.5), (0.2,0), (0.7,0)]
    for direction in (1, -1)
        wrap = SVector(2.0 * direction, 0.0)
        c = PVContour(direction .* pts, 1.0, wrap, Bool[0,0,1,0,0])
        for out in (remesh(c, params; domain=d), only.(surgery_paths([c], params, d))...)
            @test out.wrap == wrap
            @test c.nodes[3] in out.nodes[corner_indices(out)]
            @test maximum(arc_lengths(out)) < 0.5
        end
        c.corners[4] = true
        dev = only(CD._device_remesh_contours([c], params, CPU(); domain=d))
        for out in (remesh(c, params; domain=d), dev)
            @test out.nodes[corner_indices(out)] == c.nodes[3:4]
            @test maximum(arc_lengths(out)) < 0.5
        end
        short = PVContour([-wrap / 2, zero(wrap)], 1.0, wrap, Bool[0,1])
        dev = only(CD._device_remesh_contours([short], params, CPU(); domain=d))
        direct = (remesh(short, params; domain=d), dev)
        cleaned = only.(surgery_paths([short], params, d))
        for out in (direct..., cleaned...)
            @test out.wrap == wrap
            @test nnodes(out) == 16
            @test maximum(arc_lengths(out)) == params.Δ_max
            @test zero(wrap) in out.nodes
        end
        @test all(out -> out.nodes[corner_indices(out)] == [zero(wrap)], direct)
        # Surgery demotes the straight angle after resampling.
        @test all(out -> !any(out.corners), cleaned)
    end
end

@testset "Filament cleanup respects the remeshing scale" begin
    params = SurgeryParams(0.0125, 0.05, 0.2, 1e-6, 1)
    function strip(n)
        nodes = [SVector(0.05i, 0.0) for i in 0:n]
        append!(nodes, [SVector(0.05i, 0.03) for i in n:-1:0])
        c = PVContour(nodes, 1.0)
        c.corners[1] = true
        return c
    end
    # Same width, but only the shorter offcut can be discarded. A small
    # unlabelled vortex is user geometry and must survive repeated passes.
    small = circular_patch(0.02, 12, 1.0)
    debris = deepcopy(small)
    debris.corners[1] = true
    input = [strip(6), strip(10), small, debris]
    @test CD._device_filament_flags(input, params, CPU()) == [true, false, false, true]
    clean = copy(input)
    with_logger(NullLogger()) do
        CD.remove_filaments!(clean, params.area_min, params.μ, params.Δ_max)
    end
    @test clean == input[2:3]
    @test CD._device_remove_filaments!(copy(input), params, CPU()) == clean

    triangle = PVContour(SVector{2,Float64}[(0,0), (0.02,0), (0.01,0.01sqrt(3))], 1.0)
    cs = [triangle, circular_patch(1.0, 100, 1.0; cx=3.0)]
    with_logger(NullLogger()) do
        for out in surgery_paths(cs, params; passes=3)
            @test length(out) == 2
            tiny = argmin(vortex_area, out)
            @test vortex_area(tiny) ≈ vortex_area(triangle) rtol=0.05
            @test !any(tiny.corners)
        end
    end
    cs[2].nodes[1] = SVector(NaN, 0.0)
    @test_throws ArgumentError surgery!(ContourProblem(EulerKernel(), UnboundedDomain(), cs), params)
    @test_throws ArgumentError CD._device_surgery_pipeline!(
        DeviceContourState(cs), params, UnboundedDomain(), CPU())
end

@testset "Contact distance, cutoff and pair search" begin
    # A crossing by itself does not put an endpoint near the other segment.
    a, b, c, d = SVector{2,Float64}[(-1,0), (1,0), (0,-1), (0,1)]
    @test CD._surgery_contact_distance2(a, b, c, d) == 1
    cs = [circular_patch(1.0, 256, 1.0), circular_patch(1.0, 256, 1.0; cx=2.03)]
    pairs = host_pairs(cs, 0.05)
    @test !isempty(pairs)
    @test packed_pairs(cs, 0.05) == pairs
    for chunk in (1024, CD._PAIR_SCAN_CHUNK)
        buf = CD._device_close_pair_candidate_buffer(cs, 0.05, CPU(); pair_chunk=chunk)
        @test sort(CD._unpack_close_pair_candidates(buf)) == pairs
    end

    @testset "Only endpoints strictly inside the cutoff can win a tie" begin
        δ = 1f0 / 128
        choose = CD._flat_stitch_endpoint
        edges = (0f0, 0f0, 1f0, 0f0, 1f0, prevfloat(δ), 0f0, δ)
        @test choose(edges...) == 1
        @test choose(edges..., δ^2) == 2
        @test choose(edges..., prevfloat(δ)^2) == 0

        function approach(x)
            w, g, s = 0.5f0, δ / 2, 2δ
            polygon(v) = PVContour([SVector{2,Float32}(x + a, b) for (a,b) in v],
                                   1f0, SVector(0f0, 0f0), Bool[1,1,0,1,1,0])
            return [polygon([(w,0), (0,0), (0,-0.25), (0,-0.5), (w,-0.5), (w,-0.25)]),
                    polygon([(0,g), (w,s+g), (w-s/2,s+g+0.25), (w-s,s+g+0.5),
                             (-s,0.5+g), (-s/2,0.25+g)])]
        end
        params = SurgeryParams(δ, 4δ, 1f0, 1f-6, 1)
        x = 2f0^14
        base, shifted = approach(0f0), approach(x)
        @test all(a.nodes == b.nodes .- Ref(SVector(x, 0f0)) for (a,b) in zip(base, shifted))
        for cs in (base, shifted)
            source, node, seg, pt = CD._best_node_segment_contact(cs[1], 1, cs[2], 1)
            @test source && node == 2 && seg == 1
            @test CD._point_segment_dist2(pt, cs[2].nodes[1], cs[2].nodes[2]) == (δ/2)^2
            # Replay the selected pair with its closest point exactly at
            # the cutoff. Neither rewrite may insert an ineligible stitch.
            selected = [(1, 1, 2, 1)]
            host = deepcopy(cs)
            CD.reconnect!(host, selected; δ=δ/2)
            dev = CD._device_rewrite_contours(cs, selected, UnboundedDomain(),
                                              CPU(); δ=δ/2)
            for out in (host, dev)
                @test map(c -> c.nodes, out) == map(c -> c.nodes, cs)
                @test map(c -> c.corners, out) == map(c -> c.corners, cs)
            end
        end
        original = surgery_paths(base, params, UnboundedDomain())
        moved = surgery_paths(shifted, params, UnboundedDomain())
        for (a,b) in zip(original, moved)
            @test length(a) == length(b) == 1
            @test vortex_area(only(a)) ≈ vortex_area(only(b)) rtol=0.002
        end
    end

    @testset "Endpoint contacts between bin samples" begin
        # Both samples nearest this corner are outside its 3×3 neighbourhood.
        function box(a, u, v, offset; split=true)
            c = a .+ offset
            pts = [c, c+u/2, c+u, c+u+v/2, c+u+v, c+v, c+v/2]
            corners = BitVector([1,0,1,0,1,1,0])
            if !split
                deleteat!(pts, 2)
                deleteat!(corners, 2)
            end
            return PVContour(pts, 1.0, zero(c), corners)
        end
        params = with_logger(NullLogger()) do
            SurgeryParams(1.0, 0.95, 1.1, 1e-6, 5)
        end
        for offset in (0.0, 0.125)
            cs = [box(SVector(0.984375,0.984375), SVector(-4.,0.), SVector(0.,-4.), offset),
                  box(SVector(0.625,2.6875), SVector(2.0625,-2.0625),
                      SVector(2.0625,2.0625), offset; split=false)]
            reference = packed_pairs(cs, params.δ)
            @test length(reference) == 2
            @test host_pairs(cs, params.δ) == reference
            @test host_pairs(cs, params.δ; width=2params.δ) == reference
            @test all(out -> length(out) == 1, surgery_paths(cs, params))
        end
    end
end

@testset "Periodic contact away from the nearest midpoint" begin
    for T in (Float32, Float64)
        d = PeriodicDomain(T(1), T(4))
        params = SurgeryParams(T(0.005), T(0.03), T(6), T(1e-7), 1)
        u, v = SVector{2,T}(1,1), SVector{2,T}(-1,1)
        function strip(a, b, y, h)
            pts = [a*u+y*v, b*u+y*v, b*u+(y+h)*v, ((a+b)/2)*u+(y+h)*v, a*u+(y+h)*v]
            return PVContour(pts, one(T), zero(u), BitVector([1,1,1,0,1]))
        end
        # The long side spans 1.75 x-periods. Its closest contact is
        # near the end of that side, at a gap of √2 / 512.
        for split in (false, true), image in (0, 2)
            long = strip(T(3.5), T(0), T(0), T(-0.125))
            if split
                insert!(long.nodes, 2, (long.nodes[1]+long.nodes[2])/2)
                insert!(long.corners, 2, false)
            end
            short = strip(T(0.125), T(0.625), T(1/512), T(0.125))
            short.nodes .+= Ref(SVector{2,T}(image,0))
            cs = [long, short]
            pairs = host_pairs(cs, params.δ, d; width=params.μ)
            @test !isempty(pairs)
            @test packed_pairs(cs, params.δ, d) == pairs
            @test minimum(p -> CD._close_pair_distance2(cs, p, d), pairs) ≈ T(2/512^2)
            for out in surgery_paths(cs, params, d)
                @test vortex_area(only(out)) ≈ one(T) atol=0.01
            end
        end
    end
end

@testset "Periodic contacts stay in the selected image" begin
    box = PeriodicDomain(2.0)
    params = SurgeryParams(0.005, 0.02, 0.2, 1e-6, 1)
    function merge_at(x)
        cs = [circular_patch(0.4, 60, 1; cx=x),
              circular_patch(0.1, 16, 1; cx=x + 0.484, cy=0.14)]
        wrap_nodes!(ContourProblem(EulerKernel(), box, cs))
        return only.(surgery_paths(cs, params, box))
    end
    reference, packed = merge_at(0.0)
    @test reference.nodes ≈ packed.nodes rtol=1e-10
    for translated in merge_at(1.6)
        @test translated.nodes .- Ref(SVector(1.6, 0.0)) ≈ reference.nodes rtol=1e-10
    end

    domain = PeriodicDomain(1.0)
    band = rectangle_patch(-0.995, 0.995, -0.1, 0.1, 50, 1)
    sp = SurgeryParams(0.02, 0.08, 0.1, 1e-6, 10)
    for out in surgery_paths([band], sp, domain)
        @test vortex_area(only(out)) ≈ vortex_area(band) rtol=1e-6
        @test maximum(arc_lengths(only(out))) < 0.2
    end
    @testset "A split cannot switch to a closer self-image" begin
        # The neck is at x ≈ 0. Independently wrapping the endpoints would
        # instead connect ±0.999, introducing an edge almost two units long.
        v = [SVector(0.999, 0.0), SVector(0.0001, 0.003),
             SVector(0.03, 0.11), SVector(-0.9, 0.1)]
        cs = [PVContour(vcat(v, -v), 1.0)]
        pairs = host_pairs(cs, 0.01, domain)
        @test sort(packed_pairs(cs, 0.01, domain)) == pairs
        @test CD._select_reconnection_pairs(cs, pairs, domain) == [(1, 1, 1, 5)]
        cpu, dev = deepcopy(cs), deepcopy(cs)
        CD.reconnect!(cpu, pairs, domain)
        CD._device_reconnect!(dev, pairs, domain, CPU())
        for out in (cpu, dev)
            @test length(out) == 2
            @test all(c -> abs(c.nodes[1][1]) < 0.001, out)
            @test all(c -> maximum(arc_lengths(c)) < 1.01, out)
        end
    end
end

@testset "Reconnection requires compatible PV on both sides" begin
    params = SurgeryParams(0.005, 0.02, 0.1, 1e-6, 1)
    left = circular_patch(0.5, 128, 1; cx=-0.5015)
    for (jump, clockwise, expected) in ((1, false, 1), (1, true, 2), (-1, false, 2))
        right = circular_patch(0.5, 128, jump; cx=0.5015)
        clockwise && reverse!(right.nodes)
        for out in surgery_paths([left, right], params)
            @test length(out) == expected
            Γ = sum(c -> vortex_area(c)*c.pv, out)
            @test Γ ≈ vortex_area(left) + jump*vortex_area(right) atol=0.002
        end
    end

    # A shell below the precision of the common background still separates the patches.
    for q in (0f0, 1f-4)
        cs = [circular_patch(2.0, 128, 1f5; T=Float32),
              circular_patch(0.502, 128, q; T=Float32),
              circular_patch(0.5, 128, 1; T=Float32),
              circular_patch(0.5, 128, 1; cx=1.004, T=Float32)]
        pairs = host_pairs(cs, 0.005f0)
        @test isempty(pairs) == !iszero(q)
        @test packed_pairs(cs, 0.005f0) == pairs
    end

    # Horizontal probes must stay within the enclosing shell at large vertical offsets.
    for y in (0f0, Float32(2^23))
        rect(a, b, h, q) = rectangle_patch(a, b, y-h, y+h, 1, q; T=Float32)
        cs = [rect(-0.25, -1/128, 4, 1), rect(1/128, 0.25, 4, 1), rect(-0.5, 0, 5, 2)]
        for search in (host_pairs, packed_pairs)
            @test !isempty(search(cs[1:2], 0.02f0))
            @test isempty(search(cs, 0.02f0))
        end
    end
end

@testset "Splitting narrow channels preserves the lobes" begin
    function dumbbell(w; n=40, nchan=1)
        pts = SVector{2,Float64}[]
        θ0 = asin(w)
        for t in range(-π + θ0, π - θ0, length=n)
            push!(pts, SVector(2 + cos(t), sin(t)))
        end
        xr = 2 - cos(θ0)
        for k in 1:(nchan - 1)
            push!(pts, SVector(xr - 2xr * k / nchan, w))
        end
        for t in range(θ0, 2π - θ0, length=n)
            push!(pts, SVector(-2 + cos(t), sin(t)))
        end
        for k in 1:(nchan - 1)
            push!(pts, SVector(-xr + 2xr * k / nchan, -w))
        end
        return PVContour(pts, 1.0)
    end
    for (w, n, segments, δ) in ((0.004, 40, 1, 0.0125), (0.002, 48, 40, 0.01))
        params = SurgeryParams(δ, 4δ, 0.2, 1e-6, 1)
        d = dumbbell(w; n, nchan=segments)
        if segments == 1
            r = remesh(d, params)
            channel = [p for p in r.nodes if abs(p[1]) < 0.9]
            @test length(channel) >= 2 * floor(Int, 1.8 / params.Δ_max) - 2
            @test maximum(p -> abs(abs(p[2]) - w), channel) < 1e-3
        end
        outcomes = with_logger(NullLogger()) do
            surgery_paths([d], params; passes=2)
        end
        for out in outcomes
            @test length(out) == 2
            @test all(c -> c.pv == 1 && isapprox(vortex_area(c), π; rtol=0.01), out)
            @test sort([centroid(c)[1] for c in out]) ≈ [-2, 2] atol=0.03
            @test vortex_area(d) - 0.02 < sum(vortex_area, out) <= vortex_area(d) + 1e-12
        end
    end
end

@testset "Promoted corners reconnect once and protect the new stitch" begin
    function polyline(verts, ds)
        nodes = SVector{2,Float64}[]
        n = length(verts)
        for k in 1:n
            a = verts[k]
            b = verts[mod1(k + 1, n)]
            m = max(1, round(Int, sqrt(sum(abs2, b - a)) / ds))
            for q in 0:(m - 1)
                push!(nodes, a + (b - a) * q / m)
            end
        end
        return nodes
    end
    function notched_rectangle(gap; half=0.25, ds=0.004)
        verts = [SVector(-1.0, 0.0), SVector(1.0, 0.0), SVector(1.0, 1.0),
                 SVector(half, 1.0), SVector(0.0, gap), SVector(-half, 1.0),
                 SVector(-1.0, 1.0)]
        return PVContour(polyline(verts, ds), 1.0)
    end
    params = SurgeryParams(0.0125, 0.05, 0.2, 1e-6, 1)
    neck = notched_rectangle(0.008)
    host, packed = surgery_paths([neck], params)
    @test length(host) == length(packed) == 2
    @test sum(vortex_area, host) ≈ vortex_area(neck) rtol=2e-3
    for (a,b) in zip(host, packed)
        @test a.corners == b.corners
        @test maximum(norm, a.nodes .- b.nodes) < 1e-9
    end
    @test isempty(host_pairs(host, params.δ))
    @test isempty(packed_pairs(packed, params.δ))
    @test all(cs -> length(cs) == 2, surgery_paths(host, params))
    @test all(cs -> length(cs) == 1, surgery_paths([notched_rectangle(0.02)], params))
end

@testset "A closing gap traps a clockwise hole and resizes RK4" begin
    # A counterclockwise annular sector with a narrow gap at angle zero.
    polar(r, θ) = SVector(r*cos(θ), r*sin(θ))
    gap = 0.002
    nodes = [polar(1, θ) for θ in range(gap, 2π-gap; length=401)]
    append!(nodes, [polar(r, 2π-gap) for r in (0.9, 0.8, 0.7)])
    append!(nodes, [polar(0.6, θ) for θ in range(2π-gap, gap; length=241)])
    append!(nodes, [polar(r, gap) for r in (0.7, 0.8, 0.9)])
    p = Problem(; contours=[PVContour(nodes, 1.0)], dt=0.01)
    Γ = circulation(p)
    evolve!(p; nsteps=5)
    @test length(contours(p)) == 2
    @test count(c -> vortex_area(c) < 0, contours(p)) == 1
    @test circulation(p) ≈ Γ rtol=5e-3
    @test length(p.stepper.k1) == total_nodes(p)
    timestep!(p)
    @test all(c -> all(isfinite, first(c.nodes)), contours(p))
end
