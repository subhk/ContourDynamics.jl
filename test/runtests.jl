using Test, Logging, LinearAlgebra
using ContourDynamics, StaticArrays

const CD = ContourDynamics
const EXTENDED = get(ENV, "CONTOURDYNAMICS_EXTENDED_TESTS", "false") == "true"

# A straight-sided polygon with independent control of the mesh resolution.
function rectangle_patch(xmin, xmax, ymin, ymax, n, pv; T=Float64)
    v = SVector{2,T}[(xmin, ymin), (xmax, ymin), (xmax, ymax), (xmin, ymax)]
    nodes = [v[j] + (i / T(n)) * (v[mod1(j + 1, 4)] - v[j]) for j in 1:4 for i in 0:n-1]
    return PVContour(nodes, T(pv))
end

function two_layer_kernel(ld::T=1.0) where {T}
    return MultiLayerQGKernel(SVector(ld), SMatrix{2,2,T}(-1, 1, 1, -1) / (2ld^2))
end

const REQUESTED = isempty(ARGS) ? ["all"] : ARGS
const CPU_GROUPS = ("core", "numerical", "device", "performance")
const OPTIONAL = ("jld2", "diffeq", "recorded")
const VALID_GROUPS = ("all", CPU_GROUPS..., "surgery", "extensions", OPTIONAL..., "hardware")
for group in REQUESTED
    group in VALID_GROUPS || error("Unknown test group $group. Choose from $(join(VALID_GROUPS, ", "))")
end

selected(group) = group in REQUESTED || ("all" in REQUESTED && group in CPU_GROUPS)

function test_extension(group, dependency)
    required = group in REQUESTED || "extensions" in REQUESTED
    required || "all" in REQUESTED || return false
    Base.find_package(dependency) !== nothing && return true
    required && error("Test group $group requires $dependency in the active environment")
    @info "Skipping unavailable optional extension" dependency
    return false
end

function run_suite(title, file)
    @testset "$title" begin
        include(file)
    end
end

@testset verbose=true "ContourDynamics" begin
    selected("core") && run_suite("Core", "test_core.jl")
    any(selected, ("core", "surgery")) && run_suite("Surgery", "test_surgery.jl")
    selected("numerical") && run_suite("Numerical accuracy", "test_numerical.jl")
    if any(selected, ("device", "performance", "hardware"))
        run_suite("Device and performance", "test_device.jl")
    end
    if any(selected, ("all", "extensions", OPTIONAL...))
        run_suite("Extensions", "test_extensions.jl")
    end
end
