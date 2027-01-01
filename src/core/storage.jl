# The storage object is the single authority for geometry and topology.
abstract type _AbstractContourStorage end
# A stable identity for per-trajectory snapshots in the ODE extension. The
# vector itself changes contents (and thus its hash) during a surgery pass.
mutable struct _HostContourStorage{C} <: _AbstractContourStorage
    const data::C
end
struct _DeviceContourStorage{S} <: _AbstractContourStorage
    data::S
end
# A reshape may give independent array objects the same backing memory.
# Empty vectors can share a sentinel allocation, but only identical objects
# alias on resize.
_contour_buffer_id(a::Vector) = isempty(a) ? objectid(a) : only(Base.dataids(a))
# Before Julia 1.13, dataids identifies the BitVector wrapper even when
# reshape shares its underlying storage. Track the shared chunk vector.
_contour_buffer_id(flags::BitVector) = _contour_buffer_id(flags.chunks)

# RK stages scatter into each contour in turn. A repeated buffer would make
# the last writer move all of its aliases. Copy only the affected entries
# and their containing vector, leaving independent inputs borrowed as usual.
function _independent_contours(cs::Vector{<:PVContour}, seen)
    id = _contour_buffer_id(cs)
    result = id in seen ? copy(cs) : cs
    push!(seen, id)
    for (i, c) in pairs(cs)
        nodes, corners = _contour_buffer_id(c.nodes), _contour_buffer_id(c.corners)
        if nodes in seen || corners in seen
            result === cs && (result = copy(cs))
            result[i] = PVContour(copy(c.nodes), c.pv, c.wrap, copy(c.corners))
        else
            push!(seen, nodes, corners)
        end
    end
    return result
end

_problem_storage(cs, dev, kernel) = _storage(cs, dev)

function _problem_storage(cs, ::CPU, kernel::BetaPlaneQGKernel)
    # A live front may come directly from the kernel, even via a reshape.
    # Reserve the frozen arrays first so only aliased live data gets copied.
    reference = kernel.reference_contours
    seen = Set{UInt}((_contour_buffer_id(reference),))
    for c in reference
        push!(seen, _contour_buffer_id(c.nodes), _contour_buffer_id(c.corners))
    end
    return _HostContourStorage(_independent_contours(cs, seen))
end

function _storage(cs::Vector{<:PVContour}, ::CPU)
    length(cs) <= 1 && return _HostContourStorage(cs)
    return _HostContourStorage(_independent_contours(cs, Set{UInt}()))
end

function _storage(layers::Tuple, ::CPU)
    seen = Set{UInt}()
    return _HostContourStorage(map(cs -> _independent_contours(cs, seen), layers))
end
_storage(data::Vector{PVContour{T}}, dev::GPU) where {T} =
    _DeviceContourStorage(DeviceContourState(data, dev))
_storage(data::Tuple, dev::GPU) =
    _DeviceContourStorage(map(layer -> DeviceContourState(layer, dev), data))

_storage_data(storage::_AbstractContourStorage) = storage.data
_borrow_contours(storage::_HostContourStorage) = storage.data
_borrow_contours(::_DeviceContourStorage) = error(
    "Device contours cannot be borrowed on the host; use snapshot_contours(prob).")
_materialize_storage(storage::_HostContourStorage) = storage.data
_materialize_storage(storage::_DeviceContourStorage{<:DeviceContourState}) = materialize_contours(storage.data)
_materialize_storage(storage::_DeviceContourStorage{<:Tuple}) = map(materialize_contours, storage.data)
_snapshot_storage(storage::_HostContourStorage) = deepcopy(storage.data)
_snapshot_storage(storage::_DeviceContourStorage) = _materialize_storage(storage)
_device_storage(storage::_DeviceContourStorage) = storage.data
_device_storage(::_HostContourStorage) = nothing
