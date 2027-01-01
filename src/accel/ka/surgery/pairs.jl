# Close-pair detection and reconnection planning: segment-distance predicates,
# candidate generation, the interior-vorticity admissibility test, and
# independent split/merge pair selection.

@inline _flat_surgery_domain(::UnboundedDomain, ::Type{T}) where {T} =
    (false, zero(T), zero(T))
@inline _flat_surgery_domain(domain::PeriodicDomain, ::Type{T}) where {T} =
    (true, T(domain.Lx), T(domain.Ly))

@kernel function _eligible_surgery_segment_flags_kernel!(flags, wrapx, wrapy,
                                                         lengths, active,
                                                         contour_of_node,
                                                         total_nodes)
    g = @index(Global)
    if g <= total_nodes
        ci = contour_of_node[g]
        keep = !iszero(active[ci]) && lengths[ci] >= 3 &&
               iszero(wrapx[ci]) && iszero(wrapy[ci])
        flags[g] = keep ? UInt8(1) : UInt8(0)
    end
end

@kernel function _compact_eligible_surgery_segments_kernel!(eligible, slots,
                                                            flags, total_nodes)
    g = @index(Global)
    if g <= total_nodes && !iszero(flags[g])
        eligible[slots[g]] = g
    end
end

function _device_eligible_surgery_segment_indices(flat::FlatContourTopology,
                                                  dev::AbstractDevice=CPU())
    total_nodes = _flat_nnodes(flat)
    total_nodes == 0 && return device_zeros(dev, Int, 0)

    flags = device_zeros(dev, UInt8, total_nodes)
    @_ka_launch dev total_nodes _eligible_surgery_segment_flags_kernel!(
        flags, flat.wrapx, flat.wrapy, flat.lengths, flat.active,
        flat.contour_of_node, total_nodes)
    slots = device_zeros(dev, Int, total_nodes)
    count_store = device_zeros(dev, Int, 1)
    _device_compact_scan!(slots, count_store, flags, total_nodes, dev)
    neligible = to_cpu(count_store)[1]
    eligible = device_zeros(dev, Int, neligible)
    if neligible > 0
        @_ka_launch dev total_nodes _compact_eligible_surgery_segments_kernel!(
            eligible, slots, flags, total_nodes)
    end
    return eligible
end

# Number of unordered pairs (a < b) among `n` eligible segments.
@inline _triangular_pair_count(n) = (n * (n - 1)) >> 1

# Inverse of the row-major triangular numbering of unordered pairs: 1-based
# `pair_idx` in `1:_triangular_pair_count(n)` maps to `(a, b)` with
# `1 <= a < b <= n`, ordered by `b` then `a` (the same order the former
# full-square sweep produced for its `g1 < g2` survivors). With `p = pair_idx
# - 1` and `t = b - 1`, `p = t(t-1)/2 + (a-1)`, so `t = ⌊(1 + √(1+8p))/2⌋`.
# The square root is taken in Float32 (cheap on every GPU); its rounding error
# is below one for `t < 2^24`, and the integer fix-up below makes the result
# exact regardless. No integer division is needed: `>> 1` is a shift.
@inline function _triangular_pair(pair_idx)
    p = pair_idx - 1
    t = floor(Int, (1 + sqrt(Float32(1 + 8 * p))) / 2)
    while (t * (t - 1)) >> 1 > p
        t -= 1
    end
    while (t * (t + 1)) >> 1 <= p
        t += 1
    end
    a = p - ((t * (t - 1)) >> 1) + 1
    return a, t + 1
end

# ── Block prefilter ──────────────────────────────────────
#
# Testing all neligible(neligible-1)/2 segment pairs is quadratic even when
# nothing is close. The eligible list is ascending in global node index, so
# consecutive entries are consecutive along a contour and a run of them is
# spatially compact. It is cut into blocks of `2^block_shift` segments; each
# block gets a bounding box, and only block pairs whose boxes come within δ of
# each other have their segment pairs tested. The box test is conservative
# (it never drops a pair the exact test would accept), so the candidate set is
# unchanged; for well-separated geometry the work drops from O(n²) to
# O(n · block) plus O((n / block)²) box tests.

# Smallest block, and the largest number of blocks: beyond it the block grows
# with the problem so the block-pair table stays below ~2^19 entries.
const _PAIR_BLOCK_MIN = 32
const _PAIR_BLOCK_MAX_COUNT = 1024

# log2 of the block size (a power of two, so pair decoding needs only shifts).
@inline function _pair_block_shift(neligible::Int)
    block = nextpow(2, max(_PAIR_BLOCK_MIN, cld(neligible, _PAIR_BLOCK_MAX_COUNT)))
    return trailing_zeros(block)
end

# Bounding box of the segments of each block. Eligible segments belong to
# closed (non-spanning) contours, so the closing segment needs no wrap offset.
@kernel function _pair_block_bounds_kernel!(xlo, xhi, ylo, yhi, eligible, x, y,
                                            offsets, lengths, contour_of_node,
                                            local_index, block_shift, neligible,
                                            nblocks)
    blk = @index(Global)
    if blk <= nblocks
        first_seg = ((blk - 1) << block_shift) + 1
        last_seg = min(blk << block_shift, neligible)
        g = eligible[first_seg]
        bxlo = x[g]
        bxhi = bxlo
        bylo = y[g]
        byhi = bylo
        @inbounds for a in first_seg:last_seg
            g = eligible[a]
            ci = contour_of_node[g]
            gn = local_index[g] < lengths[ci] ? g + 1 : offsets[ci]
            bxlo = min(bxlo, min(x[g], x[gn]))
            bxhi = max(bxhi, max(x[g], x[gn]))
            bylo = min(bylo, min(y[g], y[gn]))
            byhi = max(byhi, max(y[g], y[gn]))
        end
        xlo[blk] = bxlo
        xhi[blk] = bxhi
        ylo[blk] = bylo
        yhi[blk] = byhi
    end
end

# Whether intervals [lo1, hi1] and [lo2, hi2] come within δ of each other
# (modulo the period 2L when `periodic`). The pad exceeds δ by a margin that
# covers the rounding of the exact segment test, keeping the filter
# conservative.
@inline function _flat_intervals_within(lo1, hi1, lo2, hi2, periodic, L, δ)
    pad = δ + δ / 64 +
          32 * eps(typeof(δ)) * (abs(lo1) + abs(hi1) + abs(lo2) + abs(hi2) + L)
    reach = ((hi1 - lo1) + (hi2 - lo2)) / 2 + pad
    d = (lo1 + hi1) / 2 - (lo2 + hi2) / 2
    if periodic
        d -= round(d / (2 * L)) * (2 * L)
    end
    return abs(d) <= reach
end

# Block pairs are numbered triangularly including the diagonal (a block
# against itself): index p ↔ `(a, t) = _triangular_pair(p)` over nblocks + 1
# items, meaning blocks `a <= b = t - 1`.
@kernel function _pair_block_overlap_kernel!(flags, xlo, xhi, ylo, yhi,
                                             periodic, Lx, Ly, δ, nblockpairs)
    p = @index(Global)
    if p <= nblockpairs
        a, t = _triangular_pair(p)
        b = t - 1
        near = _flat_intervals_within(xlo[a], xhi[a], xlo[b], xhi[b], periodic, Lx, δ) &&
               _flat_intervals_within(ylo[a], yhi[a], ylo[b], yhi[b], periodic, Ly, δ)
        flags[p] = near ? UInt8(1) : UInt8(0)
    end
end

# Work item `local_idx` of a sweep chunk → positions `(a, b)` in the eligible
# list. Each surviving block pair owns `block²` consecutive work items; the
# item's rank inside it selects one segment from each block. Items with
# `a >= b` (the redundant half of a diagonal block pair) or `b > neligible`
# (the tail of the last block) are not pairs and are rejected by the caller.
@inline function _block_pair_segments(local_idx, block_pair_offset, block_pairs,
                                      block_shift)
    k = local_idx - 1
    q = k >> (2 * block_shift)
    r = k & ((1 << (2 * block_shift)) - 1)
    blk_a, t = _triangular_pair(block_pairs[block_pair_offset + q + 1])
    a = ((blk_a - 1) << block_shift) + (r & ((1 << block_shift) - 1)) + 1
    b = ((t - 2) << block_shift) + (r >> block_shift) + 1
    return a, b
end

# Device twin of the pair test in the CPU `find_close_segments` (everything
# except the far-side PV admissibility, which runs on the compacted
# candidates): segments g1 < g2 are a candidate when they are far enough
# apart along a shared contour or carry the same PV jump, their
# node-to-segment contact distance is below δ, and they are not two parts of
# one reconnection stitch.
@inline function _flat_close_pair_candidate(g1, g2, x, y, pv, wrapx, wrapy,
                                            offsets, lengths, contour_of_node,
                                            local_index, corners,
                                            periodic, Lx, Ly, δ, δ2)
    ci = contour_of_node[g1]
    cj = contour_of_node[g2]
    li = local_index[g1]
    lj = local_index[g2]
    if ci == cj
        nc = lengths[ci]
        dist_along = abs(li - lj)
        dist_along = min(dist_along, nc - dist_along)
        dist_along > 2 || return false
    else
        _same_surgery_pv(pv[ci], pv[cj]) || return false
    end

    ax1 = x[g1]
    ay1 = y[g1]
    if li < lengths[ci]
        bx1 = x[g1 + 1]
        by1 = y[g1 + 1]
    else
        off = offsets[ci]
        bx1 = x[off] + wrapx[ci]
        by1 = y[off] + wrapy[ci]
    end

    ax2 = x[g2]
    ay2 = y[g2]
    if lj < lengths[cj]
        bx2 = x[g2 + 1]
        by2 = y[g2 + 1]
    else
        off = offsets[cj]
        bx2 = x[off] + wrapx[cj]
        by2 = y[off] + wrapy[cj]
    end

    if periodic && ci != cj
        ax2, ay2, bx2, by2 = _flat_contact_image(
            ax1, ay1, bx1, by1, ax2, ay2, bx2, by2, Lx, Ly)
    end

    _flat_surgery_contact_distance2(ax1, ay1, bx1, by1,
                                    ax2, ay2, bx2, by2) < δ2 || return false

    off_i = offsets[ci]
    off_j = offsets[cj]
    return !_flat_stitch_protected(
        l -> (x[off_i + l - 1], y[off_i + l - 1]),
        l -> !iszero(corners[off_i + l - 1]), lengths[ci], li,
        l -> (x[off_j + l - 1], y[off_j + l - 1]),
        l -> !iszero(corners[off_j + l - 1]), lengths[cj], lj,
        ci == cj, δ, periodic, Lx, Ly)
end

# Evaluates the segment pairs of block pairs `block_pair_offset+1 …` of the
# surviving list, writing chunk-local validity flags, so the caller sweeps the
# pair space with O(chunk) scratch. `eligible` is ascending, so `a < b`
# implies `g1 < g2`.
@kernel function _close_pair_candidate_kernel!(valid, block_pair_offset, nlocal,
                                               block_pairs, block_shift,
                                               neligible, eligible,
                                               x, y, pv, wrapx, wrapy, offsets,
                                               lengths, contour_of_node, local_index,
                                               corners, periodic, Lx, Ly, δ, δ2)
    local_idx = @index(Global)
    if local_idx <= nlocal
        a, b = _block_pair_segments(local_idx, block_pair_offset, block_pairs,
                                    block_shift)
        is_valid = false
        if a < b && b <= neligible
            is_valid = _flat_close_pair_candidate(
                eligible[a], eligible[b], x, y, pv, wrapx, wrapy, offsets,
                lengths, contour_of_node, local_index, corners,
                periodic, Lx, Ly, δ, δ2)
        end
        valid[local_idx] = is_valid ? UInt8(1) : UInt8(0)
    end
end

@kernel function _compact_close_pair_candidates_kernel!(pair_ci, pair_i,
                                                        pair_cj, pair_j,
                                                        slots, valid,
                                                        block_pair_offset,
                                                        block_pairs, block_shift,
                                                        eligible,
                                                        contour_of_node,
                                                        local_index, nlocal)
    local_idx = @index(Global)
    if local_idx <= nlocal && !iszero(valid[local_idx])
        slot = slots[local_idx]
        a, b = _block_pair_segments(local_idx, block_pair_offset, block_pairs,
                                    block_shift)
        g1 = eligible[a]
        g2 = eligible[b]
        pair_ci[slot] = contour_of_node[g1]
        pair_i[slot] = local_index[g1]
        pair_cj[slot] = contour_of_node[g2]
        pair_j[slot] = local_index[g2]
    end
end

# Segment pairs evaluated per launch when sweeping the surviving block pairs
# (rounded to whole block pairs, at least one). Bounds the validity/scan
# scratch to ~33 MB for any problem below ~10^6 eligible segments.
const _PAIR_SCAN_CHUNK = 1 << 20

function _empty_close_pair_candidates(dev::AbstractDevice)
    empty_ints = device_zeros(dev, Int, 0)
    return DeviceClosePairCandidates(empty_ints, empty_ints, empty_ints, empty_ints)
end

# Surviving block-pair indices (ascending) for the eligible segment list.
function _device_close_block_pairs(flat::FlatContourTopology{T}, eligible,
                                   block_shift::Int, δ, domain::AbstractDomain,
                                   dev::AbstractDevice) where {T}
    neligible = length(eligible)
    nblocks = ((neligible - 1) >> block_shift) + 1
    xlo = device_zeros(dev, T, nblocks)
    xhi = device_zeros(dev, T, nblocks)
    ylo = device_zeros(dev, T, nblocks)
    yhi = device_zeros(dev, T, nblocks)
    @_ka_launch dev nblocks _pair_block_bounds_kernel!(
        xlo, xhi, ylo, yhi, eligible, flat.x, flat.y, flat.offsets,
        flat.lengths, flat.contour_of_node, flat.local_index, block_shift,
        neligible, nblocks)

    nblockpairs = _triangular_pair_count(nblocks + 1)
    periodic, Lx, Ly = _flat_surgery_domain(domain, T)
    flags = device_zeros(dev, UInt8, nblockpairs)
    @_ka_launch dev nblockpairs _pair_block_overlap_kernel!(
        flags, xlo, xhi, ylo, yhi, periodic, Lx, Ly, T(δ), nblockpairs)

    slots = device_zeros(dev, Int, nblockpairs)
    count_store = device_zeros(dev, Int, 1)
    _device_compact_scan!(slots, count_store, flags, nblockpairs, dev)
    nsurvivors = to_cpu(count_store)[1]
    block_pairs = device_zeros(dev, Int, nsurvivors)
    if nsurvivors > 0
        @_ka_launch dev nblockpairs _compact_eligible_surgery_segments_kernel!(
            block_pairs, slots, flags, nblockpairs)
    end
    return block_pairs
end

# Candidates come out grouped by block pair; put them back in the order of
# the plain triangular sweep (by second segment, then first), so the output
# does not depend on the block or chunk size. The list is small (contacts
# only), so this is a bulk host round trip rather than a device sort.
function _sort_close_pair_candidates(candidates::DeviceClosePairCandidates,
                                     dev::AbstractDevice)
    pairs_out = _unpack_close_pair_candidates(candidates)
    sort!(pairs_out; by=p -> (p[3], p[4], p[1], p[2]))
    return _pack_close_pair_candidates(pairs_out, dev)
end

function _device_close_pair_candidate_buffer(flat::FlatContourTopology{T}, δ,
                                             domain::AbstractDomain,
                                             dev::AbstractDevice;
                                             pair_chunk::Int=_PAIR_SCAN_CHUNK) where {T}
    _flat_nnodes(flat) == 0 && return _empty_close_pair_candidates(dev)

    eligible = _device_eligible_surgery_segment_indices(flat, dev)
    neligible = length(eligible)
    neligible < 2 && return _empty_close_pair_candidates(dev)

    block_shift = _pair_block_shift(neligible)
    block_pairs = _device_close_block_pairs(flat, eligible, block_shift, δ,
                                            domain, dev)
    nblockpairs = length(block_pairs)
    nblockpairs == 0 && return _empty_close_pair_candidates(dev)

    # Sweep the surviving block pairs in fixed-size chunks: scratch stays
    # O(chunk) while the compacted candidate output — small in practice — is
    # concatenated across chunks.
    pair_shift = 2 * block_shift
    block_pairs_per_chunk = max(1, pair_chunk >> pair_shift)
    chunk = min(nblockpairs, block_pairs_per_chunk) << pair_shift
    valid = device_zeros(dev, UInt8, chunk)
    slots = device_zeros(dev, Int, chunk)
    scan_a = device_zeros(dev, Int, chunk)
    scan_b = device_zeros(dev, Int, chunk)
    count_store = device_zeros(dev, Int, 1)
    periodic, Lx, Ly = _flat_surgery_domain(domain, T)
    δT = T(δ)
    δ2 = δT^2

    V = typeof(slots)
    parts = Tuple{V,V,V,V}[]
    total = 0
    lo = 0
    while lo < nblockpairs
        len = min(block_pairs_per_chunk, nblockpairs - lo) << pair_shift
        @_ka_launch dev len _close_pair_candidate_kernel!(
            valid, lo, len, block_pairs, block_shift, neligible, eligible,
            flat.x, flat.y, flat.pv, flat.wrapx, flat.wrapy, flat.offsets,
            flat.lengths, flat.contour_of_node, flat.local_index, flat.corners,
            periodic, Lx, Ly, δT, δ2)
        # Most chunks hold no contact. One device reduction detects that and
        # skips the O(log chunk)-launch compaction scan and its count readback.
        if any(!iszero, view(valid, 1:len))
            _device_compact_scan!(slots, count_store, valid, len, dev, scan_a, scan_b)
            c = to_cpu(count_store)[1]
            p_ci = device_zeros(dev, Int, c)
            p_i = device_zeros(dev, Int, c)
            p_cj = device_zeros(dev, Int, c)
            p_j = device_zeros(dev, Int, c)
            @_ka_launch dev len _compact_close_pair_candidates_kernel!(
                p_ci, p_i, p_cj, p_j, slots, valid, lo, block_pairs,
                block_shift, eligible, flat.contour_of_node,
                flat.local_index, len)
            push!(parts, (p_ci, p_i, p_cj, p_j))
            total += c
        end
        lo += len >> pair_shift
    end

    total == 0 && return _empty_close_pair_candidates(dev)

    if length(parts) == 1
        candidates = DeviceClosePairCandidates(parts[1][1], parts[1][2],
                                               parts[1][3], parts[1][4])
    else
        pair_ci = device_zeros(dev, Int, total)
        pair_i = device_zeros(dev, Int, total)
        pair_cj = device_zeros(dev, Int, total)
        pair_j = device_zeros(dev, Int, total)
        off = 1
        for (p_ci, p_i, p_cj, p_j) in parts
            n = length(p_ci)
            copyto!(pair_ci, off, p_ci, 1, n)
            copyto!(pair_i, off, p_i, 1, n)
            copyto!(pair_cj, off, p_cj, 1, n)
            copyto!(pair_j, off, p_j, 1, n)
            off += n
        end
        candidates = DeviceClosePairCandidates(pair_ci, pair_i, pair_cj, pair_j)
    end
    return total == 1 ? candidates : _sort_close_pair_candidates(candidates, dev)
end

# Adapters: any contour container, domain defaults to unbounded, dev to CPU.
function _device_close_pair_candidate_buffer(input::_UnflatContourInput, δ,
                                             domain::AbstractDomain=UnboundedDomain(),
                                             dev::AbstractDevice=CPU(); kwargs...)
    return _device_close_pair_candidate_buffer(_as_flat(input, dev), δ, domain, dev;
                                               kwargs...)
end
_device_close_pair_candidate_buffer(input::_UnflatContourInput, δ, dev::AbstractDevice;
                                    kwargs...) =
    _device_close_pair_candidate_buffer(input, δ, UnboundedDomain(), dev; kwargs...)

function _unpack_close_pair_candidates(candidates::DeviceClosePairCandidates)
    ci = to_cpu(candidates.ci)
    i = to_cpu(candidates.i)
    cj = to_cpu(candidates.cj)
    j = to_cpu(candidates.j)
    pairs_out = Vector{Tuple{Int,Int,Int,Int}}(undef, length(ci))
    @inbounds for k in eachindex(ci)
        pairs_out[k] = (ci[k], i[k], cj[k], j[k])
    end
    return pairs_out
end


@inline function _flat_segment_endpoints(x, y, wrapx, wrapy, offsets, lengths, ci, i)
    off = offsets[ci]
    n = lengths[ci]
    g = off + i - 1
    ax = x[g]
    ay = y[g]
    bx = i < n ? x[g + 1] : x[off] + wrapx[ci]
    by = i < n ? y[g + 1] : y[off] + wrapy[ci]
    return ax, ay, bx, by
end

@inline function _flat_probe_in_closed_contour(probe, x, y, wrapx, wrapy,
                                               offsets, lengths, ci,
                                               periodic, Lx, Ly)
    (!iszero(wrapx[ci]) || !iszero(wrapy[ci])) && return false
    off = offsets[ci]
    getnode = i -> (x[off + i - 1], y[off + i - 1])
    return _probe_in_polygon(probe, lengths[ci], getnode, periodic, Lx, Ly)
end

@inline function _flat_same_side_level(x, y, pv, wrapx, wrapy, offsets, lengths,
                                       ci, i, cj, j, side, δ, ncontours,
                                       periodic, Lx, Ly)
    p = _side_probe(_flat_segment_endpoints(x, y, wrapx, wrapy, offsets, lengths, ci, i)..., side, δ)
    q = _side_probe(_flat_segment_endpoints(x, y, wrapx, wrapy, offsets, lengths, cj, j)..., side, δ)
    return _same_side_level(pv[ci], pv[cj], ncontours,
        k -> _flat_probe_in_closed_contour(p, x, y, wrapx, wrapy, offsets,
                                           lengths, k, periodic, Lx, Ly),
        k -> _flat_probe_in_closed_contour(q, x, y, wrapx, wrapy, offsets,
                                           lengths, k, periodic, Lx, Ly),
        k -> sign(_flat_closed_area2(x, y, wrapx, wrapy, offsets, lengths, k)) * pv[k])
end

# Device twin of the far-side admissibility test in `find_close_segments`.
@kernel function _admissible_close_pair_kernel!(valid, pair_ci, pair_i,
                                                pair_cj, pair_j, x, y, pv,
                                                wrapx, wrapy, offsets, lengths,
                                                δ, ncontours, periodic, Lx, Ly,
                                                npairs)
    k = @index(Global)
    if k <= npairs
        ci = pair_ci[k]
        cj = pair_cj[k]
        ok = ci == cj
        if !ok
            i = pair_i[k]
            j = pair_j[k]
            ax1, ay1, bx1, by1 = _flat_segment_endpoints(x, y, wrapx, wrapy,
                                                         offsets, lengths, ci, i)
            ax2, ay2, bx2, by2 = _flat_segment_endpoints(x, y, wrapx, wrapy,
                                                         offsets, lengths, cj, j)
            if periodic
                ax2, ay2, bx2, by2 = _flat_contact_image(
                    ax1, ay1, bx1, by1, ax2, ay2, bx2, by2, Lx, Ly)
            end
            side_i = _flat_far_side(ax1, ay1, bx1, by1,
                                    (ax2 + bx2) / 2, (ay2 + by2) / 2)
            side_j = _flat_far_side(ax2, ay2, bx2, by2,
                                    (ax1 + bx1) / 2, (ay1 + by1) / 2)
            ok = side_i == side_j &&
                 _flat_same_side_level(x, y, pv, wrapx, wrapy, offsets, lengths,
                                       ci, i, cj, j, side_i, δ, ncontours,
                                       periodic, Lx, Ly)
        end
        valid[k] = ok ? UInt8(1) : UInt8(0)
    end
end

function _device_admissible_close_segment_buffer(flat::FlatContourTopology{T}, δ,
                                                 domain::AbstractDomain,
                                                 dev::AbstractDevice) where {T}
    candidates = _device_close_pair_candidate_buffer(flat, δ, domain, dev)
    npairs = length(candidates.ci)
    npairs == 0 && return candidates

    ncontours = _flat_ncontours(flat)
    valid = device_zeros(dev, UInt8, npairs)
    periodic, Lx, Ly = _flat_surgery_domain(domain, T)
    @_ka_launch dev npairs _admissible_close_pair_kernel!(
        valid, candidates.ci, candidates.i, candidates.cj, candidates.j,
        flat.x, flat.y, flat.pv, flat.wrapx, flat.wrapy, flat.offsets,
        flat.lengths, T(δ), ncontours, periodic, Lx, Ly, npairs)

    slots = device_zeros(dev, Int, npairs)
    count_store = device_zeros(dev, Int, 1)
    _device_compact_scan!(slots, count_store, valid, npairs, dev)
    nadmissible = to_cpu(count_store)[1]

    out_ci = device_zeros(dev, Int, nadmissible)
    out_i = device_zeros(dev, Int, nadmissible)
    out_cj = device_zeros(dev, Int, nadmissible)
    out_j = device_zeros(dev, Int, nadmissible)
    if nadmissible > 0
        @_ka_launch dev npairs _compact_selected_pair_candidates_kernel!(
            out_ci, out_i, out_cj, out_j, slots, valid, candidates.ci,
            candidates.i, candidates.cj, candidates.j, npairs)
    end

    return DeviceClosePairCandidates(out_ci, out_i, out_cj, out_j)
end

# Adapter: any contour container; the admissibility test always takes an
# explicit domain.
function _device_admissible_close_segment_buffer(input::_UnflatContourInput, δ,
                                                 domain::AbstractDomain,
                                                 dev::AbstractDevice=CPU())
    return _device_admissible_close_segment_buffer(_as_flat(input, dev), δ, domain, dev)
end

# Host-side test seam: unpacked candidate tuples.
function _device_close_pair_candidates(contours::Vector{PVContour{T}}, δ,
                                       dev::AbstractDevice=CPU()) where {T}
    return _unpack_close_pair_candidates(
        _device_close_pair_candidate_buffer(contours, δ, dev))
end

function _pack_pair_vectors(pairs::Vector{Tuple{Int,Int,Int,Int}},
                            dev::AbstractDevice=CPU())
    npairs = length(pairs)
    ci = Vector{Int}(undef, npairs)
    i = Vector{Int}(undef, npairs)
    cj = Vector{Int}(undef, npairs)
    j = Vector{Int}(undef, npairs)
    @inbounds for k in 1:npairs
        ci[k], i[k], cj[k], j[k] = pairs[k]
    end
    return to_device(dev, ci), to_device(dev, i), to_device(dev, cj), to_device(dev, j)
end

function _pack_close_pair_candidates(pairs::Vector{Tuple{Int,Int,Int,Int}},
                                     dev::AbstractDevice=CPU())
    ci, i, cj, j = _pack_pair_vectors(pairs, dev)
    return DeviceClosePairCandidates(ci, i, cj, j)
end

# Normalize a `_DevicePairList` to packed device candidates.
_as_candidates(candidates::DeviceClosePairCandidates, ::AbstractDevice) = candidates
_as_candidates(pairs::Vector{Tuple{Int,Int,Int,Int}}, dev::AbstractDevice) =
    _pack_close_pair_candidates(pairs, dev)

@kernel function _pair_distance_plan_kernel!(distance2, op, pair_ci, pair_i,
                                             pair_cj, pair_j, x, y, wrapx,
                                             wrapy, offsets, lengths,
                                             periodic, Lx, Ly, npairs)
    k = @index(Global)
    if k <= npairs
        ci = pair_ci[k]
        i = pair_i[k]
        cj = pair_cj[k]
        j = pair_j[k]

        g1 = offsets[ci] + i - 1
        ax1 = x[g1]
        ay1 = y[g1]
        if i < lengths[ci]
            bx1 = x[g1 + 1]
            by1 = y[g1 + 1]
        else
            off = offsets[ci]
            bx1 = x[off] + wrapx[ci]
            by1 = y[off] + wrapy[ci]
        end

        g2 = offsets[cj] + j - 1
        ax2 = x[g2]
        ay2 = y[g2]
        if j < lengths[cj]
            bx2 = x[g2 + 1]
            by2 = y[g2 + 1]
        else
            off = offsets[cj]
            bx2 = x[off] + wrapx[cj]
            by2 = y[off] + wrapy[cj]
        end

        if periodic && ci != cj
            ax2, ay2, bx2, by2 = _flat_contact_image(
                ax1, ay1, bx1, by1, ax2, ay2, bx2, by2, Lx, Ly)
        end

        distance2[k] = _flat_surgery_contact_distance2(ax1, ay1, bx1, by1,
                                                       ax2, ay2, bx2, by2)
        op[k] = ci == cj ? UInt8(1) : UInt8(2)
    end
end

function _device_reconnection_plan_from_vectors(flat::FlatContourTopology{T},
                                                pair_ci, pair_i, pair_cj, pair_j,
                                                domain::AbstractDomain,
                                                dev::AbstractDevice) where {T}
    npairs = length(pair_ci)
    distance2 = device_zeros(dev, T, npairs)
    op = device_zeros(dev, UInt8, npairs)
    selected = device_zeros(dev, UInt8, npairs)
    if npairs > 0
        periodic, Lx, Ly = _flat_surgery_domain(domain, T)
        @_ka_launch dev npairs _pair_distance_plan_kernel!(
            distance2, op, pair_ci, pair_i, pair_cj, pair_j,
            flat.x, flat.y, flat.wrapx, flat.wrapy, flat.offsets,
            flat.lengths, periodic, Lx, Ly, npairs)
    end
    return DeviceReconnectionPlan(pair_ci, pair_i, pair_cj, pair_j,
                                  distance2, op, selected)
end

# Adapters: any contour container and pair list, domain defaults to unbounded.
function _device_reconnection_plan(input::_DeviceContourInput, pairs::_DevicePairList,
                                   domain::AbstractDomain=UnboundedDomain(),
                                   dev::AbstractDevice=CPU())
    c = _as_candidates(pairs, dev)
    return _device_reconnection_plan_from_vectors(
        _as_flat(input, dev), c.ci, c.i, c.cj, c.j, domain, dev)
end
_device_reconnection_plan(input::_DeviceContourInput, pairs::_DevicePairList,
                          dev::AbstractDevice) =
    _device_reconnection_plan(input, pairs, UnboundedDomain(), dev)

@kernel function _compact_selected_pair_candidates_kernel!(out_ci, out_i,
                                                           out_cj, out_j,
                                                           slots, selected,
                                                           pair_ci, pair_i,
                                                           pair_cj, pair_j,
                                                           npairs)
    k = @index(Global)
    if k <= npairs && !iszero(selected[k])
        slot = slots[k]
        out_ci[slot] = pair_ci[k]
        out_i[slot] = pair_i[k]
        out_cj[slot] = pair_cj[k]
        out_j[slot] = pair_j[k]
    end
end

# Greedy independent-pair planner, run on the host: rank candidates by
# `(distance2, (ci, i, cj, j))` exactly like the CPU `_select_reconnection_pairs`
# and take each contour at most once, closest first. Returns the per-candidate
# selection flags and the chosen candidate indices in pick order. The
# candidate list is small (admissible contacts only), so this is far cheaper
# than a serial O(npairs × nselected) pass on a single device work-item.
function _select_independent_pairs_host(pair_ci::Vector{Int}, pair_i::Vector{Int},
                                        pair_cj::Vector{Int}, pair_j::Vector{Int},
                                        distance2::Vector{T}, ncontours::Int) where {T}
    npairs = length(pair_ci)
    ranked = Vector{Tuple{T,Int,Int,Int,Int,Int}}(undef, npairs)
    @inbounds for k in 1:npairs
        ranked[k] = (distance2[k], pair_ci[k], pair_i[k], pair_cj[k], pair_j[k], k)
    end
    _sort_reconnection_candidates!(ranked)

    used_contours = falses(ncontours)
    selected = zeros(UInt8, npairs)
    picks = Int[]
    sizehint!(picks, min(npairs, ncontours))
    @inbounds for (_, ci, _, cj, _, k) in ranked
        (used_contours[ci] || used_contours[cj]) && continue
        push!(picks, k)
        selected[k] = UInt8(1)
        used_contours[ci] = true
        used_contours[cj] = true
    end
    return selected, picks
end

# Selected pairs are laid out in pick order (closest first), so split
# daughters are appended in the same order on both backends and the resulting
# contour vectors match element for element. `plan.selected` is populated as
# well because the rewrite layout oracle and tests read it.
function _device_select_reconnection_pair_buffer(flat::FlatContourTopology,
                                                 candidates::DeviceClosePairCandidates,
                                                 domain::AbstractDomain,
                                                 dev::AbstractDevice)
    npairs = length(candidates.ci)
    if npairs == 0
        empty_ints = device_zeros(dev, Int, 0)
        return DeviceClosePairCandidates(empty_ints, empty_ints, empty_ints, empty_ints)
    end

    plan = _device_reconnection_plan(flat, candidates, domain, dev)
    h_ci = to_cpu(plan.ci)
    h_i = to_cpu(plan.i)
    h_cj = to_cpu(plan.cj)
    h_j = to_cpu(plan.j)
    selected, picks = _select_independent_pairs_host(
        h_ci, h_i, h_cj, h_j, to_cpu(plan.distance2), _flat_ncontours(flat))
    copyto!(plan.selected, selected)

    return DeviceClosePairCandidates(to_device(dev, h_ci[picks]),
                                     to_device(dev, h_i[picks]),
                                     to_device(dev, h_cj[picks]),
                                     to_device(dev, h_j[picks]))
end

# Adapters: any contour container and pair list, domain defaults to unbounded.
function _device_select_reconnection_pair_buffer(input::_UnflatContourInput,
                                                 pairs::_DevicePairList,
                                                 domain::AbstractDomain=UnboundedDomain(),
                                                 dev::AbstractDevice=CPU())
    return _device_select_reconnection_pair_buffer(
        _as_flat(input, dev), _as_candidates(pairs, dev), domain, dev)
end
_device_select_reconnection_pair_buffer(input::_UnflatContourInput, pairs::_DevicePairList,
                                        dev::AbstractDevice) =
    _device_select_reconnection_pair_buffer(input, pairs, UnboundedDomain(), dev)
