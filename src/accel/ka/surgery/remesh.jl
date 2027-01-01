# Dritschel weighted remeshing: node density from curvature, cubic
# interpolation onto the new node distribution, corner promotion/demotion, and
# area-preserving correction.

@inline function _flat_target_interval_count(total_length, current::Int, μ, Δ_max)
    min_intervals = max(1, Int(ceil(total_length / Δ_max)))
    max_intervals = max(min_intervals, Int(floor(total_length / μ)))
    return clamp(current, min_intervals, max_intervals)
end

@inline function _flat_closed_remesh_interval_count(total_length, q, μ, Δ_max)
    min_intervals = max(3, Int(ceil(total_length / Δ_max)))
    max_intervals = max(min_intervals, Int(floor(total_length / μ)))
    return clamp(Int(round(q)), min_intervals, max_intervals)
end

# A span of (numerically) zero length cannot be resampled; like the CPU
# `_resample_fixed_corner_path`, its original nodes are kept verbatim, so it
# contributes exactly `current` segments.
@inline _flat_degenerate_span(total_length) = iszero(total_length)

@inline function _flat_fixed_span_interval_count(total_length, q, current::Int,
                                                 μ, Δ_max)
    if _flat_degenerate_span(total_length)
        return max(1, current)
    end
    min_intervals = max(1, Int(ceil(total_length / Δ_max)))
    max_intervals = max(min_intervals, Int(floor(total_length / μ)))
    target_intervals = _flat_target_interval_count(total_length, current, μ, Δ_max)
    n_intervals = clamp(Int(round(q)), min_intervals, max_intervals)
    return max(1, n_intervals, target_intervals)
end

# Device twin of `_has_coincident_node`: whether any node other than `g` lies
# at the same point as node `g`, within the stitch tolerance.
@inline function _flat_has_coincident_node(x, y, g, total_nodes, δ, periodic, Lx, Ly)
    px = x[g]
    py = y[g]
    tol = _flat_stitch_tolerance(px, py, δ)
    tol2 = tol * tol
    found = false
    @inbounds for h in 1:total_nodes
        if h != g
            found |= _flat_within_tolerance(px - x[h], py - y[h], tol2,
                                            periodic, Lx, Ly)
        end
    end
    return found
end

# Reads only coordinates besides its own flag, so the in-place update of
# `corners` does not depend on workitem order.
@kernel function _demote_obtuse_state_corners_kernel!(corners, x, y, wrapx,
                                                      wrapy, offsets, lengths,
                                                      contour_of_node,
                                                      local_index, total_nodes,
                                                      δ, periodic, Lx, Ly)
    g = @index(Global)
    if g <= total_nodes && !iszero(corners[g])
        ci = contour_of_node[g]
        li = local_index[g]
        n = lengths[ci]
        if n >= 3
            off = offsets[ci]
            curr_x = x[g]
            curr_y = y[g]
            prev_x = li == 1 ? x[off + n - 1] - wrapx[ci] : x[g - 1]
            prev_y = li == 1 ? y[off + n - 1] - wrapy[ci] : y[g - 1]
            next_x = li == n ? x[off] + wrapx[ci] : x[g + 1]
            next_y = li == n ? y[off] + wrapy[ci] : y[g + 1]
            vprev_x = prev_x - curr_x
            vprev_y = prev_y - curr_y
            vnext_x = next_x - curr_x
            vnext_y = next_y - curr_y
            l_prev = sqrt(vprev_x * vprev_x + vprev_y * vprev_y)
            l_next = sqrt(vnext_x * vnext_x + vnext_y * vnext_y)
            # The two coincident nodes of a reconnection stitch keep their
            # labels (see the CPU `_demote_obtuse_corners`).
            if _resolved_corner_angle(l_prev, l_next) &&
               vprev_x * vnext_x + vprev_y * vnext_y < zero(curr_x) &&
               !_flat_has_coincident_node(x, y, g, total_nodes, δ,
                                          periodic, Lx, Ly)
                corners[g] = UInt8(0)
            end
        end
    end
end

@kernel function _promote_high_curvature_state_corners_kernel!(
    out_corners, corners, x, y, wrapx, wrapy, offsets, lengths,
    δ, μ, ncontours)
    ci = @index(Global)
    if ci <= ncontours
        off = offsets[ci]
        n = lengths[ci]
        @inbounds for li in 1:n
            g = off + li - 1
            out_corners[g] = corners[g]
        end
        # Like the CPU `_promote_high_curvature_corners`, a closed contour
        # below the remeshing resolution (perimeter under 4μ) is not labelled.
        # Same summation order as `_contour_perimeter`.
        perimeter = zero(δ)
        if n >= 3 && iszero(wrapx[ci]) && iszero(wrapy[ci])
            @inbounds for li in 1:n
                g = off + li - 1
                gn = li == n ? off : g + 1
                dx = x[gn] - x[g]
                dy = y[gn] - y[g]
                perimeter += sqrt(dx * dx + dy * dy)
            end
        end
        if n >= 3 && iszero(wrapx[ci]) && iszero(wrapy[ci]) && !(perimeter < 4 * μ)
            @inbounds for li in 1:n
                g = off + li - 1
                iszero(out_corners[g]) || continue
                prev_i = li == 1 ? n : li - 1
                next_i = li == n ? 1 : li + 1
                prev_g = off + prev_i - 1
                next_g = off + next_i - 1
                (iszero(out_corners[prev_g]) && iszero(out_corners[next_g])) || continue
                κ = _state_signed_node_curvature(x, y, wrapx, wrapy, offsets,
                                                 lengths, corners, ci, li)
                abs(κ) >= inv(δ) || continue
                curr_x = x[g]
                curr_y = y[g]
                prev_x = li == 1 ? x[off + n - 1] - wrapx[ci] : x[g - 1]
                prev_y = li == 1 ? y[off + n - 1] - wrapy[ci] : y[g - 1]
                next_x = li == n ? x[off] + wrapx[ci] : x[g + 1]
                next_y = li == n ? y[off] + wrapy[ci] : y[g + 1]
                v1x = prev_x - curr_x
                v1y = prev_y - curr_y
                v2x = next_x - curr_x
                v2y = next_y - curr_y
                if v1x * v2x + v1y * v2y > zero(curr_x)
                    out_corners[g] = UInt8(1)
                end
            end
        end
    end
end

function _demote_obtuse_corners!(state::DeviceContourState{T}, δ,
                                 domain::AbstractDomain,
                                 dev::AbstractDevice=CPU()) where {T}
    total_nodes = length(state.x)
    total_nodes == 0 && return state
    periodic, Lx, Ly = _flat_surgery_domain(domain, T)
    @_ka_launch dev total_nodes _demote_obtuse_state_corners_kernel!(
        state.corners, state.x, state.y, state.wrapx, state.wrapy,
        state.offsets, state.lengths, state.contour_of_node,
        state.local_index, total_nodes, T(δ), periodic, Lx, Ly)
    return state
end
_demote_obtuse_corners!(state::DeviceContourState{T},
                        dev::AbstractDevice=CPU()) where {T} =
    _demote_obtuse_corners!(state, zero(T), UnboundedDomain(), dev)

_promote_high_curvature_corners!(state::DeviceContourState{T}, δ,
                                 dev::AbstractDevice=CPU()) where {T} =
    _promote_high_curvature_corners!(state, δ, zero(T), dev)

function _promote_high_curvature_corners!(state::DeviceContourState{T}, δ, μ,
                                          dev::AbstractDevice) where {T}
    total_nodes = length(state.x)
    out_corners = device_zeros(dev, UInt8, total_nodes)
    ncontours = length(state.lengths)
    if ncontours > 0
        @_ka_launch dev ncontours _promote_high_curvature_state_corners_kernel!(
            out_corners, state.corners, state.x, state.y, state.wrapx,
            state.wrapy, state.offsets, state.lengths, T(δ), T(μ), ncontours)
    end
    state.corners = out_corners
    return state
end

# Per-node remesh inputs. Besides the per-segment length and node curvature,
# this precomputes what the O(n²) density loop reads per source segment
# (midpoint and |pv|·length) and the per-node partials of the per-contour
# perimeter and signed area, which a segmented scan then reduces.
@kernel function _remesh_input_geometry_kernel!(seg_lengths, signed_curvatures,
                                                abs_curvatures, seg_midx, seg_midy,
                                                seg_weight, area_part,
                                                x, y, pv, wrapx, wrapy, offsets,
                                                lengths, contour_of_node,
                                                local_index, corners,
                                                total_nodes)
    g = @index(Global)
    if g <= total_nodes
        @inbounds begin
            ci = contour_of_node[g]
            li = local_index[g]
            off = offsets[ci]
            ax = x[g]
            ay = y[g]
            bx = li < lengths[ci] ? x[g + 1] : x[off] + wrapx[ci]
            by = li < lengths[ci] ? y[g + 1] : y[off] + wrapy[ci]
            dx = bx - ax
            dy = by - ay
            ei = sqrt(dx * dx + dy * dy)
            seg_lengths[g] = ei
            seg_midx[g] = (ax + bx) / 2
            seg_midy[g] = (ay + by) / 2
            seg_weight[g] = ei * abs(pv[ci])
            κ = _state_signed_node_curvature(x, y, wrapx, wrapy, offsets,
                                             lengths, corners, ci, li)
            signed_curvatures[g] = κ
            abs_curvatures[g] = abs(κ)
            ox = eltype(area_part)(x[off])
            oy = eltype(area_part)(y[off])
            px = ax - ox
            py = ay - oy
            next_x = bx - ox
            next_y = by - oy
            area_part[g] = px * next_y - next_x * py
        end
    end
end

@kernel function _remesh_contour_geometry_kernel!(perimeters, target_area,
                                                  perim_scan, area_scan,
                                                  offsets, lengths, ncontours)
    ci = @index(Global)
    if ci <= ncontours
        @inbounds begin
            T = eltype(perimeters)
            n = lengths[ci]
            last = offsets[ci] + n - 1
            perimeters[ci] = n > 0 ? perim_scan[last] : zero(T)
            target_area[ci] = n > 0 ? area_scan[last] / 2 : zero(T)
        end
    end
end

@kernel function _remesh_node_density_kernel!(node_density_curvatures, x, y,
                                              contour_of_node, seg_midx,
                                              seg_midy, seg_weight,
                                              abs_curvatures, perimeters, μ,
                                              Δ_max, domain, total_nodes)
    g = @index(Global)
    if g <= total_nodes
        ci = contour_of_node[g]
        xj = x[g]
        yj = y[g]
        L = max(perimeters[ci] / eltype(x)(2π), Δ_max)
        d2_floor = eps(typeof(L)) * L^2
        numerator = zero(L)
        denominator = zero(L)

        # Four contiguous loads per source segment (midpoint, |pv|·length,
        # |κ|); the per-segment geometry is precomputed by
        # `_remesh_input_geometry_kernel!`.
        @inbounds for sg in 1:total_nodes
            w = seg_weight[sg]
            iszero(w) && continue
            dx, dy = _min_image(SVector(xj - seg_midx[sg], yj - seg_midy[sg]), domain)
            d2 = max(dx * dx + dy * dy, d2_floor)
            weight = w / d2
            denominator += weight
            numerator += weight * abs_curvatures[sg]
        end

        # Units of |pv|/length: see the CPU `_dritschel_segment_densities`.
        K_j = iszero(denominator) ? zero(denominator) : numerator / denominator
        α = eltype(x)(2) / eltype(x)(3)
        sqrt2 = sqrt(eltype(x)(2))
        # Public μ is a length; the dimensionless density parameter is μ/L.
        node_density_curvatures[g] = inv(μ) * (K_j * L)^α + sqrt2 * K_j
    end
end

@kernel function _remesh_raw_density_kernel!(raw_densities, raw_weighted, x,
                                             offsets, lengths, contour_of_node,
                                             local_index, seg_lengths,
                                             node_density_curvatures, δ,
                                             total_nodes)
    g = @index(Global)
    if g <= total_nodes
        ci = contour_of_node[g]
        li = local_index[g]
        next_g = li < lengths[ci] ? g + 1 : offsets[ci]
        sqrt2 = sqrt(eltype(x)(2))
        κ̃ = (node_density_curvatures[g] + node_density_curvatures[next_g]) / 2
        raw = κ̃ <= zero(κ̃) ? zero(κ̃) : κ̃ / (one(κ̃) + δ * κ̃ / sqrt2)
        raw_densities[g] = raw
        raw_weighted[g] = raw * seg_lengths[g]
    end
end

@kernel function _remesh_density_scale_kernel!(density_scale, x, offsets,
                                               lengths, weighted_scan,
                                               perimeters, μ, Δ_max, ncontours)
    ci = @index(Global)
    if ci <= ncontours
        n = lengths[ci]
        @inbounds weighted = n > 0 ? weighted_scan[offsets[ci] + n - 1] :
                                     zero(eltype(x))

        min_density = one(eltype(x)) / Δ_max
        target_intervals = _flat_target_interval_count(perimeters[ci], n, μ, Δ_max)
        density_scale[ci] = weighted <= eps(typeof(weighted)) ?
                            min_density :
                            eltype(x)(target_intervals) / weighted
    end
end

# Per-node clamped density and the weighted-measure / corner partials that a
# segmented scan turns into the per-contour measure prefix (`measure_start`),
# total measure, and corner presence.
@kernel function _remesh_density_measure_kernel!(densities, measure_part,
                                                 corner_part, raw_densities,
                                                 density_scale, seg_lengths,
                                                 corners, contour_of_node,
                                                 μ, Δ_max, total_nodes)
    g = @index(Global)
    if g <= total_nodes
        @inbounds begin
            ci = contour_of_node[g]
            T = eltype(densities)
            density = clamp(raw_densities[g] * density_scale[ci],
                            one(T) / Δ_max, one(T) / μ)
            densities[g] = density
            measure_part[g] = seg_lengths[g] * density
            corner_part[g] = iszero(corners[g]) ? zero(T) : one(T)
        end
    end
end

# Exclusive measure prefix within each contour from the inclusive scan.
@kernel function _remesh_measure_start_kernel!(measure_start, measure_scan,
                                               local_index, total_nodes)
    g = @index(Global)
    if g <= total_nodes
        @inbounds measure_start[g] = local_index[g] == 1 ?
                                     zero(eltype(measure_start)) :
                                     measure_scan[g - 1]
    end
end

# Per-contour remesh sizing. The measure totals come from the segmented scan;
# only the fixed-corner span walk (inherently sequential per contour) remains
# a per-contour loop.
@kernel function _remesh_measure_kernel!(q_measure, out_lengths,
                                         remesh_mode,
                                         out_pv, out_wrapx, out_wrapy,
                                         measure_scan, corner_scan,
                                         densities, corners,
                                         seg_lengths, perimeters,
                                         in_pv, in_wrapx, in_wrapy,
                                         offsets, lengths, μ, Δ_max,
                                         periodic, ncontours)
    ci = @index(Global)
    if ci <= ncontours
        off = offsets[ci]
        n = lengths[ci]
        @inbounds measure = n > 0 ? measure_scan[off + n - 1] : zero(eltype(densities))
        @inbounds has_corner = n > 0 && !iszero(corner_scan[off + n - 1])
        q_measure[ci] = measure
        out_pv[ci] = in_pv[ci]
        out_wrapx[ci] = in_wrapx[ci]
        out_wrapy[ci] = in_wrapy[ci]

        spanning = !iszero(in_wrapx[ci]) || !iszero(in_wrapy[ci])
        if n == 2 && periodic && spanning
            remesh_mode[ci] = UInt8(3)
            out_lengths[ci] = _straight_intervals(seg_lengths[off], Δ_max) +
                              _straight_intervals(seg_lengths[off + 1], Δ_max)
        elseif n < 3
            remesh_mode[ci] = UInt8(2)
            out_lengths[ci] = n
        elseif has_corner
            total_out = 0
            first_corner = 0
            prev_corner = 0
            @inbounds for li in 1:n
                if !iszero(corners[off + li - 1])
                    first_corner == 0 && (first_corner = li)
                    if prev_corner != 0
                        span_len = zero(eltype(densities))
                        span_measure = zero(eltype(densities))
                        span_segments = 0
                        seg = prev_corner
                        while seg != li
                            gi = off + seg - 1
                            span_len += seg_lengths[gi]
                            span_measure += seg_lengths[gi] * densities[gi]
                            span_segments += 1
                            seg = seg < n ? seg + 1 : 1
                        end
                        total_out += _flat_fixed_span_interval_count(
                            span_len, span_measure, span_segments, μ, Δ_max)
                    end
                    prev_corner = li
                end
            end
            if prev_corner != 0
                span_len = zero(eltype(densities))
                span_measure = zero(eltype(densities))
                span_segments = 0
                seg = prev_corner
                while seg != first_corner
                    gi = off + seg - 1
                    span_len += seg_lengths[gi]
                    span_measure += seg_lengths[gi] * densities[gi]
                    span_segments += 1
                    seg = seg < n ? seg + 1 : 1
                end
                if prev_corner == first_corner
                    @inbounds for li in 1:n
                        gi = off + li - 1
                        span_len += seg_lengths[gi]
                        span_measure += seg_lengths[gi] * densities[gi]
                    end
                    span_segments = n
                end
                total_out += _flat_fixed_span_interval_count(
                    span_len, span_measure, span_segments, μ, Δ_max)
            end

            if total_out >= 3
                remesh_mode[ci] = UInt8(1)
                out_lengths[ci] = total_out
            else
                remesh_mode[ci] = UInt8(2)
                out_lengths[ci] = n
            end
        elseif _flat_degenerate_span(perimeters[ci])
            # A closed contour of (numerically) zero perimeter cannot be
            # resampled; the CPU `_resample_closed_weighted` returns its nodes
            # unchanged. Cornered contours took the fixed-corner path above.
            remesh_mode[ci] = UInt8(2)
            out_lengths[ci] = n
        else
            remesh_mode[ci] = UInt8(0)
            out_lengths[ci] = _flat_closed_remesh_interval_count(perimeters[ci],
                                                                 measure, μ, Δ_max)
        end
    end
end

# Remesh point on a segment; shares `_remesh_cubic_point_scalar` with the CPU
# `_point_at_weighted_measure`, including the bulge taper for edges longer
# than Δ_max.
@inline function _flat_cubic_point_xy(ax, ay, bx, by, κa, κb, p, Δ_max)
    return _remesh_cubic_point_scalar(ax, ay, bx, by, κa, κb, p, Δ_max)
end

@kernel function _materialize_remesh_outputs_kernel!(out_x, out_y, out_corners,
                                                     out_offsets, out_lengths,
                                                     out_node_contour, x, y,
                                                     wrapx, wrapy, offsets,
                                                     lengths, seg_lengths,
                                                     signed_curvatures,
                                                     densities, measure_start,
                                                     q_measure, remesh_mode,
                                                     corners, μ, Δ_max,
                                                     total_out_nodes)
    g = @index(Global)
    if g <= total_out_nodes
        ci = out_node_contour[g]
        out_local = g - out_offsets[ci] + 1
        off = offsets[ci]
        n = lengths[ci]
        ox = zero(eltype(out_x))
        oy = zero(eltype(out_y))
        corner = UInt8(0)
        written = false

        if remesh_mode[ci] == UInt8(3)
            first_count = _straight_intervals(seg_lengths[off], Δ_max)
            first_edge = out_local <= first_count
            start = first_edge ? off : off + 1
            j = first_edge ? out_local - 1 : out_local - first_count - 1
            count = first_edge ? first_count : out_lengths[ci] - first_count
            t = eltype(x)(j) / count
            bx = first_edge ? x[off + 1] : x[off] + wrapx[ci]
            by = first_edge ? y[off + 1] : y[off] + wrapy[ci]
            ox = x[start] + t * (bx - x[start])
            oy = y[start] + t * (by - y[start])
            corner = iszero(j) ? corners[start] : UInt8(0)
            written = true
        elseif remesh_mode[ci] == UInt8(2)
            in_g = off + out_local - 1
            ox = x[in_g]
            oy = y[in_g]
            corner = corners[in_g]
            written = true
        elseif remesh_mode[ci] == UInt8(1)
            remaining = out_local
            first_corner = 0
            prev_corner = 0
            chosen_start = 0
            chosen_intervals = 0
            chosen_segments = 0
            chosen_measure = zero(eltype(out_x))
            chosen_len = zero(eltype(out_x))

            @inbounds for li in 1:n
                if !iszero(corners[off + li - 1])
                    first_corner == 0 && (first_corner = li)
                    if prev_corner != 0 && chosen_start == 0
                        span_len = zero(eltype(out_x))
                        span_measure = zero(eltype(out_x))
                        span_segments = 0
                        seg = prev_corner
                        while seg != li
                            gi = off + seg - 1
                            span_len += seg_lengths[gi]
                            span_measure += seg_lengths[gi] * densities[gi]
                            span_segments += 1
                            seg = seg < n ? seg + 1 : 1
                        end
                        n_intervals = _flat_fixed_span_interval_count(
                            span_len, span_measure, span_segments, μ, Δ_max)
                        if remaining > n_intervals
                            remaining -= n_intervals
                        else
                            chosen_start = prev_corner
                            chosen_intervals = n_intervals
                            chosen_segments = span_segments
                            chosen_measure = span_measure
                            chosen_len = span_len
                            break
                        end
                    end
                    prev_corner = li
                end
            end

            if chosen_start == 0
                span_len = zero(eltype(out_x))
                span_measure = zero(eltype(out_x))
                span_segments = 0
                seg = prev_corner
                while seg != first_corner
                    gi = off + seg - 1
                    span_len += seg_lengths[gi]
                    span_measure += seg_lengths[gi] * densities[gi]
                    span_segments += 1
                    seg = seg < n ? seg + 1 : 1
                end
                if prev_corner == first_corner
                    @inbounds for li in 1:n
                        gi = off + li - 1
                        span_len += seg_lengths[gi]
                        span_measure += seg_lengths[gi] * densities[gi]
                    end
                    span_segments = n
                end
                chosen_start = prev_corner
                chosen_intervals = _flat_fixed_span_interval_count(
                    span_len, span_measure, span_segments, μ, Δ_max)
                chosen_segments = span_segments
                chosen_measure = span_measure
                chosen_len = span_len
            end

            if _flat_degenerate_span(chosen_len)
                # Zero-length span: keep its original nodes verbatim and flag
                # them all as corners, as the CPU `_resample_fixed_corner_path`
                # does. `remaining <= chosen_segments`, so this never reaches
                # the span's closing corner.
                li = chosen_start + remaining - 1
                shifted = li > n
                shifted && (li -= n)
                in_g = off + li - 1
                ox = shifted ? x[in_g] + wrapx[ci] : x[in_g]
                oy = shifted ? y[in_g] + wrapy[ci] : y[in_g]
                corner = UInt8(1)
                written = true
            elseif remaining == 1
                in_g = off + chosen_start - 1
                ox = x[in_g]
                oy = y[in_g]
                corner = UInt8(1)
                written = true
            else
                s_target = chosen_measure * (remaining - 1) / chosen_intervals
                span_measure = zero(eltype(out_x))
                seg = chosen_start
                @inbounds for count in 1:chosen_segments
                    in_g = off + seg - 1
                    next_measure = span_measure + seg_lengths[in_g] * densities[in_g]
                    if s_target <= next_measure || count == chosen_segments
                        seg_measure = next_measure - span_measure
                        p = seg_measure <= eps(typeof(seg_measure)) ? zero(seg_measure) :
                            (s_target - span_measure) / seg_measure
                        p = min(max(p, zero(p)), one(p))
                        next_li = seg < n ? seg + 1 : 1
                        next_g = off + next_li - 1
                        # The closing span crosses the stored seam once.
                        # Move its tail into the image of the closing corner.
                        shifted = seg < chosen_start
                        ax = shifted ? x[in_g] + wrapx[ci] : x[in_g]
                        ay = shifted ? y[in_g] + wrapy[ci] : y[in_g]
                        bx = shifted || seg == n ? x[next_g] + wrapx[ci] : x[next_g]
                        by = shifted || seg == n ? y[next_g] + wrapy[ci] : y[next_g]
                        ox, oy = _flat_cubic_point_xy(ax, ay, bx, by,
                                                      signed_curvatures[in_g],
                                                      signed_curvatures[next_g], p,
                                                      Δ_max)
                        corner = UInt8(0)
                        written = true
                        break
                    end
                    span_measure = next_measure
                    seg = seg < n ? seg + 1 : 1
                end
            end
        end

        if !written
            nout = out_lengths[ci]
            s_target = q_measure[ci] * (out_local - 1) / nout
            # `measure_start + seg_measure` is the (monotone) cumulative
            # measure, so the first segment whose end reaches `s_target` is
            # found by binary search; none reaching it selects the last.
            lo = 1
            hi = n
            @inbounds while lo < hi
                mid = (lo + hi) >> 1
                gi = off + mid - 1
                if s_target <= measure_start[gi] + seg_lengths[gi] * densities[gi]
                    hi = mid
                else
                    lo = mid + 1
                end
            end
            seg = lo

            in_g = off + seg - 1
            seg_measure = seg_lengths[in_g] * densities[in_g]
            p = seg_measure <= eps(typeof(seg_measure)) ? zero(seg_measure) :
                (s_target - measure_start[in_g]) / seg_measure
            p = min(max(p, zero(p)), one(p))
            next_g = seg < n ? in_g + 1 : off
            ax = x[in_g]
            ay = y[in_g]
            bx = seg < n ? x[next_g] : x[off] + wrapx[ci]
            by = seg < n ? y[next_g] : y[off] + wrapy[ci]
            ox, oy = _flat_cubic_point_xy(ax, ay, bx, by,
                                          signed_curvatures[in_g],
                                          signed_curvatures[next_g], p, Δ_max)
            corner = UInt8(0)
        end

        out_x[g] = ox
        out_y[g] = oy
        out_corners[g] = corner
    end
end

# Per-output-node polygon partials (relative to the contour's first node):
# cross product, centroid numerators, coordinate sums, and area error scale.
@kernel function _remesh_output_node_moments_kernel!(cross_part, cx_part, cy_part,
                                                     sx_part, sy_part, scale_part,
                                                     out_x, out_y, out_offsets,
                                                     out_lengths, out_node_contour,
                                                     total_out_nodes)
    g = @index(Global)
    if g <= total_out_nodes
        @inbounds begin
            ci = out_node_contour[g]
            off = out_offsets[ci]
            n = out_lengths[ci]
            ng = g - off + 1 < n ? g + 1 : off
            ox = eltype(cross_part)(out_x[off])
            oy = eltype(cross_part)(out_y[off])
            px = out_x[g] - ox
            py = out_y[g] - oy
            next_x = out_x[ng] - ox
            next_y = out_y[ng] - oy
            cross = px * next_y - next_x * py
            cross_part[g] = cross
            # The post-correction acceptance check only needs signed area.
            if cx_part !== nothing
                cx_part[g] = (px + next_x) * cross
                cy_part[g] = (py + next_y) * cross
                sx_part[g] = px
                sy_part[g] = py
                scale_part[g] = _area_error_scale(px, py, next_x, next_y)
            end
        end
    end
end

@kernel function _remesh_output_moments_kernel!(out_area, out_centroid_x,
                                                out_centroid_y, out_area_tolerance,
                                                cross_scan, cx_scan, cy_scan,
                                                sx_scan, sy_scan, scale_scan,
                                                out_x, out_y, out_offsets,
                                                out_lengths, ncontours)
    ci = @index(Global)
    if ci <= ncontours && out_lengths[ci] == 0
        T = eltype(out_area)
        out_area[ci] = zero(T)
        out_area_tolerance[ci] = zero(T)
        out_centroid_x[ci] = zero(T)
        out_centroid_y[ci] = zero(T)
    elseif ci <= ncontours
        off = out_offsets[ci]
        n = out_lengths[ci]
        T = eltype(out_area)
        last = off + n - 1
        @inbounds begin
            ox = out_x[off]
            oy = out_y[off]
            area2 = cross_scan[last]
            cx_num = cx_scan[last]
            cy_num = cy_scan[last]
            sx = sx_scan[last]
            sy = sy_scan[last]
            scale = scale_scan[last]
        end

        area = area2 / 2
        area_tolerance = _area_tolerance(scale)
        out_area[ci] = area
        out_area_tolerance[ci] = area_tolerance
        if abs(area) <= area_tolerance
            out_centroid_x[ci] = ox + sx / n
            out_centroid_y[ci] = oy + sy / n
        else
            inv6A = one(area) / (6 * area)
            out_centroid_x[ci] = ox + cx_num * inv6A
            out_centroid_y[ci] = oy + cy_num * inv6A
        end
    end
end

@kernel function _preserve_remesh_area_kernel!(out_x, out_y, out_node_contour,
                                               out_area, out_centroid_x,
                                               out_centroid_y, target_area,
                                               out_area_tolerance, wrapx, wrapy,
                                               remesh_mode, total_out_nodes)
    g = @index(Global)
    if g <= total_out_nodes
        ci = out_node_contour[g]
        if remesh_mode[ci] == UInt8(0) && iszero(wrapx[ci]) && iszero(wrapy[ci])
            target = target_area[ci]
            current = out_area[ci]
            # Both area checks use the tolerance of the remeshed polygon, as
            # the CPU `_preserve_closed_area!` does.
            if abs(target) > out_area_tolerance[ci] &&
               abs(current) > out_area_tolerance[ci] &&
               ((target > zero(target)) == (current > zero(current)))
                scale = sqrt(abs(target / current))
                if abs(scale - one(scale)) > 4 * eps(typeof(scale))
                    cx = out_centroid_x[ci]
                    cy = out_centroid_y[ci]
                    out_x[g] = cx + scale * (out_x[g] - cx)
                    out_y[g] = cy + scale * (out_y[g] - cy)
                end
            end
        end
    end
end

# Smallest-magnitude real root of a t² + b t + c = 0, device-friendly twin of
# `_smallest_quadratic_root`. Returns `(t, ok)`; `ok=false` means no usable root.
@inline function _device_smallest_quadratic_root(a::T, b::T, c::T) where {T}
    coefficient_scale = max(abs(a), abs(b), abs(c))
    iszero(coefficient_scale) && return (zero(T), false)
    a /= coefficient_scale
    b /= coefficient_scale
    c /= coefficient_scale
    if abs(a) <= eps(T)
        abs(b) <= eps(T) && return (zero(T), false)
        return (-c / b, true)
    end
    disc = b * b - 4 * a * c
    disc < zero(T) && return (zero(T), false)
    sd = sqrt(disc)
    q = -(b + (b >= zero(T) ? sd : -sd)) / 2
    r1 = q / a
    abs(q) <= eps(T) && return (r1, true)
    r2 = c / q
    return (abs(r1) <= abs(r2) ? r1 : r2, true)
end

# Corner-mode area preservation. The corner-free path (`_preserve_remesh_area_kernel!`,
# remesh_mode 0) rescales about the centroid, but that moves fixed corners. For
# the fixed-corner modes (1 and 2) restore the area by displacing only the free
# (non-corner) nodes along d = (p - centroid); the signed area is quadratic in
# the scalar step `t`. This kernel computes that `t` per contour (corners pinned),
# mirroring the CPU `_preserve_closed_area_fixed_corners!`.
# Per-output-node partials of the quadratic's B and C coefficients (corners
# pinned: a corner's displacement is zero).
@kernel function _remesh_corner_area_partials_kernel!(B_part, C_part, out_x, out_y,
                                                      out_corners, out_offsets,
                                                      out_lengths, out_node_contour,
                                                      out_centroid_x, out_centroid_y,
                                                      total_out_nodes)
    g = @index(Global)
    if g <= total_out_nodes
        @inbounds begin
            T = eltype(B_part)
            ci = out_node_contour[g]
            off = out_offsets[ci]
            n = out_lengths[ci]
            ng = g - off + 1 < n ? g + 1 : off
            cx = out_centroid_x[ci]
            cy = out_centroid_y[ci]
            pix = out_x[g]
            piy = out_y[g]
            pjx = out_x[ng]
            pjy = out_y[ng]
            dix = iszero(out_corners[g]) ? pix - cx : zero(T)
            diy = iszero(out_corners[g]) ? piy - cy : zero(T)
            djx = iszero(out_corners[ng]) ? pjx - cx : zero(T)
            djy = iszero(out_corners[ng]) ? pjy - cy : zero(T)
            local_pix = pix - cx
            local_piy = piy - cy
            local_pjx = pjx - cx
            local_pjy = pjy - cy
            B_part[g] = (local_pix * djy - djx * local_piy) +
                        (dix * local_pjy - local_pjx * diy)
            C_part[g] = dix * djy - djx * diy
        end
    end
end

@kernel function _remesh_corner_area_step_kernel!(step, target_area, out_area,
                                                  out_area_tolerance,
                                                  B_scan, C_scan,
                                                  out_offsets, out_lengths,
                                                  wrapx, wrapy, remesh_mode, ncontours)
    ci = @index(Global)
    if ci <= ncontours
        T = eltype(step)
        step[ci] = zero(T)
        mode = remesh_mode[ci]
        if (mode == UInt8(1) || mode == UInt8(2)) &&
           iszero(wrapx[ci]) && iszero(wrapy[ci])
            target = target_area[ci]
            A0 = out_area[ci]
            if abs(target) > out_area_tolerance[ci] &&
               abs(A0) > out_area_tolerance[ci] &&
               ((target > zero(target)) == (A0 > zero(A0)))
                rhs = target - A0
                if abs(rhs) > T(8) * eps(T) * abs(target)
                    n = out_lengths[ci]
                    last = out_offsets[ci] + n - 1
                    @inbounds B = n > 0 ? B_scan[last] : zero(T)
                    @inbounds C = n > 0 ? C_scan[last] : zero(T)
                    B /= 2
                    C /= 2
                    t, ok = _device_smallest_quadratic_root(C, B, -rhs)
                    if ok && isfinite(t) && abs(t) <= T(1) / 2
                        step[ci] = t
                    end
                end
            end
        end
    end
end

@kernel function _apply_corner_area_step_kernel!(out_x, out_y, out_node_contour,
                                                 out_centroid_x, out_centroid_y,
                                                 out_corners, step, total_out_nodes)
    g = @index(Global)
    if g <= total_out_nodes
        ci = out_node_contour[g]
        t = step[ci]
        if !iszero(t) && iszero(out_corners[g])
            cx = out_centroid_x[ci]
            cy = out_centroid_y[ci]
            out_x[g] = out_x[g] + t * (out_x[g] - cx)
            out_y[g] = out_y[g] + t * (out_y[g] - cy)
        end
    end
end

# Reuse the mode buffer as the rejection mask after all corrections. The
# proposed buffer can be shorter than the input, so a rejection may require
# new offsets even if only one contour could not be remeshed.
@kernel function _check_remesh_area_kernel!(reject, area_scan, target_area,
                                            offsets, lengths, wrapx, wrapy,
                                            x, y, corners, ncontours)
    ci = @index(Global)
    if ci <= ncontours
        n = lengths[ci]
        check = reject[ci] != UInt8(2) && n > 0 && iszero(wrapx[ci]) && iszero(wrapy[ci])
        # One work item owns the entire contour for the rare roundoff retry.
        reject[ci] = UInt8(check && !_accept_remesh_area!(
            (x, y), corners, offsets[ci], n, target_area[ci], area_scan[offsets[ci] + n - 1] / 2))
    end
end

@kernel function _select_remesh_nodes_kernel!(x, y, corners, offsets, node_contour,
                                             reject, old_x, old_y, old_corners, old_offsets,
                                             new_x, new_y, new_corners, new_offsets, total)
    g = @index(Global)
    if g <= total
        ci = node_contour[g]
        i = g - offsets[ci]
        if !iszero(reject[ci])
            j = old_offsets[ci] + i
            x[g], y[g], corners[g] = old_x[j], old_y[j], old_corners[j]
        else
            j = new_offsets[ci] + i
            x[g], y[g], corners[g] = new_x[j], new_y[j], new_corners[j]
        end
    end
end

function _device_remesh_supported(contours::Vector{PVContour{T}}, domain) where {T}
    @inbounds for c in contours
        nnodes(c) == 2 && is_spanning(c) && domain isa PeriodicDomain && continue
        nnodes(c) < 3 && return false
    end
    return true
end

function _device_remesh_outputs(flat::FlatContourTopology{T},
                                params::SurgeryParams,
                                dev::AbstractDevice=CPU();
                                domain::AbstractDomain=UnboundedDomain()) where {T}
    ncontours = _flat_ncontours(flat)
    total_nodes = _flat_nnodes(flat)
    if ncontours == 0 || total_nodes == 0
        empty_t = device_zeros(dev, T, 0)
        empty_i = device_zeros(dev, Int, 0)
        empty_b = device_zeros(dev, UInt8, 0)
        return DeviceRewriteOutputs(empty_t, empty_t, empty_t, empty_t,
                                    empty_t, empty_i, empty_i, empty_b)
    end

    seg_lengths = device_zeros(dev, T, total_nodes)
    signed_curvatures = device_zeros(dev, T, total_nodes)
    abs_curvatures = device_zeros(dev, T, total_nodes)
    seg_midx = device_zeros(dev, T, total_nodes)
    seg_midy = device_zeros(dev, T, total_nodes)
    seg_weight = device_zeros(dev, T, total_nodes)
    # Keep the same precision as the host polygon integrals throughout
    # both segmented scans and the area correction. Nodes stay in T.
    W = promote_type(T, Float64)
    area_part = device_zeros(dev, W, total_nodes)
    @_ka_launch dev total_nodes _remesh_input_geometry_kernel!(
        seg_lengths, signed_curvatures, abs_curvatures, seg_midx, seg_midy,
        seg_weight, area_part,
        flat.x, flat.y, flat.pv, flat.wrapx, flat.wrapy,
        flat.offsets, flat.lengths, flat.contour_of_node, flat.local_index,
        flat.corners, total_nodes)

    # Scratch for the node→contour segmented reductions (reused per stage).
    scan_a = (device_zeros(dev, T, total_nodes), device_zeros(dev, W, total_nodes))
    scan_b = (device_zeros(dev, T, total_nodes), device_zeros(dev, W, total_nodes))
    perim_scan, area_scan = _device_segmented_scan(
        (seg_lengths, area_part), scan_a, scan_b, flat.contour_of_node,
        total_nodes, (+, +), dev)
    perimeters = device_zeros(dev, T, ncontours)
    target_area = device_zeros(dev, W, ncontours)
    @_ka_launch dev ncontours _remesh_contour_geometry_kernel!(
        perimeters, target_area, perim_scan, area_scan, flat.offsets,
        flat.lengths, ncontours)

    node_density_curvatures = device_zeros(dev, T, total_nodes)
    @_ka_launch dev total_nodes _remesh_node_density_kernel!(
        node_density_curvatures, flat.x, flat.y, flat.contour_of_node,
        seg_midx, seg_midy, seg_weight, abs_curvatures, perimeters,
        T(params.μ), T(params.Δ_max), domain, total_nodes)

    raw_densities = device_zeros(dev, T, total_nodes)
    raw_weighted = seg_weight   # density weights no longer needed
    density_scale = device_zeros(dev, T, ncontours)
    @_ka_launch dev total_nodes _remesh_raw_density_kernel!(
        raw_densities, raw_weighted, flat.x, flat.offsets, flat.lengths,
        flat.contour_of_node, flat.local_index, seg_lengths,
        node_density_curvatures, T(params.δ), total_nodes)
    weighted_scan, = _device_segmented_scan(
        (raw_weighted,), scan_a[1:1], scan_b[1:1], flat.contour_of_node,
        total_nodes, (+,), dev)
    @_ka_launch dev ncontours _remesh_density_scale_kernel!(
        density_scale, flat.x, flat.offsets, flat.lengths, weighted_scan,
        perimeters, T(params.μ), T(params.Δ_max), ncontours)

    densities = device_zeros(dev, T, total_nodes)
    measure_part = device_zeros(dev, T, total_nodes)
    corner_part = area_part
    @_ka_launch dev total_nodes _remesh_density_measure_kernel!(
        densities, measure_part, corner_part, raw_densities, density_scale,
        seg_lengths, flat.corners, flat.contour_of_node, T(params.μ),
        T(params.Δ_max), total_nodes)
    measure_scan, corner_scan = _device_segmented_scan(
        (measure_part, corner_part), scan_a, scan_b, flat.contour_of_node,
        total_nodes, (+, max), dev)
    measure_start = device_zeros(dev, T, total_nodes)
    @_ka_launch dev total_nodes _remesh_measure_start_kernel!(
        measure_start, measure_scan, flat.local_index, total_nodes)

    q_measure = device_zeros(dev, T, ncontours)
    out_lengths = device_zeros(dev, Int, ncontours)
    remesh_mode = device_zeros(dev, UInt8, ncontours)
    out_pv = device_zeros(dev, T, ncontours)
    out_wrapx = device_zeros(dev, T, ncontours)
    out_wrapy = device_zeros(dev, T, ncontours)
    @_ka_launch dev ncontours _remesh_measure_kernel!(
        q_measure, out_lengths, remesh_mode, out_pv, out_wrapx, out_wrapy,
        measure_scan, corner_scan, densities, flat.corners, seg_lengths,
        perimeters, flat.pv, flat.wrapx, flat.wrapy, flat.offsets,
        flat.lengths, T(params.μ), T(params.Δ_max), domain isa PeriodicDomain, ncontours)

    out_offsets = device_zeros(dev, Int, ncontours)
    total_store = device_zeros(dev, Int, 1)
    @_ka_launch dev ncontours _prefix_lengths_kernel!(
        out_offsets, total_store, out_lengths, ncontours)
    total_out_nodes = to_cpu(total_store)[1]

    out_node_contour = device_zeros(dev, Int, total_out_nodes)
    @_ka_launch dev ncontours _out_node_contour_kernel!(
        out_node_contour, out_offsets, out_lengths, ncontours)

    out_x = device_zeros(dev, T, total_out_nodes)
    out_y = device_zeros(dev, T, total_out_nodes)
    out_corners = device_zeros(dev, UInt8, total_out_nodes)
    @_ka_launch dev total_out_nodes _materialize_remesh_outputs_kernel!(
        out_x, out_y, out_corners, out_offsets, out_lengths,
        out_node_contour, flat.x, flat.y, flat.wrapx, flat.wrapy,
        flat.offsets, flat.lengths, seg_lengths, signed_curvatures,
        densities, measure_start, q_measure, remesh_mode, flat.corners,
        T(params.μ), T(params.Δ_max), total_out_nodes)

    moment_parts = ntuple(_ -> device_zeros(dev, W, total_out_nodes), 6)
    out_scan_a = ntuple(_ -> device_zeros(dev, W, total_out_nodes), 6)
    out_scan_b = ntuple(_ -> device_zeros(dev, W, total_out_nodes), 6)
    @_ka_launch dev total_out_nodes _remesh_output_node_moments_kernel!(
        moment_parts..., out_x, out_y, out_offsets, out_lengths,
        out_node_contour, total_out_nodes)
    moment_scans = _device_segmented_scan(
        moment_parts, out_scan_a, out_scan_b, out_node_contour,
        total_out_nodes, (+, +, +, +, +, +), dev)
    out_area = device_zeros(dev, W, ncontours)
    out_centroid_x = device_zeros(dev, W, ncontours)
    out_centroid_y = device_zeros(dev, W, ncontours)
    out_area_tolerance = device_zeros(dev, W, ncontours)
    @_ka_launch dev ncontours _remesh_output_moments_kernel!(
        out_area, out_centroid_x, out_centroid_y, out_area_tolerance,
        moment_scans..., out_x, out_y, out_offsets, out_lengths, ncontours)
    @_ka_launch dev total_out_nodes _preserve_remesh_area_kernel!(
        out_x, out_y, out_node_contour, out_area, out_centroid_x,
        out_centroid_y, target_area,
        out_area_tolerance, out_wrapx, out_wrapy, remesh_mode, total_out_nodes)

    # Fixed-corner modes (1, 2) preserve area by moving only free nodes.
    B_part, C_part = moment_parts[1], moment_parts[2]
    @_ka_launch dev total_out_nodes _remesh_corner_area_partials_kernel!(
        B_part, C_part, out_x, out_y, out_corners, out_offsets, out_lengths,
        out_node_contour, out_centroid_x, out_centroid_y, total_out_nodes)
    B_scan, C_scan = _device_segmented_scan(
        (B_part, C_part), out_scan_a[1:2], out_scan_b[1:2], out_node_contour,
        total_out_nodes, (+, +), dev)
    corner_area_step = device_zeros(dev, W, ncontours)
    @_ka_launch dev ncontours _remesh_corner_area_step_kernel!(
        corner_area_step, target_area, out_area, out_area_tolerance,
        B_scan, C_scan, out_offsets, out_lengths, out_wrapx, out_wrapy,
        remesh_mode, ncontours)
    @_ka_launch dev total_out_nodes _apply_corner_area_step_kernel!(
        out_x, out_y, out_node_contour, out_centroid_x, out_centroid_y,
        out_corners, corner_area_step, total_out_nodes)

    # Sum the actual polygon after rounding the corrected coordinates. Reuse
    # the scan scratch and repack on the device only if a contour failed.
    @_ka_launch dev total_out_nodes _remesh_output_node_moments_kernel!(
        moment_parts[1], nothing, nothing, nothing, nothing, nothing,
        out_x, out_y, out_offsets, out_lengths, out_node_contour, total_out_nodes)
    corrected, = _device_segmented_scan(
        moment_parts[1:1], out_scan_a[1:1], out_scan_b[1:1], out_node_contour,
        total_out_nodes, (+,), dev)
    reject = remesh_mode
    @_ka_launch dev ncontours _check_remesh_area_kernel!(
        reject, corrected, target_area, out_offsets, out_lengths, out_wrapx, out_wrapy,
        out_x, out_y, out_corners, ncontours)
    if any(!iszero, reject)
        out_lengths .= ifelse.(iszero.(reject), out_lengths, flat.lengths)
        offsets = device_zeros(dev, Int, ncontours)
        @_ka_launch dev ncontours _prefix_lengths_kernel!(
            offsets, total_store, out_lengths, ncontours)
        total = to_cpu(total_store)[1]
        ci = device_zeros(dev, Int, total)
        @_ka_launch dev ncontours _out_node_contour_kernel!(ci, offsets, out_lengths, ncontours)
        x = device_zeros(dev, T, total)
        y = device_zeros(dev, T, total)
        corners = device_zeros(dev, UInt8, total)
        @_ka_launch dev total _select_remesh_nodes_kernel!(
            x, y, corners, offsets, ci, reject, flat.x, flat.y, flat.corners, flat.offsets,
            out_x, out_y, out_corners, out_offsets, total)
        return DeviceRewriteOutputs(x, y, out_pv, out_wrapx, out_wrapy,
                                    offsets, out_lengths, corners)
    end

    return DeviceRewriteOutputs(out_x, out_y, out_pv, out_wrapx, out_wrapy,
                                out_offsets, out_lengths, out_corners)
end

function _device_remesh_outputs(contours::Vector{PVContour{T}},
                                params::SurgeryParams,
                                dev::AbstractDevice=CPU();
                                domain::AbstractDomain=UnboundedDomain()) where {T}
    _device_remesh_supported(contours, domain) || return nothing
    return _device_remesh_outputs(_pack_flat_topology(contours, dev), params, dev; domain)
end

function _device_remesh_outputs(state::DeviceContourState{T},
                                params::SurgeryParams,
                                dev::AbstractDevice=CPU();
                                domain::AbstractDomain=UnboundedDomain()) where {T}
    return _device_remesh_outputs(_flat_topology(state, dev), params, dev; domain)
end

function _device_remesh_contours(contours::Vector{PVContour{T}},
                                 params::SurgeryParams,
                                 dev::AbstractDevice=CPU();
                                 domain::AbstractDomain=UnboundedDomain()) where {T}
    outputs = _device_remesh_outputs(contours, params, dev; domain)
    outputs === nothing && return nothing
    return _unpack_rewrite_outputs(outputs)
end
