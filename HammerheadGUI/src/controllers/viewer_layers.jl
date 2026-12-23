# The viewers' content as numbered layers of plain data. A renderer keeps no
# state of the session: it asks for the layers whose revision changed and draws
# them. A layer is computed when it is requested, not when it changes. The
# pictures travel as tiles of a max-pooled pyramid, so a renderer loads only
# what is on screen and small particles stay visible when zoomed out.

"""
    VIEWER_LAYERS

The layers of the two viewers. `:image` (the picture's size, limits, and title),
`:shade` (excluded and out-of-view pixels), `:vectors`, and `:overlay` (editing
overlays, window outlines, the detection preview, and calibration dots) belong
to the image viewer. `:results` (the displayed field), `:result_vectors`,
`:result_overlay` (the selection and the tool's points), and `:profile` belong
to the results viewer. [`viewer_layer`](@ref) lists their fields.
"""
const VIEWER_LAYERS = (:image, :shade, :vectors, :overlay, :results, :result_vectors,
                       :result_overlay, :profile)

const LayerPoint = NTuple{2,Float32}
const LayerColor = NTuple{4,UInt8}

"The side of a square picture tile in pixels ([`image_tile`](@ref))."
const TILE_SIZE = 512

"The value of a raster layer's cells that hold no measurement (a `NaN` in the field)."
const EMPTY_VALUE = 1.0f30

const _VALID = LayerColor((51, 209, 255, 255))
const _FLAGGED = LayerColor((255, 77, 77, 255))
const _BLACK = LayerColor((0, 0, 0, 255))
const _WHITE = LayerColor((255, 255, 255, 255))
const _WINDOWS = (LayerColor((255, 204, 51, 255)), LayerColor((140, 242, 115, 255)),
                  LayerColor((242, 115, 242, 255)), LayerColor((102, 191, 255, 255)))
const _MASKING = LayerColor((255, 115, 64, 255))           # exclusion polygons
const _HOLE = LayerColor((77, 217, 255, 255))              # polygons restoring an area
const _TOOL = LayerColor((255, 235, 64, 255))              # selection, region corner, scale line, probe
const _PARTICLE = LayerColor((255, 217, 64, 255))
const _TOOL_PATH = LayerColor((0, 242, 255, 255))
const _RESIDUAL = LayerColor((0, 217, 255, 255))
const _FIDUCIAL = LayerColor((0, 255, 255, 255))

# ---------------------------------------------------------------- pictures

"""
    image_limits(img, auto::Bool) -> (low, high)

The display limits of a picture: its full intensity range, or with `auto` its
0.5–99.5 % percentile band. Nonfinite values are ignored.
"""
function image_limits(img::AbstractMatrix, auto::Bool)
    if !auto
        lo, hi = Inf32, -Inf32
        for v in img
            isfinite(v) && ((lo, hi) = (min(lo, v), max(hi, v)))
        end
    else
        stride = max(1, length(img) ÷ 250_000)
        vals = Float32[img[k] for k in 1:stride:length(img) if isfinite(img[k])]
        isempty(vals) && return (0.0f0, 1.0f0)
        sort!(vals)
        n = length(vals)
        lo, hi = vals[clamp(round(Int, 0.005 * (n - 1)) + 1, 1, n)],
                 vals[clamp(round(Int, 0.995 * (n - 1)) + 1, 1, n)]
    end
    isfinite(lo) || return (0.0f0, 1.0f0)
    hi > lo || (hi = lo + 1)
    return (Float32(lo), Float32(hi))
end

# One picture with its max-pooled reductions: level 0 is the picture, and each
# further level halves the size. The levels are computed on first use.
struct ImagePyramid
    id::Int
    image::AbstractMatrix
    limits::NTuple{2,Float32}
    auto_limits::NTuple{2,Float32}
    count::Int                                     # the number of levels
    levels::Vector{Matrix{Float32}}                # levels 1, 2, … as far as computed
    lock::ReentrantLock
end

function ImagePyramid(id::Int, img::AbstractMatrix)
    count = 1
    while max(size(img)...) > TILE_SIZE << (count - 1)
        count += 1
    end
    return ImagePyramid(id, img, image_limits(img, false), image_limits(img, true), count,
                        Matrix{Float32}[], ReentrantLock())
end

# Halve a picture, keeping the brightest of each 2×2 block (the odd last row and
# column keep their value).
function _pool(img::AbstractMatrix)
    nr, nc = size(img)
    out = Matrix{Float32}(undef, cld(nr, 2), cld(nc, 2))
    Threads.@threads for c in axes(out, 2)
        c1, c2 = 2c - 1, min(2c, nc)
        @inbounds for r in axes(out, 1)
            r1, r2 = 2r - 1, min(2r, nr)
            out[r, c] = max(img[r1, c1], img[r2, c1], img[r1, c2], img[r2, c2])
        end
    end
    return out
end

function _pyramid_level(p::ImagePyramid, level::Int)
    level == 0 && return p.image
    return lock(p.lock) do
        while length(p.levels) < level
            push!(p.levels, _pool(isempty(p.levels) ? p.image : last(p.levels)))
        end
        p.levels[level]
    end
end

# ---------------------------------------------------------------- overlays

# Lines, markers, and labels in picture coordinates, with their colors.
struct OverlayShapes
    segments::Vector{LayerPoint}                   # two per line
    segment_colors::Vector{LayerColor}             # one per line
    dashed::Vector{UInt8}                          # one per line
    points::Vector{LayerPoint}
    point_colors::Vector{LayerColor}
    point_sizes::Vector{Float32}                   # screen pixels, or negative picture units
    point_shapes::Vector{UInt8}                    # an index into MARKER_SHAPES, from 0
    label_points::Vector{LayerPoint}
    label_colors::Vector{LayerColor}
    labels::Vector{String}
end
OverlayShapes() = OverlayShapes(LayerPoint[], LayerColor[], UInt8[], LayerPoint[], LayerColor[],
                                Float32[], UInt8[], LayerPoint[], LayerColor[], String[])

"The marker shapes of an overlay layer's points, by their number from 0."
const MARKER_SHAPES = (:disc, :ring, :square, :triangle, :cross)

function _polyline!(o::OverlayShapes, pts, color::LayerColor; closed::Bool = false, dashed::Bool = false)
    n = length(pts)
    for k in 1:(closed ? n : n - 1)
        push!(o.segments, LayerPoint(pts[k]), LayerPoint(pts[mod1(k + 1, n)]))
        push!(o.segment_colors, color)
        push!(o.dashed, dashed)
    end
    return o
end

function _marker!(o::OverlayShapes, p, color::LayerColor, size::Real, shape::Symbol = :disc)
    push!(o.points, LayerPoint(p))
    push!(o.point_colors, color)
    push!(o.point_sizes, Float32(size))
    push!(o.point_shapes, UInt8(findfirst(==(shape), MARKER_SHAPES) - 1))
    return o
end

_label!(o::OverlayShapes, p, text::AbstractString, color::LayerColor) =
    (push!(o.label_points, LayerPoint(p)); push!(o.label_colors, color); push!(o.labels, text); o)

_rectangle(x0, y0, x1, y1) = ((x0, y0), (x1, y0), (x1, y1), (x0, y1))

# The mask editor's polygons, and the point where the next click continues a
# polygon.
function _mask_overlay!(o::OverlayShapes, me::MaskEditor)
    for (k, (p, hole)) in enumerate(zip(me.polygons[], me.holes[]))
        _polyline!(o, p, me.selected[] == k ? _TOOL : hole ? _HOLE : _MASKING; closed = true)
    end
    color = me.hole_mode[] ? _HOLE : _MASKING
    _polyline!(o, me.active[], color; dashed = true)
    foreach(v -> _marker!(o, v, color, 8), me.active[])
    return isempty(me.active[]) ? nothing : (:line, last(me.active[]))
end

function _region_overlay!(o::OverlayShapes, wf::PlanarWorkflow)
    roi = wf.roi[]
    roi === nothing && return
    _polyline!(o, _rectangle(first(roi.cols) - 0.5, first(roi.rows) - 0.5,
                             last(roi.cols) + 0.5, last(roi.rows) + 0.5), _WHITE; closed = true, dashed = true)
    return
end
_region_overlay!(::OverlayShapes, ::AbstractWorkflow) = nothing

function _tool_overlay!(o::OverlayShapes, wf::AbstractWorkflow, sz)
    ps, tool = wf.prepare, wf.viewer[].tool
    if tool === :mask
        me = ps.mask[]
        return me === nothing || me.size != sz ? nothing : _mask_overlay!(o, me)
    elseif tool === :roi
        corner = ps.roi[] === nothing ? nothing : ps.roi[].anchor[]
        corner === nothing && return nothing
        _marker!(o, corner, _TOOL, 14, :cross)
        return (:box, corner)
    elseif tool === :scale
        st = ps.scale[]
        st === nothing && return nothing
        pts = st.points[]
        foreach(p -> _marker!(o, p, _TOOL, 9), pts)
        length(pts) == 1 && return (:line, pts[1])
        d = pixel_distance(st)
        d === nothing && return nothing
        _polyline!(o, pts, _TOOL)
        _label!(o, (pts[1] .+ pts[2]) ./ 2, string(round(d; digits = 1), " px"), _TOOL)
    elseif _probe_shown(wf) && ps.preview.probe[] !== nothing
        rect = probe_rect(ps.preview.probe[], ps.preview.probe_window[], sz)
        if rect !== nothing
            x0, y0 = rect.x0 - 0.5, rect.y0 - 0.5
            _polyline!(o, _rectangle(x0, y0, x0 + rect.window, y0 + rect.window), _TOOL; closed = true)
        end
    end
    return nothing
end

function _window_overlay!(o::OverlayShapes, wf::AbstractWorkflow, sz)
    windows = viewer_windows(wf, sz)
    cx, cy = windows.center
    for (k, w) in enumerate(windows.sizes)
        color = _WINDOWS[mod1(k, length(_WINDOWS))]
        _polyline!(o, _rectangle(cx - w / 2, cy - w / 2, cx + w / 2, cy + w / 2), color; closed = true)
        _label!(o, (cx - w / 2, cy - w / 2), "$w px", color)
    end
    return
end

function _particle_overlay!(o::OverlayShapes, wf::PlanarWorkflow)
    p = viewer_particles(wf)
    p === nothing && return
    for k in 1:length(p)
        d = p.diameter[k]                                # NaN when the fit gave no width
        _marker!(o, (p.x[k], p.y[k]), _PARTICLE, -(isfinite(d) ? max(d, 2) : 2), :ring)
    end
    return
end
_particle_overlay!(::OverlayShapes, ::AbstractWorkflow) = nothing

"""
    residual_gain(largest, target) -> Float64

The 1-2-5 magnification that draws an error of `largest` at most `target` long.
"""
function residual_gain(largest::Real, target::Real)
    (isfinite(largest) && largest > 0) || return 1.0
    g = target / largest
    e = floor(log10(g))
    m = g / 10^e
    return (m >= 5 ? 5 : m >= 2 ? 2 : 1) * 10^e
end

# The plasma colormap at eight even steps.
const _PLASMA = ((13, 8, 135), (84, 2, 163), (139, 10, 165), (185, 50, 137),
                 (219, 92, 104), (244, 136, 73), (254, 188, 43), (240, 249, 33))
function _plasma(t::Real)
    s = clamp(isfinite(t) ? Float64(t) : 0.0, 0.0, 1.0) * (length(_PLASMA) - 1)
    i = min(floor(Int, s), length(_PLASMA) - 2)
    a, b = _PLASMA[i + 1], _PLASMA[i + 2]
    return LayerColor((round.(UInt8, a .+ (s - i) .* (b .- a))..., 0xff))
end

# The plate that the image viewer shows, as (review, plane, fitted camera), or `nothing`.
_shown_plate(::AbstractWorkflow) = nothing
function _shown_plate(wf::StereoWorkflow)
    wf.viewer[].image === :plate || return nothing
    cr = wf.calibration.reviews[wf.camera[]][]
    return cr === nothing ? nothing : (cr, cr.plane[], cr.camera[])
end

# The largest reprojection error on any plate of the camera and the magnification
# of the residual arrows, or `nothing` without a fit. All plates share both, so
# their colors and arrows compare.
function _residual_scale(cr::CalibrationReview)
    cr.camera[] === nothing && return nothing
    largest = maximum(i -> maximum(plane_errors(cr, i).errors; init = 0.0), 1:nplanes(cr))
    return (; largest, gain = residual_gain(largest, 0.04 * maximum(size(first(cr.images)))))
end

function _plate_note(wf::AbstractWorkflow)
    shown = _shown_plate(wf)
    shown === nothing && return ""
    scale = _residual_scale(shown[1])
    scale === nothing && return " · no fit: dots as detected"
    return " · residual arrows ×$(number_text(scale.gain))"
end

# Returns the scale of the drawn errors, or `nothing` when no errors are drawn.
function _plate_overlay!(o::OverlayShapes, wf::AbstractWorkflow)
    shown = _shown_plate(wf)
    shown === nothing && return nothing
    cr, plane, _ = shown
    g = cr.grids[plane]
    scale = _residual_scale(cr)
    if scale === nothing
        foreach(p -> _marker!(o, p, _plasma(0), 7), g.pixels)
    else
        res = plane_residuals(cr, plane)
        for (p, r) in zip(res.pixels, res.residuals)
            _polyline!(o, (p, (p[1] + scale.gain * r[1], p[2] + scale.gain * r[2])), _RESIDUAL)
            _marker!(o, p, _plasma(hypot(r...) / max(scale.largest, eps())), 7)
        end
    end
    g.square === nothing || _marker!(o, g.square, _FIDUCIAL, 20, :square)
    g.triangle === nothing || _marker!(o, g.triangle, _FIDUCIAL, 20, :triangle)
    return scale
end

# The overlay's fields. `band` names what follows the pointer from
# `band_point` while a gesture is unfinished: a `line`, a `box`, or `none`.
function _overlay_fields(o::OverlayShapes, band = nothing; extra...)
    kind, point = band === nothing ? (:none, (0.0, 0.0)) : band
    return (; o.segments, o.segment_colors, o.dashed, o.points, o.point_colors, o.point_sizes,
            o.point_shapes, o.label_points, o.label_colors, o.labels, band = kind,
            band_point = Float64[point[1], point[2]], extra...)
end

# ---------------------------------------------------------------- layers

"""
    ViewerLayers(wf::AbstractWorkflow; arrow_scale = nothing)

The content of a workflow's viewers with a revision number per layer
([`VIEWER_LAYERS`](@ref)). [`update_layers!`](@ref) finds the layers that
changed, [`layer_revision`](@ref) returns a layer's number, and
[`viewer_layer`](@ref) computes its content. Pictures have an id, and
[`image_tile`](@ref) returns their tiles. `arrow_scale` fixes the factor from
displacements to drawn lengths in the results viewer, which otherwise suits each
result.
"""
mutable struct ViewerLayers
    wf::AbstractWorkflow
    revisions::Dict{Symbol,Int}
    keys::Dict{Symbol,Any}
    pyramids::Vector{ImagePyramid}                 # the most recent pictures, latest last
    next_id::Int
    picture::Any                                   # `viewer_image`'s value that is shown
    arrow_scale::Union{Nothing,Float64}
end

function ViewerLayers(wf::AbstractWorkflow; arrow_scale::Union{Nothing,Real} = nothing)
    l = ViewerLayers(wf, Dict{Symbol,Int}(n => 0 for n in VIEWER_LAYERS), Dict{Symbol,Any}(),
                     ImagePyramid[], 1, nothing, arrow_scale)
    update_layers!(l)
    return l
end

"The pictures whose tiles stay available: frames A and B, raw and processed."
const _KEPT_PICTURES = 4

# The pyramid of a picture. The same matrix keeps its id, so a renderer that
# returns to a picture finds its tiles again.
function _pyramid!(l::ViewerLayers, img::AbstractMatrix)
    k = findfirst(p -> p.image === img, l.pyramids)
    if k !== nothing
        p = l.pyramids[k]
        push!(deleteat!(l.pyramids, k), p)
        return p
    end
    p = ImagePyramid(l.next_id, img)
    l.next_id += 1
    push!(l.pyramids, p)
    length(l.pyramids) > _KEPT_PICTURES && popfirst!(l.pyramids)
    return p
end

"""
    set_layers_workflow!(l::ViewerLayers, wf::AbstractWorkflow)

Show another workflow (a change of recording type). Every layer gets a new
revision on the next [`update_layers!`](@ref).
"""
function set_layers_workflow!(l::ViewerLayers, wf::AbstractWorkflow)
    l.wf = wf
    empty!(l.keys)
    empty!(l.pyramids)
    l.picture = nothing
    return l
end

"""
    layer_revision(l::ViewerLayers, name::Symbol) -> Int

The revision of a layer. It increases when [`update_layers!`](@ref) finds that the layer's
content changed, so a client requests a layer again only for a new number.
"""
layer_revision(l::ViewerLayers, name::Symbol) = l.revisions[name]

_image_loading(wf::PlanarWorkflow) = current_pair(wf.frames) !== nothing && pair_loading(wf.frames)
_image_loading(wf::StereoWorkflow) =
    wf.viewer[].image !== :plate && (fs = shown_frames(wf); current_pair(fs) !== nothing && pair_loading(fs))

# What each layer depends on. A picture or a result counts by identity.
function _layer_keys(l::ViewerLayers)
    wf, ex = l.wf, l.wf.explorer[]
    pic = l.picture
    sz = pic.image === nothing ? nothing : size(pic.image)
    v = wf.viewer[]
    image = (pic.image, pic.space, pic.title, _shown_plate(wf))
    shade = (sz, pic.space, _shade_mask(wf, pic.space), _shade_view(wf, pic.space))
    vectors = (viewer_result(wf), pic.space, _vector_grid(wf))
    overlay = (sz, pic.space, v.tool, wf.prepare.revision[], viewer_windows(wf, sz),
               _overlay_inputs(wf), _shown_plate(wf))
    ex === nothing &&
        return (; image, shade, vectors, overlay, results = nothing, result_vectors = nothing,
                result_overlay = nothing, profile = nothing)
    r = current_result(ex)
    f = ex.field[]
    results = (ex, r, f, current_color_limits(ex), f === :image ? ex.image[] : nothing,
               ex.include_flagged[])
    result_vectors = (ex, r, ex.show_vectors[], ex.highlight_outliers[], f === :image)
    result_overlay = (ex, r, ex.selection[], ex.tool[], copy(ex.tool_points[]), ex.tool_selected[],
                      ex.circulation_result[] !== nothing)
    return (; image, shade, vectors, overlay, results, result_vectors, result_overlay,
            profile = (ex, r, ex.tool[], ex.profile_data[]))
end

_shade_mask(wf::PlanarWorkflow, space::Symbol) = space === :camera ? _mask_inputs(wf) : nothing
_shade_mask(wf::StereoWorkflow, space::Symbol) = space === :grid ? wf.mask[] : nothing
_mask_inputs(wf::PlanarWorkflow) = (wf.mask[], isempty(wf.frame_masks.files[]) ? nothing : wf.frame_masks.loaded[])
_shade_view(::PlanarWorkflow, ::Symbol) = nothing
_shade_view(wf::StereoWorkflow, space::Symbol) = space === :grid ? wf.calibration.dewarpers[] : nothing
_vector_grid(::PlanarWorkflow) = nothing
_vector_grid(wf::StereoWorkflow) = wf.calibration.dewarpers[]
_overlay_inputs(wf::PlanarWorkflow) = (wf.roi[], viewer_particles(wf))
_overlay_inputs(::StereoWorkflow) = nothing

"""
    update_layers!(l::ViewerLayers) -> Vector{Symbol}

Compare each layer's inputs with those of its last revision, give the changed
layers a new revision, and return their names. While a pair of frames loads,
the image layer keeps the previous picture.
"""
function update_layers!(l::ViewerLayers)
    pic = viewer_image(l.wf)
    (pic.image === nothing && l.picture !== nothing && _image_loading(l.wf)) || (l.picture = pic)
    changed = Symbol[]
    for (name, key) in pairs(_layer_keys(l))
        haskey(l.keys, name) && isequal(l.keys[name], key) && continue
        l.keys[name] = key
        l.revisions[name] += 1
        push!(changed, name)
    end
    return changed
end

"""
    viewer_layer(l::ViewerLayers, name::Symbol) -> NamedTuple

The content of a layer at its current revision. Coordinates are those of the
picture or the result: `x` along the columns and `y` along the rows, with the
center of the first pixel of a picture at `(1, 1)`. Rasters are column-major
vectors with `rows` and `cols`, and the center of cell `(r, c)` lies at
`(x0 + (c - 1) * dx, y0 + (r - 1) * dy)`.

- `:image`: `id` (0 without a picture), `rows`, `cols`, `levels`, the limits
  `low`/`high` and `auto_low`/`auto_high`, `space`, and `title`.
- `:shade`: `rows`, `cols`, and `cells` (1 excluded by the mask, 2 outside a
  camera's view), all empty when nothing is shaded.
- `:vectors`, `:result_vectors`: arrows at `x`, `y` with the displacement `u`,
  `v`, the flag `outlier`, and the length factor `scale`, trajectories as line
  segments (`tracks`, two points each), and the colors `valid` and `flagged`.
- `:overlay`, `:result_overlay`: lines (`segments`, `segment_colors`,
  `dashed`), markers (`points`, `point_colors`, `point_sizes`,
  `point_shapes`), labels (`label_points`, `label_colors`, `labels`), and the
  unfinished gesture's `band` and `band_point`. The `grips` of
  `:result_overlay` are the tool's points, which a drag can move. The `error_high`
  of `:overlay` is the reprojection error at the top of the plate dots' color scale,
  or 0 when no dots are colored.
- `:results`: `kind` (`none`, `grid`, `image`, `points`, or `tracks`), its
  data, `low`/`high`, `colormap`, `label`, `xlabel`, `ylabel`, and `up`
  (whether +y points up).
- `:profile`: `s`, `values`, `xlabel`, and `ylabel`, empty without a profile.
"""
function viewer_layer(l::ViewerLayers, name::Symbol)
    name === :image && return _image_layer(l)
    name === :shade && return _shade_layer(l)
    name === :vectors && return _vector_layer(l.wf, l.picture.space)
    name === :overlay && return _overlay_layer(l)
    name in VIEWER_LAYERS || throw(ArgumentError("no viewer layer :$name"))
    ex = l.wf.explorer[]
    name === :results && return _results_layer(l, ex)
    name === :result_vectors && return _result_vector_layer(ex, l.arrow_scale)
    name === :result_overlay && return _result_overlay_layer(ex)
    return _profile_layer(ex)
end

_picture_fields(::Nothing) = (; id = 0, rows = 0, cols = 0, levels = 0, low = 0.0f0, high = 1.0f0,
                              auto_low = 0.0f0, auto_high = 1.0f0)
_picture_fields(p::ImagePyramid) =
    (; id = p.id, rows = size(p.image, 1), cols = size(p.image, 2), levels = p.count,
     low = p.limits[1], high = p.limits[2], auto_low = p.auto_limits[1], auto_high = p.auto_limits[2])

function _image_layer(l::ViewerLayers)
    pic = l.picture
    p = pic.image === nothing ? nothing : _pyramid!(l, pic.image)
    unit = pic.space === :grid ? "dewarped px" : "px"
    return (; _picture_fields(p)..., space = pic.space, title = pic.title * _plate_note(l.wf),
            xlabel = "x ($unit)", ylabel = "y ($unit)")
end

function _shade_layer(l::ViewerLayers)
    pic, wf = l.picture, l.wf
    sz = pic.image === nothing ? nothing : size(pic.image)
    fits(m) = m !== nothing && size(m) == sz ? m : nothing
    mask, outside = if wf isa StereoWorkflow
        pic.space === :grid ? (fits(wf.mask[]), fits(out_of_view(wf))) : (nothing, nothing)
    else
        (pic.space === :camera ? fits(representative_mask(wf)) : nothing, nothing)
    end
    mask === nothing && outside === nothing && return (; rows = 0, cols = 0, cells = UInt8[])
    cells = zeros(UInt8, sz)
    outside === nothing || (cells[outside] .= 0x02)
    mask === nothing || (cells[mask] .= 0x01)
    return (; rows = sz[1], cols = sz[2], cells = vec(cells))
end

_arrow_fields(::Nothing) = (; x = Float32[], y = Float32[], u = Float32[], v = Float32[],
                            outlier = UInt8[], scale = 1.0)
_arrow_fields(d) = (; x = Vector{Float32}(d.x), y = Vector{Float32}(d.y), u = Vector{Float32}(d.u),
                    v = Vector{Float32}(d.v), outlier = Vector{UInt8}(d.outlier), scale = Float64(d.scale))

# The trajectories as line segments, with the index of each segment's trajectory.
function _track_segments(r)
    pts, owner = LayerPoint[], Int32[]
    r isa TrackingResult || return pts, owner
    for (k, t) in pairs(r.trajectories)
        xs, ys = trajectory_points(t)
        for i in 1:length(xs)-1
            (isfinite(xs[i]) && isfinite(xs[i+1])) || continue        # a gap
            push!(pts, LayerPoint((xs[i], ys[i])), LayerPoint((xs[i+1], ys[i+1])))
            push!(owner, k)
        end
    end
    return pts, owner
end

_vector_layer(wf::AbstractWorkflow, space::Symbol) =
    (; _arrow_fields(viewer_arrows(wf, space))..., tracks = first(_track_segments(viewer_result(wf))),
     valid = _VALID, flagged = _FLAGGED)

function _overlay_layer(l::ViewerLayers)
    wf, pic = l.wf, l.picture
    o = OverlayShapes()
    pic.image === nothing && return _overlay_fields(o; error_high = 0.0)
    sz = size(pic.image)
    band = nothing
    if pic.space !== :plate
        _window_overlay!(o, wf, sz)
        pic.space === :camera && (_region_overlay!(o, wf); _particle_overlay!(o, wf))
        band = _tool_overlay!(o, wf, sz)
    end
    scale = _plate_overlay!(o, wf)
    return _overlay_fields(o, band; error_high = scale === nothing ? 0.0 : scale.largest)
end

# ---------------------------------------------------------------- results

# The first value and the step of an even axis (1 for a single value).
_axis_step(x) = length(x) > 1 ? (Float64(first(x)), (Float64(last(x)) - Float64(first(x))) / (length(x) - 1)) :
                (Float64(first(x)), 1.0)

_field_colormap(field::Symbol) = field === :image ? :grays : is_diverging(field) ? :diverging : :viridis

const _NO_RESULTS = (; kind = :none, label = "", xlabel = "", ylabel = "", up = false, low = 0.0, high = 1.0,
                     colormap = :viridis, id = 0, rows = 0, cols = 0, levels = 0,
                     x0 = 1.0, dx = 1.0, y0 = 1.0, dy = 1.0)

_results_layer(::ViewerLayers, ::Nothing) = _NO_RESULTS
function _results_layer(l::ViewerLayers, ex::ResultExplorer)
    r, field = current_result(ex), ex.field[]
    low, high = Float64.(current_color_limits(ex))
    high > low || (high = low + 1)
    unit = r.scale !== nothing ? r.scale.length_unit : r isa StereoPIVResult ? "world units" : "px"
    base = (; _NO_RESULTS..., label = field_label(r, field), xlabel = "x ($unit)", ylabel = "y ($unit)",
            up = r isa StereoPIVResult, low, high, colormap = _field_colormap(field))
    if field === :image
        img = ex.image[]
        img === nothing && return base
        p = _pyramid!(l, img)
        gx, gy = image_extent(ex)
        (x0, dx), (y0, dy) = _axis_step(gx), _axis_step(gy)
        # the tiles hold values scaled by the picture's limits
        return (; base..., _picture_fields(p)..., low, high, picture_low = p.limits[1], picture_high = p.limits[2],
                kind = :image, x0, dx, y0, dy)
    elseif r isa GridResult
        data = current_field_values(ex)
        (x0, dx), (y0, dy) = _axis_step(r.x), _axis_step(r.y)
        cells = Float32[isfinite(v) ? Float32(v) : EMPTY_VALUE for v in vec(data)]
        return (; base..., kind = :grid, rows = size(data, 1), cols = size(data, 2), cells, x0, dx, y0, dy)
    elseif r isa PTVResult
        return (; base..., kind = :points, points = LayerPoint.(zip(r.x, r.y)),
                values = Vector{Float32}(current_field_values(ex)))
    end
    tracks, owner = _track_segments(r)
    speeds = current_field_values(ex)
    values = Float32[isfinite(speeds[k]) ? speeds[k] : low for k in owner]
    return (; base..., kind = :tracks, tracks, values)
end

_result_vector_layer(::Nothing, _) = (; _arrow_fields(nothing)..., tracks = LayerPoint[], valid = _BLACK, flagged = _FLAGGED)
function _result_vector_layer(ex::ResultExplorer, fixed::Union{Nothing,Float64})
    r = current_result(ex)
    valid = ex.field[] === :image ? _VALID : _BLACK
    d = nothing
    if ex.show_vectors[] && r isa Union{GridResult,PTVResult}
        a = vector_data(r)
        isempty(a.x) || (d = (; a.x, a.y, a.u, a.v, a.outlier, scale = something(fixed, auto_lengthscale(r, a))))
    end
    return (; _arrow_fields(d)..., tracks = LayerPoint[], valid,
            flagged = ex.highlight_outliers[] ? _FLAGGED : valid)
end

_result_overlay_layer(::Nothing) = _overlay_fields(OverlayShapes(); grips = LayerPoint[])
function _result_overlay_layer(ex::ResultExplorer)
    o = OverlayShapes()
    sel = selection_point(current_result(ex), ex.selection[])
    sel === nothing || _marker!(o, sel, _FIDUCIAL, 16, :ring)
    tool, pts = ex.tool[], ex.tool_points[]
    closed = ex.circulation_result[] !== nothing
    length(pts) >= 2 && _polyline!(o, pts, _TOOL_PATH; closed)
    for (k, p) in enumerate(pts)
        k == ex.tool_selected[] ? _marker!(o, p, _TOOL, 13) : _marker!(o, p, _TOOL_PATH, 9)
    end
    drawing = tool === :profile ? length(pts) == 1 : tool === :circulation && !closed && !isempty(pts)
    return _overlay_fields(o, drawing ? (:line, last(pts)) : nothing; grips = LayerPoint.(pts))
end

function _profile_layer(ex)
    prof = ex === nothing ? nothing : profile_series(ex)
    prof === nothing && return (; s = Float32[], values = Float32[], xlabel = "", ylabel = "")
    return (; s = Vector{Float32}(prof.s), values = Float32[isfinite(v) ? v : EMPTY_VALUE for v in prof.values],
            prof.xlabel, prof.ylabel)
end

# ---------------------------------------------------------------- tiles

"""
    image_pyramid(l::ViewerLayers, id::Integer)

The picture with the given id for [`image_tile`](@ref), or `nothing` when it is
no longer kept.
"""
function image_pyramid(l::ViewerLayers, id::Integer)
    k = findfirst(p -> p.id == id, l.pyramids)
    return k === nothing ? nothing : l.pyramids[k]
end

"""
    image_tile(p::ImagePyramid, level, row, col) -> (; rows, cols, cells)

One tile of a picture, counted from 0 down (`row`) and across (`col`). At
`level` 0 a tile holds [`TILE_SIZE`](@ref)² pixels; at each further level a cell
holds the brightest pixel of twice the block size, so a small particle stays
visible when zoomed out. `cells` is a column-major `Float16` vector scaled so
that 0 and 1 are the picture's full limits.
"""
function image_tile(p::ImagePyramid, level::Integer, row::Integer, col::Integer)
    0 <= level < p.count || throw(ArgumentError("the picture has the levels 0 to $(p.count - 1), got $level"))
    data = _pyramid_level(p, Int(level))
    rows = (row * TILE_SIZE + 1):min((row + 1) * TILE_SIZE, size(data, 1))
    cols = (col * TILE_SIZE + 1):min((col + 1) * TILE_SIZE, size(data, 2))
    (row >= 0 && col >= 0 && !isempty(rows) && !isempty(cols)) ||
        throw(ArgumentError("level $level has no tile ($row, $col)"))
    return (; rows = length(rows), cols = length(cols), cells = _tile_cells(data, rows, cols, p.limits))
end

function _tile_cells(data::AbstractMatrix, rows, cols, (lo, hi)::NTuple{2,Float32})
    f = 1 / (hi - lo)
    cells = Vector{Float16}(undef, length(rows) * length(cols))
    k = 0
    @inbounds for c in cols, r in rows
        v = Float32(data[r, c])
        cells[k += 1] = Float16(isfinite(v) ? (v - lo) * f : 0.0f0)
    end
    return cells
end

# ---------------------------------------------------------------- readout

"""
    viewer_readout(l::ViewerLayers, x, y) -> String

The position and the pixel value under the pointer in the image viewer, or an
empty text outside the picture.
"""
function viewer_readout(l::ViewerLayers, x::Real, y::Real)
    img = l.picture.image
    (img === nothing || !isfinite(x) || !isfinite(y)) && return ""
    r, c = round(Int, y), round(Int, x)
    checkbounds(Bool, img, r, c) || return ""
    return @sprintf("x %.1f, y %.1f px   intensity %.4g", x, y, Float64(img[r, c]))
end

"""
    results_readout(ex, x, y) -> String

The position under the pointer in the results viewer and the displayed field's
value there, or an empty text outside a field.
"""
results_readout(::Nothing, ::Real, ::Real) = ""
function results_readout(ex::ResultExplorer, x::Real, y::Real)
    (isfinite(x) && isfinite(y)) || return ""
    r, field = current_result(ex), ex.field[]
    unit = r.scale !== nothing ? r.scale.length_unit : r isa StereoPIVResult ? "world units" : "px"
    at = @sprintf("x %.5g, y %.5g %s", x, y, unit)
    gx, gy = field === :image ? image_extent(ex) : r isa GridResult ? (r.x, r.y) : (nothing, nothing)
    gx === nothing && return at
    (x0, dx), (y0, dy) = _axis_step(gx), _axis_step(gy)
    i, j = round(Int, (y - y0) / dy) + 1, round(Int, (x - x0) / dx) + 1
    data = current_field_values(ex)
    checkbounds(Bool, data, i, j) || return at
    v = data[i, j]
    return string(at, "   ", field_label(r, field), isfinite(v) ? @sprintf(" %.4g", v) : " no value")
end
