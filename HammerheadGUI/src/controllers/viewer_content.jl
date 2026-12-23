# What the image viewer draws for `wf.viewer[]` (viewer.jl), as plain data: the
# picture, the vectors over it, and the window outlines. A canvas only turns
# these into its toolkit's objects.

# ---------------------------------------------------------------- planar

viewer_images(::PlanarWorkflow) = (:frame, :processed, :ruler)
viewer_tools(::PlanarWorkflow) = (:none, :probe, :pass_probe, :mask, :roi, :scale)
viewer_vector_sources(::PlanarWorkflow) = (:none, :test, :run)

function step_viewer(wf::PlanarWorkflow)
    step = wf.step[]
    step === :prepare && return _prepare_viewer(wf, :frame)
    step === :passes &&
        return ViewerState(; tool = :pass_probe, vectors = :test, windows = true, particles = true)
    step === :run && return ViewerState(; vectors = :run)
    step === :results && return ViewerState(; pane = :results)
    return ViewerState()
end

# The representative pair's shown frame, or `nothing` while there is none.
function _shown_or_nothing(fs::FrameSet)
    return try
        shown_image(fs)
    catch
        nothing
    end
end

# The shown frame after preprocessing, or `nothing` before the preview has it.
_processed_frame(wf::AbstractWorkflow, fs::FrameSet) =
    fs.shown[] === :a ? wf.prepare.preview.processed[] : wf.prepare.preview.processed2[]

"""
    viewer_image(wf::AbstractWorkflow) -> (; image, space, title)

The picture that `wf.viewer[]` selects: its matrix (`nothing` when there is
none, or while the frames load), the coordinates it is drawn in, and a title.
`space` is `:camera` (camera pixels), `:grid` (dewarped pixels of a stereo
workflow), `:plate` (a calibration plate), or `:ruler` (the image for
measuring the pixel size). A picture that is not available falls back to the
raw frame.
"""
function viewer_image(wf::PlanarWorkflow)
    want, fs = wf.viewer[].image, wf.frames
    if want === :processed
        img = _processed_frame(wf, fs)
        img === nothing || return (; image = img, space = :camera, title = "")
    elseif want === :ruler && wf.prepare.ruler[] !== nothing
        return (; image = wf.prepare.ruler[], space = :ruler, title = "")
    end
    return (; image = _shown_or_nothing(fs), space = :camera, title = "")
end

# ---------------------------------------------------------------- stereo

viewer_images(::StereoWorkflow) = (:frame, :processed, :dewarped, :plate)
viewer_tools(::StereoWorkflow) = (:none, :probe, :pass_probe, :mask)
viewer_vector_sources(::StereoWorkflow) = (:none, :test, :run, :disparity)

function step_viewer(wf::StereoWorkflow)
    step = wf.step[]
    step === :images && return ViewerState()
    if step === :calibration
        return wf.calibration.page[] === :selfcal ?
               ViewerState(; image = :dewarped, vectors = :disparity) : ViewerState(; image = :plate)
    end
    step === :prepare && return _prepare_viewer(wf, :dewarped)
    step === :passes &&
        return ViewerState(; image = :dewarped, tool = :pass_probe, vectors = :test, windows = true)
    step === :run && return ViewerState(; image = :dewarped, vectors = :run)
    return ViewerState(; pane = :results, image = :dewarped)
end

function viewer_image(wf::StereoWorkflow)
    v, k = wf.viewer[], wf.camera[]
    v.image === :plate && return _plate_image(wf)
    fs = shown_frames(wf)
    which = "camera $k · " * (fs.shown[] === :a ? "frame A" : "frame B")
    raw(note = "") = (; image = _shown_or_nothing(fs), space = :camera, title = which * note)
    v.image === :frame && return raw()
    gsz = grid_size(wf)
    if v.image === :processed
        img = _processed_frame(wf, fs)
        if img !== nothing
            grid = gsz !== nothing && size(img) == gsz
            return (; image = img, space = grid ? :grid : :camera,
                    title = which * " · processed" * (grid ? ", dewarped" : ""))
        end
    end
    dw = wf.dewarped[]
    img = dw === nothing || gsz === nothing || size(dw[1]) != gsz ? nothing :
          fs.shown[] === :a || dw[2] === nothing ? dw[1] : dw[2]
    v.vectors === :disparity &&
        return (; image = img, space = :grid, title = which * " · dewarped · " * _disparity_note(wf.calibration))
    img === nothing || return (; image = img, space = :grid, title = which * " · dewarped")
    return raw(wf.calibration.dewarpers[] === nothing ? " · not dewarped (calibrate first)" :
               " · dewarping…")
end

function _plate_image(wf::StereoWorkflow)
    cal, k = wf.calibration, wf.camera[]
    # a review of one camera does not know which camera of a rig it is
    camera = isempty(cal.plates[3 - k][]) && cal.reviews[k][] !== nothing ? "" : "camera $k · "
    plate(image, title) = (; image, space = :plate, title = camera * title)
    cr = cal.reviews[k][]
    if cr !== nothing
        i = cr.plane[]
        return plate(cr.images[i], "plate $i of $(nplanes(cr)) · z = $(number_text(cr.zs[i])) $(cal.length_unit[])")
    end
    plates = cal.plates[k][]
    isempty(plates) && return plate(nothing, "no calibration plates")
    img = plates[1].image
    img isa AbstractMatrix && return plate(img, "plate 1 · not fitted yet")
    return plate(nothing, "fit the calibration to show its plates")
end

function _disparity_note(cal::StereoCalibration)
    s = cal.selfcal[]
    s === nothing && return "self-calibrate to see the disparity"
    disparity_map(cal) === nothing && return "disparity maps not kept"
    return "disparity camera 1 → 2, pass $(cal.disparity_pass[]) of $(length(s.report.passes))" *
           " · arrows ×$(number_text(round(_disparity_scale(cal); sigdigits = 2)))"
end

# One arrow scale for every pass (the first, largest disparity's), so the
# correction's effect shows as shorter arrows.
_disparity_scale(cal::StereoCalibration) = auto_lengthscale(first(cal.selfcal[].report.disparity_maps))

"""
    grid_vector_data(r::StereoPIVResult, grid::DewarpGrid) -> NamedTuple

The in-plane vectors of a stereo result in dewarped pixels of `grid`
(`(; x, y, u, v, outlier)` as `vector_data` returns them, with `x` = column
and `y` = row of the dewarped image and the displacements divided by the
grid steps, signs included), plus `spacing`, the vector spacing in dewarped
pixels.
"""
function grid_vector_data(r::StereoPIVResult, grid::DewarpGrid)
    d = vector_data(r)
    sx, sy = step(grid.x), step(grid.y)
    x0, y0 = first(grid.x), first(grid.y)
    spacing = min(minimum(abs.(diff(r.x)); init = Inf) / abs(sx),
                  minimum(abs.(diff(r.y)); init = Inf) / abs(sy))
    return (; x = @.(1 + (d.x - x0) / sx), y = @.(1 + (d.y - y0) / sy),
            u = d.u ./ sx, v = d.v ./ sy, outlier = d.outlier, spacing)
end

# ---------------------------------------------------------------- overlays

"""
    viewer_result(wf::AbstractWorkflow)

The result that `wf.viewer[].vectors` draws over the picture, or `nothing`:
the pair test's (unless `wf.test.show_vectors` is off, or the test analyzed
other frames than the ones now selected), the latest finished pair's, or the
self-calibration disparity map.
"""
function viewer_result(wf::AbstractWorkflow)
    source = wf.viewer[].vectors
    source === :test &&
        return wf.test.show_vectors[] && !_test_of_other_frames(wf) ? wf.test.result[] : nothing
    source === :run && return isempty(wf.run.completed[]) ? nothing : last(wf.run.completed[])
    source === :disparity && return disparity_map(wf.calibration)
    return nothing
end

# Vectors over a picture that they were not measured on would mislead. A test
# with changed settings still belongs to its frames.
_test_of_other_frames(wf::AbstractWorkflow) = wf.test.inputs[] !== nothing && _inputs_stale(wf)

"""
    viewer_arrows(wf::AbstractWorkflow, space = viewer_image(wf).space)

The arrows of [`viewer_result`](@ref) in the coordinates of the picture, as
`(; x, y, u, v, outlier, scale)`, where `scale` multiplies the displacements to
drawn lengths. `nothing` without a result, for trajectories (drawn as lines),
and for a stereo result over a picture that is not on the dewarped grid.
"""
function viewer_arrows(wf::PlanarWorkflow, space::Symbol = :camera)
    r = viewer_result(wf)
    r isa Union{GridResult,PTVResult} || return nothing
    d = vector_data(r)
    isempty(d.x) && return nothing
    return (; d.x, d.y, d.u, d.v, d.outlier, scale = auto_lengthscale(r, d))
end

function viewer_arrows(wf::StereoWorkflow, space::Symbol = viewer_image(wf).space)
    r, dws = viewer_result(wf), wf.calibration.dewarpers[]
    space === :grid || return nothing
    if r isa PIVResult                                    # a disparity map, in grid pixels
        d = vector_data(r)
        return (; d.x, d.y, d.u, d.v, d.outlier, scale = _disparity_scale(wf.calibration))
    elseif r isa StereoPIVResult && dws !== nothing
        d = grid_vector_data(r, dws[1].grid)
        dmax = maximum(k -> hypot(d.u[k], d.v[k]), eachindex(d.u); init = 0.0)
        scale = isfinite(d.spacing) && dmax > 0 ? 0.85 * d.spacing / dmax : 1.0
        return (; d.x, d.y, d.u, d.v, d.outlier, scale)
    end
    return nothing
end

"""
    viewer_windows(wf::AbstractWorkflow, image_size) -> (; sizes, center)

The interrogation windows to outline when `wf.viewer[].windows` is on: the
distinct window sizes of the pass schedule (pixels, in pass order) and the
point `(x, y)` they are centered on, which is the middle of the analyzed region
of a picture of `image_size` `(rows, cols)`. `sizes` is empty when nothing is
outlined.
"""
function viewer_windows(wf::AbstractWorkflow, image_size::Union{Nothing,Dims{2}})
    (wf.viewer[].windows && image_size !== nothing && _uses_windows(wf)) ||
        return (; sizes = Int[], center = (0.0, 0.0))
    return (; sizes = unique(Int[p.window_size[1] for p in wf.passes.passes[]]),
            center = _region_center(wf, image_size))
end

# The particle modes use the pass schedule only as their PIV predictor.
_uses_windows(::AbstractWorkflow) = true
_uses_windows(wf::PlanarWorkflow) =
    !_particle_mode(wf.passes.mode[]) || wf.particles.predictor[] === :piv

_region_center(::AbstractWorkflow, (rows, cols)) = ((cols + 1) / 2, (rows + 1) / 2)
function _region_center(wf::PlanarWorkflow, (rows, cols))
    roi = wf.roi[]
    roi === nothing && return ((cols + 1) / 2, (rows + 1) / 2)
    return ((first(roi.cols) + last(roi.cols)) / 2, (first(roi.rows) + last(roi.rows)) / 2)
end

"""
    viewer_particles(wf::PlanarWorkflow)

The detection preview's `Particles` when `wf.viewer[].particles` is on and a
particle mode is chosen, otherwise `nothing`.
"""
viewer_particles(wf::PlanarWorkflow) = _previews_detection(wf) ? wf.particles.detected[] : nothing
