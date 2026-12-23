# The presenter: what a window shows for a workflow and the commands it can run,
# without a window toolkit. The presenter turns the controllers into named
# properties and model rows, reports each change to its consumer, and runs the
# `hh_*` commands (commands.jl). The Qt window (../qt/shell.jl) is one consumer;
# a consumer only displays the text it is given.

# ---------------------------------------------------------------- rows

mutable struct StepRow
    key::String
    label::String
    status::String                                 # :todo/:ok/:attention/:busy
    summary::String
end

mutable struct PassRow
    number::Int                                    # "index" and "state" clash with QML names
    window::Int
    search::Int
    overlap::Float64
    iterations::Int
end

# One preprocessing step; options travel as "|"-joined keys, labels, values.
mutable struct PrepStepRow
    number::Int
    label::String
    optionKeys::String
    optionLabels::String
    optionValues::String
    error::String
end

# One calibration plate of a camera; `info` is its fit summary once fitted.
mutable struct PlateRow
    number::Int
    label::String
    z::String
    info::String
end

# The rows of each model by name; the stereo plate lists exist in every session.
const MODEL_ROWS = (stepModel = StepRow, passModel = PassRow, prepModel = PrepStepRow,
                    plates1Model = PlateRow, plates2Model = PlateRow)

_same_row(a::R, b::R) where {R} = all(f -> isequal(getfield(a, f), getfield(b, f)), fieldnames(R))

# ---------------------------------------------------------------- presenter

"""
    Change(kind, key, value)

One change that a [`Presenter`](@ref) reports to its consumer.

- `:property`: the property `key` (a `String`) has the new `value`.
- `:rows`: show rows of the model `key` (a `Symbol`) again. `value` holds their
  indices, or is `nothing` when the number of rows changed and the consumer must
  show all of `p.rows[key]`. A row is also reported when the presenter rejected
  an edit of it that the consumer still displays.
"""
struct Change
    kind::Symbol
    key::Union{String,Symbol}
    value::Any
end

"""
    Presenter(wf::AbstractWorkflow; queue = Channel{Any}(Inf), review = nothing)

What a window shows for the workflow `wf`, independent of the window toolkit.

- `shown` holds the properties by key and `rows` the rows of each model by name
  (`MODEL_ROWS`). Every key exists from the start, for both recording types.
- `emit` receives each [`Change`](@ref) immediately. Without it (`nothing`)
  the changes collect until [`take_changes!`](@ref). A new presenter reports
  nothing: its consumer first shows all of `shown` and `rows`.
- `view` receives the commands for the consumer's viewers
  ([`viewer_command!`](@ref)), or is `nothing`.
- `queue` holds the background updates that [`tick!`](@ref) applies.
- `review` is the [`ReviewSession`](@ref Controllers.ReviewSession) that `wf` belongs to
  when the window shows only a review. The property `review` is then its kind.

The commands (`hh_*`) act on the presenter that [`with_presenter`](@ref) or
[`use_presenter!`](@ref) sets for the calling task.
"""
mutable struct Presenter
    wf::AbstractWorkflow
    rows::Dict{Symbol,Vector}
    shown::Dict{String,Any}
    changes::Vector{Change}
    emit::Any
    view::Any
    queue::Channel{Any}
    dirty::Base.RefValue{Bool}
    plate_infos::Dict{Int,Any}                     # fit summaries per camera (cached)
    pending_switch::Any                            # (type, then) awaiting confirmation
    review::Union{Nothing,ReviewSession}
end

function Presenter(wf::AbstractWorkflow; queue::Channel{Any} = Channel{Any}(Inf),
                   review::Union{Nothing,ReviewSession} = nothing)
    p = Presenter(wf, Dict{Symbol,Vector}(k => R[] for (k, R) in pairs(MODEL_ROWS)),
                  Dict{String,Any}(), Change[], nothing, nothing, queue, Ref(true),
                  Dict{Int,Any}(), nothing, review)
    for (k, v) in INITIAL_PROPERTIES
        _set!(p, k, v)
    end
    # the GPU switch: installed device packages are looked up once
    _set!(p, "gpuInstalled", !isempty(gpu_packages()))
    _set!(p, "gpuPackages", join((Controllers._gpu_package(b) for b in gpu_packages()), " and "))
    # a window may load the pages of both recording types, so the keys of the
    # other type are set from a fresh session of it
    other = new_workflow(recording_type(wf) === :stereo ? :planar : :stereo)
    _refresh_frames!(p, other)
    _refresh_region!(p, other)
    _refresh_window!(p, other)
    _connect!(p)
    refresh!(p)
    empty!(p.changes)
    return p
end

Base.show(io::IO, p::Presenter) =
    print(io, "Presenter(", p.wf, "; ", length(p.shown), " properties)")

_emit!(p::Presenter, c::Change) = (p.emit === nothing ? push!(p.changes, c) : p.emit(c); nothing)

"""
    take_changes!(p::Presenter) -> Vector{Change}

Remove and return the changes collected since the last call, in order. A
presenter with an `emit` function collects none.
"""
take_changes!(p::Presenter) = splice!(p.changes, 1:length(p.changes))

"""
    viewer_command!(view, name::Symbol, args...)

Run the command `name` in the consumer's viewers. A consumer adds a method for
the type of its `view`; the fallback does nothing, so a presenter without a
view accepts every command.

| Command | Arguments | Effect |
|---|---|---|
| `:contrast` | `on::Bool` | Stretch the picture's contrast (display only) |
| `:view_mode` | `mode::Symbol` | What a drag does: `:edit`, `:zoom`, or `:pan` |
| `:reset_view` | `pane::Symbol` | Show the whole picture (`:image`) or field (`:results`) |
| `:popout` | | Move the viewer to its own window, or back |
| `:session` | `wf` | The presenter's workflow was replaced by `wf` |
"""
viewer_command!(view, name::Symbol, args...) = nothing

# Set a property and report it, unless the value is unchanged.
function _set!(p::Presenter, key::String, val)
    haskey(p.shown, key) && isequal(p.shown[key], val) && return
    p.shown[key] = val
    _emit!(p, Change(:property, key, val))
    return
end

# Replace the rows of a model. With an unchanged count only the changed rows are
# reported, so a text field under edit in another row keeps its state.
function _sync_rows!(p::Presenter, name::Symbol, new::Vector)
    rows = p.rows[name]
    if length(new) == length(rows)
        changed = [i for i in eachindex(new) if !_same_row(rows[i], new[i])]
        isempty(changed) && return
        rows[changed] = new[changed]
        _emit!(p, Change(:rows, name, changed))
    else
        empty!(rows)
        append!(rows, new)
        _emit!(p, Change(:rows, name, nothing))
    end
    return
end

# Report a row again after a rejected edit.
_resend_row!(p::Presenter, name::Symbol, i::Integer) =
    checkbounds(Bool, p.rows[name], i) && _emit!(p, Change(:rows, name, [Int(i)]))

const _PRESENTER_KEY = :hammerhead_presenter

"""
    current_presenter() -> Union{Nothing,Presenter}

The presenter that the calling task's commands act on, or `nothing`.
"""
current_presenter() = get(task_local_storage(), _PRESENTER_KEY, nothing)::Union{Nothing,Presenter}

"""
    with_presenter(f, p::Presenter)

Call `f()` with `p` as the presenter of the `hh_*` commands, and return its value.
"""
with_presenter(f, p::Presenter) = task_local_storage(f, _PRESENTER_KEY, p)

"""
    use_presenter!(p::Union{Nothing,Presenter})

Set `p` as the presenter for the commands the calling task runs from now on
(`nothing` removes it).
"""
function use_presenter!(p::Union{Nothing,Presenter})
    p === nothing ? delete!(task_local_storage(), _PRESENTER_KEY) :
                    task_local_storage(_PRESENTER_KEY, p)
    return p
end

"""
    tick!(p::Presenter) -> Bool

Apply the queued background updates and refresh what changed. A consumer calls
it regularly on the task that owns the controllers. Returns whether the
presenter was refreshed.
"""
function tick!(p::Presenter)
    while isready(p.queue)
        f = take!(p.queue)
        try
            f()
        catch err
            @error "HammerheadGUI background update failed" exception = (err, catch_backtrace())
        end
    end
    p.dirty[] || return false
    p.dirty[] = false
    refresh!(p)
    return true
end

"""
    replace_workflow!(p::Presenter, wf::AbstractWorkflow)

Show another session in the same window (a change of recording type). The
replaced workflow's background jobs are abandoned.
"""
function replace_workflow!(p::Presenter, wf::AbstractWorkflow)
    old = p.wf
    cancel_run!(old)
    Controllers._abandon_jobs!(old)
    # the new session runs its jobs as the old one did
    wf.deliver[], old.deliver[] = old.deliver[], f -> f()
    wf.spawn[], old.spawn[] = old.spawn[], false
    old.viewer_follows_steps[] || free_viewer!(wf)
    p.wf = wf
    empty!(p.plate_infos)
    for k in 1:2
        _sync_rows!(p, _plates_model(k), PlateRow[])
    end
    _set!(p, "autoContrast", false)
    _connect!(p)
    viewer_command!(p.view, :session, wf)
    p.dirty[] = true
    return p
end

# ---------------------------------------------------------------- observables

# Any change of the session marks the presenter for a refresh on the next tick.
function _connect!(p::Presenter)
    wf = p.wf
    # a replaced session (`replace_workflow!`) no longer reaches the presenter
    current(f) = (_...) -> (p.wf === wf && f(); nothing)
    mark = current(() -> p.dirty[] = true)
    ps, pe, t, r = wf.prepare, wf.passes, wf.test, wf.run
    pp = ps.preview
    for obs in (wf.step, wf.viewer, wf.preprocessing, wf.mask, wf.scale, wf.saved, wf.settings_path,
                wf.explorer, wf.results_path, wf.status,
                ps.revision, ps.status, ps.background_running, ps.roi_error, ps.scale_error,
                ps.ruler_name,
                pp.error_step, pp.status, pp.processed, pp.processed2,
                pe.passes, pe.preset, pe.mode, pe.image_type, pe.error,
                pe.backend, pe.gpu_loading, pe.gpu_status,
                t.result, t.running, t.status, t.show_vectors, r.output_path, r.running, r.progress, r.status,
                r.completed, r.finished_output)
        on(mark, obs)
    end
    _connect_window!(p, wf, mark)
    # these rows follow an edit immediately
    on(current(() -> _refresh_pass_rows!(p, wf)), pe.passes)
    onany(current(() -> _refresh_prep_rows!(p, wf)), pp.steps, pp.error, pp.error_step)
    function watch_explorer(ex)
        ex === nothing && return
        for obs in (ex.frame, ex.field, ex.selection, ex.color_mode, ex.show_vectors, ex.status,
                    ex.tool, ex.tool_points, ex.profile_data, ex.circulation_result,
                    ex.color_min, ex.color_max, ex.color_percentiles, ex.physical_units,
                    ex.include_flagged, ex.revalidation, ex.image_frame, ex.image_available,
                    ex.tool_selected)
            on(mark, obs)
        end
    end
    on(watch_explorer, wf.explorer)
    watch_explorer(wf.explorer[])
    _refresh_pass_rows!(p, wf)
    _refresh_prep_rows!(p, wf)
    return p
end

# Every property exists from the start: a consumer binds them all before the
# session has results, particles, or frames.
const INITIAL_PROPERTIES = (
    "viewMode" => "edit", "resultFieldKeys" => "",
    "resultFieldLabels" => "", "resultField" => "", "resultFieldLabel" => "",
    "resultColorScale" => "percentile", "resultColorLow" => "2", "resultColorHigh" => "98",
    "resultHasScale" => false, "resultPhysical" => true, "resultIncludeFlagged" => false,
    "resultIsPlanar" => false, "resultRevalidate" => false, "rvUodEnable" => true,
    "rvUodThreshold" => "2", "rvUodNeighborhood" => 2, "rvMinPeakRatio" => "1",
    "rvReplace" => true,
    # the Particles page's keys (planar particle modes; other windows keep these)
    "particleMode" => false, "ptvThreshold" => "auto", "ptvThresholdK" => "",
    "ptvMinSeparation" => "", "ptvMinDiameter" => "", "ptvMaxDiameter" => "",
    "ptvSearchRadius" => "", "ptvIntensityWeight" => "", "ptvDiameterWeight" => "",
    "ptvUodThreshold" => "", "ptvUodEpsilon" => "", "ptvUodNeighbors" => "",
    "ptvUodEnable" => true, "ptvPredictor" => "piv", "ptvMinTrackLength" => 3,
    "ptvMaxGap" => 0, "ptvError" => "", "ptvDetectStatus" => "", "frameCount" => 0,
    "resultVectors" => true, "selectionText" => "", "resultsStatus" => "",
    "resultTool" => "inspect", "resultToolsAvailable" => false, "toolSummary" => "",
    "gpuProblem" => "", "autoContrast" => false,
    # per-frame mask images (planar only)
    "frameMaskCount" => 0, "frameMasksInfo" => "", "patternDir3" => "",
    "pattern3" => "*.png", "patternCount3" => 0, "patternInfo3" => "",
    "switchQuestion" => "",
    # a review page's keys
    "review" => "", "reviewSummary" => "", "reviewModel" => "")

# The planar window's own observables: the frames and the ROI.
function _connect_window!(p::Presenter, wf::PlanarWorkflow, mark)
    fs = wf.frames
    for f in (fs, wf.frame_masks), obs in (f.files, f.pair_mode, f.pair, f.loading, f.loaded, f.load_error,
                                          f.pattern_dir, f.pattern, f.pattern_matches, f.pattern_error)
        on(mark, obs)
    end
    on(mark, wf.roi)
    on(mark, fs.shown)
    pt = wf.particles
    for obs in (pt.ptv, pt.predictor, pt.min_track_length, pt.max_gap, pt.error, pt.detect_status,
                pt.detected)
        on(mark, obs)
    end
    return
end

# ---------------------------------------------------------------- refresh

function _refresh_pass_rows!(p::Presenter, wf::AbstractWorkflow)
    _sync_rows!(p, :passModel, [PassRow(i, r.window, r.search, r.overlap, r.iterations)
                                for (i, r) in enumerate(pass_rows(wf.passes))])
    return
end

function _prep_row(pp, i::Int, step::PreprocessStep)
    opts = step_options(step)
    return PrepStepRow(i, preprocess_label(step.operation), join(first.(opts), "|"),
                       join((Controllers.OPTION_LABELS[k] for k in first.(opts)), "|"),
                       join(last.(opts), "|"), pp.error_step[] == i ? pp.error[] : "")
end

function _refresh_prep_rows!(p::Presenter, wf::AbstractWorkflow)
    pp = wf.prepare.preview
    _sync_rows!(p, :prepModel, [_prep_row(pp, i, step) for (i, step) in enumerate(pp.steps[])])
    return
end

# What the viewers show (`wf.viewer`) and what they can show, "|"-joined.
function _refresh_viewer!(p::Presenter, wf::AbstractWorkflow)
    v = wf.viewer[]
    _set!(p, "viewerPane", String(v.pane))
    _set!(p, "viewerImage", String(v.image))
    _set!(p, "viewerTool", String(v.tool))
    _set!(p, "viewerVectors", String(v.vectors))
    _set!(p, "viewerWindows", v.windows)
    _set!(p, "viewerParticles", v.particles)
    _set!(p, "viewerImages", join(viewer_images(wf), "|"))
    _set!(p, "viewerTools", join(viewer_tools(wf), "|"))
    _set!(p, "viewerVectorSources", join(viewer_vector_sources(wf), "|"))
    return
end

# The Prepare step's properties.
function _refresh_prepare!(p::Presenter, wf::AbstractWorkflow)
    ps = wf.prepare
    pp = ps.preview
    _set!(p, "preparePage", String(ps.page[]))
    _set!(p, "hasFrameSize", ps.mask[] !== nothing)
    _set!(p, "prepareStatus", ps.status[])
    _set!(p, "backgroundRunning", ps.background_running[])
    _set!(p, "backgroundNote", something(background_note(wf), ""))
    _set!(p, "pipelineSummary", pipeline_summary(pp))
    _set!(p, "previewStatus", pp.status[])
    _set!(p, "showProcessed", ps.show_processed[])
    _set!(p, "probeWindow", pp.probe_window[])
    _set!(p, "probeSummary", probe_summary(pp))

    me = ps.mask[]
    _set!(p, "maskStatus", me === nothing ? _no_mask_editor(wf) :
                            Controllers.status_text(me) * (me.raster[] === nothing ? "" : ", raster mask"))
    _set!(p, "maskDrawing", me !== nothing && !isempty(me.active[]))
    _set!(p, "maskSelected", me !== nothing && me.selected[] !== nothing)
    _set!(p, "hasMask", wf.mask[] !== nothing)

    _refresh_region!(p, wf)

    sc = wf.scale[]
    st = ps.scale[]
    _set!(p, "hasScale", sc !== nothing)
    _set!(p, "scalePixelSize", sc === nothing ? "" : number_text(sc.pixel_size))
    _set!(p, "scaleLengthUnit", sc === nothing ? "" : sc.length_unit)
    _set!(p, "scaleDt", sc === nothing ? "" : number_text(sc.dt))
    _set!(p, "scaleTimeUnit", sc === nothing ? "" : sc.time_unit)
    _set!(p, "scaleSummary", _scale_summary(wf))
    _set!(p, "scaleSeparation", st === nothing ? "" : number_text(st.separation[]))
    _set!(p, "scaleMeasureUnit", st === nothing ? "" : st.length_unit[])
    _set!(p, "scaleMeasure", st === nothing ? "" : Controllers.scale_summary(st))
    _set!(p, "scaleError", ps.scale_error[])
    _set!(p, "rulerName", ps.ruler_name[])
    _set!(p, "probeOnPasses", passes_probe_available(wf))
    return
end

_no_mask_editor(::PlanarWorkflow) = "add frames to draw a mask"
_scale_summary(wf::PlanarWorkflow) = scale_description(wf.scale[])

# The planar Region page.
function _refresh_region!(p::Presenter, wf::PlanarWorkflow)
    ed = wf.prepare.roi[]
    roi = wf.roi[]
    sz = ed === nothing ? nothing : ed.size
    rows = roi !== nothing ? roi.rows : sz === nothing ? (1:0) : 1:sz[1]
    cols = roi !== nothing ? roi.cols : sz === nothing ? (1:0) : 1:sz[2]
    _set!(p, "roiRowFirst", isempty(rows) ? "" : string(first(rows)))
    _set!(p, "roiRowLast", isempty(rows) ? "" : string(last(rows)))
    _set!(p, "roiColFirst", isempty(cols) ? "" : string(first(cols)))
    _set!(p, "roiColLast", isempty(cols) ? "" : string(last(cols)))
    _set!(p, "roiSummary", ed === nothing ? "add frames to select a region" : Controllers.roi_summary(ed))
    _set!(p, "roiError", wf.prepare.roi_error[])
    _set!(p, "hasRoi", roi !== nothing)
    return
end

_window_kind(::PlanarWorkflow) = "planar PIV"

function _refresh_frames!(p::Presenter, wf::PlanarWorkflow)
    fs = wf.frames
    problem = frames_problem(fs)
    _set!(p, "framesSummary", frames_summary(fs))
    _set!(p, "framesProblem", problem === nothing ? "" : problem)
    _set!(p, "pairMode", String(fs.pair_mode[]))
    _refresh_pattern!(p, 0, fs)
    _set!(p, "shown", String(fs.shown[]))
    fm = wf.frame_masks
    _refresh_pattern!(p, 3, fm)
    nm = length(fm.files[])
    problem = frame_masks_problem(wf)
    _set!(p, "frameMaskCount", nm)
    _set!(p, "frameMasksInfo", problem !== nothing ? problem :
                                nm == 0 ? "No mask images. Every pair uses the mask above" :
                                "$nm mask image" * (nm == 1 ? "" : "s") * ", one per frame" *
                                (fm.loading[] ? " (loading the pair's masks…)" :
                                 isempty(fm.load_error[]) ? "" : ". " * fm.load_error[]))
    return
end

# The folder-and-pattern row of camera `k` (0: the planar frame set).
function _refresh_pattern!(p::Presenter, k::Int, fs::FrameSet)
    n = length(fs.pattern_matches[])
    _set!(p, "patternDir$k", fs.pattern_dir[])
    _set!(p, "pattern$k", fs.pattern[])
    _set!(p, "patternCount$k", n)
    _set!(p, "patternInfo$k", !isempty(fs.pattern_error[]) ? fs.pattern_error[] :
                               n == 0 ? "" :
                               "$n matching file" * (n == 1 ? "" : "s") * ": " *
                               basename(first(fs.pattern_matches[])) *
                               (n > 1 ? " … " * basename(last(fs.pattern_matches[])) : ""))
    return
end

# The Particles page (planar particle modes): every option as text.
function _refresh_window!(p::Presenter, wf::PlanarWorkflow)
    pt = wf.particles
    ptv = pt.ptv[]
    _set!(p, "particleMode", Controllers._particle_mode(wf.passes.mode[]))
    _set!(p, "ptvThreshold", ptv.threshold === :auto ? "auto" : number_text(ptv.threshold))
    for (key, f) in (("ptvThresholdK", :threshold_k), ("ptvMinSeparation", :min_separation),
                     ("ptvMinDiameter", :min_diameter), ("ptvMaxDiameter", :max_diameter),
                     ("ptvSearchRadius", :search_radius), ("ptvIntensityWeight", :intensity_weight),
                     ("ptvDiameterWeight", :diameter_weight), ("ptvUodThreshold", :uod_threshold),
                     ("ptvUodEpsilon", :uod_epsilon), ("ptvUodNeighbors", :uod_neighbors))
        _set!(p, key, number_text(getfield(ptv, f)))
    end
    _set!(p, "ptvUodEnable", ptv.uod_enable)
    _set!(p, "ptvPredictor", String(pt.predictor[]))
    _set!(p, "ptvMinTrackLength", pt.min_track_length[])
    _set!(p, "ptvMaxGap", pt.max_gap[])
    _set!(p, "ptvError", pt.error[])
    _set!(p, "ptvDetectStatus", pt.detect_status[])
    _set!(p, "frameCount", length(wf.frames.files[]))
    return
end

# What the shown pair test analyzed, for the Passes page's test bar.
function _test_heading(t)
    rec, inp = t.recipe[], t.inputs[]
    (t.result[] === nothing || rec === nothing || inp === nothing) && return ""
    rec.mode === :ensemble && return "Ensemble of $(length(first(inp))) pairs"
    rec.mode === :tracking && return "Tracking through $(length(first(inp))) frames from pair $(t.pair[])"
    return "Pair $(t.pair[])"
end

const _REVIEW_TITLES = (calibration = "calibration review", selfcal = "self-calibration review", results = "results")

function _window_title(p::Presenter)
    p.review === nothing || return "Hammerhead | " * _REVIEW_TITLES[p.review.kind]
    wf = p.wf
    name = isempty(wf.settings_path[]) ? "untitled settings" : basename(wf.settings_path[])
    modified = try
        settings_modified(wf)
    catch
        true
    end
    return "Hammerhead $(_window_kind(wf)) | " * name * (modified ? " •" : "")
end

function _refresh_review!(p::Presenter, rv::ReviewSession)
    model = review_model(rv)
    _set!(p, "review", String(rv.kind))
    _set!(p, "reviewSummary", review_summary(rv))
    _set!(p, "reviewModel", model === nothing ? "" : String(model))
    return
end
_refresh_review!(::Presenter, ::Nothing) = nothing

"""
    refresh!(p::Presenter)

Set every property and row from the workflow; only actual changes are reported.
"""
function refresh!(p::Presenter)
    wf = p.wf
    pe, t, r = wf.passes, wf.test, wf.run
    _set!(p, "title", _window_title(p))
    _set!(p, "modality", String(recording_type(wf)))
    _set!(p, "step", String(wf.step[]))
    _set!(p, "status", wf.status[])

    _refresh_frames!(p, wf)
    # the pair bar: the representative pair, or on Results the shown result
    pos, count = pair_position(wf)
    _set!(p, "pairIndex", pos)
    _set!(p, "pairCount", count)
    # what the Test and Run buttons act on, whatever the pair bar steps through
    _set!(p, "testPair", Controllers._representative_pair(wf))
    _set!(p, "recordingPairs", npairs(wf))
    problem = workflow_problem(wf)
    _set!(p, "analysisProblem", problem === nothing ? "" : problem)

    _refresh_viewer!(p, wf)
    _refresh_prepare!(p, wf)
    _set!(p, "preset", pe.preset[] === nothing ? "custom" : String(pe.preset[]))
    _set!(p, "passesError", pe.error[])
    _set!(p, "passesSummary", passes_summary(pe))
    _set!(p, "correlation", String(option_value(pe, :correlation)))
    _set!(p, "subpixel", String(option_value(pe, :subpixel)))
    _set!(p, "padding", option_value(pe, :padding))
    _set!(p, "apodization", option_value(pe, :apodization))
    _set!(p, "imageInterpolation", String(option_value(pe, :image_interpolation)))
    _set!(p, "predictorInterpolation", String(option_value(pe, :predictor_interpolation)))
    _set!(p, "uncertainty", option_value(pe, :uncertainty))
    _set!(p, "uodEnable", option_value(pe, :uod_enable))
    _set!(p, "uodThreshold", number_text(option_value(pe, :uod_threshold)))
    _set!(p, "uodNeighborhood", option_value(pe, :uod_neighborhood))
    _set!(p, "minPeakRatio", number_text(option_value(pe, :min_peak_ratio)))
    _set!(p, "replaceOutliers", option_value(pe, :replace_outliers))
    _set!(p, "mode", String(pe.mode[]))
    _set!(p, "precision", string(pe.image_type[]))
    _set!(p, "gpuOn", pe.backend[] !== :cpu || pe.gpu_loading[])
    _set!(p, "gpuLoading", pe.gpu_loading[])
    _set!(p, "gpuStatus", pe.gpu_status[])
    gp = gpu_problem(wf)
    _set!(p, "gpuProblem", gp === nothing ? "" : gp)

    s = test_summary(t)
    _set!(p, "testRunning", t.running[])
    _set!(p, "testStatus", t.status[])
    _set!(p, "testLines", s === nothing ? "" : join(summary_lines(s; previous = t.previous[]), "\n"))
    _set!(p, "testStale", s !== nothing && test_stale(wf))
    _set!(p, "testShowVectors", t.show_vectors[])
    _set!(p, "testHeading", _test_heading(t))

    _set!(p, "outputPath", r.output_path[])
    _set!(p, "runRunning", r.running[])
    _set!(p, "runDone", r.progress[][1])
    _set!(p, "runTotal", r.progress[][2])
    _set!(p, "runStatus", r.status[])
    _set!(p, "runEta", run_eta(r))
    _set!(p, "runProgress", run_progress(r))

    ex = wf.explorer[]
    label = p.review === nothing ? nothing : review_title(p.review)
    _set!(p, "resultsLabel", label === nothing ? step_status(wf, :results)[2] : label)
    _set!(p, "resultsFile", wf.results_path[] === nothing ? "" : wf.results_path[])
    if ex !== nothing
        res = current_result(ex)
        fields = available_fields(res)
        # newline-separated: labels such as "|velocity|" contain "|"
        _set!(p, "resultFieldKeys", join(String.(fields), "\n"))
        _set!(p, "resultFieldLabels", join([field_label(res, f) for f in fields], "\n"))
        _set!(p, "resultField", String(ex.field[]))
        _set!(p, "resultFieldLabel", field_label(res, ex.field[]))
        scale_mode = color_scale_mode(ex)
        _set!(p, "resultColorScale", String(scale_mode))
        if scale_mode === :absolute
            _set!(p, "resultColorLow", number_text(round(ex.color_min[]; sigdigits = 4)))
            _set!(p, "resultColorHigh", number_text(round(ex.color_max[]; sigdigits = 4)))
        else
            _set!(p, "resultColorLow", number_text(ex.color_percentiles[][1]))
            _set!(p, "resultColorHigh", number_text(ex.color_percentiles[][2]))
        end
        _set!(p, "resultHasScale", has_scale(ex))
        _set!(p, "resultPhysical", ex.physical_units[])
        _set!(p, "resultIncludeFlagged", ex.include_flagged[])
        _set!(p, "resultIsPlanar", res isa PIVResult)
        rv = revalidation_settings(ex)
        _set!(p, "resultRevalidate", ex.revalidation[] !== nothing)
        _set!(p, "rvUodEnable", rv.uod_enable)
        _set!(p, "rvUodThreshold", number_text(rv.uod_threshold))
        _set!(p, "rvUodNeighborhood", rv.uod_neighborhood)
        _set!(p, "rvMinPeakRatio", number_text(rv.min_peak_ratio))
        _set!(p, "rvReplace", rv.replace)
        _set!(p, "resultVectors", ex.show_vectors[])
        _set!(p, "selectionText", describe_selection(ex))
        _set!(p, "resultsStatus", ex.status[])
        _set!(p, "resultTool", String(ex.tool[]))
        _set!(p, "resultToolsAvailable", res isa PIVResult)
        _set!(p, "toolSummary", tool_summary(ex))
    end
    _set!(p, "hasResults", ex !== nothing)
    _set!(p, "resultsInMemory", results_in_memory(wf))
    # the frame toggles: of the representative pair, or of the result's image
    Controllers._results_active(wf) && _set!(p, "shown", String(ex.image_frame[]))

    _refresh_window!(p, wf)
    _refresh_review!(p, p.review)

    _sync_rows!(p, :stepModel, map(collect(workflow_steps(wf))) do step
        state, summary = step_status(wf, step)
        StepRow(String(step), step_label(wf, step), String(state), summary)
    end)
    return p
end
