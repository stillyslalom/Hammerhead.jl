# The commands a window runs, as `hh_*` functions. Each acts on the calling
# task's presenter (`current_presenter`), only changes state, and returns:
# longer work runs on worker tasks. Arguments come from a toolkit's callbacks,
# so numbers may arrive as floats and choices as text.

# Run a command body on the current presenter. An error goes to the status line
# instead of the consumer.
function _with_presenter(f)
    p = current_presenter()
    p === nothing && return nothing
    try
        f(p)
    catch err
        p.wf.status[] = "error: " * Controllers._errmsg(err)
        @error "HammerheadGUI command failed" exception = (err, catch_backtrace())
    end
    p.dirty[] = true
    return nothing
end

# File dialog URLs → local paths (a plain path is kept).
function _url_to_path(url::AbstractString)
    s = String(url)
    startswith(s, "file://") || return s
    s = s[8:end]                                   # drop "file://"
    Sys.iswindows() && startswith(s, "/") && occursin(r"^/[A-Za-z]:", s) && (s = s[2:end])
    return _percent_decode(s)
end

function _percent_decode(s::String)
    io = IOBuffer()
    i = firstindex(s)
    while i <= lastindex(s)
        if s[i] == '%' && i + 2 <= lastindex(s)
            write(io, parse(UInt8, s[i+1:i+2]; base = 16))
            i += 3
        else
            write(io, s[i])
            i = nextind(s, i)
        end
    end
    return String(take!(io))
end

# ---------------------------------------------------------------- commands

# What the pair bar and pairing controls act on: the frame set, or both
# cameras of a stereo workflow.
_frames_target(wf::PlanarWorkflow) = wf.frames
_frames_target(wf::StereoWorkflow) = wf

_paths(urls) = sort!([_url_to_path(u) for u in split(String(urls), '\n') if !isempty(u)];
                     by = p -> (dirname(p), Controllers._natural_key(basename(p))))

hh_set_step(name) = _with_presenter(p -> set_step!(p.wf, Symbol(String(name))))
hh_add_files(urls) = _with_presenter(p -> add_files!(p.wf.frames, _paths(urls)))
hh_clear_files() = _with_presenter(p -> clear_files!(_frames_target(p.wf)))
hh_set_pair_mode(mode) = _with_presenter(p -> set_pair_mode!(_frames_target(p.wf), Symbol(String(mode))))
hh_select_pair(i) = _with_presenter(p -> go_to_pair!(p.wf, round(Int, i)))
hh_step_pair(delta) = _with_presenter(p -> step_pair!(p.wf, round(Int, delta)))
function hh_set_contrast(on)
    _with_presenter() do p
        viewer_command!(p.view, :contrast, Bool(on))
        _set!(p, "autoContrast", Bool(on))
    end
end
function hh_set_view_mode(mode)
    _with_presenter() do p
        m = Symbol(String(mode))
        m in VIEW_MODES || throw(ArgumentError("view mode must be one of $(VIEW_MODES), got :$m"))
        viewer_command!(p.view, :view_mode, m)
        _set!(p, "viewMode", String(m))
    end
end
# Show the whole image or field again (ctrl-click does the same).
hh_reset_view() = _with_presenter(p -> viewer_command!(p.view, :reset_view,
                                                       Controllers._results_active(p.wf) ? :results : :image))
hh_show_frame(which) = _with_presenter(p -> switch_frame!(p.wf, Symbol(String(which))))
hh_fill_preset(level) = _with_presenter(p -> fill_preset!(p.wf.passes, Symbol(String(level))))
function hh_set_pass(i, field, value)
    _with_presenter() do p
        k = round(Int, i)
        # a rejected edit leaves the schedule unchanged: re-send the row so the
        # control shows the kept value again
        set_pass!(p.wf.passes, k, Symbol(String(field)), value) || _resend_row!(p, :passModel, k)
    end
end
hh_add_pass() = _with_presenter(p -> add_pass!(p.wf.passes))
hh_remove_pass(i) = _with_presenter(p -> remove_pass!(p.wf.passes, round(Int, i)))
function hh_set_option(option, value)
    _with_presenter() do p
        o = Symbol(String(option))
        v = value isa Union{Bool,Number} ? value : Symbol(string(value))
        set_option!(p.wf.passes, o, v)
    end
end
hh_set_mode(mode) = _with_presenter(p -> set_mode!(p.wf.passes, Symbol(String(mode))))
function hh_particle_option(option, value)
    _with_presenter() do p
        p.wf isa PlanarWorkflow || throw(ArgumentError("not a planar window"))
        v = value isa Bool ? value : value isa Real ? number_text(value) : string(value)
        edit_particle_option!(p.wf.particles, Symbol(String(option)), v)
    end
end
hh_set_precision(name) = _with_presenter(p -> set_image_type!(p.wf.passes, String(name) == "Float32" ? Float32 : Float64))
hh_use_gpu(on) = _with_presenter(p -> use_gpu!(p.wf, Bool(on)))
hh_test() = _with_presenter(p -> test_pair!(p.wf))
hh_test_vectors(on) = _with_presenter(p -> (p.wf.test.show_vectors[] = Bool(on)))
hh_set_output(url) = _with_presenter(p -> (p.wf.run.output_path[] = _url_to_path(String(url))))
hh_start_run() = _with_presenter(p -> start_run!(p.wf))
hh_cancel_run() = _with_presenter(p -> cancel_run!(p.wf))
# Settings of the other recording type open in a fresh session of that type.
function hh_open_settings(url)
    _with_presenter() do p
        path = _url_to_path(String(url))
        type = recording_type(path)
        if type === nothing || type === recording_type(p.wf)
            load_settings!(p.wf, path)
        else
            request_recording_type!(p, type, wf -> load_settings!(wf, path))
        end
    end
end

# ---------------------------------------------------------------- recording type

hh_set_modality(type) = _with_presenter(p -> request_recording_type!(p, Symbol(String(type))))
function hh_confirm_switch()
    _with_presenter() do p
        pending, p.pending_switch = p.pending_switch, nothing
        _set!(p, "switchQuestion", "")
        pending === nothing || _switch_recording_type!(p, pending...)
    end
end
hh_cancel_switch() = _with_presenter(p -> (p.pending_switch = nothing; _set!(p, "switchQuestion", "")))

"""
    request_recording_type!(p::Presenter, type::Symbol, then = nothing)

Change the session's recording type (one of `RECORDING_TYPES`): immediately
when nothing would be lost, otherwise after the window's confirmation (the
property `switchQuestion`, answered by `hh_confirm_switch` or
`hh_cancel_switch`). `then(wf)` runs on the new session, for example to open
the settings that asked for the change.
"""
function request_recording_type!(p::Presenter, type::Symbol, then = nothing)
    type in RECORDING_TYPES ||
        throw(ArgumentError("recording type must be planar or stereo, got $type"))
    same = type === recording_type(p.wf)
    same && then === nothing && return p
    question = same ? nothing : switch_question(p.wf, type)
    if question === nothing
        _switch_recording_type!(p, type, then)
    else
        p.pending_switch = (type, then)
        _set!(p, "switchQuestion", question)
    end
    return p
end

function _switch_recording_type!(p::Presenter, type::Symbol, then = nothing)
    type === recording_type(p.wf) || replace_workflow!(p, new_workflow(type))
    then === nothing || then(p.wf)
    p.dirty[] = true
    return p
end

hh_save_settings(url) = _with_presenter(p -> save_settings(p.wf, _url_to_path(String(url))))
hh_open_results(url) = _with_presenter(p -> begin
    open_results!(p.wf, _url_to_path(String(url)))
    set_step!(p.wf, :results)
end)
function hh_save_run_results(url)
    _with_presenter() do p
        path = isempty(String(url)) ? p.wf.run.output_path[] : _url_to_path(String(url))
        isempty(path) && throw(ArgumentError("choose a results file"))
        save_run_results!(p.wf, path)
    end
end
# ---------------------------------------------------------------- viewers

# Change one field of the viewer state (`ViewerState`): what the image viewer
# shows, its tool, or the pane that the pair bar acts on.
function hh_set_viewer(field, value)
    _with_presenter() do p
        f = Symbol(String(field))
        f in fieldnames(ViewerState) || throw(ArgumentError("unknown viewer setting $f"))
        set_viewer!(p.wf; f => value isa Bool ? value : Symbol(String(value)))
    end
end
# Gestures in the image viewer, at picture coordinates (x = column, y = row).
hh_canvas_click(x, y) = _with_presenter(p -> canvas_click!(p.wf, x, y))
hh_canvas_alt_click() = _with_presenter(p -> canvas_alt_click!(p.wf))
hh_canvas_key(key) = _with_presenter(p -> canvas_key!(p.wf, Symbol(String(key))))

hh_toggle_popout() = _with_presenter(p -> viewer_command!(p.view, :popout))

# Prepare step
hh_set_prepare_page(page) = _with_presenter(p -> set_prepare_page!(p.wf, Symbol(String(page))))
hh_add_step(op) = _with_presenter(p -> add_step!(p.wf.prepare.preview, Symbol(String(op))))
hh_remove_step(i) = _with_presenter(p -> remove_step!(p.wf.prepare.preview, round(Int, i)))
hh_move_step(i, offset) =
    _with_presenter(p -> move_step!(p.wf.prepare.preview, round(Int, i), round(Int, offset)))
function hh_set_step_option(i, key, value)
    _with_presenter() do p
        k = round(Int, i)
        # a rejected value leaves the step unchanged: re-send the row so the
        # field shows the kept value with the error beneath it
        edit_step_option!(p.wf, k, String(key), string(value))
        _resend_row!(p, :prepModel, k)
    end
end
hh_estimate_background(n) = _with_presenter(p -> estimate_background!(p.wf; frames = round(Int, n)))
hh_show_processed(on) = _with_presenter(p -> (p.wf.prepare.show_processed[] = Bool(on)))
hh_set_probe_window(ws) = _with_presenter(p -> set_probe_window!(p.wf.prepare.preview, string(ws)))
hh_clear_probe() = _with_presenter(p -> clear_probe!(p.wf.prepare.preview))

const _MASK_ACTIONS = Dict("hole" => begin_hole!, "undo" => undo_vertex!, "close" => close_active!,
                           "cancel" => cancel_active!, "delete" => delete_selected!,
                           "clear" => clear_polygons!)
function hh_mask_action(name)
    _with_presenter() do p
        me = p.wf.prepare.mask[]
        me === nothing || _MASK_ACTIONS[String(name)](me)
    end
end
function hh_mask_morph(op, radius)
    _with_presenter() do p
        me = p.wf.prepare.mask[]
        me === nothing && return
        n = round(Int, radius)
        String(op) == "grow" ? grow_mask!(me, n) : shrink_mask!(me, n)
    end
end
hh_load_mask(url) = _with_presenter(p -> load_mask_file!(p.wf, _url_to_path(String(url))))
hh_save_mask(url) = _with_presenter(p -> save_mask_file(p.wf, _url_to_path(String(url))))
hh_set_roi(r1, r2, c1, c2) = _with_presenter(p -> edit_roi!(p.wf, string(r1), string(r2), string(c1), string(c2)))
hh_clear_roi() = _with_presenter(p -> begin
    ed = p.wf.prepare.roi[]
    ed === nothing ? (p.wf.roi[] = nothing) : clear_roi!(ed)
    p.wf.prepare.roi_error[] = ""
end)
hh_set_scale(field, value) = _with_presenter(p -> edit_scale!(p.wf, Symbol(String(field)), string(value)))
hh_clear_scale() = _with_presenter(p -> clear_scale!(p.wf))
hh_load_ruler(url) = _with_presenter(p -> load_ruler!(p.wf, _url_to_path(String(url))))
hh_clear_ruler() = _with_presenter(p -> clear_ruler!(p.wf))
# Frames by folder and pattern; camera 0 is the planar window's frame set,
# 3 its per-frame mask images.
_pattern_frames(p, k) = k == 0 ? p.wf.frames : k == 3 ? p.wf.frame_masks : camera_frames(p.wf, k)
hh_add_frame_masks(urls) = _with_presenter(p -> add_files!(p.wf.frame_masks, _paths(urls)))
hh_clear_frame_masks() = _with_presenter(p -> clear_files!(p.wf.frame_masks))
hh_set_frame_pattern(k, dir, pattern) =
    _with_presenter(p -> set_frame_pattern!(_pattern_frames(p, round(Int, k)), _url_to_path(String(dir)),
                                         String(pattern)))
hh_add_matching(k) = _with_presenter(p -> (n = add_matching!(_pattern_frames(p, round(Int, k)));
                                        p.wf.status[] = "added $n " * (k == 3 ? "mask image" : "frame") *
                                                         (n == 1 ? "" : "s")))
function hh_pattern_from_frames(k, urls)
    _with_presenter() do p
        paths = _paths(urls)
        length(paths) == 2 || throw(ArgumentError("choose two frames, e.g. the first pair"))
        dir, pattern = infer_pattern(paths...)
        set_frame_pattern!(_pattern_frames(p, round(Int, k)), dir, pattern)
    end
end
hh_clear_scale_points() = _with_presenter(p -> begin
    st = p.wf.prepare.scale[]
    st === nothing || clear_points!(st)
end)

function _with_explorer(f)
    _with_presenter() do p
        ex = p.wf.explorer[]
        ex === nothing || f(ex)
    end
end
hh_result_field(key) = _with_explorer(ex -> set_field!(ex, Symbol(String(key))))
hh_result_color_scale(mode) = _with_explorer(ex -> set_color_scale_mode!(ex, Symbol(String(mode))))
function hh_result_color_bounds(lo, hi)
    _with_explorer() do ex
        if color_scale_mode(ex) === :absolute
            set_color_limits!(ex; min = string(lo), max = string(hi))
        else
            set_color_percentiles!(ex, string(lo), string(hi))
        end
    end
end
hh_result_physical(on) = _with_explorer(ex -> set_physical_units!(ex, Bool(on)))
hh_result_include_flagged(on) = _with_explorer(ex -> set_include_flagged!(ex, Bool(on)))
hh_result_revalidate(on) =
    _with_explorer(ex -> Bool(on) ? set_revalidation!(ex, revalidation_settings(ex)) :
                                    set_revalidation!(ex, nothing))
hh_result_revalidation(key, value) =
    _with_explorer(ex -> edit_revalidation!(ex, Symbol(String(key)),
                                            value isa Bool ? value : string(value)))
hh_result_vectors(on) = _with_explorer(ex -> (ex.show_vectors[] = Bool(on)))
hh_result_tool(name) = _with_explorer(ex -> set_tool!(ex, Symbol(String(name))))
hh_result_clear_tool() = _with_explorer(clear_tool!)
# Gestures in the results viewer, at the result's coordinates. `tol` is the pick
# radius of the tool's points.
hh_result_click(x, y, tol) = _with_explorer(ex -> click!(ex, x, y; tol))
hh_result_alt_click() = _with_explorer(ex -> alt_click!(ex))
hh_result_key(key) = _with_explorer(ex -> canvas_key!(ex, Symbol(String(key))))
hh_result_move_point(i, x, y) = _with_explorer(function (ex)
    ex.tool_selected[] = round(Int, i)
    move_tool_point!(ex, round(Int, i), x, y)
end)

# ---------------------------------------------------------------- stereo commands

function _with_stereo(f)
    _with_presenter() do p
        p.wf isa StereoWorkflow || throw(ArgumentError("not a stereo window"))
        f(p.wf)
    end
end

_camera(k) = round(Int, k)

hh_set_camera(k) = _with_stereo(wf -> set_camera!(wf, _camera(k)))
hh_add_camera_files(k, urls) = _with_stereo(wf -> add_files!(wf, _paths(urls); camera = _camera(k)))
hh_clear_camera_files(k) = _with_stereo(wf -> clear_files!(wf; camera = _camera(k)))

# New plates start at z = 0; the page asks for each plate's z.
hh_add_plates(k, urls) = _with_stereo(wf -> begin
    for path in _paths(urls)
        add_plate!(wf.calibration, _camera(k), path, 0.0)
    end
    set_camera!(wf, _camera(k))
end)
hh_remove_plate(k, i) = _with_stereo(wf -> remove_plate!(wf.calibration, _camera(k), round(Int, i)))
hh_clear_plates(k) = _with_stereo(wf -> clear_plates!(wf.calibration, _camera(k)))
function hh_set_plate_z(k, i, z)
    _with_stereo() do wf
        cal = wf.calibration
        try
            set_plate_z!(cal, _camera(k), round(Int, i), string(z))
            isempty(cal.error[]) || (cal.error[] = "")
        catch err
            cal.error[] = Controllers._errmsg(err)
            # the field shows the kept value again
            _resend_row!(current_presenter(), _plates_model(_camera(k)), round(Int, i))
        end
    end
end
# Show a plate on the viewer: its camera, and its plane once fitted.
hh_select_plate(k, i) = _with_stereo(wf -> begin
    set_camera!(wf, _camera(k))
    cr = wf.calibration.reviews[_camera(k)][]
    cr === nothing || round(Int, i) > nplanes(cr) || set_plane!(cr, round(Int, i))
end)
hh_calibration_option(option, value) =
    _with_stereo(wf -> edit_calibration_option!(wf.calibration, Symbol(String(option)),
                                                value isa Bool ? value :
                                                value isa Real ? number_text(value) : string(value)))
hh_set_calibration_page(name) = _with_stereo(wf -> set_calibration_page!(wf.calibration, String(name)))
hh_set_disparity_pass(i) = _with_stereo(wf -> set_disparity_pass!(wf.calibration, round(Int, i)))
hh_fit_calibration() = _with_stereo(wf -> fit_calibration!(wf.calibration))
hh_build_dewarpers() = _with_stereo(wf -> build_dewarpers!(wf.calibration))
hh_start_selfcal() = _with_stereo(start_selfcal!)
hh_apply_selfcal() = _with_stereo(apply_selfcal!)
hh_open_calibration(url) = _with_stereo(wf -> open_calibration!(wf, _url_to_path(String(url))))
hh_save_calibration(url) = _with_stereo(wf -> save_calibration_file(wf, _url_to_path(String(url))))
hh_set_separate_preprocessing(on) = _with_stereo(wf -> set_separate_preprocessing!(wf, Bool(on)))

# ---------------------------------------------------------------- review pages

function hh_review_model(model)
    _with_presenter() do p
        p.review === nothing && throw(ArgumentError("not a review page"))
        set_review_model!(p.review, Symbol(String(model)))
    end
end

"""
The commands a consumer can run on a presenter, by name. Run one with
[`with_presenter`](@ref), or after [`use_presenter!`](@ref) in the calling task.
"""
const COMMANDS = Symbol[name for name in names(@__MODULE__; all = true) if startswith(String(name), "hh_")]
