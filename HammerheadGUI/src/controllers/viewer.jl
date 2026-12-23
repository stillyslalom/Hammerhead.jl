# What the image viewer shows and what a click in it does, kept apart from the
# open step. `wf.viewer` holds one immutable `ViewerState`, so a change of
# several fields reaches the listeners as one update. The wizard window derives
# the state from its step (`step_viewer`, applied by `_follow_steps!`); a window
# with its own tool palette and layer toggles calls `free_viewer!` and then sets
# the state with `set_viewer!`.
# viewer_content.jl turns the state into the image, vectors, and window outlines
# to draw.

"""
    ViewerState(; pane = :image, image = :frame, tool = :none, vectors = :none,
                windows = false, particles = false)

What a workflow's viewers show (`wf.viewer[]`). It does not depend on the open
step.

- `pane`: the viewer that the pair bar and the frame A/B switch act on,
  `:image` or `:results`.
- `image`: the picture in the image viewer, one of [`viewer_images`](@ref)`(wf)`.
- `tool`: what a click in the image viewer does, one of
  [`viewer_tools`](@ref)`(wf)`.
- `vectors`: the result drawn over the picture, one of
  [`viewer_vector_sources`](@ref)`(wf)`.
- `windows`: whether the interrogation windows of the passes are outlined.
- `particles`: whether the particle modes preview their detection.

Change it with [`set_viewer!`](@ref).
"""
Base.@kwdef struct ViewerState
    pane::Symbol = :image
    image::Symbol = :frame
    tool::Symbol = :none
    vectors::Symbol = :none
    windows::Bool = false
    particles::Bool = false
end

"""
    VIEW_MODES

What a drag in a viewer does: `:edit` (clicks go to the viewer's tool, left-drag
zooms to a box, right-drag pans), `:zoom` (drag a box to zoom; clicks do not
edit), and `:pan` (left-drag pans). Scroll zooms in every mode.
"""
const VIEW_MODES = (:edit, :zoom, :pan)

"""
    viewer_images(wf::AbstractWorkflow) -> Tuple{Vararg{Symbol}}

The pictures the image viewer can show: `:frame` (the raw frame) and
`:processed` (the preprocessing preview), with `:ruler` (the image loaded for
measuring the pixel size) in a planar workflow, and `:dewarped` and `:plate`
(the selected calibration plate) in a stereo workflow. A picture that is not
available yet falls back to the frame (see [`viewer_image`](@ref)).
"""
function viewer_images end

"""
    viewer_tools(wf::AbstractWorkflow) -> Tuple{Vararg{Symbol}}

What a click in the image viewer can do: `:none`, `:probe` (correlate one
window of the size set for the probe), `:pass_probe` (the same with the final
pass's window size), `:mask` (draw and select polygons), and in a planar
workflow `:roi` (set a corner of the region) and `:scale` (measure a line).
"""
function viewer_tools end

"""
    viewer_vector_sources(wf::AbstractWorkflow) -> Tuple{Vararg{Symbol}}

The results the image viewer can draw over the picture: `:none`, `:test` (the
pair test), `:run` (the latest finished pair of the run), and in a stereo
workflow `:disparity` (the selected self-calibration pass).
"""
function viewer_vector_sources end

"""
    set_viewer!(wf::AbstractWorkflow; pane, image, tool, vectors, windows, particles)

Change the given fields of `wf.viewer` ([`ViewerState`](@ref)) and keep the
others. An unknown choice throws an `ArgumentError` and changes nothing.
Leaving a tool drops its unfinished gesture (a polygon being drawn, a pending
region corner).
"""
function set_viewer!(wf::AbstractWorkflow; kwargs...)
    old = wf.viewer[]
    fields = (; (k => getfield(old, k) for k in fieldnames(ViewerState))...)
    new = ViewerState(; fields..., kwargs...)
    for (what, value, choices) in (("viewer pane", new.pane, (:image, :results)),
                                   ("viewer image", new.image, viewer_images(wf)),
                                   ("viewer tool", new.tool, viewer_tools(wf)),
                                   ("vector source", new.vectors, viewer_vector_sources(wf)))
        value in choices ||
            throw(ArgumentError("$what must be one of $(join(choices, ", ")), got $value"))
    end
    new.tool === old.tool || _drop_gesture!(wf.prepare)
    new === old || (wf.viewer[] = new)
    return wf
end

# Drop the unfinished gesture of an editor (a polygon, a region corner).
function _drop_gesture!(ps::PrepareState)
    me, ed = ps.mask[], ps.roi[]
    me === nothing || cancel_active!(me)
    ed === nothing || cancel_corner!(ed)
    return ps
end

"""
    step_viewer(wf::AbstractWorkflow) -> ViewerState

The viewer state that belongs to the open step (and to the open Prepare or
Calibration page) in the step-by-step window.
"""
function step_viewer end

"""
    free_viewer!(wf::AbstractWorkflow)

Stop the open step from setting the viewer (`wf.viewer_follows_steps[] = false`)
and show what suits a window with its own viewer controls: the frame, dewarped
in a stereo workflow once it can be, with the pair test's vectors and the
detection preview over it.
"""
function free_viewer!(wf::AbstractWorkflow)
    wf.viewer_follows_steps[] = false
    image = :dewarped in viewer_images(wf) ? :dewarped : :frame
    return set_viewer!(wf; pane = :image, image, tool = :none, vectors = :test, windows = false, particles = true)
end

# The wizard's rule: a change of the step or of a sub-page sets the viewer.
# This is the only place where the step decides what the viewer does.
function _follow_steps!(wf::AbstractWorkflow, sources...)
    function follow(_...)
        wf.viewer_follows_steps[] || return
        s = step_viewer(wf)
        s === wf.viewer[] || (wf.viewer[] = s)
        return
    end
    onany(follow, wf.step, wf.prepare.page, wf.prepare.show_processed, sources...)
    follow()
    return wf
end

# Whether the pair bar and the frame switch act on the shown result.
_results_active(wf::AbstractWorkflow) = wf.viewer[].pane === :results && wf.explorer[] !== nothing

# The viewer state of a Prepare page: the page's picture, and its tool when the
# workflow has one (a stereo Scale page has none).
function _prepare_viewer(wf::AbstractWorkflow, base::Symbol)
    page = wf.prepare.page[]
    page === :preprocess &&
        return ViewerState(; image = wf.prepare.show_processed[] ? :processed : base, tool = :probe)
    return ViewerState(; image = page === :scale && :ruler in viewer_images(wf) ? :ruler : base,
                       tool = page in viewer_tools(wf) ? page : :none)
end
