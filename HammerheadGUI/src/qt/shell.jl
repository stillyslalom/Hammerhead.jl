# Qt Quick shell for the workflow window (QML.jl + QMLMakie): a consumer of the
# presenter (../presenter/), which holds what the window shows and runs its
# commands. The shell forwards the presenter's changes to QML's property map and
# item models, and owns the Makie canvases.
#
# Threading: Qt's event loop owns the main thread while a window is open.
# QML→Julia calls only change state and return. Background jobs hand their
# observable updates to `deliver`, which queues them; `hh_tick` (a QML Timer,
# ~60 Hz) has the presenter apply them on the GUI thread and refresh.
#
# Canvases: QMLMakie canvases (`MakieArea`) are never destroyed while a
# window is open — destroying one leaves a dangling callback in jlqml that
# crashes at window teardown. The main window and the pop-out window each own
# one canvas for their lifetime; figures move between them instead.

const QML_DIR = joinpath(@__DIR__, "..", "qml")

# ---------------------------------------------------------------- Qt setup

const _QT_READY = Ref(false)

# GLFW contexts (GLMakie windows and offscreen `colorbuffer` screens) and the
# Qt windows' GL contexts must not share a process: once a GLFW context had
# existed, Qt's render thread crashed in the AMD driver. A Qt window refuses
# to open next to a GLFW screen; `_QT_OPENED` lets the standalone GLMakie
# views warn after a Qt window was opened.
const _QT_OPENED = Ref(false)

_glfw_screen_count() = count(s -> !(s isa GLMakie.Screen{QMLMakie.QMLWindow}), GLMakie.ALL_SCREENS)

function _check_no_glfw_screens()
    n = _glfw_screen_count()
    n == 0 && return
    throw(ArgumentError(
        "this Julia session has created $n GLMakie screen" * (n == 1 ? "" : "s") *
        " (a result_explorer, calibration_review, or selfcal_review window, or an " *
        "offscreen render), and GLMakie windows and the Qt workflow windows cannot " *
        "share a process (the graphics driver can crash). Restart Julia to open " *
        "this window; browse results in its Results step instead of a GLMakie window."))
end

function _warn_if_qt_opened(view::AbstractString)
    _QT_OPENED[] || return
    @warn "$view opens a GLMakie window, and a Qt workflow window was opened in this " *
          "Julia session: planar_window and stereo_window cannot open again in this " *
          "session once a GLMakie window exists (the graphics driver can crash). " *
          "Use the window's Results step, or a separate Julia session." maxlog = 1
    return
end

function _qt_init!()
    _QT_READY[] && return
    if Sys.iswindows()
        # The FluentWinUI3 style plugin depends on a library outside the DLL
        # search path; load it first so the native Windows 11 style is used.
        impl = joinpath(Qt6Declarative_jll.artifact_dir, "bin",
                        "Qt6QuickControls2FluentWinUI3StyleImpl.dll")
        isfile(impl) && Libdl.dlopen(impl)
        # Quick Controls reads the style when QML first imports it (after app
        # start). Qt reads msvcrt's copy of the environment, which Julia's ENV
        # (Win32 SetEnvironmentVariable) does not update, so set both.
        style = get(ENV, "QT_QUICK_CONTROLS_STYLE", "FluentWinUI3")
        ENV["QT_QUICK_CONTROLS_STYLE"] = style
        ccall((:_putenv_s, "msvcrt"), Cint, (Cstring, Cstring), "QT_QUICK_CONTROLS_STYLE", style)
    end
    _QT_READY[] = true
    return
end

# Glyphs a canvas may show (ASCII, the symbols of the controllers' labels,
# Makie's tick minus). A glyph first laid out while a window is open reaches
# the atlas texture through a callback that runs outside Qt's render, where
# no GL context is current, and draws as garbage; glyphs in the atlas before
# the first render upload with it.
const _CANVAS_GLYPHS = vcat(Char(32):Char(126), collect("°±²³·¼×÷ΓΔεπσωµ–—−…›→↔∘≤≥≈|"))

# Rendering these glyphs takes ~3 s, so the warmed atlas is cached on disk
# next to Makie's own atlas cache and loaded on the next start, provided no
# screen uses the session's atlas yet and the cache holds every glyph it has.
const _ATLAS_KEY = (2048, 64)                        # GLMakie's atlas
_atlas_cache_path() = Makie.get_cache_path(_ATLAS_KEY...) * ".hammerheadgui"

function _load_cached_atlas!(atlas)
    path = _atlas_cache_path()
    (isempty(atlas.font_render_callback) && isfile(path)) || return atlas
    cached = try
        Makie.load_texture_atlas(path)
    catch
        return atlas
    end
    all(k -> haskey(cached.mapping, k), keys(atlas.mapping)) || return atlas
    Makie.TEXTURE_ATLASES[_ATLAS_KEY] = cached
    return cached
end

function _warm_glyph_atlas!()
    atlas = _load_cached_atlas!(Makie.get_texture_atlas(_ATLAS_KEY...))
    n = length(atlas.mapping)
    fonts = Makie.theme(:fonts)
    for key in keys(fonts)
        font = Makie.to_font(fonts[key][])
        for c in _CANVAS_GLYPHS
            Makie.insert_glyph!(atlas, c, font)
        end
    end
    if length(atlas.mapping) > n
        path = _atlas_cache_path()
        try
            tmp = path * ".$(getpid()).tmp"
            Makie.store_texture_atlas(tmp, atlas)
            mv(tmp, path; force = true)
        catch
        end
    end
    return
end

# After a window closes Qt has destroyed its GL contexts: forget the canvases'
# screens so GLMakie neither renders to them nor frees them at exit.
function _release_qml_screens!()
    for s in GLMakie.ALL_SCREENS
        s isa GLMakie.Screen{QMLMakie.QMLWindow} && (s.glscreen.context.valid = false)
    end
    filter!(s -> !(s isa GLMakie.Screen{QMLMakie.QMLWindow}), GLMakie.ALL_SCREENS)
    for key in collect(keys(GLMakie.atlas_texture_cache))
        key[2] isa QMLMakie.QMLWindow || continue
        _, callback = pop!(GLMakie.atlas_texture_cache, key)
        Makie.remove_font_render_callback!(key[1], callback)
    end
    return
end

# ---------------------------------------------------------------- canvas host

"""
Which canvas shows the current figure, and the two-phase move between the
main window's canvas and the pop-out window's: the source canvas first draws
its own placeholder (GLMakie releases the figure in that canvas's GL
context), then the figure goes to the target.
"""
mutable struct CanvasHost
    props::JuliaPropertyMap
    placeholder::Dict{Symbol,Figure}
    content::Figure
    area::Symbol                                   # :main or :pop
    pending::Union{Nothing,Symbol}                 # target area of a move
end

function CanvasHost(props::JuliaPropertyMap, content::Figure)
    ph = Dict(:main => Figure(size = (10, 10)), :pop => Figure(size = (10, 10)))
    props["main"] = content
    props["pop"] = ph[:pop]
    props["popped"] = false
    return CanvasHost(props, ph, content, :main, nothing)
end

_area_key(a::Symbol) = a === :main ? "main" : "pop"

function show_figure!(h::CanvasHost, fig::Figure)
    fig === h.content && return h
    h.content = fig
    h.pending === nothing && (h.props[_area_key(h.area)] = fig)
    return h
end

function toggle_popout!(h::CanvasHost)
    h.pending === nothing || return h
    target = h.area === :main ? :pop : :main
    h.props[_area_key(h.area)] = h.placeholder[h.area]
    h.pending = target
    return h
end

# Called every tick; completes a move once the figure is free.
function advance!(h::CanvasHost)
    h.pending === nothing && return false
    isempty(Makie.get_scene(h.content).current_screens) || return true
    h.area = h.pending
    h.pending = nothing
    h.props[_area_key(h.area)] = h.content
    h.props["popped"] = h.area === :pop
    return true
end

# ---------------------------------------------------------------- bridge

"""
The Qt window's side of a [`Presenter`](@ref Presenters.Presenter) `p`: the
property map `app` and the item models QML is bound to, the image canvas of the
current session (`PlanarCanvas` or `StereoCanvas`), the results canvas, and the
`CanvasHost` that places them. All but the image canvas last as long as the
window, across a change of recording type.
"""
mutable struct WorkflowShell
    p::Presenter
    canvas::Union{PlanarCanvas,StereoCanvas}
    host::CanvasHost
    results::ResultsCanvas
    app::JuliaPropertyMap
    models::Dict{Symbol,JuliaItemModel}
end

function WorkflowShell(p::Presenter)
    app = JuliaPropertyMap()
    app["grabPath"] = ""
    foreach(((k, v),) -> app[k] = v, p.shown)
    canvas = _image_canvas(p.wf)
    # an item model shares its rows with the presenter
    models = Dict{Symbol,JuliaItemModel}(k => JuliaItemModel(rows) for (k, rows) in p.rows)
    sh = WorkflowShell(p, canvas, CanvasHost(app, canvas.fig), results_canvas(), app, models)
    p.emit = c -> _show_change!(sh, c)
    p.view = sh
    _follow_explorer!(sh)
    return sh
end

_image_canvas(wf::PlanarWorkflow) = planar_canvas(wf)
_image_canvas(wf::StereoWorkflow) = stereo_canvas(wf)

# The results canvas shows the session's open results.
function _follow_explorer!(sh::WorkflowShell)
    wf = sh.p.wf
    show = ex -> (sh.p.wf === wf && set_explorer!(sh.results, ex); nothing)
    on(show, wf.explorer)
    show(wf.explorer[])
    return
end

# Pass one change of the presenter on to QML.
function _show_change!(sh::WorkflowShell, c::Change)
    if c.kind === :property
        sh.app[c.key] = c.value
        return
    end
    model, rows = sh.models[c.key], sh.p.rows[c.key]
    if c.value === nothing
        QML.force_model_update(model)
    else
        for i in c.value
            model[i] = rows[i]
        end
    end
    return
end

function Presenters.viewer_command!(sh::WorkflowShell, name::Symbol, args...)
    if name === :contrast
        set_contrast!(sh.canvas, sh.p.wf, args...)
    elseif name === :view_mode
        set_view_mode!(sh.canvas.ax, args[1], :workflow_gesture)
        set_view_mode!(sh.results.ax, args[1], :results_gesture)
        sh.results.view_mode[] = args[1]
    elseif name === :reset_view
        c = args[1] === :results ? sh.results : sh.canvas
        reset_limits!(c.ax)
        c.dirty[] = true
    elseif name === :popout
        toggle_popout!(sh.host)
    elseif name === :session
        sh.canvas = _image_canvas(args[1])
        set_view_mode!(sh.canvas.ax, Symbol(sh.p.shown["viewMode"]), :workflow_gesture)
        _follow_explorer!(sh)
    end
    return
end

# ---------------------------------------------------------------- QML callbacks

const _SHELL = Ref{Union{Nothing,WorkflowShell}}(nothing)
# `_TICK_HOOK[](shell)` runs on every tick (scripted smoke tests drive the
# window through it); `request_close()` closes the window from Julia.
const _TICK_HOOK = Ref{Any}(nothing)
const _CLOSE_REQUESTED = Ref(false)

"""
    request_close()

Close the open workflow window (from a callback or a tick hook).
"""
request_close() = (_CLOSE_REQUESTED[] = true; nothing)

"""
    request_grab(path)

Save an image of the open workflow window's body (step pages and viewer
canvas) to `path` (PNG) on the window's next tick, through QML
`grabToImage`. This is the way to take screenshots and render checks of a
window: it works from a tick hook or callback, also offscreen or with the
display asleep. The file appears asynchronously, shortly after the tick.
"""
request_grab(path::AbstractString) = (sh = _SHELL[]; sh === nothing || (sh.app["grabPath"] = String(path)); nothing)
hh_grab_started() = (sh = _SHELL[]; sh === nothing || (sh.app["grabPath"] = ""); nothing)

# The Hammerhead icon (docs/make_icons.jl writes it).
const ICON_ICO = joinpath(QML_DIR, "icons", "hammerhead.ico")
const _ICON_TRIES = Ref(0)

# Windows: show the icon in the title bar and taskbar. Qt Quick windows have
# no icon property and QML.jl does not expose QGuiApplication's, so the icon
# is sent to the window (found by its title) on the first ticks after it
# opens. Elsewhere the window keeps the platform default.
function _set_window_icon(title::AbstractString)
    Sys.iswindows() || return true
    hwnd = ccall((:FindWindowW, "user32"), Ptr{Cvoid}, (Ptr{Cvoid}, Cwstring), C_NULL, title)
    hwnd == C_NULL && return false
    for (which, metric) in ((0, 49), (1, 11))     # ICON_SMALL/SM_CXSMICON, ICON_BIG/SM_CXICON
        px = ccall((:GetSystemMetrics, "user32"), Cint, (Cint,), metric)
        icon = ccall((:LoadImageW, "user32"), Ptr{Cvoid},
                     (Ptr{Cvoid}, Cwstring, Cuint, Cint, Cint, Cuint),
                     C_NULL, ICON_ICO, 1, px, px, 0x10)      # IMAGE_ICON, LR_LOADFROMFILE
        icon == C_NULL ||
            ccall((:SendMessageW, "user32"), Ptr{Cvoid}, (Ptr{Cvoid}, Cuint, Csize_t, Ptr{Cvoid}),
                  hwnd, 0x0080, which, icon)                 # WM_SETICON
    end
    return true
end

# Returns 0 (nothing to draw), 1 (redraw the canvases), or 2 (close the window).
function hh_tick()
    sh = _SHELL[]
    sh === nothing && return 0
    # Only thread 1 runs libuv's event loop, and it sits in Qt's exec(): pump
    # it here, or a worker waiting on a subprocess, timer, or socket (loading a
    # GPU package runs ROCm/CUDA discovery tools) waits until the window closes.
    Base.process_events()
    if _ICON_TRIES[] > 0
        _ICON_TRIES[] = _set_window_icon(sh.p.shown["title"]) ? 0 : _ICON_TRIES[] - 1
    end
    if _TICK_HOOK[] !== nothing
        try
            _TICK_HOOK[](sh)
        catch err
            @error "tick hook failed" exception = (err, catch_backtrace())
            request_close()
        end
    end
    _CLOSE_REQUESTED[] && (_CLOSE_REQUESTED[] = false; return 2)
    tick!(sh.p)
    # the canvas of the active viewer (the image until there are results)
    show_figure!(sh.host, Controllers._results_active(sh.p.wf) ? sh.results.fig : sh.canvas.fig)
    moving = advance!(sh.host)
    redraw = sh.canvas.dirty[] || sh.results.dirty[] || moving
    sh.canvas.dirty[] = false
    sh.results.dirty[] = false
    return redraw ? 1 : 0
end

# QML calls the presenter's commands by name, and the window's two callbacks.
function _register_qml_functions()
    @qmlfunction hh_tick hh_grab_started
    for name in Presenters.COMMANDS
        QML.qmlfunction(String(name), getfield(Presenters, name))
    end
    return
end

# ---------------------------------------------------------------- launcher

# Open `qml` for `wf` and block until the window closes. `setup()` runs once
# background work goes to the window's queue (so frames added there load on a
# worker).
function _run_window(setup, wf::AbstractWorkflow, qml::AbstractString)
    _SHELL[] === nothing || throw(ArgumentError("a HammerheadGUI window is already open"))
    _check_no_glfw_screens()
    # From here on background work goes to the window's queue and nothing
    # reads image files on this (the GUI) thread: the pair loads on a worker.
    queue = Channel{Any}(Inf)
    previous_deliver, previous_spawn = wf.deliver[], wf.spawn[]
    wf.deliver[] = f -> put!(queue, f)
    wf.spawn[] = true
    try
        setup()
        _qt_init!()
        # GLMakie refuses to draw in any GL context until GLFW is initialized, and
        # GLFW 4 no longer does that when it loads. This creates no GLFW context.
        GLMakie.GLFW.Init()
        _QT_OPENED[] = true
        _warm_glyph_atlas!()
        p = use_presenter!(Presenter(wf; queue))
        sh = WorkflowShell(p)
        _SHELL[] = sh
        _CLOSE_REQUESTED[] = false
        _register_qml_functions()
        _ICON_TRIES[] = 120                    # about two seconds of ticks
        loadqml(joinpath(QML_DIR, qml); app = sh.app, sh.models...)
        exec()
    finally
        # the session open at the end (a change of recording type replaces it)
        final = _SHELL[] === nothing ? wf : _SHELL[].p.wf
        cancel_run!(final)
        _SHELL[] = nothing
        use_presenter!(nothing)
        if final === wf
            wf.deliver[] = previous_deliver
            wf.spawn[] = previous_spawn
        else
            final.deliver[] = f -> f()
            final.spawn[] = false
        end
        Controllers._abandon_jobs!(final)
        _release_qml_screens!()
        wf = final
    end
    return wf
end

_entry_list(x) = x isa AbstractString || x isa AbstractMatrix ? [x] : x

"""
    hammerhead(wf = nothing; type = nothing, files = nothing, files1 = nothing,
               files2 = nothing, settings = nothing, dewarpers = nothing,
               calibration = nothing) -> AbstractWorkflow

Open the Hammerhead window and return its session's workflow when the window
closes. The window analyzes one recording at a time, of the type chosen on
the Images step: one camera (planar PIV and particle analysis, a
[`PlanarWorkflow`](@ref Controllers.PlanarWorkflow)) or two cameras (stereo
PIV, a [`StereoWorkflow`](@ref Controllers.StereoWorkflow), with a
Calibration step). Its steps (Images, [Calibration,] Prepare, Passes, Test
pair, Run, Results) share one image canvas, which can be popped out into its
own window. Changing the recording type starts a fresh session, after
confirming what the current one would lose; so does opening settings or
results of the other type.

The session starts from `wf`, or a fresh one of recording `type` (`:planar`
or `:stereo`). Without either, the inputs decide: `files1`, `files2`,
`dewarpers`, `calibration`, or stereo `settings` start a stereo session,
otherwise it is planar. Planar: `files` adds frames (paths in acquisition
order). Stereo: `files1`/`files2` add each camera's frames (entry `i` of both
cameras is the same instant); `dewarpers = (dw1, dw2)` uses `ImageDewarper`s
built in a script instead of the Calibration step's fit; `calibration` opens
a saved camera rig or the calibration stored in a stereo results file.
`settings` opens a recipe or results file. Settings are saved and opened as
core `PIVRecipe` files, and a run's output file also carries its recipe.

The call blocks while the window is open (Qt runs its event loop on this
thread). Start Julia with several threads (`julia -t auto`) so tests and
batch runs leave the window responsive. Closing the window cancels a batch
in progress after its current pair; finished pairs are kept.

The window throws an `ArgumentError` when this Julia session already has a
GLMakie screen (a [`result_explorer`](@ref), [`calibration_review`](@ref), or
[`selfcal_review`](@ref) window, or an offscreen `colorbuffer`): GLMakie's
windows and the Qt window cannot share a process. Restart Julia, and browse
results in the window's Results step.
"""
function hammerhead(wf::Union{Nothing,AbstractWorkflow} = nothing; type = nothing,
                    files = nothing, files1 = nothing, files2 = nothing, settings = nothing,
                    dewarpers = nothing, calibration = nothing)
    stereo_inputs = files1 !== nothing || files2 !== nothing || dewarpers !== nothing ||
                    calibration !== nothing
    if wf === nothing
        type = something(type, stereo_inputs ? :stereo :
                               settings !== nothing && recording_type(settings) === :stereo ?
                               :stereo : :planar)
        wf = new_workflow(type)
    elseif type !== nothing && type !== recording_type(wf)
        throw(ArgumentError("type = :$type does not match the $(recording_type(wf)) workflow given"))
    end
    if wf isa PlanarWorkflow
        stereo_inputs && throw(ArgumentError("files1, files2, dewarpers and calibration " *
                                             "need a stereo session (type = :stereo)"))
    else
        files === nothing || throw(ArgumentError("a stereo session takes files1 and files2, not files"))
    end
    return _run_window(wf, "HammerheadWindow.qml") do
        if wf isa StereoWorkflow
            dewarpers === nothing || set_dewarpers!(wf, dewarpers...)
            calibration === nothing || open_calibration!(wf, calibration)
            files1 === nothing || add_files!(wf, _entry_list(files1); camera = 1)
            files2 === nothing || add_files!(wf, _entry_list(files2); camera = 2)
        else
            files === nothing || add_files!(wf.frames, _entry_list(files))
        end
        settings === nothing || load_settings!(wf, settings)
    end
end

"""
    planar_window(wf = PlanarWorkflow(); files = nothing, settings = nothing)

Open the [`hammerhead`](@ref) window on a one-camera (planar) session:
`hammerhead(wf; files, settings)`.
"""
planar_window(wf::PlanarWorkflow = PlanarWorkflow(); files = nothing, settings = nothing) =
    hammerhead(wf; files, settings)

"""
    stereo_window(wf = StereoWorkflow(); files1 = nothing, files2 = nothing,
                  settings = nothing, dewarpers = nothing, calibration = nothing)

Open the [`hammerhead`](@ref) window on a two-camera (stereo) session:
`hammerhead(wf; files1, files2, settings, dewarpers, calibration)`. The
settings and the calibration save separately: the Calibration step has its
own Open and Save buttons.
"""
stereo_window(wf::StereoWorkflow = StereoWorkflow(); files1 = nothing, files2 = nothing,
              settings = nothing, dewarpers = nothing, calibration = nothing) =
    hammerhead(wf; files1, files2, settings, dewarpers, calibration)
