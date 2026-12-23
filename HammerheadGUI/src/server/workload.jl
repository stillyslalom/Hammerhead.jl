# What the precompile workload runs of the session server: a session's messages,
# layers, and tiles without a socket, whose tasks would outlive the precompile
# process. The methods that need a socket are named at the end.

function _session_workload(wf::AbstractWorkflow, commands; review = nothing)
    wf.viewer_follows_steps[] && free_viewer!(wf)
    presenter, layers = Presenter(wf; review), ViewerLayers(wf)
    view = ServerView(layers)
    presenter.view = view
    s = SessionServer(presenter, layers, view, "t", 0, nothing, ReentrantLock(), ServerClient[], nothing,
                      Threads.Atomic{Bool}(false), Base.Event(), nothing, nothing)
    query = Dict("token" => "t")
    get_path(path) = _respond(s, HTTP.Request("GET", path), path, query)
    JSON.json(state_message(presenter, layers))
    foreach(name -> get_path("/layer/$name"), VIEWER_LAYERS)
    for command in commands
        if command isa Function                    # a job that its command would give to a worker
            command(wf)
            presenter.dirty[] = true
        else
            request = JSON.json(Dict("id" => 1, "call" => first(command), "args" => collect(Any, command[2:end])))
            handle_request(presenter, view, JSON.parse(request))
        end
        tick!(presenter)
        updated = update_layers!(layers)
        JSON.json(changes_message(presenter, take_changes!(presenter), layers, updated))
        foreach(name -> get_path("/layer/$name"), updated)
    end
    id = viewer_layer(layers, :image).id
    id > 0 && get_path("/tile/$id/0/0/0")
    _pump!(s)
    list_folder(@__DIR__)
    return
end

# The presets differ in what they compile: medium deforms the pictures, and high adds
# the uncertainty.
const _WORKLOAD_COMMANDS = (
    ("hh_set_viewer", "windows", true), ("hh_set_step", "prepare"), ("hh_set_step", "passes"),
    ("hh_fill_preset", "high"), ("readout", "image", 5, 5), ("hh_set_viewer", "tool", "mask"),
    ("hh_canvas_click", 8, 8), ("hh_canvas_key", "escape"),
    wf -> test_pair!(wf; spawn = false), ("hh_fill_preset", "medium"), wf -> start_run!(wf; spawn = false),
    ("hh_set_viewer", "pane", "results"), ("readout", "results", 32, 32))

# A session on 16-bit TIFF files, as cameras write them, after a load of 8-bit files.
function _planar_workload()
    mktempdir() do dir
        save(k, T) = (path = joinpath(dir, "$T$k.tif"); FileIO.save(path, Gray.(rand(T, 128, 128))); path)
        load_image(save(1, N0f8))
        wf = PlanarWorkflow()
        files = join((save(k, N0f16) for k in 1:4), "\n")
        _session_workload(wf, (("hh_add_files", files), _WORKLOAD_COMMANDS...))
        return wf
    end
end

# A calibration review of three small plates, seen by a camera that faces them.
function _review_workload()
    camera = PinholeCamera([1750.0 0 128; 0 -1750 128; 0 0 1], [1.0 0 0; 0 1 0; 0 0 1], [0.0, 0.0, 500.0])
    plate(z) = render_calibration_target(camera, (256, 256); spacing = 15.0, z,
                                         marker_square = (-30.0, -7.5), marker_triangle = (-15.0, -7.5))
    zs = [-3.0, 0.0, 3.0]
    review = ReviewSession(CalibrationReview(plate.(zs), zs; spacing = 15.0, origin_offset = (30.0, 7.5)))
    _session_workload(review.wf, (("hh_select_plate", 1, 2), ("hh_review_model", "pinhole")); review)
    return review
end

precompile(serve_session, (PlanarWorkflow,))
precompile(serve_session, (ReviewSession,))
precompile(serve_session, (StereoWorkflow,))
precompile(_tick_loop, (SessionServer, Float64))
precompile(_serve_client, (SessionServer, HTTP.WebSockets.WebSocket))
precompile(_handle_message, (SessionServer, ServerClient, String))
precompile(_handle_stream, (SessionServer, HTTP.Stream{HTTP.Request,HTTP.Connection{Sockets.TCPSocket}}))
precompile(_main, (Vector{String},))
