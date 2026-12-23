# What the precompile workload runs of the session server: a session's messages,
# layers, and tiles without a socket, whose tasks would outlive the precompile
# process. The methods that need a socket are named at the end.

function _session_workload(wf::AbstractWorkflow, commands)
    wf.viewer_follows_steps[] && free_viewer!(wf)
    presenter, layers = Presenter(wf), ViewerLayers(wf)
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

const _WORKLOAD_COMMANDS = (
    ("hh_set_viewer", "windows", true), ("hh_set_step", "prepare"), ("hh_set_step", "passes"),
    ("hh_fill_preset", "low"), ("readout", "image", 5, 5), ("hh_set_viewer", "tool", "mask"),
    ("hh_canvas_click", 8, 8), ("hh_canvas_key", "escape"),
    wf -> test_pair!(wf; spawn = false), wf -> start_run!(wf; spawn = false),
    ("hh_set_viewer", "pane", "results"), ("readout", "results", 32, 32))

precompile(serve_session, (PlanarWorkflow,))
precompile(serve_session, (StereoWorkflow,))
precompile(_tick_loop, (SessionServer, Float64))
precompile(_serve_client, (SessionServer, HTTP.WebSockets.WebSocket))
precompile(_handle_message, (SessionServer, ServerClient, String))
precompile(_handle_stream, (SessionServer, HTTP.Stream{HTTP.Request,HTTP.Connection{Sockets.TCPSocket}}))
precompile(_main, (Vector{String},))
