# The messages of the session server. A message is a JSON object. The server
# sends the presenter's state and each later change, and a client sends requests
# that name an `hh_*` command or a server method.

"The version of the session server's protocol. A client checks it on connection."
const PROTOCOL_VERSION = 1

"""
The requests that a client can send besides the commands in
[`COMMANDS`](@ref Presenters.COMMANDS).

| Method | Arguments | Result |
|---|---|---|
| `readout` | `pane`, `x`, `y` | The text about the point `(x, y)` in the viewer `image` or `results` |
| `files` | `folder` | The listing of a folder on the server's machine ([`list_folder`](@ref)) |
| `shutdown` | | `null`. Stops the server |
"""
const SERVER_METHODS = ("readout", "files", "shutdown")

# A value as JSON data. JSON has no nonfinite numbers.
_wire(x::Union{AbstractString,Symbol}) = String(x)
_wire(x::Union{Bool,Integer,Nothing}) = x
_wire(x::Real) = isfinite(x) ? Float64(x) : nothing
_wire(x::Union{AbstractVector,Tuple}) = Any[_wire(v) for v in x]
_wire(x::AbstractDict) = Dict{String,Any}(String(k) => _wire(v) for (k, v) in x)
_wire(x) = string(x)

# A row of a presenter model as a JSON object with one member per field.
_wire_rows(rows) = Any[Dict{String,Any}(String(f) => _wire(getfield(r, f)) for f in fieldnames(typeof(r)))
                       for r in rows]

_wire_revisions(l::ViewerLayers, names) = Dict{String,Any}(String(n) => layer_revision(l, n) for n in names)

"""
    state_message(p::Presenter, layers::ViewerLayers) -> Dict{String,Any}

The message that a client receives on connection: the protocol version, every
property, the rows of every model, and the revision of every viewer layer.
"""
state_message(p::Presenter, layers::ViewerLayers) = Dict{String,Any}(
    "type" => "state", "protocol" => PROTOCOL_VERSION,
    "properties" => Dict{String,Any}(k => _wire(v) for (k, v) in p.shown),
    "rows" => Dict{String,Any}(String(k) => _wire_rows(v) for (k, v) in p.rows),
    "layers" => _wire_revisions(layers, VIEWER_LAYERS))

"""
    changes_message(p::Presenter, changes, layers::ViewerLayers, updated) -> Dict{String,Any}

The message for the `changes` that `p` reported in one tick: the changed
`properties`, all `rows` of each changed model, and the new revisions of the
`updated` viewer `layers`. `reshow` lists the rows that a client must show again
even when they hold the same values (the presenter rejected an edit), with the
row index counted from 0.
"""
function changes_message(p::Presenter, changes, layers::ViewerLayers, updated)
    properties, rows, reshow = Dict{String,Any}(), Dict{String,Any}(), Any[]
    for c in changes
        if c.kind === :property
            # the value now, which a later change of the key in this tick may have replaced
            properties[c.key] = _wire(p.shown[c.key])
        else
            rows[String(c.key)] = _wire_rows(p.rows[c.key])
            c.value === nothing ||
                append!(reshow, (Dict{String,Any}("model" => String(c.key), "index" => i - 1) for i in c.value))
        end
    end
    return Dict{String,Any}("type" => "changes", "properties" => properties, "rows" => rows,
                            "reshow" => reshow, "layers" => _wire_revisions(layers, updated))
end

"""
    ServerView(layers::ViewerLayers)

The viewers that a session server gives to its presenter. A change of session
goes to `layers`, and `:reset_view` becomes a `view` message for the clients,
which own the zoom. The clients read the contrast and the drag mode from the
presenter's properties.
"""
struct ServerView
    layers::ViewerLayers
    outbox::Vector{Any}                            # the view messages since the last broadcast
end
ServerView(layers::ViewerLayers) = ServerView(layers, Any[])

function Presenters.viewer_command!(v::ServerView, name::Symbol, args...)
    if name === :session
        set_layers_workflow!(v.layers, args[1])
    elseif name === :reset_view
        push!(v.outbox, Dict{String,Any}("type" => "view", "command" => "reset_view", "args" => _wire(args)))
    end
    return nothing
end

function _readout(layers::ViewerLayers, pane, x::Real, y::Real)
    pane == "image" && return viewer_readout(layers, x, y)
    pane == "results" && return results_readout(layers.wf.explorer[], x, y)
    throw(ArgumentError("no viewer pane \"$pane\""))
end

"""
    handle_request(p::Presenter, view::ServerView, request) -> value

Run one client request on the calling task and return its result as JSON data.
`request` has the member `call`, which names a command or a method in
[`SERVER_METHODS`](@ref), and `args`, the list of arguments. A command runs with
`p` as the current presenter. An unknown name throws an `ArgumentError`.
"""
function handle_request(p::Presenter, view::ServerView, request)
    name = get(request, "call", nothing)
    name isa AbstractString || throw(ArgumentError("a request names its command in \"call\""))
    args = get(request, "args", Any[])
    args isa AbstractVector || throw(ArgumentError("a request's \"args\" is a list"))
    if Symbol(name) in COMMANDS
        f = getfield(Presenters, Symbol(name))
        with_presenter(() -> f(args...), p)
        return nothing
    elseif name == "readout"
        return _readout(view.layers, args[1], args[2], args[3])
    end
    throw(ArgumentError("no command or method \"$name\""))
end
