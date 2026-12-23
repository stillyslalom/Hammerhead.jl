# The session server: one presenter, served to local clients over a WebSocket for
# the state and commands, and over HTTP for the viewer layers, the picture tiles,
# and the window page.

# One WebSocket client. A writer task sends the messages in `outbox`, so a slow
# client does not delay the session.
mutable struct ServerClient
    const socket::HTTP.WebSockets.WebSocket
    const outbox::Channel{String}
    writer::Union{Nothing,Task}
end

# Send the messages that `c` still holds, then close its socket.
function _finish(c::ServerClient)
    close(c.outbox)
    try
        c.writer === nothing || wait(c.writer)
        close(c.socket)
    catch
    end
    return
end

"""
    SessionServer

A running session server, returned by [`serve_session`](@ref). `port` is the TCP
port on 127.0.0.1, `token` is the secret that every session request must carry,
`presenter` is the session's presenter, and `page` is the folder of the window
page that the server serves, or `nothing`. `workflow(s)` returns the session's
workflow, `close` stops the server, and `wait` blocks until it has stopped.
"""
mutable struct SessionServer
    presenter::Presenter
    layers::ViewerLayers
    view::ServerView
    token::String
    port::Int
    http::Any                                      # the `HTTP.Server`
    lock::ReentrantLock                            # held for every use of the presenter
    clients::Vector{ServerClient}
    ticker::Union{Nothing,Task}
    closed::Threads.Atomic{Bool}
    done::Base.Event
    restore::Any                                   # the workflow's own settings before the server
    page::Union{Nothing,String}
end

Base.wait(s::SessionServer) = wait(s.done)
Base.isopen(s::SessionServer) = !s.closed[]
Base.show(io::IO, s::SessionServer) =
    print(io, "SessionServer(", isopen(s) ? "port $(s.port)" : "closed", ", ", workflow(s), ")")

"""
    workflow(s::SessionServer) -> AbstractWorkflow

The workflow that the server's session holds now. A change of recording type in
the window replaces it. Hold `s.lock` while changing the workflow of a running
server.
"""
workflow(s::SessionServer) = s.presenter.wf

"""
    session_url(s::SessionServer; scheme = "ws") -> String

The address of the server's WebSocket endpoint with the token.
"""
session_url(s::SessionServer; scheme::AbstractString = "ws") =
    string(scheme, "://127.0.0.1:", s.port, "/session?token=", s.token)

"""
    page_url(s::SessionServer) -> String

The address of the window page that `s` serves, with the port and the token that
the page connects with. A server started without a page throws an `ArgumentError`.
"""
function page_url(s::SessionServer)
    s.page === nothing && throw(ArgumentError("this session server serves no window page"))
    return string("http://127.0.0.1:", s.port, "/?port=", s.port, "&token=", s.token)
end

"""
    serve_session(wf::AbstractWorkflow; port = 0, token = …, tick = 1 / 60, page = nothing) -> SessionServer
    serve_session(review::ReviewSession; kwargs...) -> SessionServer

Start a session server for `wf`, or for a review
([`ReviewSession`](@ref Controllers.ReviewSession)), and return immediately. The server listens on
127.0.0.1 only. With `port = 0` the operating system assigns a free port, which
the returned server reports in `port`. `token` defaults to 32 random bytes in
hexadecimal. `tick` is the interval in seconds at which the server applies the
results of background jobs.

A client opens the WebSocket at `/session` and passes the token as the `token`
query parameter, or as a bearer token in the `Authorization` header. The server
first sends a `state` message ([`state_message`](@ref)), and after each tick with
changes a `changes` message ([`changes_message`](@ref)). A client sends a request
as `{"id": …, "call": name, "args": […]}`, where `name` is a command in
[`COMMANDS`](@ref Presenters.COMMANDS) or a method in [`SERVER_METHODS`](@ref).
The server runs the request, sends the resulting changes to every client, and
then answers the caller with `{"type": "reply", "id": …, "ok": true, "result": …}`,
or with `"ok": false` and an `error` text. A command reports a rejected edit in
the status line, so its reply is still `ok`.

Two endpoints return binary buffers ([`encode_layer`](@ref)) and take the same
token:

- `GET /layer/<name>`: a viewer layer ([`Controllers.viewer_layer`](@ref)). The
  response's `ETag` is the layer's revision, and a request with that revision in
  `If-None-Match` receives status 304 without a body.
- `GET /tile/<id>/<level>/<row>/<col>`: a tile of the picture `id`
  ([`Controllers.image_tile`](@ref)). A tile never changes, so a client may keep it.

With `page`, the folder of the built window page, the server also answers `GET`
requests for the page's files without a token. The page holds no session data and
needs the token to open the session.

Every client shares the one session. While the server runs, background jobs run
on worker tasks, and the open step does not set the viewer
([`Controllers.free_viewer!`](@ref)). `close` cancels a running batch and restores
the workflow's job settings.
"""
function serve_session(wf::AbstractWorkflow; port::Integer = 0,
                       token::AbstractString = bytes2hex(rand(Random.RandomDevice(), UInt8, 32)),
                       tick::Real = 1 / 60, page::Union{Nothing,AbstractString} = nothing,
                       review::Union{Nothing,ReviewSession} = nothing)
    isempty(token) && throw(ArgumentError("a session server needs a token"))
    page === nothing || isfile(joinpath(page, "index.html")) ||
        throw(ArgumentError("the page folder $page holds no index.html"))
    socket = Sockets.listen(Sockets.InetAddr(Sockets.IPv4(127, 0, 0, 1), port))
    queue = Channel{Any}(Inf)
    restore = (wf.deliver[], wf.spawn[], wf.viewer_follows_steps[])
    wf.viewer_follows_steps[] && free_viewer!(wf)
    presenter = Presenter(wf; queue, review)
    layers = ViewerLayers(wf; arrow_scale = review === nothing ? nothing : review_arrow_scale(review))
    view = ServerView(layers)
    presenter.view = view
    s = SessionServer(presenter, layers, view, String(token), Int(Sockets.getsockname(socket)[2]), nothing,
                      ReentrantLock(), ServerClient[], nothing, Threads.Atomic{Bool}(false), Base.Event(),
                      (wf, restore), page === nothing ? nothing : abspath(page))
    wf.deliver[] = f -> put!(queue, f)
    wf.spawn[] = true
    s.http = HTTP.listen!(http -> _handle_stream(s, http); server = socket, verbose = -1)
    s.ticker = errormonitor(Threads.@spawn _tick_loop(s, Float64(tick)))
    return s
end
serve_session(review::ReviewSession; kwargs...) = serve_session(review.wf; review, kwargs...)

function Base.close(s::SessionServer)
    clients = lock(s.lock) do
        Threads.atomic_xchg!(s.closed, true) && return nothing
        wf = workflow(s)
        cancel_run!(wf)
        first_wf, (deliver, spawn, follows) = s.restore
        same = wf === first_wf
        wf.deliver[], wf.spawn[] = same ? (deliver, spawn) : (f -> f(), false)
        wf.viewer_follows_steps[] = same ? follows : true
        Controllers._abandon_jobs!(wf)
        s.presenter.view = nothing                  # what a script still holds keeps no pictures
        copy(s.clients)
    end
    clients === nothing && return
    foreach(_finish, clients)
    try
        HTTP.forceclose(s.http)
    catch
    end
    s.ticker === nothing || wait(s.ticker)
    notify(s.done)
    return
end

function _tick_loop(s::SessionServer, interval::Float64)
    while !s.closed[]
        sleep(interval)
        lock(() -> s.closed[] || _pump!(s), s.lock)
    end
    return
end

# Run the presenter's tick and send what changed to every client. The caller
# holds the server's lock.
function _pump!(s::SessionServer)
    updated = Symbol[]
    try
        tick!(s.presenter) && (updated = update_layers!(s.layers))
    catch err
        @error "HammerheadGUI server tick failed" exception = (err, catch_backtrace())
    end
    changes = take_changes!(s.presenter)
    isempty(changes) && isempty(updated) ||
        _broadcast(s, JSON.json(changes_message(s.presenter, changes, s.layers, updated)))
    foreach(m -> _broadcast(s, JSON.json(m)), splice!(s.view.outbox, 1:length(s.view.outbox)))
    return
end

_broadcast(s::SessionServer, text::String) = foreach(c -> _post(c, text), s.clients)
_post(c::ServerClient, text::String) = (isopen(c.outbox) && put!(c.outbox, text); nothing)

# Whether two texts are equal, in a time that does not depend on where they differ.
function _same_secret(a::AbstractString, b::AbstractString)
    x, y = codeunits(a), codeunits(b)
    length(x) == length(y) || return false
    diff = 0x00
    for i in eachindex(x)
        diff |= x[i] ⊻ y[i]
    end
    return diff == 0x00
end

function _authorized(s::SessionServer, request, query)
    token = get(query, "token", "")
    if isempty(token)
        bearer = HTTP.header(request, "Authorization", "")
        startswith(bearer, "Bearer ") && (token = bearer[8:end])
    end
    return _same_secret(token, s.token)
end

function _handle_stream(s::SessionServer, http::HTTP.Stream)
    request = http.message
    uri = HTTP.URI(request.target)
    query = HTTP.queryparams(uri)
    if _authorized(s, request, query) && uri.path == "/session" && HTTP.WebSockets.isupgrade(request)
        return HTTP.WebSockets.upgrade(ws -> _serve_client(s, ws), http)
    end
    return HTTP.streamhandler(r -> _respond(s, r, uri.path, query))(http)
end

# The page may come from another origin (the development server, or the desktop
# window), so every response allows it. The token protects the session.
_response(status::Integer, body, headers...; cache::AbstractString = "no-store") =
    HTTP.Response(status, ["Access-Control-Allow-Origin" => "*", "Cache-Control" => cache,
                           "Content-Length" => string(sizeof(body)), headers...], body)
_text_response(status::Integer, text::String) =
    _response(status, text, "Content-Type" => "text/plain; charset=utf-8")

function _respond(s::SessionServer, request, path::AbstractString, query)
    session = path == "/session" || startswith(path, "/layer/") || startswith(path, "/tile/")
    if session
        _authorized(s, request, query) || return _text_response(401, "missing or invalid token")
    elseif s.page === nothing
        return _text_response(404, "no such path")
    end
    request.method == "GET" || return _text_response(405, "this server accepts only GET requests")
    session || return _page_file(s.page, path)
    startswith(path, "/layer/") && return _layer_response(s, request, path[8:end])
    startswith(path, "/tile/") && return _tile_response(s, path[7:end])
    return _text_response(404, "no such path")
end

function _layer_response(s::SessionServer, request, text::AbstractString)
    name = Symbol(text)
    name in VIEWER_LAYERS || return _text_response(404, "no viewer layer \"$text\"")
    known = HTTP.header(request, "If-None-Match", "")
    # The lock gives a matching revision and content. The encoding runs outside it.
    etag, revision, data = lock(s.lock) do
        n = layer_revision(s.layers, name)
        etag = string('"', n, '"')
        (etag, n, known == etag ? nothing : viewer_layer(s.layers, name))
    end
    data === nothing && return _response(304, UInt8[], "ETag" => etag)
    return _response(200, encode_layer(name, revision, data), "Content-Type" => "application/octet-stream",
                     "ETag" => etag, "Access-Control-Expose-Headers" => "ETag")
end

function _tile_response(s::SessionServer, text::AbstractString)
    parts = tryparse.(Int, split(text, '/'))
    length(parts) == 4 && !any(isnothing, parts) || return _text_response(404, "no such tile")
    id, level, row, col = parts
    pyramid = lock(() -> image_pyramid(s.layers, id), s.lock)
    pyramid === nothing && return _text_response(404, "no picture $id")
    tile = try
        image_tile(pyramid, level, row, col)
    catch err
        err isa ArgumentError || rethrow()
        return _text_response(404, err.msg)
    end
    return _response(200, encode_layer("tile", id, tile), "Content-Type" => "application/octet-stream")
end

# The content types of the files that a built page holds.
const _PAGE_TYPES = Dict(".html" => "text/html; charset=utf-8", ".js" => "text/javascript; charset=utf-8",
                         ".css" => "text/css; charset=utf-8", ".json" => "application/json",
                         ".svg" => "image/svg+xml", ".png" => "image/png", ".ico" => "image/x-icon",
                         ".woff2" => "font/woff2", ".woff" => "font/woff", ".map" => "application/json")

# A file of the page folder `page` at the request path `path`. The path `/` is
# the page's `index.html`. A path that leaves the folder, or names no file,
# returns status 404.
function _page_file(page::String, path::AbstractString)
    rel = HTTP.unescapeuri(String(path))
    rel == "/" && (rel = "/index.html")
    parts = split(rel, '/'; keepempty = false)
    (isempty(parts) || any(p -> p in (".", "..") || occursin('\\', p) || occursin(':', p), parts)) &&
        return _text_response(404, "no such file")
    file = joinpath(page, parts...)
    isfile(file) || return _text_response(404, "no such file")
    kind = get(_PAGE_TYPES, lowercase(last(splitext(file))), "application/octet-stream")
    return _response(200, read(file), "Content-Type" => kind)
end

function _serve_client(s::SessionServer, ws)
    client = ServerClient(ws, Channel{String}(Inf), nothing)
    client.writer = @async try
        for text in client.outbox
            HTTP.WebSockets.send(ws, text)
        end
    catch
        close(client.outbox)                       # the client has gone
    end
    lock(s.lock) do
        _pump!(s)                                  # the earlier clients receive what is pending
        _post(client, JSON.json(state_message(s.presenter, s.layers)))
        push!(s.clients, client)
    end
    try
        for message in ws
            message isa AbstractString && _handle_message(s, client, message)
        end
    catch err                                      # a client may end without a closing message
        err isa Union{EOFError,Base.IOError,HTTP.WebSockets.WebSocketError} || rethrow()
    finally
        lock(() -> filter!(c -> c !== client, s.clients), s.lock)
        close(client.outbox)
        wait(client.writer)
    end
    return
end

function _handle_message(s::SessionServer, client::ServerClient, message::AbstractString)
    request = try
        JSON.parse(message)
    catch
        nothing
    end
    request isa AbstractDict ||
        return _post(client, JSON.json(Dict{String,Any}("type" => "reply", "id" => nothing, "ok" => false,
                                                         "error" => "a request is a JSON object")))
    reply = Dict{String,Any}("type" => "reply", "id" => get(request, "id", nothing), "ok" => true, "result" => nothing)
    call = get(request, "call", nothing)
    answer(f) = try
        reply["result"] = f()
    catch err
        err isa InterruptException && rethrow()
        reply["ok"] = false
        reply["error"] = Controllers._errmsg(err)
    end
    if call == "files"                             # reads the disk, not the session
        answer(() -> list_folder(String(get(get(request, "args", Any[]), 1, ""))))
        return _post(client, JSON.json(reply))
    end
    lock(s.lock) do
        s.closed[] && return
        call == "shutdown" || answer(() -> handle_request(s.presenter, s.view, request))
        call == "readout" || _pump!(s)             # the changes reach the caller before the reply
        _post(client, JSON.json(reply))
    end
    call == "shutdown" && @async close(s)
    return
end
