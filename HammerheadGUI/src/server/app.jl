# The web window's entry points: the built page, the `browser_window` function, and
# the `hammerhead` command (`[apps.hammerhead]` in Project.toml).

"""
    window_page() -> Union{Nothing,String}

The folder of the built window page (`index.html` and its assets), or `nothing`
when none is found. The search order is the environment variable
`HAMMERHEAD_PAGE`, `share/hammerhead/page` beside the launcher of a compiled
application, and `frontend/dist` in a development checkout after `npm run build`.
"""
function window_page()
    env = get(ENV, "HAMMERHEAD_PAGE", "")
    isempty(env) || return env
    for dir in (joinpath(Sys.BINDIR, "..", "share", "hammerhead", "page"),
                joinpath(@__DIR__, "..", "..", "frontend", "dist"))
        isfile(joinpath(dir, "index.html")) && return normpath(dir)
    end
    return nothing
end

const _NO_PAGE = "the window page is missing: build it with `npm run build` in HammerheadGUI/frontend, " *
                 "or set HAMMERHEAD_PAGE to a folder that holds a built page"

# Open `url` in the default browser. Returns `false` when no browser started.
function _open_browser(url::AbstractString)
    cmd = Sys.iswindows() ? `rundll32 url.dll,FileProtocolHandler $url` :
          Sys.isapple() ? `open $url` : `xdg-open $url`
    try
        run(pipeline(cmd; stdout = devnull, stderr = devnull); wait = false)
        return true
    catch
        return false
    end
end

"""
    browser_window(wf::AbstractWorkflow = PlanarWorkflow(); port = 0, browser = true) -> SessionServer

Open `wf` in the web window: serve it with the window page ([`window_page`](@ref))
and open the page in the default browser. The call returns the running
[`SessionServer`](@ref) immediately, so the REPL stays free. `workflow(server)`
is the open session, `close(server)` ends it, and [`page_url`](@ref) returns the
address to open in another browser. With `browser = false` the page is not
opened. A missing page throws an `ArgumentError`.

The web window is under development and will replace the Qt window that
[`hammerhead`](@ref HammerheadGUI.hammerhead) opens.
"""
function browser_window(wf::AbstractWorkflow = PlanarWorkflow(); port::Integer = 0, browser::Bool = true)
    page = window_page()
    page === nothing && throw(ArgumentError(_NO_PAGE))
    s = serve_session(wf; port, page)
    browser && !_open_browser(page_url(s)) && println("Open ", page_url(s), " in a browser.")
    return s
end

# ---------------------------------------------------------------- the command

const USAGE = """
usage:
  hammerhead [settings] [--stereo] [--port n] [--no-browser]
        open the web window in the default browser; it stops when the last tab closes
  hammerhead serve [settings] [--stereo] [--port n] [--exit-on-eof]
        serve the session to local clients and print the port and token as JSON
        (--exit-on-eof stops the server when the standard input ends)
[settings] is a settings file (.toml or .jld2). Its recording type decides the session's.
"""

"""
    parse_command(args) -> (; serve, settings, stereo, port, browser, exit_on_eof, help)

Parse the arguments of the `hammerhead` command. An unknown option, a second
settings file, or a port that is not a number from 0 to 65535 throws an
`ArgumentError`.
"""
function parse_command(args::AbstractVector{<:AbstractString})
    serve = !isempty(args) && args[1] == "serve"
    settings, stereo, port, browser, exit_on_eof, help = nothing, false, 0, true, false, false
    i = serve ? 2 : 1
    while i <= length(args)
        a = args[i]
        if a == "--port"
            port = i < length(args) ? tryparse(Int, args[i += 1]) : nothing
            (port !== nothing && 0 <= port <= 65535) ||
                throw(ArgumentError("--port needs a number from 0 to 65535"))
        elseif a == "--stereo"
            stereo = true
        elseif a == "--no-browser"
            browser = false
        elseif a == "--exit-on-eof"
            exit_on_eof = true
        elseif a in ("--help", "-h")
            help = true
        elseif startswith(a, "-")
            throw(ArgumentError("unknown option $a"))
        elseif settings === nothing
            settings = String(a)
        else
            throw(ArgumentError("give at most one settings file"))
        end
        i += 1
    end
    return (; serve, settings, stereo, port, browser, exit_on_eof, help)
end

# A new session, with the settings of a file when one is given.
function _open_session(settings::Union{Nothing,AbstractString}, stereo::Bool)
    settings === nothing && return new_workflow(stereo ? :stereo : :planar)
    isfile(settings) || throw(ArgumentError("no such file: $settings"))
    wf = new_workflow(something(recording_type(settings), stereo ? :stereo : :planar))
    load_settings!(wf, settings)
    return wf
end

# Read `input` to its end and close the server. A read error also ends the stream.
function _close_at_end(s::SessionServer, input::IO)
    try
        while !eof(input)
            readavailable(input)
        end
    catch
    end
    close(s)
    return
end

# Stop the server once its page has been open and no client has been connected for
# `grace` seconds, which covers a reload of the page.
function _close_when_unused(s::SessionServer; grace::Real = 10.0, poll::Real = 0.5)
    seen, idle = false, 0.0
    while isopen(s)
        sleep(poll)
        n = lock(() -> length(s.clients), s.lock)
        seen |= n > 0
        idle = n > 0 ? 0.0 : idle + poll
        seen && idle >= grace && close(s)
    end
    return
end

# Wait until the server closes. Ctrl+C closes it.
function _wait_server(s::SessionServer)
    Base.exit_on_sigint(false)
    try
        wait(s)
    catch err
        err isa InterruptException || rethrow()
        close(s)
    end
    return
end

function _run_command(c, io::IO = stdout, input::IO = stdin)
    c.help && (print(io, USAGE); return 0)
    if c.serve
        s = serve_session(_open_session(c.settings, c.stereo); c.port, page = window_page())
        c.exit_on_eof && errormonitor(@async _close_at_end(s, input))
        println(io, JSON.json(Dict{String,Any}("hammerhead" => "serve", "protocol" => PROTOCOL_VERSION,
                                               "port" => s.port, "token" => s.token)))
        flush(io)
        _wait_server(s)
        return 0
    end
    s = browser_window(_open_session(c.settings, c.stereo); c.port, c.browser)
    println(io, "Hammerhead is open at\n  ", page_url(s),
            "\nIt stops when the last browser tab closes, or press Ctrl+C.")
    watcher = errormonitor(@async _close_when_unused(s))
    _wait_server(s)
    istaskdone(watcher) || wait(watcher)
    return 0
end

# The `hammerhead` command on `args`. Returns the exit code.
function _main(args)
    try
        return _run_command(parse_command(args))
    catch err
        err isa ArgumentError || rethrow()
        println(stderr, "hammerhead: ", err.msg)
        return 1
    end
end
