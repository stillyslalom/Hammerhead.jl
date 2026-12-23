# The session server: messages and buffers without a socket, then the HTTP and
# WebSocket endpoints with two clients and a planar session driven from one.

using HammerheadGUI.Sessions: HTTP, JSON, Sockets, encode_layer, list_folder, handle_request, state_message,
                              ServerView, parse_command, session_url, typescript_protocol,
                              TYPESCRIPT_PROTOCOL_PATH, SERVER_METHODS

# A WebSocket client that keeps the state that the server sends, as the page does.
mutable struct MirrorClient
    socket::Any
    properties::Dict{String,Any}
    rows::Dict{String,Any}
    layers::Dict{String,Any}
    views::Vector{Any}
    replies::Dict{Any,Any}                         # by request id
    order::Vector{String}                          # the type of each message
    next::Int
end

function receive!(c::MirrorClient, m)
    if m["type"] == "state"
        c.properties, c.rows, c.layers = Dict(m["properties"]), Dict(m["rows"]), Dict(m["layers"])
    elseif m["type"] == "changes"
        for (mine, theirs) in ((c.properties, "properties"), (c.rows, "rows"), (c.layers, "layers"))
            foreach(((k, v),) -> mine[k] = v, pairs(m[theirs]))
        end
    elseif m["type"] == "view"
        push!(c.views, m)
    elseif m["type"] == "reply"
        c.replies[m["id"]] = m
    end
    push!(c.order, m["type"])
    return
end

function wait_until(done; timeout = 120)
    t0 = time()
    while !done()
        time() - t0 > timeout && return false
        sleep(0.01)
    end
    return true
end

function mirror_client(server)
    c = MirrorClient(nothing, Dict(), Dict(), Dict(), Any[], Dict(), String[], 0)
    @async try
        HTTP.WebSockets.open(session_url(server)) do ws
            c.socket = ws
            for text in ws
                receive!(c, JSON.parse(text))
            end
        end
    catch                                          # the server closed the connection
    end
    wait_until(() -> !isempty(c.order)) || error("no state message from the session server")
    return c
end

function call(c::MirrorClient, name, args...)
    id = (c.next += 1)
    HTTP.WebSockets.send(c.socket, JSON.json(Dict("id" => id, "call" => name, "args" => collect(Any, args))))
    wait_until(() -> haskey(c.replies, id)) || error("no reply to $name from the session server")
    return c.replies[id]
end

server_get(url; headers = Pair{String,String}[]) =
    HTTP.get(url; headers, status_exception = false, retry = false)

# The header and the arrays of an encoded layer.
function decode_layer(bytes::Vector{UInt8})
    n = Int(ltoh(reinterpret(UInt32, bytes[5:8])[1]))
    header, data = JSON.parse(String(bytes[9:8+n])), bytes[9+n:end]
    types = Dict("float16" => Float16, "float32" => Float32, "int32" => Int32, "uint8" => UInt8)
    arrays = Dict(k => let T = types[d["dtype"]], n = d["length"] * d["size"]
                      collect(reinterpret(T, data[d["offset"]+1:d["offset"]+sizeof(T)*n]))
                  end for (k, d) in pairs(header["arrays"]))
    return header, arrays
end

@testset "Session server" begin
    @testset "Buffers and messages" begin
        layer = (; id = 3, name = :image, bad = NaN, words = ["a", "b"], at = [1.0, 2.0],
                 xy = [(1.0f0, 2.0f0), (3.0f0, 4.0f0)], colors = [(0x01, 0x02, 0x03, 0x04)],
                 flags = UInt8[1, 0, 1], half = Float16[0.5], z = Float32[7])
        bytes = encode_layer(:image, 5, layer)
        @test bytes[1:4] == b"HHL1"
        header, arrays = decode_layer(bytes)
        @test header["layer"] == "image" && header["revision"] == 5
        @test header["values"] == Dict("id" => 3, "name" => "image", "bad" => nothing,
                                       "words" => ["a", "b"], "at" => [1.0, 2.0])
        @test arrays["xy"] == 1:4 && arrays["colors"] == 1:4 && arrays["flags"] == [1, 0, 1]
        @test arrays["half"] == [0.5] && arrays["z"] == [7]
        @test all(d -> d["offset"] % 4 == 0, values(header["arrays"]))

        wf = PlanarWorkflow()
        l = ViewerLayers(wf)
        p = Presenter(wf)
        p.view = ServerView(l)
        m = JSON.parse(JSON.json(state_message(p, l)))
        @test Set(keys(m["layers"])) == Set(String.(VIEWER_LAYERS))
        @test Set(keys(m["properties"])) == Set(keys(p.shown))
        @test length(m["rows"]["stepModel"]) == length(WORKFLOW_STEPS)
        @test handle_request(p, p.view, Dict("call" => "readout", "args" => ["image", 1, 1])) == ""
        @test_throws ArgumentError handle_request(p, p.view, Dict("call" => "eval", "args" => ["1"]))
        @test_throws ArgumentError handle_request(p, p.view, Dict("args" => []))
        # each method of the server that is not a command is answered or is the server's
        @test isdisjoint(SERVER_METHODS, String.(COMMANDS))
    end

    @testset "Generated types" begin
        @test isfile(TYPESCRIPT_PROTOCOL_PATH)
        # regenerate with HammerheadGUI.Sessions.write_typescript_protocol()
        @test replace(read(TYPESCRIPT_PROTOCOL_PATH, String), "\r\n" => "\n") == typescript_protocol()
    end

    @testset "Folder listing" begin
        mktempdir() do dir
            foreach(n -> write(joinpath(dir, n), "x"), ("f10.tif", "f2.tif", ".hidden"))
            mkdir(joinpath(dir, "sub"))
            l = list_folder(dir)
            @test [e["name"] for e in l["entries"]] == ["sub", "f2.tif", "f10.tif"]
            @test l["entries"][1]["folder"] && l["entries"][2]["size"] == 1
            @test l["parent"] == dirname(dir) && homedir() in l["places"]
            @test list_folder(joinpath(dir, "f2.tif"))["path"] == dir
            @test_throws ArgumentError list_folder(joinpath(dir, "none"))
        end
    end

    @testset "Command line" begin
        @test parse_command(["serve", "a.toml", "--port", "81", "--exit-on-eof"]) ==
              (; serve = true, settings = "a.toml", stereo = false, port = 81, browser = true,
               exit_on_eof = true, help = false)
        c = parse_command(["--stereo", "--no-browser"])
        @test !c.serve && c.stereo && !c.browser && c.settings === nothing
        for bad in (["--port"], ["--port", "x"], ["--port", "70000"], ["-z"], ["a", "b"])
            @test_throws ArgumentError parse_command(bad)
        end
    end

    @testset "The precompile workload" begin
        # its commands still exist and are accepted, since a rejected one compiles little
        images = Any[rand(Float32, 64, 64) for _ in 1:4]
        wf = PlanarWorkflow(files = images)
        fill_preset!(wf.passes, :low)
        @test_logs min_level = Base.CoreLogging.Error HammerheadGUI.Sessions._session_workload(
            wf, HammerheadGUI.Sessions._WORKLOAD_COMMANDS)
        @test wf.test.result[] !== nothing && length(wf.run.completed[]) == 2
        @test wf.viewer[].tool === :mask && wf.viewer[].pane === :results
    end

    @testset "Endpoints" begin
        page = mktempdir()
        write(joinpath(page, "index.html"), "<p>page</p>")
        write(joinpath(dirname(page), "outside.txt"), "secret")
        a, b, _ = generate_synthetic_piv_pair(linear_flow(1.0, 2.0, 0.0, 0.0, 0.0, 0.0, 0.0), (128, 128), 1.0;
                                              particle_density = 0.05)
        wf = PlanarWorkflow(files = Any[a, b])
        log = Test.TestLogger(; min_level = Base.CoreLogging.Error)
        server = Base.CoreLogging.with_logger(() -> serve_session(wf; page), log)
        base = "http://127.0.0.1:$(server.port)"
        q = "?token=$(server.token)"
        try
            @test String(server_get("$base/").body) == "<p>page</p>"
            @test server_get("$base/../outside.txt").status == 404
            @test server_get("$base/..%2Foutside.txt").status == 404
            @test server_get("$base/layer/image").status == 401
            @test server_get("$base/layer/image?token=wrong").status == 401
            @test server_get("$base/layer/nothing$q").status == 404
            @test server_get("$base/layer/image"; headers = ["Authorization" => "Bearer $(server.token)"]).status == 200
            @test HTTP.post("$base/layer/image$q"; status_exception = false, retry = false).status == 405

            c, other = mirror_client(server), mirror_client(server)
            @test c.properties["viewerVectors"] == "test"
            # the frames load on a worker, and their layer follows
            @test wait_until(() -> decode_layer(server_get("$base/layer/image$q").body)[1]["values"]["id"] > 0)
            r = server_get("$base/layer/image$q")
            header, _ = decode_layer(r.body)
            v = header["values"]
            @test (v["rows"], v["cols"]) == (128, 128)
            etag = HTTP.header(r, "ETag")
            @test server_get("$base/layer/image$q"; headers = ["If-None-Match" => etag]).status == 304
            tile, arrays = decode_layer(server_get("$base/tile/$(v["id"])/0/0/0$q").body)
            @test tile["values"]["rows"] == 128 && length(arrays["cells"]) == 128^2
            @test arrays["cells"][3+128*4] ≈ (a[3, 5] - v["low"]) / (v["high"] - v["low"]) atol = 1e-3
            @test all(p -> server_get("$base/tile/$p$q").status == 404,
                      ("$(v["id"])/0/9/9", "$(v["id"])/9/0/0", "999/0/0/0", "x/0/0/0", "1/0"))

            # a command changes every client's state, and the caller sees it before the reply
            @test call(c, "hh_set_viewer", "windows", true)["ok"]
            @test c.properties["viewerWindows"] === true
            @test wait_until(() -> other.properties["viewerWindows"] === true)
            @test !call(c, "hh_set_viewer", "windows")["ok"]        # an argument is missing
            @test occursin("no command", call(c, "exit")["error"])
            @test startswith(call(c, "readout", "image", 5, 3)["result"], "x 5.0, y 3.0 px")
            @test call(c, "files", page)["result"]["entries"][1]["name"] == "index.html"
            HTTP.WebSockets.send(c.socket, "not JSON")
            @test wait_until(() -> haskey(c.replies, nothing)) && !c.replies[nothing]["ok"]

            # a page that ends without closing its connection leaves no error behind
            socket = Sockets.connect(Sockets.localhost, server.port)
            write(socket, "GET /session$q HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: Upgrade\r\n" *
                          "Upgrade: websocket\r\nSec-WebSocket-Version: 13\r\n" *
                          "Sec-WebSocket-Key: dGhlIHNhbXBsZSBub25jZQ==\r\n\r\n")
            @test wait_until(() -> length(server.clients) == 3)
            close(socket)
            @test wait_until(() -> length(server.clients) == 2)

            # a pair test from the page: background job, progress, vectors
            before = c.layers["vectors"]
            @test call(c, "hh_test")["ok"]
            @test wait_until(() -> c.layers["vectors"] > before && other.layers["vectors"] == c.layers["vectors"])
            _, arrows = decode_layer(server_get("$base/layer/vectors$q").body)
            @test !isempty(arrows["x"]) && abs(median(arrows["u"]) - 1) < 0.2 && abs(median(arrows["v"]) - 2) < 0.2

            # a change of recording type replaces the session behind the same server
            call(c, "hh_set_modality", "stereo")
            isempty(c.properties["switchQuestion"]) || call(c, "hh_confirm_switch")
            @test wait_until(() -> c.properties["modality"] == "stereo")
            @test workflow(server) isa StereoWorkflow && workflow(server).spawn[]
            @test decode_layer(server_get("$base/layer/image$q").body)[1]["values"]["id"] == 0
        finally
            close(server)
        end
        @test !isopen(server) && !workflow(server).spawn[]
        @test isempty(log.logs)
        @test close(server) === nothing                 # a second close does nothing
        @test_throws ArgumentError serve_session(PlanarWorkflow(); token = "")
        @test_throws ArgumentError serve_session(PlanarWorkflow(); page = joinpath(page, "none"))
    end
end
