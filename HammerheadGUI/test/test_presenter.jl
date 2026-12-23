# The presenter: what a window shows and the commands it runs, without a window.

@testset "Presenter" begin
    P = HammerheadGUI.Presenters
    rowkeys(p, name, field) = [getfield(r, field) for r in p.rows[name]]
    property(changes, key) = [c.value for c in changes if c.kind === :property && c.key == key]

    @testset "No window toolkit" begin
        for name in (:Figure, :Axis, :GLMakie, :Makie, :QML, :QMLMakie, :JuliaItemModel)
            @test !isdefined(P, name)
        end
    end

    @testset "Properties and rows" begin
        p = Presenter(PlanarWorkflow())
        @test isempty(take_changes!(p))                  # nothing is reported at first
        @test p.shown["step"] == "images" && p.shown["modality"] == "planar"
        @test rowkeys(p, :stepModel, :key) == collect(string.(workflow_steps(p.wf)))
        # both recording types' keys exist, whichever session is open
        @test keys(p.shown) == keys(Presenter(StereoWorkflow()).shown)

        with_presenter(p) do
            P.hh_set_step("prepare")
        end
        @test isempty(take_changes!(p)) && p.dirty[]     # refreshed on the next tick
        @test tick!(p) && !tick!(p)
        changes = take_changes!(p)
        @test property(changes, "step") == ["prepare"]
        @test allunique([c.key for c in changes if c.kind === :property])
        @test isempty(take_changes!(p))
    end

    @testset "The pair bar and the buttons" begin
        img = rand(Float32, 64, 64)
        wf = PlanarWorkflow(files = Any[img, img, img, img, img, img])
        select_pair!(wf.frames, 2)
        p = Presenter(wf)
        shown() = Tuple(p.shown[k] for k in ("pairIndex", "pairCount", "testPair", "recordingPairs"))
        @test shown() == (2, 3, 2, 3)
        # on Results the bar steps through the results, and the buttons keep to the recording
        wf.explorer[] = ResultExplorer([r_plain])
        with_presenter(() -> P.hh_set_step("results"), p)
        tick!(p)
        @test shown() == (1, 1, 2, 3)
    end

    @testset "Commands need a presenter" begin
        @test current_presenter() === nothing
        @test P.hh_set_step("prepare") === nothing       # no effect without one
        p = Presenter(PlanarWorkflow())
        @test with_presenter(current_presenter, p) === p
        @test current_presenter() === nothing
        @test use_presenter!(p) === p === current_presenter()
        use_presenter!(nothing)
        @test current_presenter() === nothing
        # an error reaches the status line, not the caller
        with_presenter(p) do
            @test_logs (:error,) P.hh_set_step("dance")
        end
        tick!(p)
        @test startswith(p.shown["status"], "error: ")
    end

    @testset "Rows" begin
        p = Presenter(PlanarWorkflow())
        with_presenter(p) do
            P.hh_fill_preset("medium")
            take_changes!(p)
            P.hh_set_pass(1.0, "window", 96.0)           # numbers arrive as floats
            c = only(filter(c -> c.key === :passModel, take_changes!(p)))
            @test c.kind === :rows && c.value == [1]
            @test p.rows[:passModel][1].window == 96
            P.hh_add_pass()
            c = only(filter(c -> c.key === :passModel, take_changes!(p)))
            @test c.value === nothing                    # a new count: show all again
            # a rejected edit reports the kept row
            P.hh_set_pass(1, "overlap", 2.0)
            c = only(filter(c -> c.key === :passModel, take_changes!(p)))
            @test c.value == [1] && p.rows[:passModel][1].window == 96

            P.hh_add_step("highpass_filter")
            value = p.rows[:prepModel][1].optionValues
            key = String(first(split(p.rows[:prepModel][1].optionKeys, "|")))
            take_changes!(p)
            P.hh_set_step_option(1, key, "nonsense")
            @test any(c -> c.key === :prepModel && c.value == [1], take_changes!(p))
            @test p.rows[:prepModel][1].optionValues == value
            @test !isempty(p.rows[:prepModel][1].error)
            P.hh_set_precision("Float64")
            @test p.wf.passes.image_type[] === Float64
        end
    end

    @testset "Viewer commands" begin
        p = Presenter(PlanarWorkflow())
        received = Any[]
        Core.eval(@__MODULE__, :(struct RecordingView; log::Vector{Any}; end))
        Core.eval(@__MODULE__, :(HammerheadGUI.Presenters.viewer_command!(v::RecordingView, name::Symbol, args...) =
                                 push!(v.log, (name, args...))))
        p.view = Base.invokelatest(getfield(@__MODULE__, :RecordingView), received)
        Base.invokelatest() do
            with_presenter(p) do
                P.hh_set_contrast(true)
                P.hh_set_view_mode("pan")
                P.hh_reset_view()
                P.hh_toggle_popout()
                @test_logs (:error,) P.hh_set_view_mode("spin")
            end
        end
        @test received == [(:contrast, true), (:view_mode, :pan), (:reset_view, :image), (:popout,)]
        @test p.shown["autoContrast"] && p.shown["viewMode"] == "pan"
        # without a view the commands still work
        p.view = nothing
        with_presenter(() -> P.hh_set_view_mode("zoom"), p)
        @test p.shown["viewMode"] == "zoom"
    end

    @testset "Background updates" begin
        queue = Channel{Any}(Inf)
        wf = PlanarWorkflow()
        p = Presenter(wf; queue)
        wf.deliver[] = f -> put!(queue, f)
        wf.deliver[](() -> set_step!(wf, :passes))
        @test p.shown["step"] == "images"
        put!(queue, () -> error("a failed update"))
        @test_logs (:error,) match_mode = :any tick!(p)  # the others still apply
        @test p.shown["step"] == "passes"
    end

    @testset "Change of recording type" begin
        p = Presenter(PlanarWorkflow())
        planar = p.wf
        rows = p.rows[:stepModel]
        with_presenter(p) do
            P.hh_set_modality("stereo")                  # nothing to lose: no question
            tick!(p)
            stereo = p.wf
            @test stereo isa StereoWorkflow && p.shown["modality"] == "stereo"
            @test p.rows[:stepModel] === rows            # a consumer's models keep their rows
            @test rowkeys(p, :stepModel, :key) == collect(string.(workflow_steps(stereo)))
            # the replaced session no longer reaches the presenter
            take_changes!(p)
            fill_preset!(planar.passes, :low)
            @test isempty(take_changes!(p)) && !p.dirty[]

            fill_preset!(stereo.passes, :low)
            add_files!(stereo, [imgA, imgB]; camera = 1)
            P.hh_set_modality("planar")
            @test !isempty(p.shown["switchQuestion"]) && p.wf === stereo
            P.hh_cancel_switch()
            @test p.shown["switchQuestion"] == "" && p.pending_switch === nothing
            P.hh_confirm_switch()                        # nothing pending
            @test p.wf === stereo
            P.hh_set_modality("planar")
            P.hh_confirm_switch()
            @test p.wf isa PlanarWorkflow && p.wf !== planar
        end
    end

    # The QML pages read only properties the presenter has and call only its
    # commands (besides the window's own few).
    @testset "Chosen files keep their numeric order" begin
        p = Presenter(PlanarWorkflow())
        with_presenter(() -> P.hh_add_files("/d/f10.tif\n/d/f2.tif\n/d/f1.tif\n/d/f9.tif"), p)
        @test p.wf.frames.files[] == "/d/" .* ["f1.tif", "f2.tif", "f9.tif", "f10.tif"]
    end

    @testset "QML uses the presenter's names" begin
        qml = joinpath(@__DIR__, "..", "src", "qml")
        text = join([read(joinpath(d, f), String) for (d, _, fs) in walkdir(qml) for f in fs
                     if endswith(f, ".qml")], "\n")
        names(re) = Set(m[1] for m in eachmatch(re, text))
        window_keys = Set(["main", "pop", "popped", "grabPath"])
        p = Presenter(PlanarWorkflow())
        @test isempty(setdiff(names(r"\bapp\.(\w+)"), keys(p.shown), window_keys))
        @test isempty(setdiff(names(r"\bJulia\.(hh_\w+)"), string.(P.COMMANDS),
                              ["hh_tick", "hh_grab_started"]))
        # only the web window uses these: the Qt canvases call the controllers for the
        # viewers' commands, and review pages exist only in the browser
        web = r"^hh_(set_viewer|review_model|canvas_\w+|result_(click|alt_click|key|move_point))$"
        @test isempty(setdiff(filter(!contains(web), string.(P.COMMANDS)), names(r"\bJulia\.(hh_\w+)")))
    end
end

# Commas, periods, and line breaks separate the facts of a text in the window. The text is
# composed in the controllers and presenter, so the sources are checked as a whole.
@testset "The window's text has no middle dot" begin
    src = joinpath(@__DIR__, "..", "src")
    files = [joinpath(d, f) for (d, _, fs) in walkdir(src) for f in fs if endswith(f, r"\.(jl|qml)")]
    @test length(files) > 40
    @test isempty(filter(f -> occursin('·', read(f, String)), files))
end
