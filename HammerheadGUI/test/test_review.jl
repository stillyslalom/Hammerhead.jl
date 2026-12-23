# Review sessions: a script's calibration fits, self-calibration report, and results in
# the web window. No GL and no Qt.
#
# Fixture: stereo_fixture.jl (a synthetic two-camera rig).

@testset "Review sessions" begin
    fx = stereo_rig(; acquisitions = 1, particles = 10)
    detect = (; spacing = 15.0, origin_offset = (30.0, 7.5))
    cr1, cr2 = (CalibrationReview(fx.plates[k], fx.zs; detect...) for k in 1:2)
    rows(p, model) = p.rows[model]
    run!(p, name, args...) = (with_presenter(() -> getfield(HammerheadGUI.Presenters, name)(args...), p); tick!(p))

    @testset "One camera's calibration" begin
        rv = ReviewSession(cr1; length_unit = "cm")
        @test rv.kind === :calibration
        p, l = Presenter(rv.wf; review = rv), ViewerLayers(rv.wf)
        @test p.shown["review"] == "calibration" && p.shown["title"] == "Hammerhead | calibration review"
        @test p.shown["reviewSummary"] == fit_summary(cr1) && p.shown["reviewModel"] == "soloff"
        @test [r.z for r in rows(p, :plates1Model)] == ["-3", "0", "3"]
        @test all(r -> occursin("dots", r.info) && occursin("rms", r.info), rows(p, :plates1Model))
        @test isempty(rows(p, :plates2Model))
        image = viewer_layer(l, :image)
        @test (image.rows, image.cols) == size(fx.plates[1][1])
        @test startswith(image.title, "plate 1 of 3 · z = -3 cm · residual arrows ×")      # no camera number

        # a plate that the script selects is shown, and so is one selected on the page
        set_plane!(cr1, 2)
        tick!(p)
        @test p.shown["calPlane"] == 2 && :image in update_layers!(l)
        run!(p, :hh_select_plate, 1, 3)
        @test cr1.plane[] == 3
        @test occursin("plate 3 of 3", viewer_layer((update_layers!(l); l), :image).title)

        # the plates share the color scale: the camera's largest error
        errors = [maximum(plane_errors(cr1, i).errors) for i in 1:3]
        scales = map(1:3) do i
            set_plane!(cr1, i)
            update_layers!(l)
            o = viewer_layer(l, :overlay)
            @test length(o.points) >= length(cr1.grids[i].pixels)
            o.error_high
        end
        @test all(==(maximum(errors)), scales)

        # a model chosen on the page refits the script's review
        run!(p, :hh_review_model, "pinhole")
        @test cr1.model[] === :pinhole && cr1.camera[] isa PinholeCamera
        @test p.shown["reviewModel"] == "pinhole" && p.shown["reviewSummary"] == fit_summary(cr1)
        @test :overlay in update_layers!(l)
        run!(p, :hh_review_model, "bundle")
        @test cr1.model[] === :pinhole && occursin("soloff, pinhole", p.shown["status"])
        run!(p, :hh_review_model, "soloff")
        @test cr1.camera[] isa SoloffCamera
    end

    @testset "Two cameras" begin
        rv = ReviewSession(cr1, cr2)
        p, l = Presenter(rv.wf; review = rv), ViewerLayers(rv.wf)
        @test length(rows(p, :plates2Model)) == 3
        @test startswith(viewer_layer(l, :image).title, "camera 1 · plate")
        run!(p, :hh_select_plate, 2, 2)
        update_layers!(l)
        @test cr2.plane[] == 2 && startswith(viewer_layer(l, :image).title, "camera 2 · plate 2")
        @test p.shown["reviewSummary"] == fit_summary(cr2)
        run!(p, :hh_review_model, "pinhole")                 # both cameras of a rig use one model
        @test cr1.model[] === cr2.model[] === :pinhole
        @test all(dw -> dw isa ImageDewarper, build_dewarpers(cr1, cr2; spacing = 0.6))
        @test_throws ArgumentError ReviewSession(cr1, cr2, cr1)
    end

    @testset "A camera without a fit" begin
        # one plane is too few for either model
        rv = ReviewSession(CalibrationReview(fx.plates[1][1:1], fx.zs[1:1]; detect...))
        p, l = Presenter(rv.wf; review = rv), ViewerLayers(rv.wf)
        @test occursin("no fit", viewer_layer(l, :image).title)
        @test viewer_layer(l, :overlay).error_high == 0
        @test !isempty(p.shown["reviewSummary"])
    end

    flow(u) = run_piv(generate_synthetic_piv_pair(linear_flow(u, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0), (64, 64), 1.0;
                                                  particle_density = 0.05)[1:2]...,
                      PIVParameters(window_size = 32, overlap = 16))
    passes = [Hammerhead.SelfCalPass(2.85, 2.74, 1200, 0.10, (a = -0.674, b = 0.001, c = -0.004)),
              Hammerhead.SelfCalPass(0.46, 0.03, 1200, 0.09, nothing)]
    R = [1.0 0.0 0.0; 0.0 1.0 0.0; 0.0 0.0 1.0]
    report(maps) = SelfCalibrationReport(passes, false, 0.05, R, [0.0, 0.0, 0.674], maps)

    @testset "Self-calibration" begin
        maps = [flow(3.0), flow(0.5)]
        rv = ReviewSession(report(maps))
        p, l = Presenter(rv.wf; review = rv), ViewerLayers(rv.wf; arrow_scale = review_arrow_scale(rv))
        @test p.shown["review"] == "selfcal" && p.shown["reviewSummary"] == selfcal_summary(rv.report)
        @test p.shown["reviewModel"] == ""
        @test (p.shown["pairIndex"], p.shown["pairCount"]) == (1, 2)
        @test startswith(p.shown["resultsLabel"], "disparity camera 1 → 2, pass 1 of 2 · arrows ×")
        first_scale = viewer_layer(l, :result_vectors).scale
        run!(p, :hh_step_pair, 1)
        @test occursin("pass 2 of 2", p.shown["resultsLabel"])
        @test :result_vectors in update_layers!(l)
        # the passes share the scale of the first, so a smaller disparity is shorter
        @test viewer_layer(l, :result_vectors).scale == first_scale == auto_lengthscale(maps[1])
        run!(p, :hh_review_model, "pinhole")
        @test occursin("no camera model", p.shown["status"])

        none = ReviewSession(report(PIVResult[]))
        p = Presenter(none.wf; review = none)
        @test !p.shown["hasResults"] && occursin("keep_disparity_maps", p.shown["reviewSummary"])
    end

    @testset "Results" begin
        r = flow(1.0)
        mktempdir() do dir
            path = joinpath(dir, "r.jld2")
            save_results(path, [r, r])
            for (source, kwargs) in ((r, (;)), ([r, r], (;)), (path, (; lazy = true)), (ResultExplorer(r), (;)))
                rv = ReviewSession(source; kwargs...)
                p = Presenter(rv.wf; review = rv)
                @test p.shown["review"] == "results" && p.shown["hasResults"] && p.shown["reviewSummary"] == ""
                @test p.shown["title"] == "Hammerhead | results"
            end
        end
        @test_throws ArgumentError ReviewSession(PIVResult[])
    end

    @testset "Server" begin
        rv = ReviewSession(cr1)
        server = serve_session(rv)
        @test workflow(server) === rv.wf
        @test server.presenter.shown["review"] == "calibration"
        close(server)
        @test server.presenter.view === nothing              # `cr1` still notifies the presenter
        set_plane!(cr1, 1)
        @test cr1.plane[] == 1
        withenv("HAMMERHEAD_PAGE" => mktempdir()) do         # a folder without a page
            @test_throws ArgumentError browser_review(cr1; browser = false)
        end
        review = @test_logs min_level = Base.CoreLogging.Error HammerheadGUI.Sessions._review_workload()
        @test review.wf.calibration.reviews[1][].camera[] isa PinholeCamera
    end
end
