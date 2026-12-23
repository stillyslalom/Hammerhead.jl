# What the viewers show (`wf.viewer`), independent of the open step.

@testset "Viewer state" begin
    @testset "Step mapping (planar)" begin
        wf = PlanarWorkflow()
        @test wf.viewer[] === ViewerState()
        expected = Dict(:images => ViewerState(),
                        :prepare => ViewerState(tool = :probe, image = :processed),
                        :passes => ViewerState(tool = :pass_probe, vectors = :test, windows = true,
                                               particles = true),
                        :run => ViewerState(vectors = :run), :results => ViewerState(pane = :results))
        wf.prepare.show_processed[] = true
        for (step, state) in expected
            set_step!(wf, step)
            @test wf.viewer[] === state
        end
        set_step!(wf, :prepare)
        wf.prepare.show_processed[] = false
        @test wf.viewer[] === ViewerState(tool = :probe)
        for (page, image) in ((:mask, :frame), (:roi, :frame), (:scale, :ruler))
            set_prepare_page!(wf, page)
            @test wf.viewer[] === ViewerState(; tool = page, image)
        end
    end

    @testset "Step mapping (stereo)" begin
        wf = StereoWorkflow()
        set_step!(wf, :calibration)
        @test wf.viewer[] === ViewerState(image = :plate)
        set_calibration_page!(wf.calibration, :selfcal)
        @test wf.viewer[] === ViewerState(image = :dewarped, vectors = :disparity)
        set_step!(wf, :prepare)
        @test wf.viewer[].tool === :probe
        set_prepare_page!(wf, :scale)                    # no measuring tool in stereo
        @test wf.viewer[] === ViewerState(image = :dewarped)
        set_step!(wf, :results)
        @test wf.viewer[] === ViewerState(pane = :results, image = :dewarped)
    end

    @testset "set_viewer!" begin
        wf = PlanarWorkflow()
        seen = ViewerState[]
        on(v -> push!(seen, v), wf.viewer)
        set_viewer!(wf; tool = :mask, vectors = :run, windows = true)
        @test only(seen) === ViewerState(tool = :mask, vectors = :run, windows = true)
        set_viewer!(wf; tool = :mask)                    # unchanged: no update
        @test length(seen) == 1
        # an unknown choice changes nothing, including the other fields
        @test_throws ArgumentError set_viewer!(wf; tool = :lasso, windows = false)
        @test_throws ArgumentError set_viewer!(wf; image = :plate)
        @test_throws ArgumentError set_viewer!(wf; vectors = :disparity)
        @test_throws ArgumentError set_viewer!(wf; pane = :plot)
        @test wf.viewer[].windows && length(seen) == 1
        swf = StereoWorkflow()
        @test_throws ArgumentError set_viewer!(swf; tool = :roi)
        @test_throws ArgumentError set_viewer!(swf; image = :ruler)
    end

    @testset "Tools, layers, and the pair bar do not need a step" begin
        wf = PlanarWorkflow()
        add_files!(wf.frames, [imgA, imgB, imgB, imgA])
        @test wf.step[] === :images
        @test !canvas_click!(wf, 40.0, 40.0)             # no tool

        set_viewer!(wf; tool = :mask)
        for (x, y) in ((10, 10), (60, 10), (60, 60))
            @test canvas_click!(wf, x, y)
        end
        @test canvas_key!(wf, :backspace)
        @test length(wf.prepare.mask[].active[]) == 2
        @test canvas_click!(wf, 60, 60) && canvas_alt_click!(wf)
        @test wf.mask[] !== nothing && any(wf.mask[])
        # leaving the tool drops an unfinished polygon
        canvas_click!(wf, 80, 80)
        set_viewer!(wf; tool = :roi)
        @test isempty(wf.prepare.mask[].active[])
        @test canvas_click!(wf, 20, 30) && canvas_click!(wf, 100, 90)
        @test wf.roi[] !== nothing
        set_viewer!(wf; tool = :probe)
        @test canvas_click!(wf, 64, 64) && wf.prepare.preview.probe[] !== nothing
        @test canvas_key!(wf, :delete) && wf.prepare.preview.probe[] === nothing
        @test wf.step[] === :images

        # window outlines follow the schedule and the region
        @test isempty(viewer_windows(wf, (128, 128)).sizes)
        set_viewer!(wf; windows = true)
        w = viewer_windows(wf, (128, 128))
        @test w.sizes == unique(p.window_size[1] for p in wf.passes.passes[])
        roi = wf.roi[]
        @test w.center == (sum(extrema(roi.cols)) / 2, sum(extrema(roi.rows)) / 2)
        @test isempty(viewer_windows(wf, nothing).sizes)

        # the test's vectors, over any step
        @test viewer_arrows(wf) === nothing
        wf.test.result[] = r_plain
        set_viewer!(wf; vectors = :test)
        @test viewer_result(wf) === r_plain
        @test viewer_arrows(wf).scale == auto_lengthscale(r_plain)
        wf.test.show_vectors[] = false
        @test viewer_result(wf) === nothing && viewer_arrows(wf) === nothing

        # the pictures, with their fallbacks
        @test viewer_image(wf).image === shown_image(wf.frames)
        set_viewer!(wf; image = :ruler)                  # none loaded
        @test viewer_image(wf).image === shown_image(wf.frames)
        set_viewer!(wf; image = :processed)
        @test viewer_image(wf).image === wf.prepare.preview.processed[]

        # the pair bar acts on the active viewer
        wf.explorer[] = ResultExplorer([r_unc, r_plain, r_unc])
        @test pair_position(wf) == (1, 2)
        set_viewer!(wf; pane = :results)
        @test pair_position(wf) == (1, 3)
        step_pair!(wf, 1)
        @test wf.explorer[].frame[] == 2 && wf.frames.pair[] == 1
    end

    @testset "Detection preview" begin
        wf = PlanarWorkflow()
        add_files!(wf.frames, [imgA, imgB])
        set_mode!(wf.passes, :ptv)
        @test viewer_particles(wf) === nothing && wf.particles.detected[] === nothing
        set_viewer!(wf; particles = true)
        @test length(viewer_particles(wf)) > 10
        set_mode!(wf.passes, :sequence)
        @test viewer_particles(wf) === nothing
    end
end
