# The viewers' content as layers (`ViewerLayers`), without a renderer.

@testset "Viewer layers" begin
    blob_pair() = particle_like_pair()
    # a small deterministic pair with one bright pixel per frame
    function particle_like_pair()
        a = fill(0.1f0, 64, 96); a[20, 30] = 0.9f0
        b = fill(0.1f0, 64, 96); b[22, 33] = 0.8f0
        return a, b
    end

    @testset "Picture tiles" begin
        img = zeros(Float32, 1100, 700)
        img[1001, 699] = 2.0f0                           # one bright pixel
        img[3, 5] = -1.0f0
        p = Controllers.ImagePyramid(7, img)
        @test p.count == 3 && p.limits == (-1.0f0, 2.0f0)
        t = image_tile(p, 0, 1, 1)                       # rows 513:1024, columns 513:700
        @test (t.rows, t.cols) == (512, 188) && length(t.cells) == 512 * 188
        cells = reshape(t.cells, t.rows, t.cols)
        @test cells[1001-512, 699-512] == 1 && count(>(0.5), cells) == 1
        @test image_tile(p, 0, 0, 0).cells[(5-1)*512+3] == 0
        # the bright pixel stays at full value in every reduced level
        for level in 1:2
            f = 2^level
            row, col = cld(1001, f), cld(699, f)
            t = image_tile(p, level, (row - 1) ÷ 512, (col - 1) ÷ 512)
            @test reshape(t.cells, t.rows, t.cols)[mod1(row, 512), mod1(col, 512)] == 1
        end
        top = image_tile(p, 2, 0, 0)
        @test (top.rows, top.cols) == (275, 175)
        @test_throws ArgumentError image_tile(p, 3, 0, 0)
        @test_throws ArgumentError image_tile(p, 0, 3, 0)
        @test_throws ArgumentError image_tile(p, 0, -1, 0)
        # raw counts beyond the Float16 range are scaled, and a flat picture is valid
        counts = Controllers.ImagePyramid(1, Float64[0 200_000; 100_000 NaN])
        @test image_tile(counts, 0, 0, 0).cells == Float16[0, 0.5, 1, 0]
        @test all(==(0), image_tile(Controllers.ImagePyramid(1, ones(4, 4)), 0, 0, 0).cells)
    end

    @testset "Revisions" begin
        a, b = blob_pair()
        wf = PlanarWorkflow(files = Any[a, b])
        free_viewer!(wf)
        l = ViewerLayers(wf)
        @test isempty(update_layers!(l))
        image = viewer_layer(l, :image)
        @test (image.rows, image.cols) == (64, 96) && image.space === :camera
        @test image_pyramid(l, image.id).image == a
        # frame B is another picture; frame A keeps its id
        switch_frame!(wf, :b)
        @test :image in update_layers!(l)
        id_b = viewer_layer(l, :image).id
        switch_frame!(wf, :a)
        update_layers!(l)
        @test id_b != image.id && viewer_layer(l, :image).id == image.id
        # an edit changes only the layers it touches
        set_viewer!(wf; tool = :mask)
        @test update_layers!(l) == [:overlay]
        canvas_click!(wf, 10.0, 10.0)
        @test update_layers!(l) == [:overlay]
        o = viewer_layer(l, :overlay)
        @test o.band === :line && o.band_point == [10.0, 10.0] && length(o.points) == 1
        canvas_click!(wf, 40.0, 10.0); canvas_click!(wf, 40.0, 40.0); canvas_alt_click!(wf)
        @test Set(update_layers!(l)) == Set([:shade, :overlay])
        s = viewer_layer(l, :shade)
        @test (s.rows, s.cols) == (64, 96) && sum(s.cells) == count(wf.mask[]) > 0
        o = viewer_layer(l, :overlay)
        @test o.band === :none && length(o.segments) == 6 && length(o.segment_colors) == 3
        @test layer_revision(l, :vectors) == 1
    end

    @testset "Tools" begin
        a, b = blob_pair()
        wf = PlanarWorkflow(files = Any[a, b])
        free_viewer!(wf)
        l = ViewerLayers(wf)
        overlay() = (update_layers!(l); viewer_layer(l, :overlay))
        set_viewer!(wf; tool = :roi)
        canvas_click!(wf, 5.0, 6.0)
        @test overlay().band === :box
        canvas_click!(wf, 50.0, 40.0)
        o = overlay()
        @test o.segments[1] == (4.5f0, 5.5f0) && all(==(1), o.dashed) && length(o.dashed) == 4
        set_viewer!(wf; tool = :scale)
        canvas_click!(wf, 10.0, 10.0); canvas_click!(wf, 40.0, 50.0)
        @test overlay().labels == ["50.0 px"]
        set_viewer!(wf; tool = :none, windows = true)
        o = overlay()
        sizes = unique(p.window_size[1] for p in wf.passes.passes[])
        @test o.labels == ["$w px" for w in sizes]
        set_viewer!(wf; windows = false)
        wf.passes.mode[] = :ptv                          # the detection preview
        o = overlay()
        @test length(o.points) == length(viewer_particles(wf)) >= 0
        @test all(<(0), o.point_sizes)                   # diameters in picture units
    end

    @testset "Results" begin
        l = ViewerLayers(PlanarWorkflow())
        @test viewer_layer(l, :results).kind === :none && viewer_layer(l, :image).id == 0
        @test isempty(viewer_layer(l, :result_vectors).x) && isempty(viewer_layer(l, :profile).s)
        a, b = generate_synthetic_piv_pair(linear_flow(1.0, 2.0, 0.01, 0.0, 0.0, 0.0, 0.0), (128, 128), 1.0;
                                           particle_density = 0.05)[1:2]
        r = run_piv(a, b, PIVParameters(window_size = 32))
        wf = PlanarWorkflow()
        wf.explorer[] = ResultExplorer(r)
        l = ViewerLayers(wf)
        f = viewer_layer(l, :results)
        ny, nx = size(r.u)
        @test f.kind === :grid && (f.rows, f.cols) == (ny, nx) && !f.up
        @test (f.x0, f.dx) == (r.x[1], r.x[2] - r.x[1])
        @test reshape(f.cells, ny, nx)[2, 3] ≈ hypot(r.u[2, 3], r.v[2, 3])
        v = viewer_layer(l, :result_vectors)
        @test length(v.x) == length(r.u) && v.valid == (0x00, 0x00, 0x00, 0xff)
        ex = wf.explorer[]
        set_tool!(ex, :profile)
        click!(ex, r.x[1], r.y[1])
        @test Set(update_layers!(l)) == Set([:result_overlay, :profile])
        o = viewer_layer(l, :result_overlay)
        @test o.band === :line && length(o.grips) == 1
        click!(ex, r.x[end], r.y[end])
        update_layers!(l)
        p = viewer_layer(l, :profile)
        @test length(p.s) == 100 && p.s[end] ≈ hypot(r.x[end] - r.x[1], r.y[end] - r.y[1])
        @test startswith(results_readout(ex, r.x[1], r.y[1]), "x ")
        @test occursin("|displacement| (px) 2", results_readout(ex, r.x[1], r.y[1]))
        # an empty cell carries the marker value
        r.u[1, 1] = NaN
        wf.explorer[] = ResultExplorer(r)
        update_layers!(l)
        @test viewer_layer(l, :results).cells[1] == EMPTY_VALUE
    end

    @testset "Scattered results" begin
        parts = Particles([10.0, 20.0, 30.0], [10.0, 20.0, 30.0], ones(3), fill(3.0, 3))
        ptv = PTVResult([10.0, 20.0, 30.0], [10.0, 20.0, 30.0], ones(3), fill(0.5, 3), fill(0.1, 3),
                        falses(3), [1, 2, 3], [1, 2, 3], parts, parts, PTVParameters())
        wf = PlanarWorkflow()
        wf.explorer[] = ResultExplorer(ptv)
        l = ViewerLayers(wf)
        f = viewer_layer(l, :results)
        @test f.kind === :points && f.points[2] == (20.0f0, 20.0f0) && length(f.values) == 3
        # a gap in a trajectory breaks its line
        tr = TrackingResult([Trajectory{Float64}(1, [10.0, 11.0, 12.0, 14.0, 15.0], fill(10.0, 5), [1, 2, 3, 5, 6])],
                            6, PTVParameters())
        wf.explorer[] = ResultExplorer(tr)
        update_layers!(l)
        f = viewer_layer(l, :results)
        @test f.kind === :tracks && length(f.tracks) == 6 && length(f.values) == 3
    end

    @testset "A free viewer ignores the step" begin
        wf = PlanarWorkflow()
        free_viewer!(wf)
        shown = wf.viewer[]
        @test shown === ViewerState(vectors = :test, particles = true)
        foreach(step -> (set_step!(wf, step); @test wf.viewer[] === shown), WORKFLOW_STEPS)
        set_prepare_page!(wf, :mask)
        @test wf.viewer[] === shown
        @test free_viewer!(StereoWorkflow()).viewer[].image === :dewarped
        # a change of recording type keeps the window's rule
        p = Presenter(wf)
        with_presenter(() -> Presenters.hh_set_modality("stereo"), p)
        @test p.wf isa StereoWorkflow && !p.wf.viewer_follows_steps[]
    end

    @testset "Readout" begin
        a, b = blob_pair()
        l = ViewerLayers(PlanarWorkflow(files = Any[a, b]))
        @test viewer_readout(l, 30.2, 20.4) == "x 30.2, y 20.4 px   intensity 0.9"
        @test viewer_readout(l, 200.0, 20.0) == "" == viewer_readout(l, NaN, 1.0)
    end
end
