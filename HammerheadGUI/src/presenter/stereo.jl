# The presenter's stereo part: the two cameras' frame lists, the Calibration
# step's fields and plate lists, and the dt-only scale.

function _connect_window!(p::Presenter, wf::StereoWorkflow, mark)
    for fs in (wf.frames1, wf.frames2)
        for obs in (fs.files, fs.pair_mode, fs.pair, fs.shown, fs.loading, fs.loaded, fs.load_error,
                    fs.pattern_dir, fs.pattern, fs.pattern_matches, fs.pattern_error)
            on(mark, obs)
        end
    end
    on(mark, wf.camera)
    on(mark, wf.dewarped)
    cal = wf.calibration
    for f in fieldnames(StereoCalibration)
        v = getfield(cal, f)
        v isa Observable && on(mark, v)
        v isa Tuple && foreach(o -> o isa Observable && on(mark, o), v)
    end
    # a review's plane selection and refits
    function watch_review(cr)
        cr === nothing && return
        on(mark, cr.plane)
        on(mark, cr.camera)
        return
    end
    for k in 1:2
        on(watch_review, cal.reviews[k])
        watch_review(cal.reviews[k][])
    end
    return
end

_window_kind(::StereoWorkflow) = "stereo PIV"
_no_mask_editor(::StereoWorkflow) = "build the dewarp grid (Calibration step) to draw a mask"
# No Region page; its keys stay empty for the shared page set.
function _refresh_region!(p::Presenter, wf::StereoWorkflow)
    for k in ("roiRowFirst", "roiRowLast", "roiColFirst", "roiColLast", "roiSummary", "roiError")
        _set!(p, k, "")
    end
    _set!(p, "hasRoi", false)
    return
end

function _scale_summary(wf::StereoWorkflow)
    sc = wf.scale[]
    unit = wf.calibration.length_unit[]
    sc === nothing && return "no time scale: velocities stay in $unit per frame"
    tu = sc.time_unit == "frame" && sc.dt != 1 ? "frames" : sc.time_unit
    return "$(number_text(sc.dt)) $tu between exposures · lengths in $(sc.length_unit)"
end

function _refresh_frames!(p::Presenter, wf::StereoWorkflow)
    problem = frames_problem(wf)
    _set!(p, "framesSummary", frames_summary(wf))
    _set!(p, "framesProblem", problem === nothing ? "" : problem)
    _set!(p, "pairMode", String(wf.frames1.pair_mode[]))
    _set!(p, "shown", String(wf.frames1.shown[]))
    _set!(p, "camera", wf.camera[])
    for k in 1:2
        fs = camera_frames(wf, k)
        problem = frames_problem(fs)
        _set!(p, "camera$(k)Frames", length(fs.files[]))
        _set!(p, "camera$(k)Summary", frames_summary(fs))
        _set!(p, "camera$(k)Problem", problem === nothing ? "" : problem)
        _refresh_pattern!(p, k, fs)
    end
    return
end

_plate_name(image) = image isa AbstractString ? basename(image) : "$(size(image, 2))×$(size(image, 1)) array"

# Per-plate fit summaries of camera `k`, when its review matches the plates.
function _plate_infos(p::Presenter, wf::StereoWorkflow, k::Int)
    cal = wf.calibration
    cr = cal.reviews[k][]
    n = length(cal.plates[k][])
    (cr === nothing || nplanes(cr) != n || fit_stale(cal)) && return fill("", n)
    key = (cr, cr.camera[])
    cached = get(p.plate_infos, k, nothing)
    cached !== nothing && cached[1] === key[1] && cached[2] === key[2] && return cached[3]
    infos = map(1:n) do i
        g = cr.grids[i]
        pe = plane_errors(cr, i)
        s = "$(length(g.pixels)) dots"
        if pe !== nothing && !isempty(pe.errors)
            rms = sqrt(sum(abs2, pe.errors) / length(pe.errors))
            r2(x) = Controllers.display_number(round(x; sigdigits = 2))
            s *= " · rms $(r2(rms)) · max $(r2(maximum(pe.errors))) px"
        end
        s
    end
    p.plate_infos[k] = (key..., infos)
    return infos
end

_plates_model(k::Integer) = k == 1 ? :plates1Model : :plates2Model

function _refresh_plate_rows!(p::Presenter, wf::StereoWorkflow)
    for k in 1:2
        infos = _plate_infos(p, wf, k)
        _sync_rows!(p, _plates_model(k),
                    [PlateRow(i, _plate_name(plate.image), number_text(plate.z), infos[i])
                     for (i, plate) in enumerate(wf.calibration.plates[k][])])
    end
    return
end

function _refresh_window!(p::Presenter, wf::StereoWorkflow)
    cal = wf.calibration
    _refresh_plate_rows!(p, wf)
    k = wf.camera[]
    cr = cal.reviews[k][]
    _set!(p, "calPlane", cr === nothing ? 0 : cr.plane[])
    _set!(p, "calPlates1", length(cal.plates[1][]))
    _set!(p, "calPlates2", length(cal.plates[2][]))
    _set!(p, "calSpacing", cal.spacing[] === nothing ? "" : number_text(cal.spacing[]))
    _set!(p, "calTwoLevel", cal.two_level[])
    _set!(p, "calLevelSeparation", number_text(cal.level_separation[]))
    off = cal.origin_offset[]
    _set!(p, "calOriginOffset", off === nothing ? "" : number_text(off[1]) * ", " * number_text(off[2]))
    _set!(p, "calInvert", cal.invert[])
    _set!(p, "calOrientation", String(cal.orientation[]))
    _set!(p, "calModel", String(cal.model[]))
    _set!(p, "calLengthUnit", cal.length_unit[])
    _set!(p, "calError", cal.error[])
    _set!(p, "calFitting", cal.fitting[])
    _set!(p, "calFitStatus", cal.fit_status[])
    _set!(p, "calFitStale", fit_stale(cal))
    _set!(p, "calCoverage", String(cal.coverage[]))
    gs = cal.grid_spacing[]
    _set!(p, "calGridSpacing", gs isa Symbol ? "auto" : number_text(gs))
    _set!(p, "calGridZ", number_text(cal.grid_z[]))
    _set!(p, "calMargin", number_text(cal.margin[]))
    _set!(p, "calBuilding", cal.building[])
    _set!(p, "calGridStatus", cal.grid_status[])
    _set!(p, "hasDewarpers", cal.dewarpers[] !== nothing)
    _set!(p, "calFitted", Controllers._fitted(cal))
    _set!(p, "calSelfcalPairs", cal.selfcal_pairs[])
    _set!(p, "calKeepMaps", cal.keep_disparity_maps[])
    _set!(p, "calSelfcalRunning", cal.selfcal_running[])
    report = cal.selfcal[] === nothing ? "" : selfcal_summary(cal.selfcal[].report)
    status = cal.selfcal_status[]
    _set!(p, "calSelfcalReport", report)
    _set!(p, "calSelfcalStatus", status == report ? "" : status)
    _set!(p, "hasSelfcal", cal.selfcal[] !== nothing)
    _set!(p, "calSelfcalApplied", cal.selfcal_applied[])
    _set!(p, "calSummary", calibration_summary(cal))
    _set!(p, "calCanBuild", can_build_grid(cal))
    _set!(p, "calibrationPage", String(cal.page[]))
    sc = cal.selfcal[]
    _set!(p, "calSelfcalPasses", sc === nothing ? 0 : length(sc.report.passes))
    _set!(p, "calHasMaps", sc !== nothing && !isempty(sc.report.disparity_maps))
    _set!(p, "calDisparityPass", cal.disparity_pass[])
    # the Prepare step: per-camera preprocessing; the scale's lengths are world units
    _set!(p, "separatePreprocessing", separate_preprocessing(wf))
    _set!(p, "scaleWorldUnit", Controllers._current_scale(wf).length_unit)
    return
end
