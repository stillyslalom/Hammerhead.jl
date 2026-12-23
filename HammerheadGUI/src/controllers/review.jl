# Review sessions: a calibration fit, a self-calibration report, or results that
# a script already has, shown in the web window's viewers without a recording. The
# session is a workflow that holds only what is reviewed, so the viewers, their
# layers, and the commands are those of the full window.

"""
    ReviewSession(cr::CalibrationReview; length_unit = "mm")
    ReviewSession(cr1::CalibrationReview, cr2::CalibrationReview; length_unit = "mm")
    ReviewSession(report::SelfCalibrationReport)
    ReviewSession(ex::ResultExplorer)
    ReviewSession(results; kwargs...)

What a review page shows. `kind` is `:calibration`, `:selfcal`, or `:results`, and
`wf` is the workflow whose viewers show the content. The reviewed object is not
copied: a plate or a camera model selected on the page is selected in `cr` too, and
a change that a script makes appears on the page. `length_unit` labels the plates'
z positions. The last form is for whatever a [`ResultExplorer`](@ref) takes: a result,
a sequence of them, or the path of a results file with `lazy`.
"""
struct ReviewSession
    kind::Symbol
    wf::AbstractWorkflow
    report::Union{Nothing,SelfCalibrationReport}
end

function ReviewSession(cr::CalibrationReview, others::CalibrationReview...; length_unit::AbstractString = "mm")
    length(others) <= 1 || throw(ArgumentError("a calibration review shows one or two cameras"))
    wf = StereoWorkflow()
    cal = wf.calibration
    cal.length_unit[] = String(length_unit)
    for (k, r) in enumerate((cr, others...))
        cal.plates[k][] = Any[(; image, z) for (image, z) in zip(r.images, r.zs)]
        cal.reviews[k][] = r
    end
    free_viewer!(wf)
    set_viewer!(wf; image = :plate, vectors = :none, particles = false)
    return ReviewSession(:calibration, wf, nothing)
end

ReviewSession(report::SelfCalibrationReport) =
    ReviewSession(:selfcal, _results_session(isempty(report.disparity_maps) ? nothing :
                                             ResultExplorer(report.disparity_maps)), report)
ReviewSession(ex::ResultExplorer) = ReviewSession(:results, _results_session(ex), nothing)
ReviewSession(results; kwargs...) = ReviewSession(ResultExplorer(results; kwargs...))

function _results_session(ex::Union{Nothing,ResultExplorer})
    wf = PlanarWorkflow()
    wf.explorer[] = ex
    free_viewer!(wf)
    set_viewer!(wf; pane = :results, vectors = :none, particles = false)
    return wf
end

Base.show(io::IO, rv::ReviewSession) = print(io, "ReviewSession(:", rv.kind, ")")

# The shown camera's calibration review, or `nothing` in a review of something else.
_shown_review(rv::ReviewSession) =
    rv.kind === :calibration ? rv.wf.calibration.reviews[rv.wf.camera[]][] : nothing

"""
    review_model(rv::ReviewSession) -> Union{Nothing,Symbol}

The camera model of the shown camera's calibration review, or `nothing` in a review
of something else.
"""
function review_model(rv::ReviewSession)
    cr = _shown_review(rv)
    return cr === nothing ? nothing : cr.model[]
end

"""
    set_review_model!(rv::ReviewSession, model::Symbol)

Fit every reviewed camera with `model` (`:soloff` or `:pinhole`). The dots are not
detected again. A fit that fails leaves its review without a camera and with the
reason in `fit_message`.
"""
function set_review_model!(rv::ReviewSession, model::Symbol)
    rv.kind === :calibration || throw(ArgumentError("this review has no camera model"))
    model in CALIBRATION_MODELS ||
        throw(ArgumentError("the camera model must be one of $(join(CALIBRATION_MODELS, ", ")), got $model"))
    for r in rv.wf.calibration.reviews
        cr = r[]
        cr === nothing || cr.model[] === model || (cr.model[] = model)
    end
    return rv
end

"""
    review_summary(rv::ReviewSession) -> String

The text beside the viewer: the shown camera's fit ([`fit_summary`](@ref)) or the
self-calibration report ([`selfcal_summary`](@ref)). It is empty for results.
"""
function review_summary(rv::ReviewSession)
    cr = _shown_review(rv)
    cr === nothing || return fit_summary(cr)
    return rv.report === nothing ? "" : selfcal_summary(rv.report)
end

"""
    review_arrow_scale(rv::ReviewSession) -> Union{Nothing,Float64}

The factor from displacements to drawn arrow lengths that every pass of a
self-calibration shares, so that a smaller disparity has shorter arrows. `nothing`
in other reviews, where each result has its own.
"""
review_arrow_scale(rv::ReviewSession) =
    rv.report === nothing || isempty(rv.report.disparity_maps) ? nothing :
    auto_lengthscale(first(rv.report.disparity_maps))

"""
    review_title(rv::ReviewSession) -> Union{Nothing,String}

The title of the results viewer in a self-calibration review, or `nothing` where the
workflow's title fits.
"""
function review_title(rv::ReviewSession)
    scale = review_arrow_scale(rv)
    scale === nothing && return nothing
    ex = rv.wf.explorer[]
    return "disparity camera 1 → 2, pass $(ex.frame[]) of $(length(rv.report.passes))" *
           " · arrows ×$(number_text(round(scale; sigdigits = 2)))"
end
