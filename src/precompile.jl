# The precompile workload: the first run of the common planar analyses, which
# otherwise compiles for many seconds. It loads small TIFF files as cameras write
# them, and it writes nothing outside a temporary folder. It covers Float64 images, the
# default of `load_image`: Float32 would add a quarter to the package's compile time.

function _precompile_workload(dir::AbstractString)
    rng = Random.Xoshiro(1)
    flow = SyntheticData.linear_flow(1.0, 1.5, 0.0, 0.0, 0.0, 0.0, 0.0)
    a, b = SyntheticData.generate_synthetic_piv_pair(flow, (160, 160), 1.0; particle_density = 0.05, rng)
    top = max(maximum(a), maximum(b))
    function save(name, T, img)
        path = joinpath(dir, name)
        FileIO.save(path, Gray{T}.(clamp.(img ./ top, 0, 1)))
        return path
    end
    load_image(save("a8.tif", N0f8, a))
    pair = (save("a.tif", N0f16, a), save("b.tif", N0f16, b))
    imgA, imgB = load_image(pair[1]), load_image(pair[2])
    mask = falses(size(a)); mask[1:8, :] .= true

    medium, high = effort_schedule(:medium), effort_schedule(:high)
    run_piv(imgA, imgB, medium)
    run_piv(imgA, imgB, medium; mask)
    run_piv(imgA, imgB, high)                                  # uncertainty, padding, iteration
    run_piv(imgA, imgB; effort = :medium)

    output = joinpath(dir, "results.jld2")
    apply_recipe(PIVRecipe(medium), [pair, pair]; output, progress = false)
    load_results(output)
    load_recipe(output)
    run_piv_sequence([pair]; effort = :medium, progress = false)
    run_piv_ensemble([pair, pair], medium; progress = false)
    run_ptv(imgA, imgB)
    return
end

# A failure costs only compilation time, so it must not stop the installation, as an
# error during precompilation would. `test_precompile.jl` runs the workload.
@setup_workload begin
    @compile_workload begin
        try
            mktempdir(_precompile_workload)
        catch err
            @warn "Hammerhead's precompile workload failed, so the first analysis compiles" exception = err
        end
    end
end
