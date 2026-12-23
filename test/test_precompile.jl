# A failure of the precompile workload only warns when the package is installed.
@testset "Precompile workload" begin
    @test_logs min_level = Base.CoreLogging.Warn mktempdir(Hammerhead._precompile_workload)
end
