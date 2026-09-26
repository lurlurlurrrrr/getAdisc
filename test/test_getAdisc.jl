using Telum
using Test

include(joinpath(@__DIR__, "..", "src", "GetAdisc.jl"))
using .GetAdisc

"""Compare the optimized contraction with the independent full-basis reference."""
function _assert_matches_sparse_reference(as)
    got = getAdisc(as)
    ref = getAdisc_sparse_reference(as)
    @test keys(got) == keys(ref)
    for key in keys(ref)
        @test got[key] ≈ ref[key] atol=1e-10 rtol=1e-10
    end
end

@testset "random SU2 operator data is fusion-valid" begin
    tensors = GetAdisc._random_su2_cycle(3; seed=3, sector_fraction=0.8)
    @test all(a -> length(symm(a)) == 1 && symm(a)[1] == SU{2}, tensors)
    @test all(a -> length(Telum.spaces(a)[1]) >= 5, tensors)
    @test all(a -> all(s -> size(Telum.sector_wmat(a, s, 1)) == (1, 1),
                        Telum.sector_slots(a)), tensors)
    operator_labels = [only(Telum.spaces(a)[3])[1][1][1] for a in tensors]
    @test any(!iszero, operator_labels)
    @test !isnothing(GetAdisc._su2_fusion_path(operator_labels))
    @test all(a -> Telum.inds(a)[3].dir in ('+', '-'), tensors)
end

@testset "random SU2 × SU2 operator data is fusion-valid" begin
    tensors = GetAdisc._random_su2xu2_cycle(3; seed=13, sector_fraction=0.8)
    @test all(a -> Telum.symm(a) == (SU{2}, SU{2}), tensors)
    @test all(a -> all(s -> size(Telum.sector_wmat(a, s, 1)) == (1, 1) &&
                            size(Telum.sector_wmat(a, s, 2)) == (1, 1),
                        Telum.sector_slots(a)), tensors)
    op_labels_1 = [only(a.spaces[3])[1][1][1] for a in tensors]
    op_labels_2 = [only(a.spaces[3])[1][2][1] for a in tensors]
    @test !isnothing(GetAdisc._su2_fusion_path(op_labels_1))
    @test !isnothing(GetAdisc._su2_fusion_path(op_labels_2))
end

@testset "getAdisc matches sparse reference for random SU2 cycles" begin
    for n in 2:4, seed in (0, 3)
        @testset "n = $n, seed = $seed" begin
            _assert_matches_sparse_reference(
                GetAdisc._random_su2_cycle(n; seed, sector_fraction=0.8))
        end
    end
end

@testset "getAdisc matches sparse reference for random SU2 × SU2 cycles" begin
    for n in 2:4, seed in (0, 3)
        @testset "n = $n, seed = $seed" begin
            _assert_matches_sparse_reference(
                GetAdisc._random_su2xu2_cycle(n; seed, sector_fraction=0.8))
        end
    end
end
