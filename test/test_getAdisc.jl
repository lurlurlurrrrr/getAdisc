using GetAdisc
using Telum
using Test

function _inputs(q, n::Int; op=:I)
    a = getproperty(q, op)
    return ntuple(_ -> a, n)
end

function _assert_matches_sparse_reference(as)
    got = getAdisc(as)
    ref = getAdisc_sparse_reference(as)
    @test keys(got) == keys(ref)
    for key in keys(ref)
        @test got[key] ≈ ref[key] atol=1e-10 rtol=1e-10
    end
end

@testset "getAdisc matches sparse reference for N=2:4 U1 spin" begin
    q = getLocalSpace(SpinOptions(:U1, 1))
    for n in 2:4
        _assert_matches_sparse_reference(_inputs(q, n; op=:Sp))
    end
end

@testset "getAdisc matches sparse reference for N=2:4 SU2 spin" begin
    q = getLocalSpace(SpinOptions(:SU2, 1))
    for n in 2:4
        _assert_matches_sparse_reference(_inputs(q, n; op=:S))
    end
end

@testset "getAdisc accepts incoming operator legs" begin
    q = getLocalSpace(SpinOptions(:SU2, 1))
    a0 = q.S
    inds = (a0.inds[1], a0.inds[2], TLIndex("op_in", '+'))
    a = TLArray(symm(a0), copy(a0.qlabels), copy(a0.wmatdata), copy(a0.wmatinfo),
                deepcopy(a0.RMTs), inds, deepcopy(a0.spaces))
    _assert_matches_sparse_reference((a, a))
end

@testset "getAdisc validation" begin
    q = getLocalSpace(SpinOptions(:U1, 1))
    @test_throws ArgumentError getAdisc((q.I,))
    @test_throws ArgumentError getAdisc((q.I, q.I))
end
