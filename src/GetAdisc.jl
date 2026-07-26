module GetAdisc

using LurCGT
using SparseArrayKit
using Telum

export getAdisc, getAdisc_sparse_reference

_next_index(k::Int, n::Int) = k == n ? 1 : k + 1
_prev_index(k::Int, n::Int) = k == 1 ? n : k - 1

function getAdisc(as::AbstractVector{<:Telum.TLArray})
    isempty(as) && throw(ArgumentError("getAdisc requires at least two TLArray inputs"))
    return getAdisc(Tuple(as))
end

function getAdisc(as::NTuple{N, <:Telum.TLArray}) where {N}
    _validate_inputs(as)
    result = Dict{NTuple{N, eltype(first(as).qlabels[1])}, Array{promote_type(map(eltype, as)...), N}}()
    cycles = _sector_cycles(as)
    for sectors in cycles
        key = ntuple(k -> Telum.sector_qlabel(as[k], sectors[k], 2), Val(N))
        block = _sector_cycle_block(as, sectors)
        if haskey(result, key)
            result[key] .+= block
        else
            result[key] = block
        end
    end
    return result
end

function _validate_inputs(as::NTuple{N, <:Telum.TLArray}) where {N}
    N >= 2 || throw(ArgumentError("getAdisc requires N >= 2"))
    ref = first(as)
    for k in 1:N
        a = as[k]
        ndims(a) == 3 || throw(ArgumentError("input $k has rank $(ndims(a)); expected rank 3"))
        Telum.symm(a) == Telum.symm(ref) ||
            throw(ArgumentError("input $k has a different symmetry tuple"))
        Telum.inds(a)[1].dir == '+' ||
            throw(ArgumentError("input $k leg 1 must be incoming"))
        Telum.inds(a)[2].dir == '-' ||
            throw(ArgumentError("input $k leg 2 must be outgoing"))
        length(Telum.spaces(a)[3]) == 1 ||
            throw(ArgumentError("input $k operator leg must have one symmetry-space entry"))
        only(Telum.spaces(a)[3])[2] == 1 ||
            throw(ArgumentError("input $k operator leg RMT dimension must be 1"))
        Telum.spaces(a)[3] == Telum.spaces(ref)[3] ||
            throw(ArgumentError("input $k operator space does not match input 1"))
    end
    for k in 1:N
        kn = _next_index(k, N)
        Telum.spaces(as[k])[2] == Telum.spaces(as[kn])[1] ||
            throw(ArgumentError("space mismatch between input $k leg 2 and input $kn leg 1"))
    end
    for k in 1:N
        a = as[k]
        for sector in Telum.sector_slots(a)
            Telum.is_sector_zero(a, sector) && continue
            size(Telum.sector_rmt(a, sector), 3) == 1 ||
                throw(ArgumentError("input $k sector $sector has non-singleton operator RMT axis"))
        end
    end
    return nothing
end

function _sector_cycles(as::NTuple{N, <:Telum.TLArray}) where {N}
    QT = eltype(first(as).qlabels[1])
    incoming = Vector{Dict{QT, Vector{Int}}}(undef, N)
    for k in 1:N
        by_q = Dict{Any, Vector{Int}}()
        for sector in Telum.sector_slots(as[k])
            Telum.is_sector_zero(as[k], sector) && continue
            qin = Telum.sector_qlabel(as[k], sector, 1)
            push!(get!(by_q, qin, Int[]), sector)
        end
        incoming[k] = by_q
    end

    cycles = Vector{NTuple{N, Int}}()
    partial = Vector{Int}(undef, N)
    for s1 in Telum.sector_slots(as[1])
        Telum.is_sector_zero(as[1], s1) && continue
        partial[1] = s1
        _extend_sector_cycles!(cycles, partial, as, incoming, 2)
    end
    return cycles
end

function _extend_sector_cycles!(cycles, partial, as::NTuple{N, <:Telum.TLArray},
                                incoming, k::Int) where {N}
    if k > N
        qlast = Telum.sector_qlabel(as[N], partial[N], 2)
        qfirst = Telum.sector_qlabel(as[1], partial[1], 1)
        qlast == qfirst && push!(cycles, ntuple(i -> partial[i], Val(N)))
        return cycles
    end

    qprev = Telum.sector_qlabel(as[k - 1], partial[k - 1], 2)
    for sector in get(incoming[k], qprev, Int[])
        partial[k] = sector
        _extend_sector_cycles!(cycles, partial, as, incoming, k + 1)
    end
    return cycles
end

function _sector_cycle_block(as::NTuple{N, <:Telum.TLArray}, sectors::NTuple{N, Int}) where {N}
    cgt = _cycle_cgt_contribution(as, sectors)
    rmts = ntuple(k -> _merged_rmt(Telum.sector_rmt(as[k], sectors[k])), Val(N))
    return _contract_cycle_rmts(rmts, cgt)
end

function _merged_rmt(rmt::AbstractArray{T, RD}) where {T, RD}
    chi = prod(size(rmt)[4:RD]; init=1)
    return reshape(rmt, size(rmt, 1), size(rmt, 2), size(rmt, 3), chi)
end

function _contract_cycle_rmts(rmts::NTuple{N, <:AbstractArray}, cgt::AbstractArray) where {N}
    outdims = ntuple(k -> size(rmts[k], 2), Val(N))
    for k in 1:N
        kn = _next_index(k, N)
        size(rmts[k], 2) == size(rmts[kn], 1) ||
            throw(DimensionMismatch("RMT dimensions do not match on cyclic bond $k"))
    end
    size(cgt) == ntuple(k -> size(rmts[k], 4), Val(N)) ||
        throw(DimensionMismatch("CGT contribution dimensions do not match RMT outer multiplicities"))

    T = promote_type(map(eltype, rmts)...)
    out = zeros(T, outdims)
    for x in CartesianIndices(out)
        acc = zero(T)
        for m in CartesianIndices(cgt)
            v = convert(T, cgt[m])
            for k in 1:N
                prev = _prev_index(k, N)
                v *= rmts[k][x[prev], x[k], 1, m[k]]
            end
            acc += v
        end
        out[x] = acc
    end
    return out
end

function _cycle_cgt_contribution(as::NTuple{N, <:Telum.TLArray}, sectors::NTuple{N, Int}) where {N}
    syms = Telum.symm(first(as))
    isempty(syms) && return ones(Float64, ntuple(_ -> 1, Val(N)))

    result = nothing
    for n in eachindex(syms)
        blocks = ntuple(k -> _sector_cgt_wmat(as[k], sectors[k], n), Val(N))
        contrib = _circular_cgt_sum(blocks)
        result = result === nothing ? contrib : _legwise_kron(result, contrib)
    end
    return result
end

function _sector_cgt_wmat(q::Telum.TLArray, sector::Int, n::Int)
    S = Telum.symm(q)[n]
    QD = ndims(q)
    qlabels, cgp, legdir = Telum._sector_cgt_metadata(q, sector, n)
    wmat = Telum.sector_wmat(q, sector, n)
    m = size(wmat, 2)
    if LurCGT.isabelian(S)
        m == 1 || throw(DimensionMismatch("Abelian symmetry $n has nontrivial w-matrix width"))
        return reshape(Float64.(wmat), ones(Int, QD)..., m)
    end

    nin, _ = legdir
    insp = Tuple(qlabels[i] for i in 1:nin)
    outsp = Tuple(qlabels[i] for i in (nin + 1):QD)
    insp_reduced, _ = LurCGT.remove_zeros(S, insp)
    outsp_reduced, _ = LurCGT.remove_zeros(S, outsp)
    cgtom = LurCGT.get_CGTom(S, insp_reduced, outsp_reduced)
    cgtom.totalOM == size(wmat, 1) ||
        throw(DimensionMismatch("outer multiplicity mismatch for symmetry $n"))

    basis = LurCGT.get_canonical_basis(S, insp, outsp, cgtom)
    cgt_shape = size(Array(basis[1]))
    cgt_arr = zeros(Float64, cgt_shape..., cgtom.totalOM)
    selectors = ntuple(_ -> (:), Val(QD))
    for i in 1:cgtom.totalOM
        cgt_arr[selectors..., i] .= Array(basis[i])
    end
    flat = reshape(cgt_arr, :, cgtom.totalOM) * wmat
    canon = reshape(flat, cgt_shape..., m)
    return permutedims(canon, (cgp..., QD + 1))
end

function _circular_cgt_sum(blocks::NTuple{N, <:AbstractArray}) where {N}
    bond_dims = ntuple(k -> size(blocks[k], 2), Val(N))
    op_dims = ntuple(k -> size(blocks[k], 3), Val(N))
    mdims = ntuple(k -> size(blocks[k], 4), Val(N))
    for k in 1:N
        kn = _next_index(k, N)
        size(blocks[k], 2) == size(blocks[kn], 1) ||
            throw(DimensionMismatch("CGT irrep dimensions do not match on cyclic bond $k"))
    end

    out = zeros(Float64, mdims)
    for m in CartesianIndices(out)
        acc = 0.0
        for alpha in CartesianIndices(bond_dims)
            for beta in CartesianIndices(op_dims)
                v = 1.0
                for k in 1:N
                    prev = _prev_index(k, N)
                    v *= blocks[k][alpha[prev], alpha[k], beta[k], m[k]]
                end
                acc += v
            end
        end
        out[m] = acc
    end
    return out
end

function _legwise_kron(A::AbstractArray, B::AbstractArray)
    N = ndims(A)
    ndims(B) == N || throw(DimensionMismatch("legwise kron rank mismatch"))
    da = ntuple(k -> size(A, k), Val(N))
    db = ntuple(k -> size(B, k), Val(N))
    ashape = Tuple(Iterators.flatten((da[k], 1) for k in 1:N))
    bshape = Tuple(Iterators.flatten((1, db[k]) for k in 1:N))
    outer = reshape(A, ashape) .* reshape(B, bshape)
    return reshape(outer, ntuple(k -> da[k] * db[k], Val(N)))
end

function _irrep_dim(syms, qlabel)
    return prod(1:length(syms); init=1) do n
        LurCGT.isabelian(syms[n]) ? 1 :
            LurCGT.dimension(LurCGT.getNsave_irep(syms[n], BigInt, qlabel[n]))
    end
end

function _space_offsets(syms, splist)
    QT = typeof(first(splist)[1])
    offsets = Dict{QT, UnitRange{Int}}()
    irrep_dims = Dict{QT, Int}()
    rmt_dims = Dict{QT, Int}()
    pos = 1
    for (qlabel, rdim) in sort(collect(splist); by=first)
        idim = _irrep_dim(syms, qlabel)
        len = idim * rdim
        offsets[qlabel] = pos:(pos + len - 1)
        irrep_dims[qlabel] = idim
        rmt_dims[qlabel] = rdim
        pos += len
    end
    return offsets, irrep_dims, rmt_dims, pos - 1
end

function _to_sparse_array(q::Telum.TLArray{T, QD, NS, RD}, ::Type{FT}) where {T, QD, NS, RD, FT}
    syms = Telum.symm(q)
    leg_info = [_space_offsets(syms, Telum.spaces(q)[l]) for l in 1:QD]
    leg_offsets = [info[1] for info in leg_info]
    leg_total = [info[4] for info in leg_info]
    result = SparseArray(zeros(FT, leg_total...))

    for sector in Telum.sector_slots(q)
        Telum.is_sector_zero(q, sector) && continue
        cgt = _full_sector_cgt_block(q, sector, FT)
        rmt = reshape(Array(Telum.sector_rmt(q, sector)), size(Telum.sector_rmt(q, sector))[1:QD]..., size(cgt, QD + 1))
        block = zeros(FT, ntuple(l -> size(cgt, l) * size(rmt, l), Val(QD)))
        selectors = ntuple(_ -> (:), Val(QD))
        for m in 1:size(cgt, QD + 1)
            block .+= _legwise_kron(cgt[selectors..., m], rmt[selectors..., m])
        end
        ranges = ntuple(l -> leg_offsets[l][Telum.sector_qlabel(q, sector, l)], Val(QD))
        result[ranges...] .+= block
    end
    return result
end

function _full_sector_cgt_block(q::Telum.TLArray, sector::Int, ::Type{FT}) where {FT}
    syms = Telum.symm(q)
    QD = ndims(q)
    isempty(syms) && return ones(FT, ntuple(_ -> 1, Val(QD))..., 1)
    block = FT.(_sector_cgt_wmat(q, sector, 1))
    for n in 2:length(syms)
        block = _leg_kron(block, FT.(_sector_cgt_wmat(q, sector, n)), QD)
    end
    return block
end

function _leg_kron(A::AbstractArray, B::AbstractArray, QD::Int)
    da = ntuple(l -> size(A, l), QD)
    db = ntuple(l -> size(B, l), QD)
    ma, mb = size(A, QD + 1), size(B, QD + 1)
    ar = reshape(A, da..., ones(Int, QD)..., ma, 1)
    br = reshape(B, ones(Int, QD)..., db..., 1, mb)
    perm = Tuple(vcat([[l, QD + l] for l in 1:QD]..., 2QD + 1, 2QD + 2))
    return reshape(permutedims(ar .* br, perm), ntuple(l -> da[l] * db[l], QD)..., ma * mb)
end

function getAdisc_sparse_reference(as::AbstractVector{<:Telum.TLArray})
    isempty(as) && throw(ArgumentError("getAdisc_sparse_reference requires at least two TLArray inputs"))
    return getAdisc_sparse_reference(Tuple(as))
end

function getAdisc_sparse_reference(as::NTuple{N, <:Telum.TLArray}) where {N}
    _validate_inputs(as)
    syms = Telum.symm(first(as))
    arrays = ntuple(k -> Array(_to_sparse_array(as[k], promote_type(map(eltype, as)...))), Val(N))
    offsets = ntuple(k -> ntuple(l -> _space_offsets(syms, Telum.spaces(as[k])[l]), Val(3)), Val(N))
    result = Dict{NTuple{N, eltype(first(as).qlabels[1])}, Array{promote_type(map(eltype, as)...), N}}()

    for key in _common_keys(as)
        dims = ntuple(k -> offsets[k][2][3][key[k]], Val(N))
        block = zeros(promote_type(map(eltype, as)...), dims)
        irrep_dims = ntuple(k -> offsets[k][2][2][key[k]], Val(N))
        op_q = only(Telum.spaces(first(as))[3])[1]
        op_irrep_dim = offsets[1][3][2][op_q]
        op_ranges = ntuple(k -> offsets[k][3][1][op_q], Val(N))
        bond_ranges = ntuple(k -> offsets[k][2][1][key[k]], Val(N))
        for x in CartesianIndices(block)
            acc = zero(eltype(block))
            for alpha in CartesianIndices(irrep_dims)
                for beta in CartesianIndices(ntuple(_ -> op_irrep_dim, Val(N)))
                    v = one(eltype(block))
                    for k in 1:N
                        prev = _prev_index(k, N)
                        idx1 = first(bond_ranges[prev]) + (x[prev] - 1) * irrep_dims[prev] + alpha[prev] - 1
                        idx2 = first(bond_ranges[k]) + (x[k] - 1) * irrep_dims[k] + alpha[k] - 1
                        idx3 = first(op_ranges[k]) + beta[k] - 1
                        v *= arrays[k][idx1, idx2, idx3]
                    end
                    acc += v
                end
            end
            block[x] = acc
        end
        result[key] = block
    end
    return result
end

function _common_keys(as::NTuple{N, <:Telum.TLArray}) where {N}
    keys = Set{NTuple{N, eltype(first(as).qlabels[1])}}()
    for sectors in _sector_cycles(as)
        push!(keys, ntuple(k -> Telum.sector_qlabel(as[k], sectors[k], 2), Val(N)))
    end
    return sort!(collect(keys))
end

end
