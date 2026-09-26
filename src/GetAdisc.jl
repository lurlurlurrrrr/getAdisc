module GetAdisc

using LurCGT
using Random
using Telum

export getAdisc, getAdisc_sparse_reference

"""Return an SU(2) fusion path for `labels` ending in the trivial irrep."""
function _su2_fusion_path(labels::AbstractVector{<:Integer})
    paths = Dict(0 => [0])
    for label in labels
        next_paths = Dict{Int, Vector{Int}}()
        for (current, path) in paths, fused in abs(current - label):2:(current + label)
            haskey(next_paths, fused) || (next_paths[fused] = [path; fused])
        end
        paths = next_paths
    end
    return get(paths, 0, nothing)
end

function _random_su2_operator_path(n::Int, rng::AbstractRNG)
    for _ in 1:1_000
        labels = rand(rng, 0:3, n)
        any(!iszero, labels) || continue
        path = _su2_fusion_path(labels)
        isnothing(path) || return labels, path
    end
    error("failed to sample SU(2) operator labels that fuse to zero")
end

"""
Create `n` random, cyclically compatible SU(2)-symmetric rank-three inputs.

`sector_fraction` is the fraction of fusion-allowed sectors retained per
tensor; it must lie in `(0, 1]`. `seed` makes the generated inputs reproducible.
"""
function _random_su2_cycle(n::Int; seed::Integer=0, sector_fraction::Real=0.5)
    n >= 2 || throw(ArgumentError("a cyclic input needs at least two tensors"))
    0 < sector_fraction <= 1 || throw(ArgumentError("sector_fraction must be in the interval (0, 1]"))
    rng = MersenneTwister(seed)
    qlabel(q::Int) = ((q,),)
    operator_labels, fusion_path = _random_su2_operator_path(n, rng)
    max_label = max(4, maximum(fusion_path) + rand(rng, 1:3))
    bond_labels = collect(0:max_label)
    operator_spaces = [[(qlabel(p), 1)] for p in operator_labels]
    bond_spaces = [[(qlabel(q), rand(rng, 1:2)) for q in bond_labels] for _ in 1:n]
    tensors = Vector{TLArray}(undef, n)
    for k in 1:n
        incoming_space, outgoing_space = bond_spaces[k == 1 ? n : k - 1], bond_spaces[k]
        p = operator_labels[k]
        allowed = Tuple{Int, Int}[(qin, qout) for qin in bond_labels
                                  for qout in abs(qin - p):2:min(qin + p, max_label)]
        pairs = shuffle(rng, allowed)[1:ceil(Int, sector_fraction * length(allowed))]
        required = (fusion_path[k], fusion_path[k + 1])
        required ∈ pairs || (pairs[end] = required)
        qlabels = [(qlabel(qin), qlabel(qout), qlabel(p)) for (qin, qout) in pairs]
        wmatdata = Float64[]; wmatinfo = Tuple{Tuple{Int, Int, Int}}[]; RMTs = Array{Float64, 4}[]
        for (qin, qout) in pairs
            offset = length(wmatdata) + 1
            push!(wmatdata, randn(rng)); push!(wmatinfo, ((offset, 1, 1),))
            rin = only(filter(e -> e[1] == qlabel(qin), incoming_space))[2]
            rout = only(filter(e -> e[1] == qlabel(qout), outgoing_space))[2]
            push!(RMTs, randn(rng, rin, rout, 1, 1))
        end
        inds = (TLIndex("bond_in_$k", '+'), TLIndex("bond_out_$k", '-'), TLIndex("op_$k", rand(rng, Bool) ? '+' : '-'))
        tensors[k] = TLArray((SU{2},), qlabels, wmatdata, wmatinfo, RMTs, inds,
                             (incoming_space, outgoing_space, operator_spaces[k]))
    end
    return tensors
end

"""Create random cyclic rank-three inputs with two independent SU(2) factors."""
function _random_su2xu2_cycle(n::Int; seed::Integer=0, sector_fraction::Real=0.5)
    n >= 2 || throw(ArgumentError("a cyclic input needs at least two tensors"))
    0 < sector_fraction <= 1 || throw(ArgumentError("sector_fraction must be in the interval (0, 1]"))
    rng = MersenneTwister(seed)
    labels1, path1 = _random_su2_operator_path(n, rng); labels2, path2 = _random_su2_operator_path(n, rng)
    qlabel(q1::Int, q2::Int) = ((q1,), (q2,))
    max1, max2 = max(4, maximum(path1) + rand(rng, 1:3)), max(4, maximum(path2) + rand(rng, 1:3))
    bond_labels = [qlabel(q1, q2) for q1 in 0:max1 for q2 in 0:max2]
    operator_spaces = [[(qlabel(labels1[k], labels2[k]), 1)] for k in 1:n]
    bond_spaces = [[(q, rand(rng, 1:2)) for q in bond_labels] for _ in 1:n]
    tensors = Vector{TLArray}(undef, n)
    for k in 1:n
        incoming_space, outgoing_space = bond_spaces[k == 1 ? n : k - 1], bond_spaces[k]
        p1, p2 = labels1[k], labels2[k]
        allowed = Tuple{Tuple{Int, Int}, Tuple{Int, Int}}[
            ((qin1, qin2), (qout1, qout2)) for qin1 in 0:max1
            for qout1 in abs(qin1 - p1):2:min(qin1 + p1, max1) for qin2 in 0:max2
            for qout2 in abs(qin2 - p2):2:min(qin2 + p2, max2)]
        pairs = shuffle(rng, allowed)[1:ceil(Int, sector_fraction * length(allowed))]
        required = ((path1[k], path2[k]), (path1[k + 1], path2[k + 1]))
        required ∈ pairs || (pairs[end] = required)
        qop = only(operator_spaces[k])[1]
        qlabels = [(qlabel(qin...), qlabel(qout...), qop) for (qin, qout) in pairs]
        wmatdata = Float64[]; wmatinfo = Tuple{Tuple{Int, Int, Int}, Tuple{Int, Int, Int}}[]; RMTs = Array{Float64, 5}[]
        for (qin, qout) in pairs
            offset = length(wmatdata) + 1
            append!(wmatdata, randn(rng, 2)); push!(wmatinfo, ((offset, 1, 1), (offset + 1, 1, 1)))
            rin = only(filter(e -> e[1] == qlabel(qin...), incoming_space))[2]
            rout = only(filter(e -> e[1] == qlabel(qout...), outgoing_space))[2]
            push!(RMTs, randn(rng, rin, rout, 1, 1, 1))
        end
        inds = (TLIndex("bond_in_$k", '+'), TLIndex("bond_out_$k", '-'), TLIndex("op_$k", rand(rng, Bool) ? '+' : '-'))
        tensors[k] = TLArray((SU{2}, SU{2}), qlabels, wmatdata, wmatinfo, RMTs, inds,
                             (incoming_space, outgoing_space, operator_spaces[k]))
    end
    return tensors
end

"""
Return the index immediately after `k` on a one-based circular sequence of
length `n`.  The final index wraps around to `1`.
"""
_next_index(k::Int, n::Int) = k == n ? 1 : k + 1

"""
Return the index immediately before `k` on a one-based circular sequence of
length `n`.  The first index wraps around to `n`.
"""
_prev_index(k::Int, n::Int) = k == 1 ? n : k - 1

"""
Compute the cyclic Adisc contraction for a vector of rank-three `TLArray`s.

The cycle length is taken directly from the vector.  Contributions from all
nonzero compatible sector cycles are accumulated by outgoing quantum-label
tuple in the returned dictionary.
"""
function getAdisc(as::AbstractVector{<:Telum.TLArray})
    N = length(as)
    tensors = Tuple(as)
    _validate_inputs(tensors)
    result = Dict{NTuple{N, eltype(first(tensors).qlabels[1])}, Array{promote_type(map(eltype, tensors)...), N}}()
    cycles = _sector_cycles(tensors)
    for sectors in cycles
        key = ntuple(k -> Telum.sector_qlabel(tensors[k], sectors[k], 2), N)
        block = _sector_cycle_block(tensors, sectors)
        if haskey(result, key)
            result[key] .+= block
        else
            result[key] = block
        end
    end
    return result
end

"""
Validate that `as` can participate in a cyclic Adisc contraction.

The inputs must be rank-three tensors with matching symmetries. Their first
two legs must have the required directions and their bond spaces must connect
in a closed cycle. Each operator leg must independently contain one
symmetry-space entry with RMT dimension one; operator spaces need not match
between inputs.
"""
function _validate_inputs(as::NTuple{N, <:Telum.TLArray}) where {N}
    N >= 2 || throw(ArgumentError("getAdisc requires N >= 2"))
    ref = first(as)
    for k in 1:N
        a = as[k]
        ndims(a) == 3 || throw(ArgumentError("input $k has rank $(ndims(a)); expected rank 3"))
        Telum.symm(a) == Telum.symm(ref) ||
            throw(ArgumentError("input $k has a different symmetry tuple"))
        a.inds[1].dir == '+' ||
            throw(ArgumentError("input $k leg 1 must be incoming"))
        a.inds[2].dir == '-' ||
            throw(ArgumentError("input $k leg 2 must be outgoing"))
        length(a.spaces[3]) == 1 ||
            throw(ArgumentError("input $k operator leg must have one symmetry-space entry"))
        only(a.spaces[3])[2] == 1 ||
            throw(ArgumentError("input $k operator leg RMT dimension must be 1"))
    end
    for k in 1:N
        kn = _next_index(k, N)
        as[k].spaces[2] == as[kn].spaces[1] ||
            throw(ArgumentError("space mismatch between input $k leg 2 and input $kn leg 1"))
    end
    return nothing
end

"""
Find all nonzero sector selections whose adjacent quantum labels form a closed
cycle across `as`.

Sectors are first indexed by incoming label for efficient continuation, then
each nonzero sector of the first array is extended recursively.
"""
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

"""
Recursively extend a partially selected sector cycle.

At position `k`, only sectors whose incoming label equals the preceding
sector's outgoing label are considered.  Once all positions are filled, the
last outgoing label is checked against the first incoming label before adding
the completed sector tuple to `cycles`.
"""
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

"""
Compute the contribution of one closed tuple of tensor sectors.

The symmetry-dependent CGT coefficient and each sector's merged RMT data are
constructed separately, then contracted over their outer-multiplicity axes.
"""
function _sector_cycle_block(as::NTuple{N, <:Telum.TLArray}, sectors::NTuple{N, Int}) where {N}
    cgt = _cycle_cgt_contribution(as, sectors)
    rmts = ntuple(Val(N)) do k
        rmt, scale = Telum.sector_rmt(as[k], sectors[k])
        _merged_rmt(scale .* rmt)
    end
    return _contract_cycle_rmts(rmts, cgt)
end

"""
Collapse all RMT axes after the first three into one outer-multiplicity axis.

The first two axes are the incoming and outgoing reduced dimensions, while the
third is the validated singleton operator axis.
"""
function _merged_rmt(rmt::AbstractArray{T, RD}) where {T, RD}
    chi = prod(size(rmt)[4:RD]; init=1)
    return reshape(rmt, size(rmt, 1), size(rmt, 2), size(rmt, 3), chi)
end

"""
Contract cyclic reduced-matrix blocks with a CGT contribution tensor.

For every output reduced index tuple, this sums over outer multiplicities and
multiplies each tensor block along the cyclic bond convention.
"""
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

"""
Build the full CGT contribution for a selected cycle of sectors.

Each symmetry factor is contracted around the cycle independently.  The
per-symmetry results are combined leg by leg with Kronecker products; tensors
without symmetries contribute the scalar-one tensor.
"""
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

"""
Return a sector's canonical CGT data transformed by its w-matrix.

For Abelian symmetries this is a reshaped w-matrix.  Otherwise canonical CGT
basis tensors are assembled over outer multiplicity, multiplied by the
w-matrix, and permuted into the tensor's original leg order.
"""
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

"""
Contract one symmetry factor's CGT blocks around a closed tensor cycle.

The result has one axis per block's w-matrix width.  It explicitly sums the
cyclic irrep-bond indices and all operator-irrep indices.
"""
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

"""
Form a Kronecker product independently on every corresponding array axis.

Unlike a conventional matrix Kronecker product, the rank is preserved and axis
`k` in the result has size `size(A, k) * size(B, k)`.
"""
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

"""
Return the product of non-Abelian irrep dimensions in `qlabel`.

Abelian symmetry factors have dimension one and therefore do not change the
result.
"""
function _irrep_dim(syms, qlabel)
    return prod(1:length(syms); init=1) do n
        LurCGT.isabelian(syms[n]) ? 1 :
            LurCGT.dimension(LurCGT.getNsave_irep(syms[n], BigInt, qlabel[n]))
    end
end

"""
Map every quantum-label sector in a space to its dense-array range.

The returned tuple contains label ranges, irrep dimensions, RMT dimensions,
and the total dense dimension.  Labels are sorted so all arrays use a stable
sector layout.
"""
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

"""Map q-label sectors to contiguous coordinates in their reduced RMT space."""
function _rmt_space_offsets(splist)
    QT = typeof(first(splist)[1])
    offsets = Dict{QT, UnitRange{Int}}()
    pos = 1
    for (qlabel, rmt_dim) in sort(collect(splist); by=first)
        offsets[qlabel] = pos:(pos + rmt_dim - 1)
        pos += rmt_dim
    end
    return offsets, pos - 1
end

"""
Compute the cyclic Adisc contraction using explicitly expanded sparse arrays.

This convenience method converts the vector to a tuple after checking that it
is nonempty, then delegates to the fixed-length reference implementation.
"""
function getAdisc_sparse_reference(as::AbstractVector{<:Telum.TLArray})
    isempty(as) && throw(ArgumentError("getAdisc_sparse_reference requires at least two TLArray inputs"))
    return getAdisc_sparse_reference(Tuple(as))
end

"""
Reference implementation of `getAdisc` based on Telum's explicit sparse-array
representation.

This is intentionally a literal full-basis contraction, not a sector-level
implementation. Each input and the returned result use Telum's
`SparseArrayKit.SparseArray` representation; the entries around every closed
virtual-bond configuration are multiplied directly.

For a fixed q-label sector, a dense virtual-leg coordinate is the pair
`(α, x)`, where `α` is a Clebsch--Gordan/irrep coordinate and `x` is an RMT
coordinate. This function sums only the `α` coordinates. It retains one `x`
axis for every cyclic bond and retains every operator-leg coordinate `o`.
Thus the returned array has axes `(x₁, …, xₙ, o₁, …, oₙ)`: `xₖ` belongs to
the incoming (first) virtual leg of `Aₖ`. Its first `N` axes have dimension
the sum of RMT dimensions over those incoming bond spaces.

In TensorOperations.jl-style notation (with `(α, x)` denoting the flattened
Telum dense-leg coordinate), the calculation is:

```julia
@tensor result[x₁, …, xₙ, o₁, …, oₙ] :=
    A₁[(α₁, x₁), (α₂, x₂), o₁] * … *
    Aₙ[(αₙ, xₙ), (α₁, x₁), oₙ]
```

The repeated `α` indices are summed; the `x` and `o` indices are free. The
second return value maps q-labels to ranges on the first `N` RMT axes.

This is deliberately slow, but avoids allocating a dense output tensor; it is
a transparent reference calculation for validating an optimized implementation.
"""
function getAdisc_sparse_reference(as::NTuple{N, <:Telum.TLArray}) where {N}
    _validate_inputs(as)
    syms = Telum.symm(first(as))

    T = promote_type(map(eltype, as)...)
    arrays = ntuple(k -> Telum.to_sparse_array(as[k], T), Val(N))
    # The full offsets split every dense virtual-leg coordinate into its
    # q-label, CG dimension, and RMT coordinate. The reduced offsets describe
    # the first N output axes after the CG coordinates have been summed.
    full_offsets = ntuple(k -> _space_offsets(syms, as[k].spaces[1]), Val(N))
    rmt_offsets = ntuple(k -> _rmt_space_offsets(as[k].spaces[1]), Val(N))
    bond_dims = ntuple(k -> rmt_offsets[k][2], Val(N))
    operator_dims = ntuple(k -> size(arrays[k], 3), Val(N))
    result = Telum.SparseArray{T}(undef, bond_dims..., operator_dims...)

    for output_index in CartesianIndices(result)
        #println("output_index = ", output_index)
        x = ntuple(k -> output_index[k], Val(N))
        o = ntuple(k -> output_index[N + k], Val(N))

        #println("x = ", x)
        #println("o = ", o)

        # Resolve each retained RMT coordinate to the q-label block and its
        # local RMT coordinate. No compatible-sector list is constructed;
        # incompatible combinations simply multiply to zero in `arrays`.
        qlabels = ntuple(k -> only(q for (q, r) in rmt_offsets[k][1] if x[k] in r), Val(N))
        #println("qlabels = ", qlabels)
        local_x = ntuple(k -> x[k] - first(rmt_offsets[k][1][qlabels[k]]) + 1, Val(N))
        #println("local_x = ", local_x)
        cgt_dims = ntuple(k -> full_offsets[k][2][qlabels[k]], Val(N))
        #println("cgt_dims = ", cgt_dims)
        total = zero(T)

        for alpha in CartesianIndices(cgt_dims)
            #println("\talpha = ", alpha)
            product = one(T)
            for k in 1:N
                #println("\t\tk = ", k)
                next = _next_index(k, N)
                # `full_offsets` uses the same `(CG, RMT)` flattening as
                # Telum.to_sparse_array: CG varies first within each RMT slot.
                idx1 = first(full_offsets[k][1][qlabels[k]]) +
                       (local_x[k] - 1) * cgt_dims[k] + alpha[k] - 1
                idx2 = first(full_offsets[next][1][qlabels[next]]) +
                       (local_x[next] - 1) * cgt_dims[next] + alpha[next] - 1
                #println("\t\tidx1 = ", idx1, ", idx2 = ", idx2)
                product *= arrays[k][idx1, idx2, o[k]]
                iszero(product) && break
            end
            total += product
        end
        result[output_index] = total
    end

    return result, first.(rmt_offsets)
end

"""
Return sorted outgoing quantum-label tuples represented by valid sector cycles.

The set removes duplicate keys when several sector cycles contribute to the
same output block.
"""
function _common_keys(as::NTuple{N, <:Telum.TLArray}) where {N}
    keys = Set{NTuple{N, eltype(first(as).qlabels[1])}}()
    for sectors in _sector_cycles(as)
        push!(keys, ntuple(k -> Telum.sector_qlabel(as[k], sectors[k], 2), Val(N)))
    end
    return sort!(collect(keys))
end

end
