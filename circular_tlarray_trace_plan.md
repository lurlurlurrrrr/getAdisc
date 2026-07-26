# Plan: circular TLArray trace with CGT degree summed

## Goal

Implement an application-level function for `N >= 2` rank-3 `TLArray` inputs

```julia
a1, a2, ..., aN
```

with fixed physical leg order:

```julia
(incoming space, outgoing space, operator)
```

The first two legs have fixed directions. The third operator leg may be either
incoming or outgoing, and the implementation must use its actual `TLIndex`
direction when building CGT/X-symbol metadata.

The dense reference operation is

```julia
A[i1, i2, ..., iN, j1, j2, ..., jN] =
    a1[i1, i2, j1] *
    a2[i2, i3, j2] *
    ... *
    aN[iN, i1, jN]
```

followed by summing all Clebsch-Gordan degrees of freedom.

The optimized implementation should use TLArray sector metadata, RMT blocks,
w-matrices, and LurCGT X-symbol data instead of converting the inputs to sparse
arrays. The result is not a `TLArray`; it is a dictionary of symmetry sectors
and corresponding processed dense RMT blocks after the CGT part has been summed
out.

This is an application of Telum rather than core Telum functionality. Keep the
implementation outside `Telum/src`.

## Proposed location

Create a separate application directory in the current workspace:

```text
GetAdisc/
```

Suggested layout:

```text
GetAdisc/Project.toml
GetAdisc/src/GetAdisc.jl
GetAdisc/test/runtests.jl
GetAdisc/test/test_getAdisc.jl
```

`GetAdisc` should depend on `Telum` and `LurCGT`, but it should not
modify Telum source files or add tests to Telum's test suite.

## Public API sketch

Start with function-level APIs. Do not add a new result type in the first pass.

```julia
getAdisc(as::NTuple{N, <:TLArray}) where {N}
getAdisc(as::AbstractVector{<:TLArray})
```

The return value should be a dictionary:

```julia
Dict{K, Array{T}}
```

where `K` is the tuple of cyclic common-space q-labels:

```julia
(q1, q2, ..., qN)
```

Here `qk` is the q-label of the common space between tensor `ak` and
`a[k_next]`, i.e. leg 2 of `ak` and leg 1 of `a[k_next]`. The operator legs do
not need to be included in the key because each operator leg has only one
symmetry-space entry and those operator spaces are common for the calculation.

## Input validation

At the start of the function:

1. Check `N >= 2`.
2. Check every input is rank-3.
3. Check all inputs share the same product symmetry tuple.
4. Check the first two leg directions match the required convention:

   ```julia
   leg 1: incoming
   leg 2: outgoing
   ```

   The third operator leg may be incoming or outgoing. Use its actual `TLIndex`
   direction metadata instead of imposing a fixed direction or inferring from
   index names.

5. Check cyclic common spaces match exactly:

   ```julia
   as[k].spaces[2] == as[k_next].spaces[1]
   ```

   where `k_next = k == N ? 1 : k + 1`.

   This should be exact `spaces` equality, not only q-label equality, because
   the RMT dimensions on the summed common space must agree.

6. Check every third leg has one copy of one symmetry sector:

   ```julia
   length(a.spaces[3]) == 1
   only(a.spaces[3])[2] == 1
   ```

7. Check every nonzero live sector has singleton RMT dimension on physical leg
   3:

   ```julia
   size(sector_rmt(a, sector), 3) == 1
   ```

8. Skip sectors whose `iszero` bit is true. For concrete eager `TLArray`
   values, do not perform payload work for undefined zero sectors.

## Sparse reference path for tests

Implement the sparse path only for tests and validation:

```julia
getAdisc_sparse_reference(as)
```

Workflow:

1. Convert each input with the existing test helper `to_sparse_array`.
2. Perform the circular contraction for `N = 2`, `N = 3`, and `N = 4`.
3. Sum all CGT-expanded degrees of freedom.
4. Convert the reference result into the same dictionary layout as `getAdisc`.

This path can be slow and allocation-heavy. It is only a correctness oracle.

## Optimized workflow

Generated or specialized code must not assume that physical leg 3 is outgoing.
Any CGT metadata, X-symbol argument construction, or stored-leg permutation must
be derived from the actual `TLIndex` directions of all participating legs.

### Phase 1: sector matching

Build valid sector cycles

```julia
(s1, s2, ..., sN)
```

such that for every `k`

```julia
sector_qlabel(as[k], 2, sk) == sector_qlabel(as[k_next], 1, sk_next)
```

and the corresponding RMT dimensions on the matched legs agree.

Avoid scanning the full Cartesian product of all sectors when possible. Build
lookup tables keyed by the cyclic bond q-label:

```julia
incoming_by_qlabel[k]
outgoing_by_qlabel[k]
```

Then enumerate only compatible cycles. For each valid cycle, collect:

```julia
q_in[k]    = q-label of leg 1 of as[k], sector sk
q_out[k]   = q-label of leg 2 of as[k], sector sk
q_op[k]    = q-label of leg 3 of as[k], sector sk
rmt[k]     = sector_rmt(as[k], sk)
wmat[k, n] = sector_wmat(as[k], sk, Val(n))
```

The result key for this cycle is:

```julia
(q_out[1], q_out[2], ..., q_out[N])
```

with `q_out[k] == q_in[k_next]` by cyclic sector matching.

### Phase 2: RMT contribution

For each valid sector cycle, compute the RMT-side contribution corresponding to

```julia
r1[i1, i2, 1, om...] *
r2[i2, i3, 1, om...] *
...
rN[iN, i1, 1, om...]
```

The third physical RMT axis is singleton and should be removed logically rather
than carried as a meaningful dimension.

The resulting RMT contribution should have layout:

```julia
(space dimensions for i1, ..., iN, outer multiplicity dimensions...)
```

Outer multiplicity axes go after the physical space axes. Use function barriers
so the hot RMT contraction sees concrete array types. Do not introduce
`Vector{Any}` for RMT storage.

For the first implementation, use small explicit kernels for `N = 2`, `N = 3`,
and `N = 4`, plus a generic fallback if useful. The tests only need `N = 2:4`,
and the explicit kernels make shape conventions easier to verify.

### Phase 3: CGT contribution

For each product symmetry component independently:

1. Determine the circular CGT contraction metadata from TLArray q-labels and
   `TLIndex` directions.
2. Use the LurCGT/TLArray CGT stored-leg ordering convention for the complete
   circular CGT contraction:
   incoming legs ordered by ascending q-label, then outgoing legs ordered by
   ascending q-label.
3. The operator leg of each input is included with its actual direction, so a
   third leg marked incoming participates in the incoming stored-leg group and a
   third leg marked outgoing participates in the outgoing stored-leg group.
4. For legs with the same direction and same q-label, preserve their relative
   order from the actual TLArray physical leg order.
5. Load or compute the needed X-symbol data through `getNsave_Xsymbol`.
6. Contract the X-symbol data with the sector w-matrices from each input.
7. Produce one `M` tensor for that symmetry.

For product symmetries, combine the per-symmetry `M` tensors with a Kronecker
product over the CGT degrees of freedom.

Do not reconstruct a whole CGR object only to recover stored-leg order. The
order is determined by TLArray q-labels and TLIndex directions.

### Phase 4: final block assembly

For each valid sector cycle:

1. Compute the RMT contribution.
2. Compute or reuse the CGT contribution.
3. Contract the RMT contribution with the Kronecker product of the `M` tensors
   over the outer multiplicity axes.
4. Accumulate the processed dense block into the output dictionary.

CGT contributions should be cached because many sector cycles may share the
same q-label and w-matrix pattern.

Skip exactly zero processed blocks unless a debugging mode explicitly asks to
retain them.

## Testing plan

Add focused tests for `N = 2`, `N = 3`, and `N = 4`.

For each `N`:

1. Build compatible rank-3 `TLArray` inputs with singleton operator legs.
2. Run `getAdisc_sparse_reference`.
3. Run `getAdisc`.
4. Compare dictionary keys exactly.
5. Compare every dense block with `≈`.

Add validation failure tests for:

- `N < 2`;
- non-rank-3 input;
- mismatched cyclic common spaces;
- third leg with multiple sectors;
- third leg with RMT dimension greater than 1;
- wrong TLIndex directions on legs 1 or 2.

Prefer adding these tests to the new focused test file because no existing test
file covers this application-level result format.

## Validation

```bash
julia --project=GetAdisc GetAdisc/test/runtests.jl
```

## Risks and open questions

Existing `getNsave_Xsymbol` APIs are pairwise-contraction oriented. The
circular `N`-tensor CGT contraction may need to be expressed as a sequence of
existing X-symbol contractions instead of introducing a new general X-symbol
object.

The RMT output layout must be documented in the function docstring and enforced
by tests. The proposed layout is physical circular-space axes first, then outer
multiplicity axes.

Performance should be acceptable for small `N`, but sector-cycle enumeration
can still become expensive. Keep matching tables q-label keyed and make each
sector-cycle block independent so later parallelization can be added without a
major rewrite.
