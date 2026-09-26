# Plan: X-symbol-based cyclic Adisc contraction

## Goal

Replace the current basis-expanding Clebsch--Gordan (CG) calculation in
`getAdisc` with a sector-level contraction that has the same convention as
`getAdisc_sparse_reference`:

```julia
result[x1, x2, ..., xN, o1, o2, ..., oN] =
    A1[x1, x2, o1] * A2[x2, x3, o2] * ... * AN[xN, x1, oN]
```

Here each displayed virtual coordinate means `(alpha, x)` in Telum's expanded
space. The CG/irrep coordinates `alpha` are summed. The implementation must
not expand a `TLArray` with `Telum.to_sparse_array` and must use
`LurCGT.getNsave_Xsymbol` to compose the non-Abelian CG pieces.

The intended result is sparse whenever the retained output coordinates are
sparse. Avoid allocating dense tensors whose shape is the product of all bond
and operator dimensions.

## Current-state analysis

`getAdisc` already has an efficient first phase:

1. `_sector_cycles` indexes each tensor's live sectors by the q-label on leg
   1 and recursively extends only compatible cycles.
2. A selected cycle obeys
   `qout[k] == qin[k_next]`; this is exactly the required q-label matching.
3. `_sector_cycle_block` obtains each selected RMT block and its scale.

The current result convention differs from the sparse reference in two ways.

| Aspect | Current `getAdisc` | Sparse reference |
| --- | --- | --- |
| Virtual output axis `x[k]` | leg 2 of tensor `k` | leg 1 of tensor `k` |
| RMT factor for tensor `k` | `rmt[k][x[k_prev], x[k], ...]` | `rmt[k][x[k], x[k_next], ...]` |
| Operator irrep coordinate | summed by `_circular_cgt_sum` | retained as output coordinate `o[k]` |
| Result layout | `Dict{outgoing q-label tuple, dense RMT block}` | one sparse expanded-basis array plus RMT-range maps |

The first two rows are a cyclic reindexing:

```julia
new[x1, ..., xN] == old[x2, ..., xN, x1]
```

but the operator-coordinate difference is substantive. The current
`_cycle_cgt_contribution` constructs canonical CG bases explicitly through
`get_canonical_basis`, multiplies each by its w-matrix, and
`_circular_cgt_sum` explicitly sums both virtual irrep coordinates and all
operator irrep coordinates. This is the expensive part to replace.

## Required semantic decision

Before implementation, choose one output contract:

1. **Match the sparse reference exactly (recommended):** retain every expanded
   operator coordinate `o[k]`. The optimized path must therefore return a
   sparse, global array (or a sparse sector-block representation that is
   losslessly convertible to one).
2. **Keep the existing `getAdisc` contract:** sum all operator irrep
   coordinates and return `Dict{q-label tuple, block}`. In that case the
   sparse reference must be changed to sum its operator axes before comparison.

This plan assumes option 1 below. If option 2 is selected, the same X-symbol
folding applies, but its final scalar closure includes every operator leg.

## X-symbol facts used by the design

`LurCGT.getNsave_Xsymbol(S, up1sp, dn1sp, up2sp, dn2sp, ctlegs1, ctlegs2)`
contracts two canonical CGTs. For a non-Abelian symmetry it returns an
`Xsymbol` whose `xsym_arr` has shape:

```julia
(outer_multiplicity_of_CGT1,
 outer_multiplicity_of_CGT2,
 outer_multiplicity_of_resulting_CGT)
```

It standardizes zero labels and contracted-leg order internally, returns
`nothing` for an impossible resulting CGT, and caches/persists calculated
symbols through LurCGT. The implementation must still construct its `up*sp`,
`dn*sp`, and contracted-leg positions from Telum's actual CG metadata:

```julia
qlabels, cgp, legdir = Telum._sector_cgt_metadata(a, sector, symmetry_index)
```

Do not infer those positions from the physical leg number. In particular,
operator leg 3 can be incoming or outgoing.

## Data representation

Introduce internal immutable descriptors; do not expose them initially.

```julia
SectorCGDescriptor
    qlabels_in_physical_order
    cgp                    # physical-to-canonical permutation from Telum
    legdir                 # canonical incoming/outgoing partition
    wmat                   # selected sector's non-Abelian w-matrix

OpenCGDescriptor
    up_spaces, down_spaces # canonical open CGT spaces after previous folds
    physical_open_legs     # maps surviving operator legs to output axes
    coefficient            # dense/sparse small array over input/result OM axes
```

For each selected sector cycle, store its RMT as a logical rank-four view:

```julia
(incoming_x, outgoing_x, operator_RMT=1, outer_multiplicity)
```

The final RMT/output accumulator should be a `Telum.SparseArray`; never use
`zeros(T, full_output_dims...)` merely to create it.

## Phase 1: validate and enumerate compatible sector cycles

Retain `_validate_inputs` and `_sector_cycles`, with these additions:

1. Validate every live sector has a singleton third RMT axis.
2. Create output q-label keys from **incoming** leg labels when matching the
   sparse-reference convention:

   ```julia
   key[k] = sector_qlabel(as[k], sectors[k], 1)
   ```

3. Use the incoming spaces for the global RMT offset maps. They define axis
   `x[k]` of the result.
4. Skip any cycle whose sector RMT is structurally zero before X-symbol work.

The matching cost remains proportional to reachable sector cycles, rather than
the Cartesian product of all sector slots.

## Phase 2: compose the CG part with X-symbols

Perform this independently for each non-Abelian symmetry factor. Abelian
factors contribute no nontrivial CG/outer-multiplicity transform and are
handled as a scalar-one coefficient.

For one sector cycle:

1. Build one `SectorCGDescriptor` per tensor using
   `_sector_cgt_metadata` and `sector_wmat`.
2. Start with tensor 1's canonical CGT and its w-matrix outer-multiplicity
   axis.
3. Fold tensors `2:N` into that open CGT one at a time. At fold `k`, contract
   the virtual leg shared by the accumulated CGT and tensor `k`; call
   `getNsave_Xsymbol` with the canonical incoming/outgoing space tuples and
   contracted-leg positions derived from both descriptors.
4. Contract the previous coefficient, tensor `k`'s w-matrix, and
   `xsym_arr` over the two consumed outer-multiplicity axes. Keep the new
   resulting-CGT outer-multiplicity axis.
5. Preserve every uncontracted operator leg, including its direction and its
   canonical-space position, in `OpenCGDescriptor`.
6. Close the last/first virtual bond with one final X-symbol operation. The
   remaining open legs are precisely the operator legs that correspond to the
   sparse-reference output axes.

The result is a compact CG coefficient tensor whose axes are the input-sector
outer multiplicities and the retained operator irrep coordinates. It replaces
the current explicit `get_canonical_basis` expansion and
`_circular_cgt_sum` loops.

### X-symbol cache

Use a local dictionary in addition to LurCGT's own persistence cache. Its key
must include:

```julia
(symmetry type, up1 spaces, down1 spaces, up2 spaces, down2 spaces,
 contracted legs 1, contracted legs 2)
```

Cache the normalized `xsym_arr` or a sentinel for an impossible fusion. This
avoids repeated metadata normalization and SQLite lookups for repeated sector
patterns.

## Phase 3: contract RMT blocks and CG coefficients

For each valid sector cycle, calculate only coordinates that can survive:

1. Iterate the selected RMT blocks' nonzero entries, grouped by their
   `(incoming_x, outgoing_x)` virtual coordinates and outer-multiplicity
   indices.
2. Join adjacent factors on the matching virtual RMT coordinate. This uses
   the requested convention directly:

   ```julia
   rmt[1][x1, x2, 1, m1] * ... * rmt[N][xN, x1, 1, mN]
   ```

3. Multiply each complete RMT cycle by the matching X-symbol-derived CG
   coefficient, indexed by `(m1, ..., mN, o1, ..., oN)`.
4. Accumulate nonzero values into the sparse output at
   `(x1, ..., xN, o1, ..., oN)`.
5. Short-circuit a partial RMT product when it becomes zero, mirroring the
   sparse-reference optimization.

For the first version, a q-label-sector block may be dense in its small local
RMT dimensions. The global accumulator remains sparse. A later optimization
can index nonzero RMT entries directly if profiling shows the local Cartesian
loops dominate.

## Public API and migration

Avoid silently changing the meaning of the existing exported `getAdisc`.

1. Implement the new algorithm as an internal function, for example
   `_getAdisc_xsymbol_sparse(as)`.
2. Add a clearly named public method, such as
   `getAdisc_sparse(as)`, returning the same `(SparseArray, rmt_offsets)`
   contract as the reference.
3. Compare it against `getAdisc_sparse_reference` in tests.
4. After validation, either make `getAdisc` an alias for the new contract or
   retain it as a compatibility wrapper that cyclically reindexes and/or sums
   operator axes explicitly.

## Test plan

1. Add a deterministic U(1)/Abelian case: X-symbol work should reduce to the
   scalar path and validate RMT indexing independently.
2. Add SU(2) cycles for `N = 2, 3, 4`, including at least one nontrivial
   operator irrep dimension.
3. Add a product-symmetry SU(2) x SU(2) case to verify independent per-factor
   X-symbol composition.
4. Test both incoming and outgoing operator-leg directions, including mixed
   directions in the same cycle.
5. Compare `Array(optimized_sparse)` to `Array(reference_sparse)` on small
   examples and compare their sparse dimensions and RMT-range maps exactly.
6. Add a structural-sparsity regression: inputs with many allowed but zero
   sectors must not cause a dense output allocation. Assert the result type is
   `Telum.SparseArray` and inspect its stored-entry count.
7. Add an X-symbol cache regression by exercising two cycles with identical
   canonical fusion metadata and asserting a cache hit through an injectable
   counter or test cache.

## Validation sequence

```bash
julia --project=. test/runtests.jl
```

Run the focused small tests first, then the existing random SU(2) and
SU(2) x SU(2) tests. Benchmark allocation counts only after correctness is
established; debug `println` statements in the sparse reference must be
removed before timing.

## Open questions requiring confirmation

1. Should the new optimized function retain all operator coordinates like the
   sparse reference, or should it sum them like the present `getAdisc`?
2. Should `getAdisc` itself adopt the new sparse-array return type, or should
   the optimized implementation be exposed as a new `getAdisc_sparse` API
   until callers migrate?
3. Is it acceptable for the X-symbol path to use LurCGT's persistent symbol
   cache (which may calculate and save a missing X-symbol), or must it run in
   read-only/no-save mode?
