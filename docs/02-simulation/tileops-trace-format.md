# The tile-op trace: a run, as tile operations

*Formerly the L0 trace (`.l0`, magic `KPUL0`), renamed in #837. The old magic and the `--emit-l0*` flags were
accepted for a compatibility window after it, and are refused now.*

A **tile-op trace** is what L-B did when it ran a csp 2 program, written as a flat list of **tile
operations**, in the order L-B executed the program's actions. Each operation names every tile it
reads and writes, and the file can carry the inputs' values. It is a record of one run, not a
program. The program is the `.csp` file: its loops state the intent, while a trace lists every tile
operation one by one. A 1M × 1M matmul in 32 × 32 tiles would be about 3 × 10¹³ ops, so it has no
trace file (ADR 0004 §4).

kpu-sim is the only source of a tile-op trace: L-B writes it while it runs a program
(`include/sw/kpu/program/csp/distributed_tileops.hpp`), and no other code writes one
(`docs/plans/retire-l0-derivations.md`).

## What it is for

- **The replay check.** `TileProgramReference` executes the trace on its own and must reproduce
  L-B's values bit for bit. kpu-run's line "L-B's tile-op trace (N ops) replays to L-B's values" is this
  check. It is how L-B, the value oracle, is checked against an independent reading of what it did.
- **The golden corpus.** Checked-in traces with their values (`--emit-tileops` and `--emit-tileops-result`)
  pin what a program computes, so a change that alters the computation shows up in a diff.
- **Debugging.** One line per operation, keyed fields, greppable and diffable. To see what a run
  did to one tile, `grep 'C:1,0' trace.tileops`. Each op's `label` names the program line that issued it.

## Where to get one

| How | What you get |
|---|---|
| `kpu-run --program p.csp --deploy d.json --run-dir <dir>` | `<dir>/trace.tileops`: the trace with the inputs' values. It is written when L-B made a trace and that trace replayed to L-B's values, whatever L-CA did, and run.json names it (`"tileops": "trace.tileops"`; a run before #837 wrote `"l0": "trace.l0"`) |
| `--emit-tileops <file>` | the same file, anywhere. Like the next two, it is written only when every level that ran agreed |
| `--emit-tileops-kernel <file>` | the trace without values (`VALUES none`): the structure only |
| `--emit-tileops-result <file>` | the operands as the program leaves them: the corpus's expected-output half |

A program with no tile-op form, such as a gather's rows, has no trace; kpu-run says why. Run a trace
again with `kpu-run --program trace.tileops`: L-B replays it alone (a trace is not a program, so L-T1
and L-CA, which run CSP programs, do not). The flags' names before #837, `--emit-l0*`, are refused,
each naming the flag to use.

## An example: one 16 × 16 tile

`docs/getting-started/matmul/` (rung 1) writes this. With the values left out, it is:

```
KPUTILEOPS 1.3.0
MIN_CONSUMER 1.3.0
OPSET tile 1.3.0
PRODUCER kpu-sim 0.10.0
PROGRAM "matmul"
VALUES inline
OPERAND "A" rows=16 cols=16 tile_rows=16 tile_cols=16 type=int8
OPERAND "B" rows=16 cols=16 tile_rows=16 tile_cols=16 type=int8
OPERAND "C" rows=16 cols=16 tile_rows=16 tile_cols=16 type=int32
VALUES_ROW "A" 0 2 -4 -1 2 -4 -1 2 -4 -1 2 -4 -1 2 -4 -1 2
...                                       (16 rows each of A, B and C)
OP kind=L3_LOAD out=A:0,0 l3=0 slot=0 bank=0 label="line 15"
OP kind=L3_MOVE out=A:0,0 l3=0 slot=0 bank=0 label="line 21"
OP kind=L3_RELEASE out=A:0,0 l3=0 slot=0 bank=0 label="line 21"
OP kind=L2_STAGE out=A:0,0 l2=0 slot=0 label="line 21"
OP kind=L3_LOAD out=B:0,0 l3=0 slot=2 bank=0 label="line 16"
OP kind=L3_MOVE out=B:0,0 l3=0 slot=2 bank=0 label="line 25"
OP kind=L3_RELEASE out=B:0,0 l3=0 slot=2 bank=0 label="line 25"
OP kind=L2_STAGE out=B:0,0 l2=0 slot=1 label="line 25"
OP kind=FEED in=A:0,0 port_kind=input port="West" label="line 29"
OP kind=FEED in=B:0,0 port_kind=input port="North" label="line 29"
OP kind=MATMUL_ACCUM in=A:0,0;B:0,0 out=C:0,0 label="line 29"
OP kind=DRAIN out=C:0,0 port_kind=output port="North" label="line 29"
OP kind=L2_RELEASE out=A:0,0 l2=0 slot=0 label="line 29"
OP kind=L2_RELEASE out=B:0,0 l2=0 slot=1 label="line 29"
OP kind=L2_STAGE out=C:0,0 l2=0 slot=2 label="line 29"
OP kind=L2_RELEASE out=C:0,0 l2=0 slot=2 label="line 33"
OP kind=L3_WRITEBACK out=C:0,0 l3=0 slot=4 bank=0 label="line 33"
OP kind=L3_STORE out=C:0,0 l3=0 slot=4 bank=0 label="line 37"
OP kind=L3_RELEASE out=C:0,0 l3=0 slot=4 bank=0 label="line 37"
END
```

Read it as the run's story. A arrives in L3 slot 0 (line 15 of the program), the BlockMover moves
it out and its L3 slot is freed, and it is staged in L2 slot 0 (line 21). B does the same. The gemm
at line 29 feeds A and B into the fabric, accumulates C, and drains C into L2 slot 2. Then C is
written back to L3 slot 4 and stored to DRAM. C's values in the file are zeros: the trace carries
the program's inputs, and C starts at zero.

## The format

Text, one record per line, read top to bottom. The first word of a line is its keyword. An `OP`'s
fields are `key=value` pairs in any order, so a field added later is a new key that an older reader
ignores, and no field ever moves. Strings are double-quoted. The reader and writer are
`include/sw/kpu/program/serialize/tileops_format.hpp`.

### The preamble

| Record | Says |
|---|---|
| `KPUTILEOPS <version>` | the magic, and the container version this file needs: which records and fields it uses. Files written before #837 open with `KPUL0`, which the reader refuses now, its message naming the rename: write the trace again with `kpu-run --emit-tileops` |
| `MIN_CONSUMER <version>` | the oldest reader version that understands its records. A reader must also know the magic: one from before #837 knows only `KPUL0`, and refuses a `KPUTILEOPS` file whatever its `MIN_CONSUMER` |
| `OPSET tile <version>` | the op set it uses: what is in this file, not what the writer knows. A matmul uses only the oldest ops, so its bytes don't change when a later build adds ops |
| `PRODUCER kpu-sim <version>` | who wrote it |
| `PROGRAM "<name>"` | the program's name |
| `VALUES inline` or `VALUES none` | whether `VALUES_ROW` records follow. `none` is a kernel: the structure without data |
| `STREAMS dataflow="<name>"` | optional: the dataflow whose L1 stream signatures go with the trace (`stream_signature.hpp`). Run traces don't write it |

### Operands

`OPERAND "<name>" rows=<R> cols=<C> tile_rows=<r> tile_cols=<c> [type=<type>] [acc=<type>]`

- One record for each tensor, with its shape and its tiling. Tiles at the right and bottom edges are
  clamped to the tensor, so a 7 × 9 tensor in 4 × 4 tiles has 2 × 3 tiles, the last ones partial.
- `type` is the number system its elements are stored in. A reader accepts `fp32` and the integer
  number systems its build registers (`src/program/numeric.cpp`): today `fp32`, `int8` and `int32`.
  Any other name is refused as a malformed `OPERAND`. Registering an integer type is enough to read
  it; another real type (an `fp16`, say) is refused even when registered, until the reader
  (`tileops_format.hpp`) learns it. It is optional and defaults to `fp32`: the writer leaves it out for an
  fp32 operand, so an all-fp32 trace (LU's, for one) has no `type=` at all.
- `acc` is the number system it accumulates in, when that differs from `type`; a requantized output
  is one. It must be a registered integer type.

`VALUES_ROW "<name>" <row> v0 v1 ...` gives one row of an operand's elements, the whole row across
all its tiles. A file with `VALUES inline` carries every row of every operand.

### Ops

`OP kind=<KIND> [in=<tiles>] [out=<tiles>] [fields...] [label="line N"]`

- A tile is `operand:ti,tj`, the tile's row and column in the operand's tiling: `C:1,0` is the
  tile in C's second tile row and first tile column. Several tiles are separated by `;`, as in
  `in=A:0,0;B:0,0`. A vector is an N × 1 operand, so its tiles are `b:j,0`.
- `label` names the line of the `.csp` program whose action issued the op.

| Kind | Opset | Does | Fields |
|---|---|---|---|
| `FEED` | 1.0 | streams an input tile into the fabric through a port | `in`, `port_kind=input`, `port` |
| `DRAIN` | 1.0 | takes a result tile out of the fabric through a port | `out`, `port_kind=output`, `port` |
| `MATMUL_ACCUM` | 1.0 | `out += alpha · (A · B)`; `alpha=-1` is LU's trailing update | `in=A;B`, `out`, `alpha` (written only when it is not 1; see below) |
| `LU_DIAG_FACTOR`, `PIVOT_APPLY`, `TRSM_LOWER_LEFT`, `TRSM_UPPER_RIGHT` | 1.0 | LU's tile kernels | `pivot` (the slot a factor writes and an apply reads) |
| `BIAS_ADD`, `ACTIVATION` | 1.1 | epilogues: `Y[r, c] += b[c]`; `Y := act(Y)` | `act` |
| `L3_LOAD`, `L3_STORE`, `L3_MOVE`, `L3_WRITEBACK`, `L3_RELEASE`, `L3_INHERIT`, `L3_RETAIN` | 1.2 | a residency's actions on its L3 slot: opened from DRAM, stored to DRAM, moved toward L2, written back from L2, freed, inherited from the operator before, kept past the program | `out` (the tile), `l3`, `slot`, `bank` |
| `L2_STAGE`, `L2_RELEASE` | 1.3 | a tile staged in an L2 slot, and the slot freed (its credit returns upstream) | `out`, `l2`, `slot` |
| `ACC_INIT` | 1.4 | an accumulator's starting value: a copy of a tile, a bias row broadcast down the rows, or zero with no input | `in` (none for a clear), `out` |
| `MATMUL_MERGE` | 1.5 | the Combiner merges a partial `P = alpha · (A · B)` into Y in L2: `Y := P` or `Y := Y + P` | `in=A;B`, `out`, `merge=overwrite\|accumulate`, `alpha` (written only when it is not 1; see below), `l2`, `slot` |
| `BLOCK_CONVERT` | 1.6 | a conversion to an OCP Microscaling block format | `out`, `format` |
| `REQUANT` | 1.7 | accumulator values into the output type, `round(x · m / 2^shift)` | `out`, `m`, `shift` |
| `REQUANT_CHANNELS` | 1.9 | the same, with a multiplier and a shift for each column | `in=m;s`, `out` |
| `MERGE_INIT` | 1.10 | an L2 accumulator's init, added on its first merge | `in`, `out` |

`alpha` is the MAC's sign bit, not a free scale. The replay accepts `alpha=1` or `alpha=-1` for an fp32
gemm, and only `alpha=1` for a typed one (int8 into int32); any other value is refused
(`tile_kernels.hpp`). A merge computes its partial through the same gemm, so the same holds for it.

Two kinds of op do different things:

- **Compute ops** (`MATMUL_ACCUM`, the LU kernels, the epilogues, `ACC_INIT`, the Combiner's ops)
  change values. The replay executes them.
- **Placement ops** (`L3_*`, `L2_*`, `FEED`, `DRAIN`) record where a tile was and which port it
  used, and compute nothing. The replay holds the L3 and L2 ops to the slots: it refuses a write into
  a live slot, a read of a slot that holds another tile, a release of a free slot, and a trace that
  ends with a slot neither released nor retained (`tile_program_reference.hpp`). The
  compute-schedule analyses skip them.

**Ports are the PE array's edges** (`pe_array.hpp`, as the RTL builds it). A `FEED` names the
edge a tile enters by, and a `DRAIN` the edge its result leaves by:

| Stream | Port | In the array |
|---|---|---|
| A | `FEED` on `West` | enters west, moves east |
| B | `FEED` on `North` | enters north, moves south |
| an accumulator's init (D, b, or the old C) | `FEED` on `South` | enters south, climbs north to its PE |
| the result C | `DRAIN` on `North` | moves north, leaves by the north edge |

A `DRAIN` and B's `FEED` share the name `North`; their `port_kind` (`output`, `input`) tells them
apart. Before #835 a trace's `DRAIN` said `South`, from the program model's single C-stream port;
the name changed, and no value did.

### Versions

The file states three versions, because they change for different reasons:
- **The container (`KPUTILEOPS`)** changes when a record or an operand field is added: 1.1 added
  `VALUES_ROW`, 1.2 `STREAMS`, 1.3 `type=`, and 1.4 `acc=`.
- **The op set (`OPSET`)** changes when an op is added (the table above), or when an existing op's
  meaning changes. Opset 1.8 is such a change: it adds no op, but lets `BIAS_ADD` and `ACTIVATION`
  act on a requantized operand (the bias in its accumulator type, relu on its own), so a file that
  does so needs a 1.8 reader.
- **The producer** records who wrote the file.

The container and op-set numbers are the least the file needs, not what the writer knows, so a file
stays loadable by the oldest reader that understands its content and knows its magic (since #837,
`KPUTILEOPS`). A reader checks `MIN_CONSUMER` against its own version; `PRODUCER` only says who wrote the file, and is never a requirement. A reader refuses an op it does not know, by name. It
never skips one: a skipped op would compute a wrong answer without saying so.

## The other records, for comparison

A tile-op trace says **what** was computed and **where** each tile was. It has no times. The records
with times are the flow files in a run directory (`debugging-a-machine-run.md`):

| Record | Level | Says |
|---|---|---|
| `trace.tileops` | L-B | each tile operation, in order, with the inputs' values |
| `lb.dflow/` | L-B | the program's steps and every tile's values |
| `dflow/` | L-CA | the machine's transactions (DMA, MESH, BLOCK_MOVE, STREAM, DRAIN) with their times |
| `mem.mflow`, `mem.dma<e>.mflow` | L-CA | each DMA engine's DRAM commands |
| `tflow/` | L-T1 | each tile move, timed under its slot's credit |

The trace is the program model's **tile-op layer** (`kpu-program-model.md`): the tile sequence, what
to compute. The model's other layer is the **stream-signature layer**: how each tile becomes an
element stream into the array, and when. It is computed from the tile-op layer and the space-time
mapping (`include/sw/kpu/program/stream/stream_signature.hpp`), and nothing writes it as a file.
Before #837 the two layers were called L0 and L1, which read as memory levels; neither is the L1, L2
or L3 memory.
