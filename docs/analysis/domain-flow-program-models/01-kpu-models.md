# 1. The Six Algorithms in the Three KPU Program Models

Part of [the program-model study](README.md). The models are those of
`docs/plans/parametric-domain-flow-program.md` §3:

- **A:** an algorithm, and a schedule written apart from it (the Halide model);
- **B:** a kernel on a virtual tile grid, folded onto the mesh by a binder (the SIMT model);
- **C:** a stream graph with windows, mapped by placement rules (the dataflow model).

**The rules every program here follows:**
- No matrix size and no machine value appears. **Program parameters** (M, N, K, …) and **hardware
  parameters** (`mesh P x Q`, `l3 slots S`, `l2 slots S2`) are names. **Schedule parameters** (tile T, …)
  are names, written by the programmer or chosen by the binder.
- Every residency is stated: a `hold`, a slot, or a `window`. Every inter-node movement is stated or
  follows from a stated stream, broadcast, reduction or halo.
- The syntax is a sketch. It is consistent within each model, so programs can be compared, but there is no
  parser for it.

**Notation.** A block is a T x T tile. `i, j, k` index blocks unless an element index is meant.
`mesh P x Q` has nodes `(p, q)`. A *row* of the mesh is the nodes with one `p`.

---

## 1.1 matmul: C = A · B (P1)

**Model A**
```
func matmul(A: tensor[M, K], B: tensor[K, N]) -> C: tensor[M, N] {
  C[i, j] = sum over k of A[i, k] * B[k, j]
}
schedule matmul on kpu(mesh P x Q, l3 slots S) with tile T {
  tile     C in T x T blocks, the sum over k in steps of T
  place    C block (i, j) on node (i mod P, j mod Q)          // block-cyclic owners
  order    k outermost, then each node's (i, j) blocks         // SUMMA
  stream   A[:, k] along the mesh rows, B[k, :] along the mesh columns
  hold     the received A[i, k] for every C block (i, j) its node owns   // N/(T·Q) uses
  hold     the received B[k, j] for every C block (i, j) its node owns   // M/(T·P) uses
  require  live tiles per node <= S
}
```
12 lines. The reuse factors in the comments are what the binder derives; the programmer can write them as
checks (`require uses(A[i,k]) = N/(T·Q)`).

**Model B**
```
kernel matmul(A, B, C) on grid(M / T, N / T) with tile T {
  node (r, c) {
    slot a, b, acc
    acc = 0
    for k in 0 .. K / T {
      a = receive A[r, k] from west;  forward east
      b = receive B[k, c] from north; forward south
      acc += gemm(a, b)
    }
    send acc to C[r, c] at the south edge
  }
}
launch matmul on kpu(mesh P x Q, l3 slots S)
  fold (r, c) onto node (r mod P, c mod Q), in k order
```
14 lines. The body is one output block's work: the systolic order on a virtual grid as large as C. When the
fold places several virtual nodes on one physical node, the `receive A[r, k]` of virtual nodes (r, c) and
(r, c + Q) are the same tile. The binder must merge them into one receive with two uses. That merge is the
reuse. The program does not state it; the fold produces it.

**Model C**
```
graph matmul(A: [M, K], B: [K, N]) -> C: [M, N] with tile T {
  a  = read A in row panels
  b  = read B in column panels
  ap = window(a, K / T tiles, N / T uses)
  bk = broadcast(b, along columns)
  c  = gemm(ap, bk), accumulated over k
  write c to C
}
map matmul onto kpu(mesh P x Q, l3 slots S) {
  ap on the owner of its row panel;  gemm on the owner of C (block-cyclic)
}
```
11 lines. The window `ap` states the reuse. The order in which C blocks are computed is not written: each
node's sequencer runs a gemm as soon as its window and its broadcast tile are present.

---

## 1.2 chained matmul: E = (A · B) · D (P8)

The intermediate T = A · B lives only in the nodes. It is never stored to DRAM.

**Model A**
```
func chained(A: tensor[M, K], B: tensor[K, N], D: tensor[N, L]) -> E: tensor[M, L] {
  T[i, j] = sum over k of A[i, k] * B[k, j]
  E[i, l] = sum over j of T[i, j] * D[j, l]
}
schedule chained on kpu(mesh P x Q, l3 slots S) with tile Tt {
  T        as matmul's schedule: block (i, j) on node (i mod P, j mod Q)
  E        block (i, l) on node (i mod P, l mod Q)
  keep     T in the nodes                                     // temp: never stored
  order    T's block row i, then E's block row i              // a row of T is consumed while held
  stream   T[i, j] along mesh row (i mod P), D[j, :] along the mesh columns
  hold     T[i, j] for every E block (i, l) its row owns      // L/(Tt·Q) uses
  require  live tiles per node <= S
}
```

**Model B**
```
kernel chained(A, B, D, E) on grid(M / T, L / T) with tile T {
  node (r, c) {
    slot a, b, t, d, acc
    acc = 0
    for j in 0 .. N / T {
      t = 0
      for k in 0 .. K / T {                          // T[r, j], recomputed per (r, c) ...
        a = receive A[r, k];  b = receive B[k, j];  t += gemm(a, b)
      }
      d = receive D[j, c] from north; forward south
      acc += gemm(t, d)
    }
    send acc to E[r, c] at the south edge
  }
}
launch chained on kpu(mesh P x Q, l3 slots S)
  fold (r, c) onto node (r mod P, c mod Q)
  share T[r, j] across the c of one row                // ... unless the fold shares it
```
Model B's per-output body recomputes T[r, j] for every c. Avoiding that needs the `share` clause: a program
statement about the fold, which is the schedule leaking back into the kernel. CUDA has the same choice:
fuse and recompute, or run two kernels with T in global memory.

**Model C**
```
graph chained(A: [M, K], B: [K, N], D: [N, L]) -> E: [M, L] with tile T {
  t  = gemm(window(read A in row panels, K / T, N / T), broadcast(read B in column panels, along columns))
  tw = window(t, N / T tiles, L / T uses)            // T's row panel, held for every E column
  e  = gemm(tw, broadcast(read D in column panels, along columns))
  write e to E
}
map chained onto kpu(mesh P x Q, l3 slots S) {
  t and tw on the owner of T (block-cyclic);  e on the owner of E
}
```
Model C states the intermediate's residency directly, as the window `tw`.

---

## 1.3 3 x 3 window: Y = the 3 x 3 box sum of X, zero outside (P2)

**Model A**
```
func box3(X: tensor[H, W]) -> Y: tensor[H, W] {
  Y[r, c] = sum over dr, dc in -1 .. 1 of X[r + dr, c + dc]       // X is 0 outside its bounds
}
schedule box3 on kpu(mesh P x Q, l3 slots S) with tile T {
  tile     X, Y in T x T blocks
  place    blocks blocked over the mesh: node (i·P·T / H, j·Q·T / W)   // neighbours' blocks one hop away
  halo     each X block's edge rows and columns, 1 deep, to its 4 neighbours (corners via 2 hops)
  hold     each X block until its 4 halos are sent and its Y block is computed   // 5 uses
  require  live tiles per node <= S
}
```
The placement is *blocked*, not cyclic. Cyclic would put a block's neighbours on different nodes and
stretch every halo across the mesh. The program states this choice; the machine's size does not appear in
it.

**Model B**
```
kernel box3(X, Y) on grid(H / T, W / T) with tile T {
  node (r, c) {
    slot x, n, s, e, w, ne, nw, se, sw
    x = load X[r, c]
    send x's top row north, bottom row south, left column west, right column east
    n = receive from north; s = from south; e = from east; w = from west    // 0 at the grid's edge
    ne, nw, se, sw = receive corners                                         // forwarded by n and s
    store box3(x, n, s, e, w, ne, nw, se, sw) to Y[r, c]
  }
}
launch box3 on kpu(mesh P x Q, l3 slots S)
  fold (r, c) onto node (r·P·T / H, c·Q·T / W)       // blocked: a cyclic fold sends halos far
```
The kernel is natural to write. The fold must be blocked. With a cyclic fold the virtual neighbours (r, c)
and (r, c + 1) sit on different physical nodes, Q - 1 hops apart at the wrap. The binder has to know this,
or the program has to say it.

**Model C**
```
graph box3(X: [H, W]) -> Y: [H, W] with tile T {
  x  = read X in blocks
  h  = halo(x, depth 1, neighbours 8)                // a stencil window
  y  = box3(x, h)
  write y to Y
}
map box3 onto kpu(mesh P x Q, l3 slots S) { blocks blocked over the mesh }
```

---

## 1.4 row reduction, then broadcast: softmax over rows (P3)

**Model A**
```
func softmax(X: tensor[M, N]) -> Y: tensor[M, N] {
  m[i]    = max over j of X[i, j]
  s[i]    = sum over j of exp(X[i, j] - m[i])
  Y[i, j] = exp(X[i, j] - m[i]) / s[i]
}
schedule softmax on kpu(mesh P x Q, l3 slots S) with tile T {
  tile     X, Y in T x T blocks;  m, s in T-row vectors
  place    block (i, j) on node (i mod P, j mod Q)
  reduce   m, then s, along each mesh row: chained west, one hop a step
  broadcast m, then s, back east along the row
  hold     each X block across the three passes            // 3 uses: max, sum, normalize
  require  live tiles per node <= S
}
```

**Model B**
```
kernel softmax(X, Y) on grid(M / T, N / T) with tile T {
  node (r, c) {
    slot x, m, s
    x = load X[r, c]
    m = rowmax(x);  m = max(m, receive m from east);  send m west;  m = receive m from west (broadcast)
    s = rowsum(exp(x - m));  s += receive s from east;  send s west;  s = receive s from west
    store exp(x - m) / s to Y[r, c]
  }
}
launch softmax on kpu(mesh P x Q, l3 slots S) fold (r, c) onto node (r mod P, c mod Q)
```
The chain along a row is written as neighbour messages on the virtual grid. After a cyclic fold, virtual
"east" is a physical hop only when the fold keeps row neighbours adjacent. The same issue as the halo.

**Model C**
```
graph softmax(X: [M, N]) -> Y: [M, N] with tile T {
  x  = window(read X in blocks, 1 tile, 3 uses)
  m  = broadcast(reduce(rowmax(x), max, along rows), along rows)
  s  = broadcast(reduce(rowsum(exp(x - m)), +, along rows), along rows)
  write exp(x - m) / s to Y
}
map softmax onto kpu(mesh P x Q, l3 slots S) { blocks block-cyclic; reductions chained along mesh rows }
```

---

## 1.5 gather and scatter by an index (P4)

G = the rows of E selected by `idx`; then E's selected rows are updated with U and written back.

**Model A**
```
func gather_update(E: tensor[V, D], idx: index[R], U: tensor[R, D]) -> E {
  G[r, :]      = E[idx[r], :]
  E[idx[r], :] = G[r, :] + U[r, :]
}
schedule gather_update on kpu(mesh P x Q, l3 slots S) with tile T {
  gather   E's rows by idx at the DMA engines, into T-row blocks of G    // the mesh sees whole tiles
  place    G, U block (r, d) on node (r mod P, d mod Q)
  scatter  each updated block back by idx at the DMA engines
  require  live tiles per node <= S
}
```
The indirection stays at the DMA. The mesh schedule is static and affine. Only the addresses depend on
data.

**Model B**
```
kernel gather_update(E, idx, U) on grid(R / T, D / T) with tile T {
  node (r, c) {
    slot g, u
    g = gather E rows idx[r·T .. r·T + T], columns c   // a DMA gather
    u = load U[r, c]
    scatter g + u to E rows idx[r·T .. r·T + T], columns c
  }
}
launch gather_update on kpu(mesh P x Q, l3 slots S) fold (r, c) onto node (r mod P, c mod Q)
```

**Model C**
```
graph gather_update(E: [V, D], idx: [R], U: [R, D]) -> E with tile T {
  g = gather(E, by idx, in T-row blocks)
  write g + read U in blocks to E, scattered by idx
}
map gather_update onto kpu(mesh P x Q, l3 slots S) { blocks block-cyclic; gathers at the edge DMA engines }
```
All three models give a short program here, because the hard part (the indirection) stays inside one
resource, the DMA engine.

---

## 1.6 LU with partial pivoting

**Model A**
```
func lu(A: tensor[N, N]) -> (A, piv) {                  // L and U overwrite A; right-looking, blocked
  for each panel p {
    piv[p], A[p.., p] = getrf(A[p.., p])                 // the pivot is found here, at run time
    A[p, p+1..]       = trsm(L[p, p], laswp(A[p, p+1..], piv[p]))
    A[p.., p+1..]     = laswp(A[p.., p+1..], piv[p])     // the swap reaches every column block
    A[p+1.., p+1..]  -= A[p+1.., p] * A[p, p+1..]        // the trailing update: a matmul
  }
}
schedule lu on kpu(mesh P x Q, l3 slots S) with tile T {
  place    block (i, j) on node (i mod P, j mod Q)       // 2D block-cyclic, as ScaLAPACK
  panel    p factored on mesh column (p mod Q)
  stream   piv[p] from that column along every mesh row   // the escape: a value, not a time
  stream   L[p.., p] along the mesh rows, U[p, p+1..] along the mesh columns
  trailing the update as matmul's schedule, over blocks (p+1.., p+1..)
  order    panels in sequence; panel p + 1 may start once its column is updated   // look-ahead depth 1
  require  live tiles per node <= S
}
```
The time map is affine within a panel and sequenced across panels. `piv[p]` is the one data-dependent value.
It is streamed, as a value, to every node whose rows it swaps. The look-ahead line is a schedule choice
that ScaLAPACK's `pdgetrf` fixes internally and HPL exposes as a parameter (its look-ahead depth).

**Model B**
```
host lu(A, piv) with tile T {
  for p in 0 .. N / T {
    launch getrf_panel(A, piv, p)      on grid(N / T - p, 1)         // a column of virtual nodes
    launch swap(A, piv, p)             on grid(N / T - p, N / T - p)
    launch trsm_row(A, p)              on grid(1, N / T - p - 1)
    launch matmul(A[p+1.., p], A[p, p+1..], A[p+1.., p+1..], -1) on grid(N / T - p - 1, N / T - p - 1)
  }
}
kernel getrf_panel(A, piv, p) on grid(R, 1) {
  node (r, 0) {
    slot a;  a = load A[p + r, p]
    for each column e of the panel {
      v = max |a[:, e]|;  v = reduce max along the column, with its row     // the pivot search
      swap rows with the winner;  scale;  update a's trailing columns
    }
    store a;  if r == 0: store the panel's pivots to piv[p]
  }
}
launch * on kpu(mesh P x Q, l3 slots S) fold (r, c) onto node ((r + p) mod P, (c + p) mod Q)
```
Model B handles data-dependent control well: it is ordinary control flow. The cost is structural. Four
launches per panel, each a new virtual grid, and the folds have to keep blocks where the previous launch
left them (the `+ p` in the fold). Otherwise every launch moves the matrix. The library implementations do
exactly this: cuSOLVER's per-panel kernels, and MAGMA's hybrid CPU/GPU panels.

**Model C**
```
graph lu(A: [N, N]) -> (A, piv) with tile T {
  col    = read A in column panels
  f, piv = getrf(col)                                   // piv: a token stream, one per panel
  rows   = laswp(read A in row panels, piv)             // consumes each panel's tokens as they arrive
  u      = trsm(f, rows)
  trail  = gemm(window(f, 1 panel, N / T uses), broadcast(u, along columns)), subtracted
  write f, u, trail back to A, and feed trail into the next panel's col
}
map lu onto kpu(mesh P x Q, l3 slots S) { blocks 2D block-cyclic; getrf on the panel's mesh column }
```
The pivot is native as a token. The feedback `trail → col` makes the graph cyclic. The order across panels
is decided at run time by credits, so look-ahead happens without being written. L-B has to choose one
order to define the values, and the other levels must reach the same values in their own orders.

---

## 1.7 What the programs show

| Algorithm | A | B | C |
|---|---|---|---|
| matmul | 12 lines; reuse stated as holds | 14; reuse produced by the fold's merges | 11; reuse stated as a window |
| chained matmul | 13; the intermediate kept by `keep` + `hold` | 18; recomputes T unless the fold `share`s it | 9; the intermediate is a window |
| 3 x 3 window | 10; blocked placement and halo stated | 12; the fold must be blocked | 7; a halo window |
| softmax | 13; chained reduce and broadcast stated | 10; neighbour messages; adjacency depends on the fold | 7 |
| gather / scatter | 10; indirection at the DMA | 9 | 5 |
| LU | 17; pivot escape, look-ahead written | 19; 4 launches per panel, folds aligned to `p` | 9; cyclic graph, look-ahead implicit |

(Code lines as written in this file; comments and blank lines excluded.)

- **A** is the most explicit. Placement, order, streams and reuse are each one line, and each can be
  checked at binding. It is the longest for regular algorithms, and the escape for LU is a special form.
- **B** reads most naturally per node. It hides placement and reuse in the fold, so the binder decides them
  and has to report them. Where neighbours matter (halo, chained reductions, LU's aligned launches), the
  program has to say something about the fold anyway.
- **C** is the shortest and handles LU's dynamism natively. Its order is decided at run time, so the least
  can be proved before the run, and L-B has to fix an order of its own.

Every model has to say **how blocks are distributed over the mesh**: cyclic for load balance in matmul and
LU, blocked for the halo. That is the question 03 and 04 take up: how MPI and its descendants make the
distribution algebraic.
