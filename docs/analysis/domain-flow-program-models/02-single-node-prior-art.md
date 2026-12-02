# 2. The Six Algorithms in the Prior Art (one device)

Part of [the program-model study](README.md). Each system is shown on the six algorithms of
[01](01-kpu-models.md) where it can express them. Where it cannot, the section says why. That is part of
the comparison.

**About the code.** Each snippet is written in the system's idiom, to show the *shape* and the *size* of a
program in it. The snippets are not compiled, and API details drift between versions; each section names
the version of the idiom it follows. Sizes are parameters wherever the system allows it.

| System | Model | Shown here |
|---|---|---|
| Halide | A: algorithm + schedule | 2.1 |
| TVM (tensor expressions) | A | 2.2 |
| Polyhedral: PolyBench + Pluto; Tiramisu | A, with the schedule computed | 2.3 |
| CUDA (with CUTLASS's and Hopper's additions) | B: virtual grid | 2.4 |
| cuSOLVER, cuBLAS | a library: the programs are calls | 2.5 |
| StreamIt | C: synchronous dataflow graph | 2.6 |
| Spatial | C-like: explicit memories and controllers, for accelerators | 2.7 |

---

## 2.1 Halide

The algorithm (`Func` definitions) is written once; the schedule (`tile`, `compute_at`, `parallel`, `gpu_tile`)
is written apart. Halide's first dimension is the innermost, so `C(j, i)` is row `i`, column `j`. Idiom:
Halide 16.

**matmul**
```cpp
ImageParam A(Float(32), 2), B(Float(32), 2);             // sizes come with the buffers at run time
Var i, j, io, jo, ii, ji;
RDom k(0, A.dim(0).extent());
Func C;
C(j, i) = 0.f;
C(j, i) += A(k, i) * B(j, k);
// schedule
C.update().tile(j, i, jo, io, ji, ii, 64, 64).reorder(ji, k, ii, jo, io).vectorize(ji, 8).parallel(io);
```

**chained matmul**
```cpp
Func T, E;
RDom k(0, K), n(0, N);
T(j, i) = 0.f;  T(j, i) += A(k, i) * B(j, k);
E(l, i) = 0.f;  E(l, i) += T(n, i) * D(l, n);
// schedule: T computed per 64-row strip of E, kept on chip while E's strip uses it
E.update().split(i, io, ii, 64).parallel(io);
T.compute_at(E, io);                                      // the intermediate's residency: one line
```

**3 x 3 window**
```cpp
Func Xc = BoundaryConditions::constant_exterior(X, 0.f);
RDom r(-1, 3, -1, 3);
Func Y;
Y(c, rr) = sum(Xc(c + r.x, rr + r.y));
Y.tile(c, rr, co, ro, ci, ri, 64, 32).vectorize(ci, 8).parallel(ro);
```

**softmax over rows**
```cpp
RDom j(0, N);
Func m, s, Y;
m(i) = maximum(X(j, i));
s(i) = sum(exp(X(j, i) - m(i)));
Y(jj, i) = exp(X(jj, i) - m(i)) / s(i);
m.compute_at(Y, i);  s.compute_at(Y, i);                  // both reductions per row, before the row's Y
```

**gather and scatter**
```cpp
Func G, Eout;
G(d, r) = E(d, clamp(idx(r), 0, V - 1));                  // a gather: an index expression
Eout(d, v) = E(d, v);
RDom rr(0, R);
Eout(d, clamp(idx(rr), 0, V - 1)) = G(d, rr) + U(d, rr);   // a scatter: an update over an RDom
```

**LU with partial pivoting.** Not expressible as one Halide pipeline. A pipeline is a DAG of stages whose
loop bounds are known before it runs. LU's pivot decides, at run time, which rows the next stages read. The
practical form is a host loop that calls a Halide pipeline per panel (the trailing update) and an extern
stage for `getrf`. Halide then schedules only the matmul part.

**Distributed Halide** (Denniston et al., PPoPP 2016) adds `.distribute(y)` to a schedule. It splits a
dimension across MPI ranks, and Halide derives the halo exchanges from the stage's footprint. It covers the
window and the elementwise stages; it does not change the LU picture.

---

## 2.2 TVM (tensor expressions)

`te.compute` gives the algorithm, with symbolic sizes (`te.var`), and a schedule transforms it. Idiom: TVM
0.12 `te` and its schedule. TensorIR (`tvm.script`) is the newer form with the same split.

**matmul**
```python
M, N, K = te.var("M"), te.var("N"), te.var("K")
A = te.placeholder((M, K), name="A");  B = te.placeholder((K, N), name="B")
k = te.reduce_axis((0, K), name="k")
C = te.compute((M, N), lambda i, j: te.sum(A[i, k] * B[k, j], axis=k), name="C")
s = te.create_schedule(C.op)
io, jo, ii, ji = s[C].tile(C.op.axis[0], C.op.axis[1], 32, 32)
ko, ki = s[C].split(k, 8);  s[C].reorder(io, jo, ko, ii, ki, ji);  s[C].vectorize(ji)
```

**chained matmul**
```python
k = te.reduce_axis((0, K));  n = te.reduce_axis((0, N))
T = te.compute((M, N), lambda i, j: te.sum(A[i, k] * B[k, j], axis=k))
E = te.compute((M, L), lambda i, l: te.sum(T[i, n] * D[n, l], axis=n))
s = te.create_schedule(E.op)
io, ii = s[E].split(E.op.axis[0], 32)
s[T].compute_at(s[E], io)                                  # T per 32-row strip of E
```

**3 x 3 window**
```python
Xp = topi.nn.pad(X, (1, 1), (1, 1))
ry, rx = te.reduce_axis((0, 3)), te.reduce_axis((0, 3))
Y = te.compute((H, W), lambda r, c: te.sum(Xp[r + ry, c + rx], axis=[ry, rx]))
```

**softmax over rows**
```python
j1, j2 = te.reduce_axis((0, N)), te.reduce_axis((0, N))
m = te.compute((M,), lambda i: te.max(X[i, j1], axis=j1))
e = te.compute((M, N), lambda i, j: te.exp(X[i, j] - m[i]))
s_ = te.compute((M,), lambda i: te.sum(e[i, j2], axis=j2))
Y = te.compute((M, N), lambda i, j: e[i, j] / s_[i])     # or topi.nn.softmax(X, axis=1)
```

**gather and scatter.** The gather is an index expression:
`G = te.compute((R, D), lambda r, d: E[idx[r], d])`. A scatter has no `te.compute` form, because a compute
defines each output element once. It is written in TensorIR or with `topi.scatter`, which is an
`ir_builder` loop.

**LU with partial pivoting.** Not expressible in `te`, for the same reason as Halide: no data-dependent
control across stages. TVM calls an external library (`tvm.contrib.cublas`, or LAPACK through
`extern`).

---

## 2.3 Polyhedral: PolyBench + Pluto; Tiramisu

The programmer writes plain loops in a static control part (SCoP). A polyhedral tool computes the schedule:
tiling, fusion and parallelism, as affine transformations. The schedule is the *output*, not something the
programmer writes. That is the difference from Halide, where a person writes it. Idiom: PolyBench/C 4.2
kernels; Pluto `--tile --parallel`.

**matmul** (PolyBench `gemm`)
```c
#pragma scop
for (i = 0; i < M; i++)
  for (j = 0; j < N; j++) {
    C[i][j] *= beta;
    for (k = 0; k < K; k++)
      C[i][j] += alpha * A[i][k] * B[k][j];
  }
#pragma endscop
```
Pluto tiles and parallelizes it with no further input (`polycc gemm.c --tile --parallel`).

**chained matmul** (PolyBench `2mm`)
```c
#pragma scop
for (i = 0; i < M; i++) for (j = 0; j < N; j++) {
  T[i][j] = 0;  for (k = 0; k < K; k++) T[i][j] += A[i][k] * B[k][j]; }
for (i = 0; i < M; i++) for (l = 0; l < L; l++) {
  E[i][l] = 0;  for (j = 0; j < N; j++) E[i][l] += T[i][j] * D[j][l]; }
#pragma endscop
```
Whether T stays on chip is decided by the tool's fusion heuristic (Pluto's `--fuse` modes), not written.

**3 x 3 window** (as PolyBench's `jacobi-2d`, one step)
```c
#pragma scop
for (r = 1; r < H - 1; r++)
  for (c = 1; c < W - 1; c++)
    Y[r][c] = X[r-1][c-1] + X[r-1][c] + X[r-1][c+1] + X[r][c-1] + X[r][c]
            + X[r][c+1] + X[r+1][c-1] + X[r+1][c] + X[r+1][c+1];
#pragma endscop
```

**softmax over rows.** Affine: a max loop, a sum loop and a divide loop per row. The `exp` is an opaque
call inside an affine statement, which is allowed.

**gather and scatter.** Not a SCoP. `E[idx[r]][d]` is an indirect access, and polyhedral analysis needs
affine subscripts. Tools overapproximate it, or leave the loop untransformed.

**LU.** *Without* pivoting it is a classic polyhedral kernel (PolyBench `lu`):
```c
#pragma scop
for (i = 0; i < N; i++) {
  for (j = 0; j < i; j++) { for (k = 0; k < j; k++) A[i][j] -= A[i][k] * A[k][j];  A[i][j] /= A[j][j]; }
  for (j = i; j < N; j++)   for (k = 0; k < i; k++) A[i][j] -= A[i][k] * A[k][j];
}
#pragma endscop
```
*With* partial pivoting it is not a SCoP. The row swap depends on a value computed in the loop.

**Tiramisu** (Baghdadi et al., CGO 2019) is a polyhedral compiler with a *written* schedule, and it targets
distributed memory. A schedule can tag a loop level for distribution (`tag_distribute_level`), and the
programmer adds explicit `send` and `receive` computations whose placement the polyhedral model checks. Its
distributed matmul and stencils are the closest prior art to Model A with explicit communication.

---

## 2.4 CUDA

The programmer writes one thread block's work on a virtual grid; the hardware's block scheduler folds the
grid onto the SMs at run time, in an order the program does not control. Idiom: CUDA 12.

**matmul** (the shared-memory tiling every CUDA course teaches)
```cuda
template <int T>
__global__ void matmul(const float* A, const float* B, float* C, int M, int N, int K) {
  __shared__ float As[T][T], Bs[T][T];
  int r = blockIdx.y * T + threadIdx.y, c = blockIdx.x * T + threadIdx.x;
  float acc = 0.f;
  for (int k0 = 0; k0 < K; k0 += T) {
    As[threadIdx.y][threadIdx.x] = (r < M && k0 + threadIdx.x < K) ? A[r * K + k0 + threadIdx.x] : 0.f;
    Bs[threadIdx.y][threadIdx.x] = (c < N && k0 + threadIdx.y < K) ? B[(k0 + threadIdx.y) * N + c] : 0.f;
    __syncthreads();
    for (int k = 0; k < T; ++k) acc += As[threadIdx.y][k] * Bs[k][threadIdx.x];
    __syncthreads();
  }
  if (r < M && c < N) C[r * N + c] = acc;
}
// launch: matmul<16><<<dim3((N + 15) / 16, (M + 15) / 16), dim3(16, 16)>>>(A, B, C, M, N, K);
```
Reuse is stated *within* a block (`As`, `Bs`). Reuse *across* blocks, a tile of A read by every block in
its row, depends on L2 and on the order in which the scheduler runs the blocks. The program does not
control that order. What production code does about it:
- **Threadblock swizzling** (CUTLASS's `GemmIdentityThreadblockSwizzle` and its relatives) remaps
  `blockIdx` so that blocks running together share A and B tiles in L2. It is a hand-written fold.
- **Stream-K** (Osama et al., PPoPP 2023) splits the k loop across SMs to fix *wave quantization*: the last
  wave of blocks leaves SMs idle when the block count is not a multiple of the SM count.
- **Thread block clusters** (Hopper, `__cluster_dims__(2, 1, 1)`) let a group of blocks be co-scheduled
  and read each other's shared memory (distributed shared memory). A locality unit the program can name.

All three exist because the dynamic, locality-blind block scheduler leaves efficiency on the table. Each
recovers part of it by letting the program say more about placement.

**chained matmul.** Two launches with T in global memory, or one fused kernel per row strip of E that
computes T's strip into shared memory (FlashAttention's structure, with a softmax between the two gemms).
The fused form is where the performance is, and it is written entirely by hand.

**3 x 3 window**
```cuda
template <int T>
__global__ void box3(const float* X, float* Y, int H, int W) {
  __shared__ float s[T + 2][T + 2];                      // the block's tile plus a 1-deep halo
  int r = blockIdx.y * T + threadIdx.y, c = blockIdx.x * T + threadIdx.x;
  for (int dy = threadIdx.y; dy < T + 2; dy += T)
    for (int dx = threadIdx.x; dx < T + 2; dx += T) {
      int rr = blockIdx.y * T + dy - 1, cc = blockIdx.x * T + dx - 1;
      s[dy][dx] = (rr >= 0 && rr < H && cc >= 0 && cc < W) ? X[rr * W + cc] : 0.f;
    }
  __syncthreads();
  if (r < H && c < W) {
    float acc = 0.f;
    for (int a = 0; a < 3; ++a) for (int b = 0; b < 3; ++b) acc += s[threadIdx.y + a][threadIdx.x + b];
    Y[r * W + c] = acc;
  }
}
```
Each block reloads its halo from global memory. The halo is not exchanged between blocks; on a GPU it is
re-read through L2.

**softmax over rows** (one block per row; warp shuffles for the reductions)
```cuda
__global__ void softmax(const float* X, float* Y, int N) {
  const float* x = X + blockIdx.x * N;  float* y = Y + blockIdx.x * N;
  float m = -INFINITY;
  for (int j = threadIdx.x; j < N; j += blockDim.x) m = fmaxf(m, x[j]);
  m = block_reduce_max(m);                                // shuffles + shared memory, ~10 lines
  float s = 0.f;
  for (int j = threadIdx.x; j < N; j += blockDim.x) s += __expf(x[j] - m);
  s = block_reduce_sum(s);
  for (int j = threadIdx.x; j < N; j += blockDim.x) y[j] = __expf(x[j] - m) / s;
}
```

**gather and scatter**
```cuda
__global__ void gather_update(float* E, const int* idx, const float* U, int R, int D) {
  int r = blockIdx.y, d = blockIdx.x * blockDim.x + threadIdx.x;
  if (d < D) { float g = E[idx[r] * D + d];  E[idx[r] * D + d] = g + U[r * D + d]; }   // atomicAdd if idx repeats
}
```

**LU with partial pivoting.** In practice, nobody writes it as a CUDA kernel: it is a library call (2.5). A
hand-written version follows Model B's structure: a host loop over panels, with kernels for the panel
(`idamax` reduction, swap, scale), the row swaps, the triangular solve and the trailing gemm.

---

## 2.5 cuSOLVER and cuBLAS

The programs are calls. The library owns the schedule, the tiling and the placement. Idiom: CUDA 12.

```c
// matmul
cublasSgemm(h, CUBLAS_OP_N, CUBLAS_OP_N, N, M, K, &one, B, N, A, K, &zero, C, N);   // column-major view
// chained matmul: two calls, T in device memory
cublasSgemm(h, ..., A, B, T);  cublasSgemm(h, ..., T, D, E);
// LU with partial pivoting
cusolverDnDgetrf_bufferSize(sh, N, N, A, N, &lwork);
cusolverDnDgetrf(sh, N, N, A, N, work, ipiv, info);
```
The window, softmax and gather/scatter are not in these libraries: they come from cuDNN (convolution,
softmax), or are hand-written. The library is the extreme of "the binder decides everything". One line per
algorithm, and nothing about placement or reuse is visible or changeable.

**cusolverMg** (multi-GPU) shows how a library exposes distribution once memory is distributed:
```c
cusolverMgCreateDeviceGrid(&grid, 1, nDevices, devices, CUDALIBMG_GRID_MAPPING_COL_MAJOR);
cusolverMgCreateMatrixDesc(&descA, N, N, N, T_A, CUDA_R_64F, grid);   // 1D column block-cyclic, block T_A
cusolverMgGetrf(mh, N, N, d_A, 1, 1, descA, d_ipiv, CUDA_R_64F, d_work, lwork, &info);
```
The caller chooses a device grid and a block size. The distribution is a descriptor (block-cyclic over the
grid), as in ScaLAPACK ([03](03-distributed-matmul-lu.md)). Only 1D column block-cyclic is supported, which
limits LU's scalability; 2D block-cyclic is what ScaLAPACK uses.

---

## 2.6 StreamIt

Programs are graphs of filters with static rates: each `work` pops, peeks and pushes a fixed number of items.
The compiler schedules the graph statically (synchronous dataflow). Idiom: StreamIt 2.1.

**matmul** (after the StreamIt benchmark `MatrixMult`)
```
float->float pipeline MatMul(int M, int K, int N) {
  add RearrangeDuplicateBoth(M, K, N);      // replicate A's rows and B's columns into (row, col) pairs
  add MultiplyAccumulateParallel(K, M * N); // a splitjoin of dot-product filters
}
float->float filter DotProduct(int K) {
  work pop 2 * K push 1 {
    float s = 0;
    for (int k = 0; k < K; k++) s += pop() * pop();
    push(s);
  }
}
```
Reuse is expressed as *duplication* in the stream (`RearrangeDuplicateBoth`). Each element is copied as
many times as it is used, and the compiler's fusion and buffer optimizations recover the sharing.

**3 x 3 window**: a filter with a `peek` window over a row-major stream:
```
float->float filter Box3(int W) {
  work pop 1 peek 2 * W + 3 push 1 {
    float s = 0;
    for (int a = 0; a < 3; a++) for (int b = 0; b < 3; b++) s += peek(a * W + b);
    push(s);  pop();
  }
}
```
`peek` is a sliding window: the compiler keeps 2W + 3 items live. That is a window in Model C's sense, sized
by the program.

**softmax over rows**: a filter that pops a whole row (`pop N push N`) and keeps it in its own state for
the two passes. Static rates require N fixed per instance.

**gather and scatter.** Not expressible with static rates: which item is read depends on `idx`. It needs a
filter holding all of E in its state, and then the graph no longer carries the data movement.

**LU.** A poor fit. The pivot is a control decision that changes which rows flow where. StreamIt's teleport
messaging can deliver it out of band, but the rates of the downstream filters cannot change with it.

---

## 2.7 Spatial

Spatial (Koeplinger et al., PLDI 2018) is an embedded language for accelerators. The programmer declares the
memories (`DRAM`, `SRAM`, `Reg`, `LineBuffer`), moves tiles between them explicitly, and writes nested
controllers (`Foreach`, `Reduce`, `MemReduce`) with parallelization factors. The compiler pipelines the
controllers. Idiom: Spatial 1.1.

**matmul**
```scala
val a = DRAM[T](M, K);  val b = DRAM[T](K, N);  val c = DRAM[T](M, N)
Accel {
  Foreach(M by TM par 2, N by TN) { (i, j) =>
    val tc = SRAM[T](TM, TN)
    MemReduce(tc)(K by TK) { k =>                     // accumulate partial tiles over k
      val ta = SRAM[T](TM, TK);  val tb = SRAM[T](TK, TN);  val p = SRAM[T](TM, TN)
      ta load a(i :: i + TM, k :: k + TK)
      tb load b(k :: k + TK, j :: j + TN)
      Foreach(TM by 1, TN by 1 par 16) { (ii, jj) =>
        p(ii, jj) = Reduce(Reg[T])(TK by 1) { kk => ta(ii, kk) * tb(kk, jj) } { _ + _ }
      }
      p
    } { _ + _ }
    c(i :: i + TM, j :: j + TN) store tc
  }
}
```
Every memory and every transfer is written, and the tile sizes and `par` factors are parameters. A design
sweep changes them.

**3 x 3 window**: a `LineBuffer` (2 rows) and a 3 x 3 `ShiftRegister`, the standard hardware structure, are
library memories:
```scala
val lb = LineBuffer[T](3, W);  val sr = RegFile[T](3, 3)
Foreach(H by 1) { r =>
  lb load x(r, 0 :: W)
  Foreach(W by 1) { c =>
    Foreach(3 by 1 par 3) { a => sr(a, *) <<= lb(a, c) }
    y(r, c) = Reduce(Reg[T])(3 by 1, 3 by 1) { (a, b) => sr(a, b) } { _ + _ }
  }
}
```

**softmax over rows**: two `Reduce`s over an on-chip row (`SRAM`), then a `Foreach` to normalize: about 10
lines.

**gather and scatter**: native, with DRAM gathers by an address SRAM (`g gather e(addrs, R)`) and scatters
(`e(addrs, R) scatter g`).

**LU**: expressible, since Spatial controllers allow data-dependent conditions (an `FSM`, or a `Reduce` to
find the pivot and an `if` to swap). The control is explicit hardware: a panel loop, a pivot search, a swap
and an update, each a controller.

---

## 2.8 What the prior art shows

| | matmul | chained | 3 x 3 window | softmax | gather / scatter | LU (pivoting) |
|---|---|---|---|---|---|---|
| Halide | 7 lines | 6 | 5 | 6 | 5 | host loop + extern |
| TVM `te` | 7 | 6 | 3 | 5 | gather only (1) | library |
| Polyhedral (SCoP) | 6, schedule computed | 4 | 4 | ~8 | not affine | not affine (no pivoting: 4) |
| CUDA | 14 + launch | hand-fused or 2 launches | 16 | 10 + 2 helpers | 4 | library / host loop |
| cuSOLVER / cuBLAS | 1 call | 2 calls | (cuDNN) | (cuDNN) | (hand-written) | 2 calls |
| StreamIt | 11 + 2 helper filters | duplicated streams | 7 | stateful filter | not static | poor fit |
| Spatial | 16 | explicit SRAMs | 8 | ~10 (est.) | native | explicit controllers |

(Code lines as written here, comments excluded; "est." where the program is described, not shown.)

The pattern, for the KPU question:
- **Separating algorithm from schedule (Halide, TVM, Tiramisu)** gives the shortest algorithms and keeps
  placement and residency in one place, the schedule. None of them handles LU's pivot; Tiramisu is the only
  one with explicit distributed communication.
- **The virtual grid (CUDA)** is natural per block. Cross-block reuse and placement fall to a scheduler
  that does not know them. Swizzles, Stream-K and clusters are the patches.
- **Libraries (cuSOLVER)** give the shortest programs and the least control. On distributed memory they
  must expose a descriptor: the distribution comes back into the interface.
- **Dataflow (StreamIt)** handles windows and pipelines elegantly. It does not handle indirection or
  data-dependent control.
- **Explicit-memory languages (Spatial)** express everything, including LU, at the cost of naming every
  memory and transfer. That is close to the bound CSP format's level of detail, with parameters kept.
