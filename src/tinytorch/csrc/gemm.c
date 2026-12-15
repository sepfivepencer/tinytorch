/*
 * TinyTorch GEMM core:  C = A @ B   (float32, row-major, C is overwritten)
 *
 *   A: M x K (row stride lda)   B: K x N (row stride ldb)   C: M x N (row stride ldc)
 *
 * Three variants, each a step on the road to a fast matrix multiply:
 *
 *   tt_sgemm_naive    textbook i-j-k triple loop. B is walked down a column, so every
 *                     inner step touches a new cache line: memory bound.
 *   tt_sgemm_blocked  BLIS-style blocking + packing with a scalar micro-kernel.
 *   tt_sgemm          same blocking, SIMD micro-kernel, split over threads.
 *
 * Blocking (Goto / BLIS):
 *
 *   for jc in N step NC:                    B panel  (KC x NC) lives in L3
 *     for pc in K step KC:
 *       pack B[pc:pc+KC, jc:jc+NC] -> Bp    (NR-wide column slivers, contiguous)
 *       for ic in M step MC:                A block  (MC x KC) lives in L2   <- threads
 *         pack A[ic:ic+MC, pc:pc+KC] -> Ap  (MR-tall row slivers, contiguous)
 *         for jr in NC step NR:             B sliver (KC x NR) lives in L1
 *           for ir in MC step MR:
 *             micro-kernel: C[MR x NR] += Ap_sliver (MR x KC) @ Bp_sliver (KC x NR)
 *
 * The micro-kernel keeps an MR x NR tile of C in registers for the whole KC loop and
 * performs MR*NR multiply-adds per MR + NR floats loaded: that ratio is what makes the
 * kernel compute bound instead of memory bound.
 *
 * SIMD is written with GCC/Clang vector extensions, so the same code becomes AVX/AVX2
 * on x86 and NEON on ARM (Apple silicon) without intrinsics.
 */
#include <pthread.h>
#include <stdlib.h>
#include <string.h>

/* Vector width in floats: 16 with AVX-512, else 8 (AVX2; on NEON the compiler splits an
 * 8-float vector into two 4-float registers). The micro-tile is MR x NR = 6 x (2 vectors),
 * i.e. 12 accumulator registers. */
#if defined(__AVX512F__)
#define VW 16
#else
#define VW 8
#endif
#define MR 6
#define NR (2 * VW)
#define KC 256
#define MC 72   /* multiple of MR */
#define NC 4032 /* multiple of NR */
#define MAX_THREADS 64

typedef float vf __attribute__((vector_size(VW * sizeof(float))));

static int imin(int a, int b) { return a < b ? a : b; }

/* ------------------------------------------------------------------ naive */
void tt_sgemm_naive(int M, int N, int K, const float *A, int lda, const float *B, int ldb,
                    float *C, int ldc) {
    for (int i = 0; i < M; i++)
        for (int j = 0; j < N; j++) {
            float acc = 0.0f;
            for (int p = 0; p < K; p++) acc += A[i * lda + p] * B[p * ldb + j];
            C[i * ldc + j] = acc;
        }
}

/* ------------------------------------------------------------------ packing */
/* A block (mc x kc) -> slivers of MR rows; inside a sliver, element (r, p) is at p*MR + r.
 * Rows past mc are zero, so the micro-kernel never needs a bounds check. */
static void pack_a(int mc, int kc, const float *A, int lda, float *Ap) {
    for (int i = 0; i < mc; i += MR) {
        int mr = imin(MR, mc - i);
        for (int p = 0; p < kc; p++) {
            for (int r = 0; r < mr; r++) Ap[r] = A[(i + r) * lda + p];
            for (int r = mr; r < MR; r++) Ap[r] = 0.0f;
            Ap += MR;
        }
    }
}

/* B panel (kc x nc) -> slivers of NR columns; inside a sliver, (p, c) is at p*NR + c. */
static void pack_b(int kc, int nc, const float *B, int ldb, float *Bp) {
    for (int j = 0; j < nc; j += NR) {
        int nr = imin(NR, nc - j);
        for (int p = 0; p < kc; p++) {
            const float *row = B + p * ldb + j;
            if (nr == NR) {
                memcpy(Bp, row, NR * sizeof(float));
            } else {
                for (int c = 0; c < nr; c++) Bp[c] = row[c];
                for (int c = nr; c < NR; c++) Bp[c] = 0.0f;
            }
            Bp += NR;
        }
    }
}

/* ------------------------------------------------------------------ micro-kernels */
/* Write back an MR x NR register tile, clipped to the real mr x nr edge. */
static void store_tile(const float *t, int mr, int nr, float *C, int ldc) {
    for (int r = 0; r < mr; r++)
        for (int c = 0; c < nr; c++) C[r * ldc + c] += t[r * NR + c];
}

/* Scalar kernel: same blocking, one multiply-add at a time. Vectorisation is switched
 * off explicitly so the benchmark shows what SIMD alone buys. */
#if defined(__clang__)
static void kernel_scalar(int kc, const float *a, const float *b, float *C, int ldc, int mr,
                          int nr) {
    float t[MR * NR] = {0};
    for (int p = 0; p < kc; p++) {
#pragma clang loop vectorize(disable) interleave(disable)
        for (int r = 0; r < MR; r++) {
            float ar = a[p * MR + r];
#pragma clang loop vectorize(disable) interleave(disable)
            for (int c = 0; c < NR; c++) t[r * NR + c] += ar * b[p * NR + c];
        }
    }
    store_tile(t, mr, nr, C, ldc);
}
#else
__attribute__((optimize("no-tree-vectorize"))) static void
kernel_scalar(int kc, const float *a, const float *b, float *C, int ldc, int mr, int nr) {
    float t[MR * NR] = {0};
    for (int p = 0; p < kc; p++)
        for (int r = 0; r < MR; r++) {
            float ar = a[p * MR + r];
            for (int c = 0; c < NR; c++) t[r * NR + c] += ar * b[p * NR + c];
        }
    store_tile(t, mr, nr, C, ldc);
}
#endif

/* SIMD kernel: 6 rows x 2 vectors = 12 accumulator registers. Per step p: load 2
 * vectors of B, broadcast 6 scalars of A, 12 fused multiply-adds. */
static void kernel_simd(int kc, const float *a, const float *b, float *C, int ldc, int mr,
                        int nr) {
    vf c00 = {0}, c01 = {0}, c10 = {0}, c11 = {0}, c20 = {0}, c21 = {0};
    vf c30 = {0}, c31 = {0}, c40 = {0}, c41 = {0}, c50 = {0}, c51 = {0};
    for (int p = 0; p < kc; p++) {
        vf b0, b1;
        memcpy(&b0, b, sizeof b0); /* unaligned-safe vector load */
        memcpy(&b1, b + VW, sizeof b1);
        c00 += a[0] * b0; c01 += a[0] * b1;
        c10 += a[1] * b0; c11 += a[1] * b1;
        c20 += a[2] * b0; c21 += a[2] * b1;
        c30 += a[3] * b0; c31 += a[3] * b1;
        c40 += a[4] * b0; c41 += a[4] * b1;
        c50 += a[5] * b0; c51 += a[5] * b1;
        a += MR;
        b += NR;
    }
    if (mr == MR && nr == NR) {
        vf *rows[MR][2] = {{&c00, &c01}, {&c10, &c11}, {&c20, &c21},
                            {&c30, &c31}, {&c40, &c41}, {&c50, &c51}};
        for (int r = 0; r < MR; r++) {
            float *crow = C + r * ldc;
            vf x0, x1;
            memcpy(&x0, crow, sizeof x0);
            memcpy(&x1, crow + VW, sizeof x1);
            x0 += *rows[r][0];
            x1 += *rows[r][1];
            memcpy(crow, &x0, sizeof x0);
            memcpy(crow + VW, &x1, sizeof x1);
        }
        return;
    }
    float t[MR * NR];
    const vf *acc[MR][2] = {{&c00, &c01}, {&c10, &c11}, {&c20, &c21},
                            {&c30, &c31}, {&c40, &c41}, {&c50, &c51}};
    for (int r = 0; r < MR; r++) {
        memcpy(t + r * NR, acc[r][0], sizeof(vf));
        memcpy(t + r * NR + VW, acc[r][1], sizeof(vf));
    }
    store_tile(t, mr, nr, C, ldc);
}

typedef void (*kernel_fn)(int, const float *, const float *, float *, int, int, int);

/* ------------------------------------------------------------------ blocked driver */
typedef struct {
    int m0, m1; /* this thread's row range [m0, m1) */
    int nc, kc;
    const float *A; /* A at column pc */
    int lda;
    const float *Bp; /* shared packed B panel */
    float *C;        /* C at column jc */
    int ldc;
    float *Ap; /* this thread's A packing buffer (MC x KC) */
    kernel_fn kernel;
} job_t;

static void *run_rows(void *arg) {
    job_t *j = (job_t *)arg;
    for (int ic = j->m0; ic < j->m1; ic += MC) {
        int mc = imin(MC, j->m1 - ic);
        pack_a(mc, j->kc, j->A + ic * j->lda, j->lda, j->Ap);
        for (int jr = 0; jr < j->nc; jr += NR) {
            int nr = imin(NR, j->nc - jr);
            const float *b = j->Bp + jr * j->kc;
            for (int ir = 0; ir < mc; ir += MR) {
                int mr = imin(MR, mc - ir);
                j->kernel(j->kc, j->Ap + ir * j->kc, b, j->C + (ic + ir) * j->ldc + jr, j->ldc,
                          mr, nr);
            }
        }
    }
    return NULL;
}

static int gemm_driver(int M, int N, int K, const float *A, int lda, const float *B, int ldb,
                       float *C, int ldc, kernel_fn kernel, int nthreads) {
    if (nthreads < 1) nthreads = 1;
    if (nthreads > MAX_THREADS) nthreads = MAX_THREADS;
    /* Split rows evenly over threads, in whole MR slivers; never more threads than slivers. */
    int slivers = (M + MR - 1) / MR;
    if (nthreads > slivers) nthreads = slivers > 0 ? slivers : 1;
    int chunk = ((slivers + nthreads - 1) / nthreads) * MR;

    for (int i = 0; i < M; i++) memset(C + i * ldc, 0, (size_t)N * sizeof(float));
    if (M == 0 || N == 0 || K == 0) return 0;

    float *Bp = aligned_alloc(64, sizeof(float) * KC * ((NC + NR - 1) / NR) * NR);
    float *Ap = aligned_alloc(64, sizeof(float) * (size_t)nthreads * MC * KC);
    if (!Bp || !Ap) {
        free(Bp);
        free(Ap);
        return -1;
    }
    pthread_t tid[MAX_THREADS];
    job_t jobs[MAX_THREADS];

    for (int jc = 0; jc < N; jc += NC) {
        int nc = imin(NC, N - jc);
        for (int pc = 0; pc < K; pc += KC) {
            int kc = imin(KC, K - pc);
            pack_b(kc, nc, B + pc * ldb + jc, ldb, Bp);
            int started = 0;
            for (int t = 0; t < nthreads; t++) {
                int m0 = t * chunk, m1 = imin(M, m0 + chunk);
                if (m0 >= m1) break;
                jobs[t] = (job_t){m0, m1, nc, kc, A + pc, lda, Bp, C + jc, ldc,
                                  Ap + (size_t)t * MC * KC, kernel};
                started++;
            }
            /* Thread 0 is the calling thread: no create/join cost in the 1-thread case. */
            int created = 1;
            for (int t = 1; t < started; t++) {
                if (pthread_create(&tid[t], NULL, run_rows, &jobs[t]) != 0) break;
                created++;
            }
            run_rows(&jobs[0]);
            for (int t = created; t < started; t++) run_rows(&jobs[t]); /* create failed */
            for (int t = 1; t < created; t++) pthread_join(tid[t], NULL);
        }
    }
    free(Bp);
    free(Ap);
    return 0;
}

/* ------------------------------------------------------------------ public API */
int tt_sgemm_blocked(int M, int N, int K, const float *A, int lda, const float *B, int ldb,
                     float *C, int ldc) {
    return gemm_driver(M, N, K, A, lda, B, ldb, C, ldc, kernel_scalar, 1);
}

int tt_sgemm(int M, int N, int K, const float *A, int lda, const float *B, int ldb, float *C,
             int ldc, int nthreads) {
    return gemm_driver(M, N, K, A, lda, B, ldb, C, ldc, kernel_simd, nthreads);
}

/* Lets Python check that the library it loaded matches the blocking it expects. */
int tt_gemm_info(int *mr, int *nr, int *kc, int *mc, int *nc, int *vw) {
    *vw = VW;
    *mr = MR; *nr = NR; *kc = KC; *mc = MC; *nc = NC;
    return 1;
}
