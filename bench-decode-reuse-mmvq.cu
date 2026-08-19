// Microbenchmark: decode-once vs decode-per-column for Q4_K MMVQ-style dot product.
//
// "per_column" replicates the exact source-level pattern of the current
// ggml-cuda mmvq.cu inner loop: for each (kbx, j, i) triple it calls the
// full vec_dot_q4_K_q8_1() (weight decode + activation gather + compute),
// independently per column j -- i.e. whatever redundancy/reuse the compiler
// finds on its own, same as production code today.
//
// "decode_once" manually hoists the weight-decode preamble (the part of
// vec_dot_q4_K_q8_1 that depends only on (row, kbx, iqs), not on column j)
// outside the column loop, and only repeats the activation-gather +
// vec_dot_q4_K_q8_1_impl_vmmq() compute call per column. Same math, same
// vec_dot_q4_K_q8_1_impl_vmmq() compute kernel, only the loop structure
// differs. This is the ceiling of what a hand-written "weight reuse" MMVQ
// kernel could save relative to what the compiler already does.
//
// Both kernels share the exact same launch config (nwarps=4, canonical
// bit-exact baseline regime), reduction structure, and rows_per_cuda_block
// as the real kernel, so the only independent variable is decode-once vs
// decode-per-column.

#include "ggml-cuda/vecdotq.cuh"
#include "ggml-cuda/common.cuh"

#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <random>
#include <chrono>

#define MY_CUDA_CHECK(x) do { \
    cudaError_t err__ = (x); \
    if (err__ != cudaSuccess) { \
        fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(err__)); \
        exit(1); \
    } \
} while (0)

struct Q4KWeightDecoded {
    int v[2];
    uint16_t aux[2];
    int bq8_offset;
    half2 dm;
};

static __device__ __forceinline__ Q4KWeightDecoded q4k_decode_weight(
        const block_q4_K * __restrict__ bq4_K, const int & iqs) {
    Q4KWeightDecoded r;
    r.bq8_offset = QR4_K * ((iqs/2) / (QI8_1/2));

    const int * q4 = (const int *)(bq4_K->qs + 16 * r.bq8_offset + 4 * ((iqs/2)%4));
    r.v[0] = q4[0];
    r.v[1] = q4[4];

    const uint16_t * scales = (const uint16_t *)bq4_K->scales;
    const int j = r.bq8_offset/2;
    if (j < 2) {
        r.aux[0] = scales[j+0] & 0x3f3f;
        r.aux[1] = scales[j+2] & 0x3f3f;
    } else {
        r.aux[0] = ((scales[j+2] >> 0) & 0x0f0f) | ((scales[j-2] & 0xc0c0) >> 2);
        r.aux[1] = ((scales[j+2] >> 4) & 0x0f0f) | ((scales[j-0] & 0xc0c0) >> 2);
    }
    r.dm = bq4_K->dm;
    return r;
}

static __device__ __forceinline__ float q4k_dot_column(
        const Q4KWeightDecoded & wd, const block_q8_1 * __restrict__ bq8_1, const int & iqs) {
    int u[2*QR4_K];
    float d8[QR4_K];
#pragma unroll
    for (int i = 0; i < QR4_K; ++i) {
        const block_q8_1 * bq8i = bq8_1 + wd.bq8_offset + i;
        d8[i] = __low2float(bq8i->ds);
        const int * q8 = (const int *)bq8i->qs + ((iqs/2)%4);
        u[2*i+0] = q8[0];
        u[2*i+1] = q8[4];
    }
    const uint8_t * sc = (const uint8_t *) wd.aux;
    const uint8_t * m  = sc + 2;
    return vec_dot_q4_K_q8_1_impl_vmmq(wd.v, u, sc, m, wd.dm, d8);
}

template <int NCOLS, int ROWS, bool DECODE_ONCE>
__global__ __launch_bounds__(4*32, 1) void bench_q4k(
        const block_q4_K * __restrict__ x, const block_q8_1 * __restrict__ y,
        float * __restrict__ dst,
        int blocks_per_row, int64_t stride_row_x, int64_t stride_col_y, int64_t stride_col_dst) {

    constexpr int nwarps    = 4;
    constexpr int warp_size = 32;
    constexpr int qi        = QI4_K;
    constexpr int vdr       = VDR_Q4_K_Q8_1_MMVQ;
    constexpr int blocks_per_iter = vdr*nwarps*warp_size/qi;

    const int tid  = warp_size*threadIdx.y + threadIdx.x;
    const int row0 = ROWS*blockIdx.x;

    float tmp[NCOLS][ROWS];
#pragma unroll
    for (int j = 0; j < NCOLS; ++j)
#pragma unroll
        for (int i = 0; i < ROWS; ++i) tmp[j][i] = 0.0f;

    for (int kbx = tid/(qi/vdr); kbx < blocks_per_row; kbx += blocks_per_iter) {
        const int kqs = vdr*(tid % (qi/vdr));
        const int kby = kbx * (QK_K/QK8_1);

        if constexpr (DECODE_ONCE) {
#pragma unroll
            for (int i = 0; i < ROWS; ++i) {
                const block_q4_K * bq4 = x + (int64_t)(row0+i)*stride_row_x + kbx;
                Q4KWeightDecoded wd = q4k_decode_weight(bq4, kqs);
#pragma unroll
                for (int j = 0; j < NCOLS; ++j) {
                    const block_q8_1 * y_col = y + (int64_t)j*stride_col_y + kby;
                    tmp[j][i] += q4k_dot_column(wd, y_col, kqs);
                }
            }
        } else {
#pragma unroll
            for (int j = 0; j < NCOLS; ++j) {
                const block_q8_1 * y_col = y + (int64_t)j*stride_col_y + kby;
#pragma unroll
                for (int i = 0; i < ROWS; ++i) {
                    const block_q4_K * bq4 = x + (int64_t)(row0+i)*stride_row_x + kbx;
                    tmp[j][i] += vec_dot_q4_K_q8_1(bq4, y_col, 0, kqs);
                }
            }
        }
    }

    __shared__ float tmp_shared[nwarps-1][NCOLS][ROWS][warp_size];
    if (threadIdx.y > 0) {
#pragma unroll
        for (int j = 0; j < NCOLS; ++j)
#pragma unroll
            for (int i = 0; i < ROWS; ++i)
                tmp_shared[threadIdx.y-1][j][i][threadIdx.x] = tmp[j][i];
    }
    __syncthreads();
    if (threadIdx.y > 0) return;

#pragma unroll
    for (int j = 0; j < NCOLS; ++j) {
#pragma unroll
        for (int i = 0; i < ROWS; ++i) {
#pragma unroll
            for (int l = 0; l < nwarps-1; ++l) tmp[j][i] += tmp_shared[l][j][i][threadIdx.x];
            tmp[j][i] = warp_reduce_sum<warp_size>(tmp[j][i]);
            if (threadIdx.x == i) {
                dst[(int64_t)j*stride_col_dst + row0+i] = tmp[j][i];
            }
        }
    }
}

template <int NCOLS, int ROWS>
static double run_variant(bool decode_once,
        const block_q4_K * d_x, const block_q8_1 * d_y, float * d_dst,
        int nrows, int blocks_per_row, int64_t stride_col_y, int reps) {

    dim3 block(32, 4);
    dim3 grid(nrows / ROWS);

    auto launch = [&]() {
        if (decode_once) {
            bench_q4k<NCOLS, ROWS, true><<<grid, block>>>(d_x, d_y, d_dst, blocks_per_row, blocks_per_row, stride_col_y, nrows);
        } else {
            bench_q4k<NCOLS, ROWS, false><<<grid, block>>>(d_x, d_y, d_dst, blocks_per_row, blocks_per_row, stride_col_y, nrows);
        }
    };

    // warmup
    for (int i = 0; i < 5; ++i) launch();
    MY_CUDA_CHECK(cudaDeviceSynchronize());

    cudaEvent_t start, stop;
    MY_CUDA_CHECK(cudaEventCreate(&start));
    MY_CUDA_CHECK(cudaEventCreate(&stop));

    MY_CUDA_CHECK(cudaEventRecord(start));
    for (int i = 0; i < reps; ++i) launch();
    MY_CUDA_CHECK(cudaEventRecord(stop));
    MY_CUDA_CHECK(cudaEventSynchronize(stop));

    float ms = 0.0f;
    MY_CUDA_CHECK(cudaEventElapsedTime(&ms, start, stop));
    MY_CUDA_CHECK(cudaEventDestroy(start));
    MY_CUDA_CHECK(cudaEventDestroy(stop));

    return (double) ms / reps;
}

template <int NCOLS, int ROWS>
static double check_correctness(const block_q4_K * d_x, const block_q8_1 * d_y, float * d_dst,
        int nrows, int blocks_per_row, int64_t stride_col_y) {
    dim3 block(32, 4);
    dim3 grid(nrows / ROWS);

    std::vector<float> out_percol((size_t) nrows * NCOLS);
    std::vector<float> out_once((size_t) nrows * NCOLS);

    bench_q4k<NCOLS, ROWS, false><<<grid, block>>>(d_x, d_y, d_dst, blocks_per_row, blocks_per_row, stride_col_y, nrows);
    MY_CUDA_CHECK(cudaDeviceSynchronize());
    MY_CUDA_CHECK(cudaMemcpy(out_percol.data(), d_dst, out_percol.size()*sizeof(float), cudaMemcpyDeviceToHost));

    bench_q4k<NCOLS, ROWS, true><<<grid, block>>>(d_x, d_y, d_dst, blocks_per_row, blocks_per_row, stride_col_y, nrows);
    MY_CUDA_CHECK(cudaDeviceSynchronize());
    MY_CUDA_CHECK(cudaMemcpy(out_once.data(), d_dst, out_once.size()*sizeof(float), cudaMemcpyDeviceToHost));

    double max_abs_diff = 0.0;
    for (size_t i = 0; i < out_percol.size(); ++i) {
        max_abs_diff = std::max(max_abs_diff, (double) fabsf(out_percol[i] - out_once[i]));
    }
    return max_abs_diff;
}

template <int NCOLS, int ROWS>
static void bench_ncols(const block_q4_K * d_x, const block_q8_1 * d_y, float * d_dst,
        int nrows, int blocks_per_row, int64_t stride_col_y, int reps) {
    double max_diff = check_correctness<NCOLS, ROWS>(d_x, d_y, d_dst, nrows, blocks_per_row, stride_col_y);
    double t_percol = run_variant<NCOLS, ROWS>(false, d_x, d_y, d_dst, nrows, blocks_per_row, stride_col_y, reps);
    double t_once   = run_variant<NCOLS, ROWS>(true,  d_x, d_y, d_dst, nrows, blocks_per_row, stride_col_y, reps);
    double speedup = t_percol / t_once;
    printf("ncols=%d rows_per_block=%d  decode-per-column: %8.4f ms  decode-once: %8.4f ms  speedup: %.3fx  max|diff|=%.3e\n",
           NCOLS, ROWS, t_percol, t_once, speedup, max_diff);
}

int main() {
    const int nrows          = 8192;
    const int blocks_per_row = 32; // n_embd = 32*256 = 8192
    const int ncols_max      = 4;
    const int reps           = 200;

    const int64_t n_blocks_x = (int64_t) nrows * blocks_per_row;
    const int64_t blocks_per_col_y = (int64_t) blocks_per_row * (QK_K/QK8_1); // = blocks_per_row*8
    const int64_t n_blocks_y = blocks_per_col_y * ncols_max;

    std::vector<block_q4_K> h_x(n_blocks_x);
    std::vector<block_q8_1> h_y(n_blocks_y);

    std::mt19937 rng(42);
    std::uniform_int_distribution<int> byte_dist(0, 255);
    std::uniform_int_distribution<int> qs_dist(-127, 127);
    std::uniform_real_distribution<float> scale_dist(0.001f, 0.05f);

    for (auto & b : h_x) {
        for (auto & c : b.qs) c = (uint8_t) byte_dist(rng);
        for (auto & c : b.scales) c = (uint8_t) byte_dist(rng);
        b.dm = __floats2half2_rn(scale_dist(rng), scale_dist(rng));
    }
    for (auto & b : h_y) {
        for (auto & c : b.qs) c = (int8_t) qs_dist(rng);
        b.ds = __floats2half2_rn(scale_dist(rng), scale_dist(rng) * 10.0f);
    }

    block_q4_K * d_x;
    block_q8_1 * d_y;
    float      * d_dst;
    MY_CUDA_CHECK(cudaMalloc(&d_x, n_blocks_x * sizeof(block_q4_K)));
    MY_CUDA_CHECK(cudaMalloc(&d_y, n_blocks_y * sizeof(block_q8_1)));
    MY_CUDA_CHECK(cudaMalloc(&d_dst, (size_t) nrows * ncols_max * sizeof(float)));
    MY_CUDA_CHECK(cudaMemcpy(d_x, h_x.data(), n_blocks_x * sizeof(block_q4_K), cudaMemcpyHostToDevice));
    MY_CUDA_CHECK(cudaMemcpy(d_y, h_y.data(), n_blocks_y * sizeof(block_q8_1), cudaMemcpyHostToDevice));

    printf("nrows=%d blocks_per_row=%d (n_embd=%d), reps=%d, nwarps=4 canonical regime\n\n",
           nrows, blocks_per_row, blocks_per_row*QK_K, reps);

    bench_ncols<1,1>(d_x, d_y, d_dst, nrows, blocks_per_row, blocks_per_col_y, reps);
    bench_ncols<2,2>(d_x, d_y, d_dst, nrows, blocks_per_row, blocks_per_col_y, reps);
    bench_ncols<3,2>(d_x, d_y, d_dst, nrows, blocks_per_row, blocks_per_col_y, reps);
    bench_ncols<4,2>(d_x, d_y, d_dst, nrows, blocks_per_row, blocks_per_col_y, reps);

    MY_CUDA_CHECK(cudaFree(d_x));
    MY_CUDA_CHECK(cudaFree(d_y));
    MY_CUDA_CHECK(cudaFree(d_dst));
    return 0;
}
