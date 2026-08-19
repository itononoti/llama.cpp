// Integration-level bit-exactness check for GGML_MMVQ_Q4K_DECODE_ONCE.
// Builds a real ggml graph (F32 activation x Q4_K weight -> mul_mat), runs it
// through the actual CUDA backend dispatch (ggml_cuda_mul_mat -> should_use_mmvq
// -> ggml_cuda_mul_mat_vec_q), once with the env var unset (stock MMVQ) and once
// with it set (decode-once path), and compares outputs for ncols_dst=1..4.
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cuda.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <random>
#include <cmath>
#include <chrono>

int main() {
    const int n_embd = 8192; // 32 Q4_K blocks/row
    const int n_out   = 4096;
    const int ncols_max = 4;

    ggml_backend_t backend = ggml_backend_cuda_init(0); // RTX3090 (device 0 in this environment's default CUDA enumeration)
    if (!backend) {
        fprintf(stderr, "failed to init cuda backend\n");
        return 1;
    }

    std::mt19937 rng(123);
    std::uniform_real_distribution<float> wdist(-1.0f, 1.0f);
    std::uniform_real_distribution<float> adist(-1.0f, 1.0f);

    std::vector<float> w_f32((size_t) n_embd * n_out);
    for (auto & v : w_f32) v = wdist(rng);
    std::vector<uint8_t> w_q4k(ggml_row_size(GGML_TYPE_Q4_K, n_embd) * n_out);
    ggml_quantize_chunk(GGML_TYPE_Q4_K, w_f32.data(), w_q4k.data(), 0, n_out, n_embd, nullptr);

    std::vector<float> act((size_t) n_embd * ncols_max);
    for (auto & v : act) v = adist(rng);

    auto run = [&](int ncols_dst, bool decode_once, std::vector<float> & out, double * avg_ms = nullptr, int reps = 1) {
        if (decode_once) {
            setenv("GGML_MMVQ_Q4K_DECODE_ONCE", "1", 1);
        } else {
            unsetenv("GGML_MMVQ_Q4K_DECODE_ONCE");
        }

        struct ggml_init_params params = { /*.mem_size=*/ ggml_tensor_overhead()*8 + ggml_graph_overhead(), /*.mem_buffer=*/ nullptr, /*.no_alloc=*/ true };
        struct ggml_context * ctx = ggml_init(params);

        struct ggml_tensor * w = ggml_new_tensor_2d(ctx, GGML_TYPE_Q4_K, n_embd, n_out);
        struct ggml_tensor * x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_embd, ncols_dst);
        struct ggml_tensor * y = ggml_mul_mat(ctx, w, x);
        ggml_set_output(y);

        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
        ggml_backend_tensor_set(w, w_q4k.data(), 0, w_q4k.size());
        ggml_backend_tensor_set(x, act.data(), 0, (size_t) n_embd*ncols_dst*sizeof(float));

        struct ggml_cgraph * graph = ggml_new_graph(ctx);
        ggml_build_forward_expand(graph, y);

        // warmup
        for (int i = 0; i < 5; ++i) ggml_backend_graph_compute(backend, graph);
        ggml_backend_synchronize(backend);

        if (avg_ms) {
            auto t0 = std::chrono::high_resolution_clock::now();
            for (int i = 0; i < reps; ++i) ggml_backend_graph_compute(backend, graph);
            ggml_backend_synchronize(backend);
            auto t1 = std::chrono::high_resolution_clock::now();
            *avg_ms = std::chrono::duration<double, std::milli>(t1 - t0).count() / reps;
        } else {
            ggml_backend_graph_compute(backend, graph);
        }

        out.resize((size_t) n_out * ncols_dst);
        ggml_backend_tensor_get(y, out.data(), 0, out.size()*sizeof(float));

        ggml_backend_buffer_free(buf);
        ggml_free(ctx);
    };

    bool all_ok = true;
    for (int ncols_dst = 1; ncols_dst <= ncols_max; ++ncols_dst) {
        std::vector<float> out_stock, out_once;
        double ms_stock = 0.0, ms_once = 0.0;
        run(ncols_dst, false, out_stock, &ms_stock, 300);
        run(ncols_dst, true,  out_once,  &ms_once,  300);

        double max_abs = 0.0;
        int n_exact = 0;
        for (size_t i = 0; i < out_stock.size(); ++i) {
            double d = fabs((double)out_stock[i] - (double)out_once[i]);
            max_abs = std::max(max_abs, d);
            if (out_stock[i] == out_once[i]) n_exact++;
        }
        bool ok = (max_abs == 0.0);
        all_ok = all_ok && ok;
        printf("ncols_dst=%d  n=%zu  n_exact=%d  max|diff|=%.6e  %s  |  stock=%.5fms decode-once=%.5fms speedup=%.3fx\n",
               ncols_dst, out_stock.size(), n_exact, max_abs, ok ? "BIT-EXACT" : "MISMATCH",
               ms_stock, ms_once, ms_stock/ms_once);
    }

    ggml_backend_free(backend);
    return all_ok ? 0 : 1;
}
