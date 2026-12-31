// Candidate exact-integer matmul kernel bench.
// Spec matmul: acc[m][n] = sum_k x[m][k] * W[n][k], x int32, W int16,
// exact int64 result. Candidates:
//  (A) oneDNN s8/u8 x s8 -> s32 matmul, 8 byte-plane decomposition:
//      x = b0 + 256 b1 + 65536 b2 + 2^24 b3   (b0..b2 u8, b3 s8)
//      W = c0 + 256 c1                        (c0 u8, c1 s8)
//      c0 = c0s + 128 (c0s s8) => b_i*c0 = b_i*c0s + 128*b_i, and the
//      correction 128*rowsum(b_i) is output-column independent.
//      Plane acc bound: K<=4608, |prod|<=255*128 => |acc|<=1.51e8 < 2^31.
//      No scales / zero-points / float anywhere in the primitive.
//  (B) hand AVX512-VNNI vpdpwssd, x split in 3 signed 11-bit chunks
//      (|chunk|<=1024, pair bound 2*1024*32767, flush int32 lanes to
//      int64 every 31 iters: 31*2*1024*32767 = 2.08e9 < 2^31-1).
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <vector>
#include <immintrin.h>
#include <omp.h>
#include "oneapi/dnnl/dnnl.hpp"

static double now_s() { struct timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts); return ts.tv_sec + ts.tv_nsec * 1e-9; }
static uint64_t rng_state = 88172645463325252ull;
static uint64_t rnd() { rng_state ^= rng_state << 13; rng_state ^= rng_state >> 7; rng_state ^= rng_state << 17; return rng_state; }

// ---------- hand kernel ----------
static void hand_matmul(const int32_t* X, const int16_t* W, int64_t* Y, int M, int N, int K) {
    // decompose X into 3 signed 11-bit chunks
    std::vector<int16_t> ch((size_t)M * 3 * K);
    #pragma omp parallel for schedule(static)
    for (int m = 0; m < M; m++)
        for (int k = 0; k < K; k++) {
            int64_t x = X[(size_t)m * K + k];
            int64_t c0 = ((x + 1024) & 2047) - 1024;
            int64_t r1 = (x - c0) >> 11;
            int64_t c1 = ((r1 + 1024) & 2047) - 1024;
            int64_t c2 = (r1 - c1) >> 11;
            ch[((size_t)m * 3 + 0) * K + k] = (int16_t)c0;
            ch[((size_t)m * 3 + 1) * K + k] = (int16_t)c1;
            ch[((size_t)m * 3 + 2) * K + k] = (int16_t)c2;
        }
    #pragma omp parallel for schedule(static)
    for (int n = 0; n < N; n++) {
        const int16_t* wrow = W + (size_t)n * K;
        for (int m0 = 0; m0 < M; m0 += 4) {
            int mb = M - m0 < 4 ? M - m0 : 4;
            int64_t acc64[4][3] = {};
            for (int kb = 0; kb < K; kb += 31 * 32) {
                int kend = kb + 31 * 32 < K ? kb + 31 * 32 : K;
                __m512i a32[4][3];
                for (int b = 0; b < mb; b++) for (int c = 0; c < 3; c++) a32[b][c] = _mm512_setzero_si512();
                for (int k = kb; k < kend; k += 32) {
                    __m512i w = _mm512_loadu_si512(wrow + k);
                    for (int b = 0; b < mb; b++)
                        for (int c = 0; c < 3; c++)
                            a32[b][c] = _mm512_dpwssd_epi32(a32[b][c], w,
                                _mm512_loadu_si512(&ch[((size_t)(m0 + b) * 3 + c) * K + k]));
                }
                for (int b = 0; b < mb; b++)
                    for (int c = 0; c < 3; c++)
                        acc64[b][c] += _mm512_reduce_add_epi32(a32[b][c]);
            }
            for (int b = 0; b < mb; b++)
                Y[(size_t)(m0 + b) * N + n] = acc64[b][0] + (acc64[b][1] << 11) + (acc64[b][2] << 22);
        }
    }
}

// ---------- oneDNN plane kernel ----------
struct DnnlPlanes {
    dnnl::engine eng{dnnl::engine::kind::cpu, 0};
    dnnl::stream strm{eng};
    int M, N, K;
    bool blocked;
    // weight planes (reordered if blocked), primitives per (i,j)
    std::vector<dnnl::memory> wmem;
    std::vector<dnnl::matmul> prim;
    std::vector<dnnl::memory> srcmem, dstmem;
    std::vector<int32_t> dstbuf[4][2];
    std::vector<uint8_t> xplane[4];
    int64_t rowsum[64][4];
    double setup_s = 0;

    DnnlPlanes(const int16_t* W, int M_, int N_, int K_, bool blocked_) : M(M_), N(N_), K(K_), blocked(blocked_) {
        double t0 = now_s();
        using dt = dnnl::memory::data_type;
        // weight planes c0s, c1s as [N][K] int8
        std::vector<int8_t> wp[2];
        wp[0].resize((size_t)N * K); wp[1].resize((size_t)N * K);
        #pragma omp parallel for schedule(static)
        for (size_t i = 0; i < (size_t)N * K; i++) {
            uint16_t u = (uint16_t)W[i];
            wp[0][i] = (int8_t)((u & 0xff) - 128);
            wp[1][i] = (int8_t)(W[i] >> 8);
        }
        for (int i = 0; i < 4; i++) {
            xplane[i].resize((size_t)M * K);
            auto sd = dnnl::memory::desc({M, K}, i < 3 ? dt::u8 : dt::s8, dnnl::memory::format_tag::ab);
            srcmem.emplace_back(sd, eng, xplane[i].data());
        }
        for (int i = 0; i < 4; i++) for (int j = 0; j < 2; j++) {
            dstbuf[i][j].assign((size_t)M * N, 0);
            auto dd = dnnl::memory::desc({M, N}, dt::s32, dnnl::memory::format_tag::ab);
            dstmem.emplace_back(dd, eng, dstbuf[i][j].data());
        }
        for (int j = 0; j < 2; j++) {
            // weights desc {K,N} strides {1,K} == row-major [N][K]
            auto wd_plain = dnnl::memory::desc({K, N}, dt::s8, {1, K});
            auto sd = dnnl::memory::desc({M, K}, dt::u8, dnnl::memory::format_tag::ab);
            auto dd = dnnl::memory::desc({M, N}, dt::s32, dnnl::memory::format_tag::ab);
            auto pd = dnnl::matmul::primitive_desc(eng, sd, wd_plain, dd);
            dnnl::memory wuser(wd_plain, eng, wp[j].data());
            if (blocked) {
                dnnl::memory wopt(pd.weights_desc(), eng);
                dnnl::reorder(wuser, wopt).execute(strm, wuser, wopt);
                strm.wait();
                wmem.push_back(wopt);
            } else {
                // keep our own copy alive inside memory object buffer
                dnnl::memory wcopy(wd_plain, eng);
                memcpy(wcopy.get_data_handle(), wp[j].data(), (size_t)N * K);
                wmem.push_back(wcopy);
            }
        }
        for (int i = 0; i < 4; i++) for (int j = 0; j < 2; j++) {
            auto sd = dnnl::memory::desc({M, K}, i < 3 ? dt::u8 : dt::s8, dnnl::memory::format_tag::ab);
            auto dd = dnnl::memory::desc({M, N}, dt::s32, dnnl::memory::format_tag::ab);
            auto pd = dnnl::matmul::primitive_desc(eng, sd, wmem[j].get_desc(), dd);
            prim.emplace_back(pd);
        }
        setup_s = now_s() - t0;
    }
    void run(const int32_t* X, int64_t* Y) {
        #pragma omp parallel for schedule(static)
        for (int m = 0; m < M; m++) {
            int64_t rs[4] = {0, 0, 0, 0};
            for (int k = 0; k < K; k++) {
                uint32_t u = (uint32_t)X[(size_t)m * K + k];
                xplane[0][(size_t)m * K + k] = u & 0xff;
                xplane[1][(size_t)m * K + k] = (u >> 8) & 0xff;
                xplane[2][(size_t)m * K + k] = (u >> 16) & 0xff;
                xplane[3][(size_t)m * K + k] = (uint8_t)(u >> 24);
                rs[0] += u & 0xff; rs[1] += (u >> 8) & 0xff;
                rs[2] += (u >> 16) & 0xff; rs[3] += (int8_t)(u >> 24);
            }
            for (int i = 0; i < 4; i++) rowsum[m][i] = rs[i];
        }
        for (int i = 0; i < 4; i++) for (int j = 0; j < 2; j++) {
            prim[i * 2 + j].execute(strm, {{DNNL_ARG_SRC, srcmem[i]},
                                           {DNNL_ARG_WEIGHTS, wmem[j]},
                                           {DNNL_ARG_DST, dstmem[i * 2 + j]}});
        }
        strm.wait();
        #pragma omp parallel for schedule(static)
        for (int m = 0; m < M; m++)
            for (int n = 0; n < N; n++) {
                __int128 acc = 0;
                for (int i = 0; i < 4; i++) {
                    int64_t corr = 128 * rowsum[m][i];
                    acc += (__int128)(dstbuf[i][0][(size_t)m * N + n] + corr) << (8 * i);
                    acc += (__int128)dstbuf[i][1][(size_t)m * N + n] << (8 * i + 8);
                }
                Y[(size_t)m * N + n] = (int64_t)acc;
            }
    }
};

static void ref_matmul(const int32_t* X, const int16_t* W, int64_t* Y, int M, int N, int K) {
    for (int m = 0; m < M; m++) for (int n = 0; n < N; n++) {
        __int128 a = 0;
        for (int k = 0; k < K; k++) a += (__int128)X[(size_t)m * K + k] * W[(size_t)n * K + k];
        Y[(size_t)m * N + n] = (int64_t)a;
    }
}

int main(int argc, char** argv) {
    int threads = argc > 1 ? atoi(argv[1]) : 1;
    omp_set_num_threads(threads);
    // exactness check, extreme values
    {
        int M = 4, N = 64, K = 4608;
        std::vector<int32_t> X(M * K); std::vector<int16_t> W((size_t)N * K);
        for (auto& v : X) v = (int32_t)rnd();
        X[0] = INT32_MAX; X[1] = INT32_MIN; X[2] = -1; X[3] = 111940100;
        for (auto& v : W) v = (int16_t)(rnd() % 65535 - 32767);
        W[0] = 32767; W[1] = -32767;
        std::vector<int64_t> Yr(M * N), Yh(M * N), Yd(M * N), Ydb(M * N);
        ref_matmul(X.data(), W.data(), Yr.data(), M, N, K);
        hand_matmul(X.data(), W.data(), Yh.data(), M, N, K);
        DnnlPlanes dp(W.data(), M, N, K, false); dp.run(X.data(), Yd.data());
        DnnlPlanes db(W.data(), M, N, K, true); db.run(X.data(), Ydb.data());
        printf("exact hand=%d dnnl_plain=%d dnnl_blocked=%d (M=%d N=%d K=%d, x incl INT32_MIN/MAX)\n",
               Yr == Yh, Yr == Yd, Yr == Ydb, M, N, K);
        if (Yr != Yh || Yr != Yd || Yr != Ydb) return 1;
    }
    struct Shape { int M, N, K; const char* name; };
    Shape shapes[] = {{1, 4608, 1536, "gate/up decode"}, {1, 1536, 4608, "down decode"},
                      {1, 2048, 1536, "q decode"}, {8, 4608, 1536, "gate b8"},
                      {32, 4608, 1536, "gate b32"}, {64, 4608, 1536, "gate b64"},
                      {64, 1536, 4608, "down b64"}, {64, 130560 / 16, 1536, "lm/16 b64"}};
    printf("threads=%d\n%-16s %4s %6s %6s | %10s %10s %10s | setup_ms plain/blocked\n", threads, "shape", "M", "N", "K", "hand GMAC/s", "dnnlP", "dnnlB");
    for (auto s : shapes) {
        std::vector<int32_t> X((size_t)s.M * s.K);
        std::vector<int16_t> W((size_t)s.N * s.K);
        for (auto& v : X) v = (int32_t)(rnd() % 2000000) - 1000000;
        for (auto& v : W) v = (int16_t)(rnd() % 65535 - 32767);
        std::vector<int64_t> Y((size_t)s.M * s.N);
        double macs = (double)s.M * s.N * s.K;
        auto bench = [&](auto&& fn) {
            fn(); // warm
            double t0 = now_s(); int it = 0;
            while (now_s() - t0 < 0.5) { fn(); it++; }
            return macs * it / (now_s() - t0) / 1e9;
        };
        double gh = bench([&] { hand_matmul(X.data(), W.data(), Y.data(), s.M, s.N, s.K); });
        DnnlPlanes dp(W.data(), s.M, s.N, s.K, false);
        double gp = bench([&] { dp.run(X.data(), Y.data()); });
        DnnlPlanes db(W.data(), s.M, s.N, s.K, true);
        double gb = bench([&] { db.run(X.data(), Y.data()); });
        printf("%-16s %4d %6d %6d | %10.2f %10.2f %10.2f | %.1f / %.1f  (W %.1f MB, hand %.2f GB/s)\n",
               s.name, s.M, s.N, s.K, gh, gp, gb, dp.setup_s * 1e3, db.setup_s * 1e3,
               (double)s.N * s.K * 2 / 1e6, gh * 1e9 * 2 / s.M / 1e9);
        fflush(stdout);
    }
    return 0;
}
