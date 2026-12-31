/* Alkaid shard integer inference engine (C).
 *
 * Bit-exact implementation of the integer spec in cin/shard.py:
 * activations int32 fixed point 2^16 (carried in int64 buffers),
 * weights int16 with per-matrix power-of-two scale FW, LUT
 * nonlinearities (luts.h, generated from the Python spec tables),
 * symmetric rshift_round, integer rmsnorm, LUT softmax, attention
 * score scale 46341>>19. Same input -> bit-identical output vs the
 * Python reference; verification = recompute + SHA256 compare.
 *
 * Matmul backends (env CIN_KERNEL=auto|hand|dnnl|scalar, default auto):
 *  - hand: AVX512-VNNI vpdpwssd, activation split into 3 signed
 *    11-bit chunks. Overflow proof: |chunk|<=1024, |w|<=32767, one
 *    vpdpwssd lane sums 2 products, |lane|<=2*1024*32767=67,100,672;
 *    int32 lanes flushed to int64 every 31 iterations:
 *    31*67,100,672 = 2,080,311,296 < 2^31-1. Exact for |x|<2^31
 *    (checked per matmul; scalar int64 fallback otherwise).
 *  - dnnl: oneDNN s8/u8 x s8 -> s32 matmul (no scales, no zero
 *    points, no float in the primitive) over 8 byte planes:
 *    x = b0+256*b1+65536*b2+2^24*b3 (b0..b2 u8, b3 s8),
 *    W = c0+256*c1 (c0 u8, c1 s8), c0 = c0s+128 =>
 *    b_i*c0 = b_i*c0s + 128*b_i (correction is column-independent).
 *    Plane acc bound: K<=4608, |prod|<=255*128 => |acc|<=1.51e8.
 *    Weight planes are derived files mmap'd from the plane dir.
 *    Used by `auto` only for rows>=CIN_DNNL_MIN_ROWS (default 32):
 *    oneDNN primitive setup + GEMV-shape overhead loses to hand at
 *    decode/block shapes (see BENCH.md kernel selection).
 *  - scalar: plain int64 loops (baseline / fallback).
 * All backends are pure integer; addition is associative, so any
 * thread/parallel order is bit-identical.
 *
 * KV cache: PagedAttention-style block table. A KV block holds
 * KV_BLOCK_POS positions x all layers in range x NKV*HD int32 for K
 * and V; each sequence has a block table, blocks are refcounted and
 * shared on fork with copy-on-write on append to a shared block.
 * Scheduler: continuous batching (iteration-level): sequences are
 * admitted when a slot frees, prefilled, then decode one token per
 * step batched with all other active sequences; finished sequences
 * retire immediately and free their blocks.
 */
#define _GNU_SOURCE
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <fcntl.h>
#include <unistd.h>
#include <time.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <immintrin.h>
#include <omp.h>
#ifndef CIN_NO_DNNL
#include <oneapi/dnnl/dnnl.h>
#endif
#include "luts.h"

#define H 1536
#define INTER 4608
#define LAYERS 24
#define NQ 16
#define NKV 2
#define HD 128
#define GROUP (NQ / NKV)
#define FA 16
#define ONE (1 << FA)
#define MAX_POS 512
#define VOCAB 130560
#define KV_BLOCK_POS 16

static void die(const char* msg) { fprintf(stderr, "shard_c: %s\n", msg); exit(1); }
static double now_s(void) { struct timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts); return ts.tv_sec + ts.tv_nsec * 1e-9; }
static void* xmalloc(size_t n) { void* p = malloc(n ? n : 1); if (!p) die("oom"); return p; }
static void* xcalloc(size_t n, size_t s) { void* p = calloc(n ? n : 1, s); if (!p) die("oom"); return p; }

/* ---------- SHA256 (FIPS 180-4) ---------- */
typedef struct { uint32_t h[8]; uint64_t len; uint8_t buf[64]; size_t buflen; } sha256_ctx;
static const uint32_t SHA_K[64] = {
 0x428a2f98,0x71374491,0xb5c0fbcf,0xe9b5dba5,0x3956c25b,0x59f111f1,0x923f82a4,0xab1c5ed5,
 0xd807aa98,0x12835b01,0x243185be,0x550c7dc3,0x72be5d74,0x80deb1fe,0x9bdc06a7,0xc19bf174,
 0xe49b69c1,0xefbe4786,0x0fc19dc6,0x240ca1cc,0x2de92c6f,0x4a7484aa,0x5cb0a9dc,0x76f988da,
 0x983e5152,0xa831c66d,0xb00327c8,0xbf597fc7,0xc6e00bf3,0xd5a79147,0x06ca6351,0x14292967,
 0x27b70a85,0x2e1b2138,0x4d2c6dfc,0x53380d13,0x650a7354,0x766a0abb,0x81c2c92e,0x92722c85,
 0xa2bfe8a1,0xa81a664b,0xc24b8b70,0xc76c51a3,0xd192e819,0xd6990624,0xf40e3585,0x106aa070,
 0x19a4c116,0x1e376c08,0x2748774c,0x34b0bcb5,0x391c0cb3,0x4ed8aa4a,0x5b9cca4f,0x682e6ff3,
 0x748f82ee,0x78a5636f,0x84c87814,0x8cc70208,0x90befffa,0xa4506ceb,0xbef9a3f7,0xc67178f2};
#define ROR(x,n) (((x)>>(n))|((x)<<(32-(n))))
static void sha256_block(sha256_ctx* c, const uint8_t* p) {
    uint32_t w[64];
    for (int i = 0; i < 16; i++) w[i] = (p[4*i]<<24)|(p[4*i+1]<<16)|(p[4*i+2]<<8)|p[4*i+3];
    for (int i = 16; i < 64; i++) {
        uint32_t s0 = ROR(w[i-15],7)^ROR(w[i-15],18)^(w[i-15]>>3);
        uint32_t s1 = ROR(w[i-2],17)^ROR(w[i-2],19)^(w[i-2]>>10);
        w[i] = w[i-16]+s0+w[i-7]+s1;
    }
    uint32_t a=c->h[0],b=c->h[1],cc=c->h[2],d=c->h[3],e=c->h[4],f=c->h[5],g=c->h[6],h=c->h[7];
    for (int i = 0; i < 64; i++) {
        uint32_t S1=ROR(e,6)^ROR(e,11)^ROR(e,25), ch=(e&f)^(~e&g);
        uint32_t t1=h+S1+ch+SHA_K[i]+w[i];
        uint32_t S0=ROR(a,2)^ROR(a,13)^ROR(a,22), mj=(a&b)^(a&cc)^(b&cc);
        uint32_t t2=S0+mj;
        h=g;g=f;f=e;e=d+t1;d=cc;cc=b;b=a;a=t1+t2;
    }
    c->h[0]+=a;c->h[1]+=b;c->h[2]+=cc;c->h[3]+=d;c->h[4]+=e;c->h[5]+=f;c->h[6]+=g;c->h[7]+=h;
}
static void sha256_init(sha256_ctx* c) {
    memcpy(c->h, (uint32_t[]){0x6a09e667,0xbb67ae85,0x3c6ef372,0xa54ff53a,0x510e527f,0x9b05688c,0x1f83d9ab,0x5be0cd19}, 32);
    c->len = 0; c->buflen = 0;
}
static void sha256_update(sha256_ctx* c, const void* data, size_t n) {
    const uint8_t* p = data; c->len += n;
    while (n) {
        size_t take = 64 - c->buflen; if (take > n) take = n;
        memcpy(c->buf + c->buflen, p, take); c->buflen += take; p += take; n -= take;
        if (c->buflen == 64) { sha256_block(c, c->buf); c->buflen = 0; }
    }
}
static void sha256_final(sha256_ctx* c, uint8_t out[32]) {
    uint64_t bits = c->len * 8;
    uint8_t pad = 0x80; sha256_update(c, &pad, 1); c->len -= 1;
    uint8_t zero = 0;
    while (c->buflen != 56) { sha256_update(c, &zero, 1); c->len -= 1; }
    uint8_t lb[8]; for (int i = 0; i < 8; i++) lb[i] = bits >> (56 - 8*i);
    /* append length without touching c->len bookkeeping further */
    memcpy(c->buf + 56, lb, 8); sha256_block(c, c->buf);
    for (int i = 0; i < 8; i++) { out[4*i]=c->h[i]>>24; out[4*i+1]=c->h[i]>>16; out[4*i+2]=c->h[i]>>8; out[4*i+3]=c->h[i]; }
}
static void sha256_hex(const void* data, size_t n, char out[65]) {
    sha256_ctx c; sha256_init(&c); sha256_update(&c, data, n);
    uint8_t d[32]; sha256_final(&c, d);
    for (int i = 0; i < 32; i++) sprintf(out + 2*i, "%02x", d[i]);
    out[64] = 0;
}

/* ---------- spec primitives (mirror cin/shard.py exactly) ---------- */
static inline int64_t rshift_round(int64_t acc, int s) {
    if (s <= 0) return acc;
    int64_t half = 1LL << (s - 1);
    return acc >= 0 ? (acc + half) >> s : -((-acc + half) >> s);
}
static int64_t silu_int(int64_t g) {
    if (g >= 16 * ONE) return g;
    if (g <= -16 * ONE) return 0;
    int64_t pos = g + 16 * ONE;
    int64_t idx = pos >> 8; if (idx > 8191) idx = 8191;
    int64_t frac = pos & 255;
    int64_t a = SILU_TAB[idx], b = SILU_TAB[idx + 1];
    return a + rshift_round((b - a) * frac, 8);
}
static unsigned __int128 isqrt128(unsigned __int128 n) {
    if (!n) return 0;
    unsigned __int128 x = (unsigned __int128)sqrt((double)n) + 2;
    while (x * x > n) x--;
    while ((x + 1) * (x + 1) <= n) x++;
    return x;
}
/* x: (rows,H) int64 -> out (rows,H) int64; lnw int16[H], FW_ln */
static void rmsnorm_int(const int64_t* x, const int16_t* lnw, int FW_ln, int64_t* out, int rows) {
    const int64_t eps = 4295; /* round(1e-6 * 2^32) */
    int sh = FA - FW_ln;
    #pragma omp parallel for schedule(static)
    for (int t = 0; t < rows; t++) {
        const int64_t* row = x + (size_t)t * H;
        unsigned __int128 ss = 0;
        for (int i = 0; i < H; i++) ss += (unsigned __int128)((__int128)row[i] * row[i]);
        unsigned __int128 mean = ss / H + (unsigned)eps;
        int64_t rms = (int64_t)isqrt128(mean);
        int64_t* o = out + (size_t)t * H;
        for (int i = 0; i < H; i++) {
            __int128 num = (__int128)row[i] * lnw[i];
            __int128 den;
            if (sh >= 0) { num <<= sh; den = rms; }
            else den = (__int128)rms << (-sh);
            __int128 half = den / 2;
            o[i] = (int64_t)(num >= 0 ? (num + half) / den : -((-num + half) / den));
        }
    }
}
/* in-place rope on (rows, nheads, HD) int64; pos per row */
static void rope_int(int64_t* x, int rows, int nheads, const int* pos) {
    #pragma omp parallel for schedule(static)
    for (int t = 0; t < rows; t++) {
        const int32_t* cos_t = ROPE_COS + (size_t)pos[t] * HD;
        const int32_t* sin_t = ROPE_SIN + (size_t)pos[t] * HD;
        for (int hd = 0; hd < nheads; hd++) {
            int64_t* v = x + ((size_t)t * nheads + hd) * HD;
            int64_t tmp[HD];
            for (int d = 0; d < HD; d++) {
                int64_t rot = d < HD/2 ? -v[d + HD/2] : v[d - HD/2];
                tmp[d] = rshift_round(v[d] * cos_t[d] + rot * sin_t[d], 14);
            }
            memcpy(v, tmp, sizeof tmp);
        }
    }
}
/* scores[0..n) int64 -> p[0..n) int64 (softmax_int) */
static void softmax_int(const int64_t* scores, int n, int64_t* p) {
    int64_t mx = scores[0];
    for (int i = 1; i < n; i++) if (scores[i] > mx) mx = scores[i];
    int64_t s = 0;
    for (int i = 0; i < n; i++) {
        int64_t d = scores[i] - mx;
        if (d < -16 * ONE) d = -16 * ONE;
        if (d > 0) d = 0;
        p[i] = EXP_TAB[(d >> 8) + 4096];
        s += p[i];
    }
    for (int i = 0; i < n; i++) p[i] = (p[i] * ONE + s / 2) / s;
}

/* ---------- weights (mmap .npy cache + manifest FW) ---------- */
typedef struct {
    const int16_t* w;   /* [out][in] */
    int out, in, fw;
    char name[32];
    const int8_t* plane[2]; /* dnnl byte planes, mmap'd, lazy */
} Mat;
typedef struct {
    char dir[1024];
    Mat layer[LAYERS][7]; /* q k v o gate up down */
    const int16_t* ln1[LAYERS]; int ln1_fw[LAYERS];
    const int16_t* ln2[LAYERS]; int ln2_fw[LAYERS];
    Mat lm; const int16_t* fn; int fn_fw;
    const uint16_t* embed; /* [VOCAB][H] bf16 bits */
    int loaded_a, loaded_b; /* layer range actually mmap'd */
    int have_head, have_embed;
} Weights;

static const char* LKEYS[7] = {"q","k","v","o","gate","up","down"};
static const int LOUT[7] = {NQ*HD, NKV*HD, NKV*HD, H, INTER, INTER, H};
static const int LIN[7]  = {H, H, H, NQ*HD, H, H, INTER};

static void* mmap_npy(const char* path, const char* descr, size_t expect_elems, size_t elem_size) {
    int fd = open(path, O_RDONLY);
    if (fd < 0) { fprintf(stderr, "shard_c: cannot open %s\n", path); exit(1); }
    struct stat st; fstat(fd, &st);
    uint8_t* base = mmap(NULL, st.st_size, PROT_READ, MAP_PRIVATE, fd, 0);
    if (base == MAP_FAILED) die("mmap failed");
    if (memcmp(base, "\x93NUMPY", 6)) die("bad npy magic");
    int major = base[6];
    size_t hlen, hoff;
    if (major == 1) { hlen = base[8] | (base[9] << 8); hoff = 10; }
    else { hlen = base[8] | (base[9]<<8) | (base[10]<<16) | ((size_t)base[11]<<24); hoff = 12; }
    char hdr[512]; size_t hn = hlen < sizeof(hdr)-1 ? hlen : sizeof(hdr)-1;
    memcpy(hdr, base + hoff, hn); hdr[hn] = 0;
    if (!strstr(hdr, descr)) { fprintf(stderr, "shard_c: %s descr mismatch: %s\n", path, hdr); exit(1); }
    if (strstr(hdr, "'fortran_order': True")) die("fortran npy unsupported");
    size_t data_off = hoff + hlen;
    if (data_off + expect_elems * elem_size > (size_t)st.st_size) die("npy truncated");
    close(fd);
    return base + data_off;
}
static char* read_file(const char* path, size_t* len) {
    FILE* f = fopen(path, "rb"); if (!f) { fprintf(stderr, "shard_c: cannot open %s\n", path); exit(1); }
    fseek(f, 0, SEEK_END); long n = ftell(f); fseek(f, 0, SEEK_SET);
    char* buf = xmalloc(n + 1);
    if (fread(buf, 1, n, f) != (size_t)n) die("read failed");
    fclose(f); buf[n] = 0; if (len) *len = n;
    return buf;
}
static int manifest_fw(const char* man, const char* name) {
    char pat[64]; snprintf(pat, sizeof pat, "\"%s\":", name);
    const char* p = strstr(man, pat);
    if (!p) { fprintf(stderr, "shard_c: manifest missing %s\n", name); exit(1); }
    return atoi(p + strlen(pat));
}
static void load_mat(Weights* W, Mat* m, const char* name, int out, int in, const char* man) {
    char path[1200]; snprintf(path, sizeof path, "%s/%s.npy", W->dir, name);
    m->w = mmap_npy(path, "<i2", (size_t)out * in, 2);
    m->out = out; m->in = in; m->fw = manifest_fw(man, name);
    snprintf(m->name, sizeof m->name, "%s", name);
    m->plane[0] = m->plane[1] = NULL;
}
static void weights_load(Weights* W, const char* dir, int a, int b, int embed, int head) {
    memset(W, 0, sizeof *W);
    snprintf(W->dir, sizeof W->dir, "%s", dir);
    char path[1200]; snprintf(path, sizeof path, "%s/manifest.json", dir);
    char* man = read_file(path, NULL);
    W->loaded_a = a; W->loaded_b = b; W->have_embed = embed; W->have_head = head;
    for (int li = a; li < b; li++) {
        for (int k = 0; k < 7; k++) {
            char name[32]; snprintf(name, sizeof name, "L%d.%s", li, LKEYS[k]);
            load_mat(W, &W->layer[li][k], name, LOUT[k], LIN[k], man);
        }
        char name[32];
        snprintf(name, sizeof name, "L%d.ln1", li);
        snprintf(path, sizeof path, "%s/%s.npy", dir, name);
        W->ln1[li] = mmap_npy(path, "<i2", H, 2); W->ln1_fw[li] = manifest_fw(man, name);
        snprintf(name, sizeof name, "L%d.ln2", li);
        snprintf(path, sizeof path, "%s/%s.npy", dir, name);
        W->ln2[li] = mmap_npy(path, "<i2", H, 2); W->ln2_fw[li] = manifest_fw(man, name);
    }
    if (embed) {
        snprintf(path, sizeof path, "%s/embed_bf16.npy", dir);
        W->embed = mmap_npy(path, "<u2", (size_t)VOCAB * H, 2);
    }
    if (head) {
        load_mat(W, &W->lm, "lm", VOCAB, H, man);
        snprintf(path, sizeof path, "%s/fn.npy", dir);
        W->fn = mmap_npy(path, "<i2", H, 2); W->fn_fw = manifest_fw(man, "fn");
    }
    free(man);
}
static void embed_rows(Weights* W, const int* toks, int n, int64_t* x) {
    for (int t = 0; t < n; t++) {
        if (toks[t] < 0 || toks[t] >= VOCAB) die("token out of range");
        const uint16_t* row = W->embed + (size_t)toks[t] * H;
        for (int i = 0; i < H; i++) {
            uint32_t bits = (uint32_t)row[i] << 16;
            float f; memcpy(&f, &bits, 4);
            x[(size_t)t * H + i] = llrint((double)f * ONE); /* round-half-even, as np.round */
        }
    }
}

/* ---------- matmul backends: Y[rows][out] = rshift_round(X @ W^T, fw) ---------- */
enum { K_AUTO, K_HAND, K_DNNL, K_SCALAR };
static int g_kernel = K_AUTO;
static int g_dnnl_min_rows = 32;

__attribute__((optimize("O2", "no-tree-vectorize")))
static void lin_scalar(const int64_t* X, const Mat* m, int64_t* Y, int rows) {
    #pragma omp parallel for schedule(static)
    for (int n = 0; n < m->out; n++) {
        const int16_t* wrow = m->w + (size_t)n * m->in;
        for (int r = 0; r < rows; r++) {
            const int64_t* x = X + (size_t)r * m->in;
            __int128 acc = 0;
            for (int k = 0; k < m->in; k++) acc += (__int128)x[k] * wrow[k];
            Y[(size_t)r * m->out + n] = rshift_round((int64_t)acc, m->fw);
        }
    }
}

/* hand vpdpwssd; requires |x| < 2^31 (checked by caller) */
static void lin_hand(const int64_t* X, const Mat* m, int64_t* Y, int rows) {
    int K = m->in, N = m->out;
    int16_t* ch = xmalloc((size_t)rows * 3 * K * 2);
    #pragma omp parallel for schedule(static)
    for (int r = 0; r < rows; r++)
        for (int k = 0; k < K; k++) {
            int64_t x = X[(size_t)r * K + k];
            int64_t c0 = ((x + 1024) & 2047) - 1024;
            int64_t r1 = (x - c0) >> 11;
            int64_t c1 = ((r1 + 1024) & 2047) - 1024;
            int64_t c2 = (r1 - c1) >> 11; /* |c2|<=512 for |x|<2^31 */
            ch[((size_t)r * 3 + 0) * K + k] = (int16_t)c0;
            ch[((size_t)r * 3 + 1) * K + k] = (int16_t)c1;
            ch[((size_t)r * 3 + 2) * K + k] = (int16_t)c2;
        }
    #pragma omp parallel for schedule(static)
    for (int n = 0; n < N; n++) {
        const int16_t* wrow = m->w + (size_t)n * K;
        for (int r0 = 0; r0 < rows; r0 += 4) {
            int mb = rows - r0 < 4 ? rows - r0 : 4;
            int64_t acc64[4][3] = {{0}};
            for (int kb = 0; kb < K; kb += 31 * 32) {
                int kend = kb + 31 * 32 < K ? kb + 31 * 32 : K;
                __m512i a32[4][3];
                for (int b = 0; b < mb; b++) for (int c = 0; c < 3; c++) a32[b][c] = _mm512_setzero_si512();
                for (int k = kb; k < kend; k += 32) {
                    __m512i w = _mm512_loadu_si512(wrow + k);
                    for (int b = 0; b < mb; b++)
                        for (int c = 0; c < 3; c++)
                            a32[b][c] = _mm512_dpwssd_epi32(a32[b][c], w,
                                _mm512_loadu_si512(&ch[((size_t)(r0 + b) * 3 + c) * K + k]));
                }
                for (int b = 0; b < mb; b++)
                    for (int c = 0; c < 3; c++)
                        acc64[b][c] += _mm512_reduce_add_epi32(a32[b][c]);
            }
            for (int b = 0; b < mb; b++) {
                int64_t acc = acc64[b][0] + (acc64[b][1] << 11) + (acc64[b][2] << 22);
                Y[(size_t)(r0 + b) * N + n] = rshift_round(acc, m->fw);
            }
        }
    }
    free(ch);
}

#ifndef CIN_NO_DNNL
/* oneDNN plane backend. Primitive cache keyed by (mat name, plane, rows).
 * Weight planes: derived int8 files in $CIN_PLANE_DIR (default
 * <cache>/planes), generated once from the int16 mmap, then mmap'd.
 * Plain (unblocked) weight format so planes can stay mmap'd; blocked
 * reorder was measured mixed (see BENCH.md) and would force a full
 * in-RAM copy per distinct row count. */
typedef struct DnnlPrim {
    char key[96];
    dnnl_primitive_t prim;
    dnnl_memory_t wmem;
    struct DnnlPrim* next;
} DnnlPrim;
static dnnl_engine_t g_eng = NULL;
static dnnl_stream_t g_strm = NULL;
static DnnlPrim* g_prims = NULL;
static int g_dnnl_failed = 0;

static int dnnl_init(void) {
    if (g_eng) return 1;
    if (g_dnnl_failed) return 0;
    if (dnnl_engine_create(&g_eng, dnnl_cpu, 0) != dnnl_success ||
        dnnl_stream_create(&g_strm, g_eng, dnnl_stream_default_flags) != dnnl_success) {
        g_dnnl_failed = 1; return 0;
    }
    return 1;
}
static const int8_t* mat_plane(Weights* W, Mat* m, int j) {
    if (m->plane[j]) return m->plane[j];
    const char* pdir = getenv("CIN_PLANE_DIR");
    char dir[1200];
    if (pdir) snprintf(dir, sizeof dir, "%s", pdir);
    else snprintf(dir, sizeof dir, "%s/planes", W->dir);
    mkdir(dir, 0755);
    char path[1400]; snprintf(path, sizeof path, "%s/%s.p%d.i8", dir, m->name, j);
    size_t n = (size_t)m->out * m->in;
    struct stat st;
    if (stat(path, &st) != 0 || (size_t)st.st_size != n) {
        char tmp[1450]; snprintf(tmp, sizeof tmp, "%s.tmp%d", path, (int)getpid());
        FILE* f = fopen(tmp, "wb");
        if (!f) return NULL;
        int8_t* buf = xmalloc(1 << 20);
        size_t done = 0;
        while (done < n) {
            size_t chunk = n - done < (1u << 20) ? n - done : (1u << 20);
            for (size_t i = 0; i < chunk; i++) {
                int16_t w = m->w[done + i];
                buf[i] = j == 0 ? (int8_t)(((uint16_t)w & 0xff) - 128) : (int8_t)(w >> 8);
            }
            if (fwrite(buf, 1, chunk, f) != chunk) { fclose(f); free(buf); return NULL; }
            done += chunk;
        }
        free(buf); fclose(f);
        if (rename(tmp, path) != 0 && stat(path, &st) != 0) return NULL;
    }
    int fd = open(path, O_RDONLY);
    if (fd < 0) return NULL;
    void* p = mmap(NULL, n, PROT_READ, MAP_PRIVATE, fd, 0);
    close(fd);
    if (p == MAP_FAILED) return NULL;
    m->plane[j] = p;
    return p;
}
static DnnlPrim* dnnl_get_prim(Weights* W, Mat* m, int j, int rows, int src_signed) {
    char key[96]; snprintf(key, sizeof key, "%s|%d|%d|%d", m->name, j, rows, src_signed);
    for (DnnlPrim* p = g_prims; p; p = p->next)
        if (!strcmp(p->key, key)) return p;
    const int8_t* plane = mat_plane(W, m, j);
    if (!plane) return NULL;
    dnnl_memory_desc_t sd, wd, dd;
    dnnl_dims_t sdims = {rows, m->in}, wdims = {m->in, m->out}, ddims = {rows, m->out};
    dnnl_dims_t sstr = {m->in, 1}, wstr = {1, m->in}, dstr = {m->out, 1};
    if (dnnl_memory_desc_create_with_strides(&sd, 2, sdims,
            src_signed ? dnnl_s8 : dnnl_u8, sstr) != dnnl_success) return NULL;
    if (dnnl_memory_desc_create_with_strides(&wd, 2, wdims, dnnl_s8, wstr) != dnnl_success) return NULL;
    if (dnnl_memory_desc_create_with_strides(&dd, 2, ddims, dnnl_s32, dstr) != dnnl_success) return NULL;
    dnnl_primitive_desc_t pd;
    dnnl_status_t rc = dnnl_matmul_primitive_desc_create(&pd, g_eng, sd, wd, NULL, dd, NULL);
    dnnl_memory_desc_destroy(sd); dnnl_memory_desc_destroy(wd); dnnl_memory_desc_destroy(dd);
    if (rc != dnnl_success) return NULL;
    DnnlPrim* p = xcalloc(1, sizeof *p);
    snprintf(p->key, sizeof p->key, "%s", key);
    const_dnnl_memory_desc_t wdesc = dnnl_primitive_desc_query_md(pd, dnnl_query_weights_md, 0);
    if (dnnl_memory_create(&p->wmem, wdesc, g_eng, (void*)plane) != dnnl_success ||
        dnnl_primitive_create(&p->prim, pd) != dnnl_success) {
        dnnl_primitive_desc_destroy(pd); free(p); return NULL;
    }
    dnnl_primitive_desc_destroy(pd);
    p->next = g_prims; g_prims = p;
    return p;
}
/* returns 1 on success, 0 to fall back */
static int lin_dnnl(Weights* W, const int64_t* X, Mat* m, int64_t* Y, int rows) {
    if (!dnnl_init()) return 0;
    int K = m->in, N = m->out;
    uint8_t* xp[4]; int32_t* dst[4][2];
    int64_t* rowsum = xmalloc((size_t)rows * 4 * 8);
    for (int i = 0; i < 4; i++) xp[i] = xmalloc((size_t)rows * K);
    for (int i = 0; i < 4; i++) for (int j = 0; j < 2; j++) dst[i][j] = xmalloc((size_t)rows * N * 4);
    #pragma omp parallel for schedule(static)
    for (int r = 0; r < rows; r++) {
        int64_t rs[4] = {0,0,0,0};
        for (int k = 0; k < K; k++) {
            uint32_t u = (uint32_t)X[(size_t)r * K + k];
            xp[0][(size_t)r*K+k] = u & 0xff; xp[1][(size_t)r*K+k] = (u >> 8) & 0xff;
            xp[2][(size_t)r*K+k] = (u >> 16) & 0xff; xp[3][(size_t)r*K+k] = u >> 24;
            rs[0] += u & 0xff; rs[1] += (u >> 8) & 0xff;
            rs[2] += (u >> 16) & 0xff; rs[3] += (int8_t)(u >> 24);
        }
        memcpy(rowsum + (size_t)r * 4, rs, sizeof rs);
    }
    int ok = 1;
    for (int i = 0; i < 4 && ok; i++) for (int j = 0; j < 2 && ok; j++) {
        DnnlPrim* p = dnnl_get_prim(W, m, j, rows, i == 3);
        if (!p) { ok = 0; break; }
        dnnl_memory_desc_t sd, dd;
        dnnl_dims_t sdims = {rows, K}, ddims = {rows, N};
        dnnl_dims_t sstr = {K, 1}, dstr = {N, 1};
        dnnl_memory_desc_create_with_strides(&sd, 2, sdims, i == 3 ? dnnl_s8 : dnnl_u8, sstr);
        dnnl_memory_desc_create_with_strides(&dd, 2, ddims, dnnl_s32, dstr);
        dnnl_memory_t smem, dmem;
        dnnl_memory_create(&smem, sd, g_eng, xp[i]);
        dnnl_memory_create(&dmem, dd, g_eng, dst[i][j]);
        dnnl_exec_arg_t args[3] = {{DNNL_ARG_SRC, smem}, {DNNL_ARG_WEIGHTS, p->wmem}, {DNNL_ARG_DST, dmem}};
        if (dnnl_primitive_execute(p->prim, g_strm, 3, args) != dnnl_success) ok = 0;
        dnnl_stream_wait(g_strm);
        dnnl_memory_destroy(smem); dnnl_memory_destroy(dmem);
        dnnl_memory_desc_destroy(sd); dnnl_memory_desc_destroy(dd);
    }
    if (ok) {
        #pragma omp parallel for schedule(static)
        for (int r = 0; r < rows; r++)
            for (int n = 0; n < N; n++) {
                __int128 acc = 0;
                for (int i = 0; i < 4; i++) {
                    acc += (__int128)(dst[i][0][(size_t)r*N+n] + 128 * rowsum[(size_t)r*4+i]) << (8*i);
                    acc += (__int128)dst[i][1][(size_t)r*N+n] << (8*i+8);
                }
                Y[(size_t)r * N + n] = rshift_round((int64_t)acc, m->fw);
            }
    }
    for (int i = 0; i < 4; i++) { free(xp[i]); free(dst[i][0]); free(dst[i][1]); }
    free(rowsum);
    return ok;
}
#endif /* CIN_NO_DNNL */

static void lin(Weights* W, const int64_t* X, Mat* m, int64_t* Y, int rows) {
    if (g_kernel == K_SCALAR) { lin_scalar(X, m, Y, rows); return; }
    /* range check for chunk/plane decompositions */
    int64_t mx = 0;
    #pragma omp parallel for reduction(max:mx) schedule(static)
    for (size_t i = 0; i < (size_t)rows * m->in; i++) {
        int64_t v = X[i] < 0 ? -X[i] : X[i];
        if (v > mx) mx = v;
    }
    if (mx >= (1LL << 31)) { lin_scalar(X, m, Y, rows); return; }
#ifndef CIN_NO_DNNL
    if (g_kernel == K_DNNL || (g_kernel == K_AUTO && rows >= g_dnnl_min_rows)) {
        if (lin_dnnl(W, X, m, Y, rows)) return;
        if (g_kernel == K_DNNL)
            fprintf(stderr, "shard_c: dnnl unavailable for %s rows=%d, hand fallback\n", m->name, rows);
    }
#endif
    lin_hand(X, m, Y, rows);
}

/* ---------- PagedAttention-style KV cache ---------- */
typedef struct KVBlock {
    int ref;
    int32_t* k; /* [nlayers][KV_BLOCK_POS][NKV*HD] */
    int32_t* v;
} KVBlock;
static int g_kv_nlayers = LAYERS;
static KVBlock* kv_block_new(void) {
    KVBlock* b = xcalloc(1, sizeof *b);
    size_t n = (size_t)g_kv_nlayers * KV_BLOCK_POS * NKV * HD;
    b->k = xmalloc(n * 4); b->v = xmalloc(n * 4);
    b->ref = 1;
    return b;
}
static void kv_block_release(KVBlock* b) {
    if (--b->ref == 0) { free(b->k); free(b->v); free(b); }
}
typedef struct Seq {
    int id;
    int* toks; int ntoks, tokcap;
    int prompt_len, n_new, generated;
    KVBlock** table; int nblocks, tablecap;
    int kv_len; /* positions present in KV */
    int done;
} Seq;
static void seq_init(Seq* s, int id, const int* toks, int n, int n_new) {
    memset(s, 0, sizeof *s);
    s->id = id; s->prompt_len = n; s->n_new = n_new;
    s->tokcap = n + n_new + 1; s->toks = xmalloc(s->tokcap * 4);
    memcpy(s->toks, toks, n * 4); s->ntoks = n;
}
static void seq_ensure_pos(Seq* s, int pos) {
    int bi = pos / KV_BLOCK_POS;
    while (s->nblocks <= bi) {
        if (s->nblocks == s->tablecap) {
            s->tablecap = s->tablecap ? s->tablecap * 2 : 8;
            s->table = realloc(s->table, s->tablecap * sizeof(KVBlock*));
            if (!s->table) die("oom");
        }
        s->table[s->nblocks++] = kv_block_new();
    }
    if (s->table[bi]->ref > 1) { /* copy-on-write */
        KVBlock* nb = kv_block_new();
        size_t n = (size_t)g_kv_nlayers * KV_BLOCK_POS * NKV * HD * 4;
        memcpy(nb->k, s->table[bi]->k, n); memcpy(nb->v, s->table[bi]->v, n);
        kv_block_release(s->table[bi]);
        s->table[bi] = nb;
    }
}
static void seq_fork(Seq* dst, Seq* src, int id) {
    *dst = *src; dst->id = id;
    dst->toks = xmalloc(src->tokcap * 4);
    memcpy(dst->toks, src->toks, src->ntoks * 4);
    dst->table = xmalloc((src->tablecap ? src->tablecap : 1) * sizeof(KVBlock*));
    memcpy(dst->table, src->table, src->nblocks * sizeof(KVBlock*));
    for (int i = 0; i < src->nblocks; i++) dst->table[i]->ref++;
}
static void seq_free_kv(Seq* s) {
    for (int i = 0; i < s->nblocks; i++) kv_block_release(s->table[i]);
    s->nblocks = 0;
}
static inline int32_t* kv_ptr(KVBlock* b, int is_v, int layer, int pos) {
    return (is_v ? b->v : b->k) +
           ((size_t)layer * KV_BLOCK_POS + (pos % KV_BLOCK_POS)) * NKV * HD;
}

/* exact int32 dot, n multiple of 16 */
static int64_t dot32(const int32_t* a, const int32_t* b, int n) {
    __m512i acc = _mm512_setzero_si512();
    for (int i = 0; i < n; i += 16) {
        __m512i va = _mm512_loadu_si512(a + i);
        __m512i vb = _mm512_loadu_si512(b + i);
        acc = _mm512_add_epi64(acc, _mm512_mul_epi32(va, vb));
        acc = _mm512_add_epi64(acc, _mm512_mul_epi32(
            _mm512_srli_epi64(va, 32), _mm512_srli_epi64(vb, 32)));
    }
    return _mm512_reduce_add_epi64(acc);
}

/* ---------- forward ---------- */
typedef struct { Seq* seq; int pos; } Row;
/* x: (nrows,H) residual in/out. use_kv: rows carry seq+pos, K/V appended
 * to paged cache and attention reads cache; else single sequence,
 * rows are positions 0..nrows-1, causal within the batch. */
static void forward_layers(Weights* W, int a, int b, Row* rows, int nrows,
                           int64_t* x, int use_kv) {
    int64_t* h = xmalloc((size_t)nrows * H * 8);
    int64_t* q = xmalloc((size_t)nrows * NQ * HD * 8);
    int64_t* kk = xmalloc((size_t)nrows * NKV * HD * 8);
    int64_t* v = xmalloc((size_t)nrows * NKV * HD * 8);
    int64_t* att = xmalloc((size_t)nrows * NQ * HD * 8);
    int64_t* gate = xmalloc((size_t)nrows * INTER * 8);
    int64_t* up = xmalloc((size_t)nrows * INTER * 8);
    int64_t* act = xmalloc((size_t)nrows * INTER * 8);
    int64_t* tmp = xmalloc((size_t)nrows * INTER * 8);
    int* pos = xmalloc(nrows * 4);
    for (int r = 0; r < nrows; r++) {
        pos[r] = use_kv ? rows[r].pos : r;
        if (pos[r] >= MAX_POS) die("position exceeds RoPE table 512");
        if (use_kv) seq_ensure_pos(rows[r].seq, pos[r]);
    }
    for (int li = a; li < b; li++) {
        rmsnorm_int(x, W->ln1[li], W->ln1_fw[li], h, nrows);
        lin(W, h, &W->layer[li][0], q, nrows);
        lin(W, h, &W->layer[li][1], kk, nrows);
        lin(W, h, &W->layer[li][2], v, nrows);
        rope_int(q, nrows, NQ, pos);
        rope_int(kk, nrows, NKV, pos);
        if (use_kv) {
            for (int r = 0; r < nrows; r++) {
                Seq* s = rows[r].seq;
                KVBlock* blk = s->table[pos[r] / KV_BLOCK_POS];
                int32_t* kd = kv_ptr(blk, 0, li - a, pos[r]);
                int32_t* vd = kv_ptr(blk, 1, li - a, pos[r]);
                for (int i = 0; i < NKV * HD; i++) {
                    int64_t kv_ = kk[(size_t)r * NKV * HD + i];
                    int64_t vv = v[(size_t)r * NKV * HD + i];
                    if (kv_ >= (1LL<<31) || kv_ < -(1LL<<31) ||
                        vv >= (1LL<<31) || vv < -(1LL<<31))
                        die("K/V exceeds int32 KV cache range");
                    kd[i] = (int32_t)kv_; vd[i] = (int32_t)vv;
                }
            }
        }
        /* attention */
        #pragma omp parallel
        {
            int64_t* scores = xmalloc(MAX_POS * 8);
            int64_t* p = xmalloc(MAX_POS * 8);
            int32_t* q32 = xmalloc(HD * 4);
            int32_t* p32 = xmalloc(MAX_POS * 4);
            #pragma omp for schedule(static)
            for (int r = 0; r < nrows; r++) {
                int npos = pos[r] + 1;
                for (int hd = 0; hd < NQ; hd++) {
                    int kvh = hd / GROUP;
                    const int64_t* qv = q + ((size_t)r * NQ + hd) * HD;
                    int qfits = 1;
                    for (int d = 0; d < HD; d++) {
                        if (qv[d] >= (1LL<<31) || qv[d] < -(1LL<<31)) qfits = 0;
                        q32[d] = (int32_t)qv[d];
                    }
                    for (int t = 0; t < npos; t++) {
                        int64_t acc;
                        if (use_kv) {
                            Seq* s = rows[r].seq;
                            const int32_t* kd = kv_ptr(s->table[t / KV_BLOCK_POS], 0, li - a, t) + kvh * HD;
                            if (qfits) acc = dot32(q32, kd, HD);
                            else { acc = 0; for (int d = 0; d < HD; d++) acc += qv[d] * kd[d]; }
                        } else {
                            const int64_t* kd = kk + ((size_t)t * NKV + kvh) * HD;
                            acc = 0; for (int d = 0; d < HD; d++) acc += qv[d] * kd[d];
                        }
                        int64_t sc = rshift_round(acc, FA);
                        scores[t] = rshift_round(sc * 46341, 19);
                    }
                    softmax_int(scores, npos, p);
                    for (int t = 0; t < npos; t++) p32[t] = (int32_t)p[t];
                    int64_t* av = att + ((size_t)r * NQ + hd) * HD;
                    for (int d = 0; d < HD; d++) {
                        __int128 acc = 0;
                        if (use_kv) {
                            Seq* s = rows[r].seq;
                            for (int t = 0; t < npos; t++)
                                acc += (__int128)p[t] *
                                       kv_ptr(s->table[t / KV_BLOCK_POS], 1, li - a, t)[kvh * HD + d];
                        } else {
                            for (int t = 0; t < npos; t++)
                                acc += (__int128)p[t] * v[((size_t)t * NKV + kvh) * HD + d];
                        }
                        av[d] = rshift_round((int64_t)acc, FA);
                    }
                }
            }
            free(scores); free(p); free(q32); free(p32);
        }
        lin(W, att, &W->layer[li][3], tmp, nrows);
        for (size_t i = 0; i < (size_t)nrows * H; i++) x[i] += tmp[i];
        rmsnorm_int(x, W->ln2[li], W->ln2_fw[li], h, nrows);
        lin(W, h, &W->layer[li][4], gate, nrows);
        lin(W, h, &W->layer[li][5], up, nrows);
        #pragma omp parallel for schedule(static)
        for (size_t i = 0; i < (size_t)nrows * INTER; i++)
            act[i] = rshift_round(silu_int(gate[i]) * up[i], FA);
        lin(W, act, &W->layer[li][6], tmp, nrows);
        int64_t mx = 0;
        for (size_t i = 0; i < (size_t)nrows * H; i++) {
            x[i] += tmp[i];
            int64_t av = x[i] < 0 ? -x[i] : x[i];
            if (av > mx) mx = av;
        }
        if (mx >= (1LL << 31)) die("residual int32 overflow");
    }
    free(h); free(q); free(kk); free(v); free(att);
    free(gate); free(up); free(act); free(tmp); free(pos);
}
/* logits for selected residual rows; returns malloc'd (nrows,VOCAB) int64 */
static int64_t* head_logits(Weights* W, const int64_t* x, int nrows) {
    int64_t* xf = xmalloc((size_t)nrows * H * 8);
    int64_t* logits = xmalloc((size_t)nrows * VOCAB * 8);
    rmsnorm_int(x, W->fn, W->fn_fw, xf, nrows);
    lin(W, xf, &W->lm, logits, nrows);
    free(xf);
    return logits;
}
static int argmax_i64(const int64_t* v, int n) {
    int best = 0;
    for (int i = 1; i < n; i++) if (v[i] > v[best]) best = i;
    return best;
}

/* ---------- interface codec (iface_encode/decode) ---------- */
static const int EXACT_DIMS[8] = {288, 614, 1312, 745, 25, 1491, 323, 267};
static int iface_bytes_per_token(int bits) {
    if (bits == 32) return H * 4;
    return 1 + 8 * 4 + (H - 8) * (bits == 8 ? 1 : 2);
}
static uint8_t* iface_encode(const int64_t* x, int T, int bits, size_t* out_len) {
    size_t n = (size_t)iface_bytes_per_token(bits) * T;
    uint8_t* buf = xmalloc(n); *out_len = n;
    if (bits == 32) {
        int32_t* o = (int32_t*)buf;
        for (size_t i = 0; i < (size_t)T * H; i++) o[i] = (int32_t)x[i];
        return buf;
    }
    int qmax = (1 << (bits - 1)) - 1;
    int is_exact[H] = {0};
    for (int i = 0; i < 8; i++) is_exact[EXACT_DIMS[i]] = 1;
    uint8_t* e_out = buf;
    int32_t* exact_out = (int32_t*)(buf + T);
    uint8_t* q_out = buf + T + (size_t)T * 8 * 4;
    for (int t = 0; t < T; t++) {
        int64_t mx = 0;
        for (int i = 0; i < H; i++) if (!is_exact[i]) {
            int64_t av = x[(size_t)t*H+i] < 0 ? -x[(size_t)t*H+i] : x[(size_t)t*H+i];
            if (av > mx) mx = av;
        }
        int e = 0;
        while ((int64_t)qmax << e < mx) e++; /* ceil(log2(mx/qmax)), exact */
        e_out[t] = (uint8_t)e;
        for (int i = 0; i < 8; i++)
            exact_out[(size_t)t * 8 + i] = (int32_t)x[(size_t)t*H + EXACT_DIMS[i]];
        int qi = 0;
        for (int i = 0; i < H; i++) if (!is_exact[i]) {
            int64_t qv = rshift_round(x[(size_t)t*H+i], e);
            if (bits == 8) ((int8_t*)q_out)[(size_t)t*(H-8)+qi] = (int8_t)qv;
            else ((int16_t*)q_out)[(size_t)t*(H-8)+qi] = (int16_t)qv;
            qi++;
        }
    }
    return buf;
}
static int64_t* iface_decode(const uint8_t* buf, int T, int bits) {
    int64_t* x = xmalloc((size_t)T * H * 8);
    if (bits == 32) {
        const int32_t* in = (const int32_t*)buf;
        for (size_t i = 0; i < (size_t)T * H; i++) x[i] = in[i];
        return x;
    }
    int is_exact[H] = {0};
    for (int i = 0; i < 8; i++) is_exact[EXACT_DIMS[i]] = 1;
    const uint8_t* e_in = buf;
    const int32_t* exact_in = (const int32_t*)(buf + T);
    const uint8_t* q_in = buf + T + (size_t)T * 8 * 4;
    for (int t = 0; t < T; t++) {
        for (int i = 0; i < 8; i++)
            x[(size_t)t*H + EXACT_DIMS[i]] = exact_in[(size_t)t * 8 + i];
        int qi = 0;
        for (int i = 0; i < H; i++) if (!is_exact[i]) {
            int64_t qv = bits == 8 ? ((const int8_t*)q_in)[(size_t)t*(H-8)+qi]
                                   : ((const int16_t*)q_in)[(size_t)t*(H-8)+qi];
            x[(size_t)t*H+i] = qv << e_in[t];
            qi++;
        }
    }
    return x;
}

/* ---------- CLI ---------- */
static const char* arg_val(int argc, char** argv, const char* name) {
    for (int i = 1; i + 1 < argc; i++) if (!strcmp(argv[i], name)) return argv[i+1];
    return NULL;
}
static int arg_flag(int argc, char** argv, const char* name) {
    for (int i = 1; i < argc; i++) if (!strcmp(argv[i], name)) return 1;
    return 0;
}
static int parse_csv_ints(const char* s, int** out) {
    int cap = 16, n = 0; int* a = xmalloc(cap * 4);
    const char* p = s;
    while (*p) {
        if (n == cap) { cap *= 2; a = realloc(a, cap * 4); if (!a) die("oom"); }
        char* end; a[n++] = strtol(p, &end, 10);
        p = *end == ',' ? end + 1 : end;
    }
    *out = a; return n;
}
static void write_file(const char* path, const void* data, size_t n) {
    FILE* f = fopen(path, "wb"); if (!f) { fprintf(stderr, "shard_c: cannot write %s\n", path); exit(1); }
    if (fwrite(data, 1, n, f) != n) die("write failed");
    fclose(f);
}

static int cmd_block(int argc, char** argv) {
    const char* cache = arg_val(argc, argv, "--cache");
    const char* layers = arg_val(argc, argv, "--layers");
    const char* tokens = arg_val(argc, argv, "--tokens");
    const char* input = arg_val(argc, argv, "--input");
    const char* output = arg_val(argc, argv, "--output");
    const char* logits_out = arg_val(argc, argv, "--logits-output");
    int head = arg_flag(argc, argv, "--head");
    int bits = arg_val(argc, argv, "--bits") ? atoi(arg_val(argc, argv, "--bits")) : 32;
    if (!cache || !layers || (!tokens && !input)) die("block needs --cache --layers and --tokens or --input");
    int a, b;
    if (sscanf(layers, "%d:%d", &a, &b) != 2 || a < 0 || b > LAYERS || a > b) die("bad --layers");
    Weights W; weights_load(&W, cache, a, b, tokens != NULL, head);
    int64_t* x; int T;
    if (tokens) {
        int* toks; T = parse_csv_ints(tokens, &toks);
        x = xmalloc((size_t)T * H * 8);
        embed_rows(&W, toks, T, x);
        free(toks);
    } else {
        const char* ts = arg_val(argc, argv, "--T");
        if (!ts) die("--input needs --T");
        T = atoi(ts);
        size_t len; uint8_t* buf = (uint8_t*)read_file(input, &len);
        if (len != (size_t)iface_bytes_per_token(bits) * T) die("input size mismatch for --T/--bits");
        x = iface_decode(buf, T, bits);
        free(buf);
    }
    double t0 = now_s();
    forward_layers(&W, a, b, NULL, T, x, 0);
    if (head) {
        int64_t* logits = head_logits(&W, x, T);
        int nxt = argmax_i64(logits + (size_t)(T - 1) * VOCAB, VOCAB);
        char hash[65]; sha256_hex(logits, (size_t)T * VOCAB * 8, hash);
        printf("{\"next_token\": %d, \"logits_hash\": \"%s\"}\n", nxt, hash);
        if (logits_out) write_file(logits_out, logits, (size_t)T * VOCAB * 8);
        if (output) {
            char js[160]; int n = snprintf(js, sizeof js,
                "{\"next_token\": %d, \"logits_hash\": \"%s\"}\n", nxt, hash);
            write_file(output, js, n);
        }
        free(logits);
    } else {
        if (!output) die("block without --head needs --output");
        size_t len; uint8_t* buf = iface_encode(x, T, bits, &len);
        write_file(output, buf, len);
        free(buf);
    }
    fprintf(stderr, "{\"cmd\":\"block\",\"layers\":[%d,%d],\"T\":%d,\"head\":%d,\"sec\":%.4f}\n",
            a, b, T, head, now_s() - t0);
    free(x);
    return 0;
}

char g_fork_hash[65] = {0};
/* gen: KV-cache + continuous batching scheduler (or --no-kv reference path) */
static int cmd_gen(int argc, char** argv) {
    const char* cache = arg_val(argc, argv, "--cache");
    if (!cache) die("gen needs --cache");
    int no_kv = arg_flag(argc, argv, "--no-kv");
    /* collect prompts */
    typedef struct { int* toks; int n, n_new; } Prompt;
    Prompt* prompts = NULL; int nprompt = 0;
    const char* prompts_s = arg_val(argc, argv, "--prompts");
    if (prompts_s) {
        const char* ns_s = arg_val(argc, argv, "--ns");
        if (!ns_s) die("--prompts needs --ns");
        int* ns; int nns = parse_csv_ints(ns_s, &ns);
        char* copy = strdup(prompts_s);
        for (char* part = strtok(copy, ";"); part; part = strtok(NULL, ";")) {
            prompts = realloc(prompts, (nprompt + 1) * sizeof(Prompt));
            prompts[nprompt].n = parse_csv_ints(part, &prompts[nprompt].toks);
            prompts[nprompt].n_new = nprompt < nns ? ns[nprompt] : ns[nns - 1];
            nprompt++;
        }
        free(copy); free(ns);
    } else {
        const char* tokens = arg_val(argc, argv, "--tokens");
        const char* n_s = arg_val(argc, argv, "--n");
        if (!tokens || !n_s) die("gen needs --tokens --n or --prompts --ns");
        int batch = arg_val(argc, argv, "--batch") ? atoi(arg_val(argc, argv, "--batch")) : 1;
        int* toks; int n = parse_csv_ints(tokens, &toks);
        prompts = xmalloc(batch * sizeof(Prompt)); nprompt = batch;
        for (int i = 0; i < batch; i++) {
            prompts[i].toks = toks; prompts[i].n = n; prompts[i].n_new = atoi(n_s);
        }
    }
    int max_batch = arg_val(argc, argv, "--max-batch") ? atoi(arg_val(argc, argv, "--max-batch")) : nprompt;
    if (max_batch < 1) max_batch = 1;
    Weights W; weights_load(&W, cache, 0, LAYERS, 1, 1);
    g_kv_nlayers = LAYERS;

    if (no_kv) {
        if (nprompt != 1) die("--no-kv is single-sequence");
        int* toks = xmalloc((prompts[0].n + prompts[0].n_new) * 4);
        memcpy(toks, prompts[0].toks, prompts[0].n * 4);
        int nt = prompts[0].n;
        double t_pre = 0, t_dec = 0;
        for (int step = 0; step < prompts[0].n_new; step++) {
            double t0 = now_s();
            int64_t* x = xmalloc((size_t)nt * H * 8);
            embed_rows(&W, toks, nt, x);
            forward_layers(&W, 0, LAYERS, NULL, nt, x, 0);
            int64_t* logits = head_logits(&W, x + (size_t)(nt - 1) * H, 1);
            int nxt = argmax_i64(logits, VOCAB);
            char hash[65]; sha256_hex(logits, (size_t)VOCAB * 8, hash);
            printf("0 %d %d %s\n", step, nxt, hash); fflush(stdout);
            toks[nt++] = nxt;
            free(x); free(logits);
            if (step == 0) t_pre = now_s() - t0; else t_dec += now_s() - t0;
        }
        fprintf(stderr, "{\"cmd\":\"gen\",\"no_kv\":1,\"prefill_sec\":%.4f,\"decode_sec\":%.4f,\"decode_steps\":%d}\n",
                t_pre, t_dec, prompts[0].n_new > 0 ? prompts[0].n_new - 1 : 0);
        return 0;
    }

    Seq* seqs = xcalloc(nprompt, sizeof(Seq));
    int* state = xcalloc(nprompt, 4); /* 0 pending 1 active 2 done */
    for (int i = 0; i < nprompt; i++)
        seq_init(&seqs[i], i, prompts[i].toks, prompts[i].n, prompts[i].n_new);
    int same_prompt_batch = prompts_s == NULL && nprompt > 1;
    double t_prefill = 0, t_decode = 0; int decode_steps = 0, decode_rows = 0;
    int remaining = nprompt, next_pending = 0, active = 0;
    while (remaining > 0) {
        /* admit + prefill while slots free (continuous batching) */
        while (active < max_batch && next_pending < nprompt) {
            Seq* s = &seqs[next_pending];
            if (same_prompt_batch && next_pending > 0 && state[0] != 0 && seqs[0].generated == 1) {
                /* fork shared-prefix KV blocks (refcounted, CoW on append) */
                int gen = seqs[0].generated;
                seq_fork(s, &seqs[0], s->id);
                /* seq 0 may have decoded further if admitted earlier in a
                 * previous wave; only fork at identical progress */
                if (gen != 1) die("internal: fork progress mismatch");
                printf("%d 0 %d %s\n", s->id, s->toks[s->ntoks - 1], g_fork_hash); fflush(stdout);
                state[next_pending] = s->generated >= s->n_new ? 2 : 1;
                if (state[next_pending] == 1) active++; else { remaining--; seq_free_kv(s); }
                next_pending++;
                continue;
            }
            double t0 = now_s();
            int T = s->prompt_len;
            int64_t* x = xmalloc((size_t)T * H * 8);
            embed_rows(&W, s->toks, T, x);
            Row* rows = xmalloc(T * sizeof(Row));
            for (int r = 0; r < T; r++) { rows[r].seq = s; rows[r].pos = r; }
            forward_layers(&W, 0, LAYERS, rows, T, x, 1);
            s->kv_len = T;
            int64_t* logits = head_logits(&W, x + (size_t)(T - 1) * H, 1);
            int nxt = argmax_i64(logits, VOCAB);
            char hash[65]; sha256_hex(logits, (size_t)VOCAB * 8, hash);
            printf("%d 0 %d %s\n", s->id, nxt, hash); fflush(stdout);
            if (same_prompt_batch) memcpy(g_fork_hash, hash, 65);
            s->toks[s->ntoks++] = nxt;
            s->generated = 1;
            free(x); free(rows); free(logits);
            t_prefill += now_s() - t0;
            if (s->generated >= s->n_new) { state[next_pending] = 2; remaining--; seq_free_kv(s); }
            else { state[next_pending] = 1; active++; }
            next_pending++;
        }
        if (active == 0) continue;
        /* one batched decode step for all active sequences */
        double t0 = now_s();
        Row* rows = xmalloc(active * sizeof(Row));
        Seq** act = xmalloc(active * sizeof(Seq*));
        int na = 0;
        for (int i = 0; i < nprompt; i++) if (state[i] == 1) {
            act[na] = &seqs[i];
            rows[na].seq = &seqs[i];
            rows[na].pos = seqs[i].ntoks - 1;
            na++;
        }
        int64_t* x = xmalloc((size_t)na * H * 8);
        for (int i = 0; i < na; i++) {
            int tok = act[i]->toks[act[i]->ntoks - 1];
            embed_rows(&W, &tok, 1, x + (size_t)i * H);
        }
        forward_layers(&W, 0, LAYERS, rows, na, x, 1);
        int64_t* logits = head_logits(&W, x, na);
        for (int i = 0; i < na; i++) {
            Seq* s = act[i];
            s->kv_len = s->ntoks;
            int nxt = argmax_i64(logits + (size_t)i * VOCAB, VOCAB);
            char hash[65]; sha256_hex(logits + (size_t)i * VOCAB, (size_t)VOCAB * 8, hash);
            printf("%d %d %d %s\n", s->id, s->generated, nxt, hash); fflush(stdout);
            s->toks[s->ntoks++] = nxt;
            s->generated++;
            if (s->generated >= s->n_new) {
                state[s->id] = 2; active--; remaining--; seq_free_kv(s);
            }
        }
        free(rows); free(act); free(x); free(logits);
        t_decode += now_s() - t0; decode_steps++; decode_rows += na;
    }
    fprintf(stderr, "{\"cmd\":\"gen\",\"seqs\":%d,\"max_batch\":%d,\"prefill_sec\":%.4f,"
                    "\"decode_sec\":%.4f,\"decode_steps\":%d,\"decode_rows\":%d}\n",
            nprompt, max_batch, t_prefill, t_decode, decode_steps, decode_rows);
    return 0;
}
int main(int argc, char** argv) {
    const char* k = getenv("CIN_KERNEL");
    if (k) {
        if (!strcmp(k, "hand")) g_kernel = K_HAND;
        else if (!strcmp(k, "dnnl")) g_kernel = K_DNNL;
        else if (!strcmp(k, "scalar")) g_kernel = K_SCALAR;
        else if (!strcmp(k, "auto")) g_kernel = K_AUTO;
        else die("bad CIN_KERNEL");
    }
    const char* mr = getenv("CIN_DNNL_MIN_ROWS");
    if (mr) g_dnnl_min_rows = atoi(mr);
    const char* th = arg_val(argc, argv, "--threads");
    if (!th) th = getenv("CIN_THREADS");
    if (th) omp_set_num_threads(atoi(th));
    if (argc < 2) die("usage: shard_c block|gen ...");
    if (!strcmp(argv[1], "block")) return cmd_block(argc, argv);
    if (!strcmp(argv[1], "gen")) return cmd_gen(argc, argv);
    die("unknown subcommand");
    return 1;
}
