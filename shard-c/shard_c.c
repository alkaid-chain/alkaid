/* Alkaid shard integer inference engine (C).
 *
 * Bit-exact implementation of the integer spec in cin/shard.py:
 * activations int32 fixed point 2^16 (carried in int64 buffers),
 * weights int16 with per-matrix power-of-two scale FW (v3 tier) or
 * int8 with per-output-row power-of-two FW (int8 tier, manifest
 * "weight_bits": 8; norm vectors per-vector FW, embedding per-row
 * int8, activations/LUTs unchanged), LUT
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
 *    x = b0+256*b1+65536*b2+2^24*b3 (b0..b2 u8, b3 s8 fed biased
 *    as u3=b3+128 with -128*rowsum(c_j) correction),
 *    W = c0+256*c1 (c0 u8, c1 s8), c0 = c0s+128 =>
 *    b_i*c0 = b_i*c0s + 128*b_i (correction is column-independent).
 *    Plane acc bound: K<=4608, |prod|<=255*128 => |acc|<=1.51e8.
 *    Weight planes are derived files mmap'd from the plane dir.
 *    Used by `auto` only for rows>=CIN_DNNL_MIN_ROWS (default 8):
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
#include <sys/resource.h>
#if defined(__x86_64__) || defined(__i386__)
#include <immintrin.h>
#endif
/* Kernel arch selection: AVX512-VNNI fast path when compiled for it
 * (-march=native on a VNNI CPU), AVX2 path with -mavx2, plain scalar
 * otherwise. All paths are exact integer arithmetic, so output is
 * bit-identical on every arch; only speed differs. */
#if defined(__AVX512VNNI__) && defined(__AVX512F__)
#define CIN_AVX512 1
#else
#define CIN_AVX512 0
#endif
#if !CIN_AVX512 && defined(__AVX2__)
#define CIN_AVX2 1
#else
#define CIN_AVX2 0
#endif
#if CIN_AVX2
static inline int32_t reduce256_epi32(__m256i v) {
    __m128i lo = _mm256_castsi256_si128(v);
    __m128i hi = _mm256_extracti128_si256(v, 1);
    __m128i s = _mm_add_epi32(lo, hi);
    s = _mm_add_epi32(s, _mm_srli_si128(s, 8));
    s = _mm_add_epi32(s, _mm_srli_si128(s, 4));
    return _mm_cvtsi128_si32(s);
}
static inline int64_t reduce256_epi64(__m256i v) {
    int64_t t[4];
    _mm256_storeu_si256((__m256i*)t, v);
    return t[0] + t[1] + t[2] + t[3];
}
#endif
#include <omp.h>
#ifndef CIN_NO_DNNL
#include <oneapi/dnnl/dnnl.h>
#endif
#ifdef CIN_HAVE_BROTLI
#include <brotli/encode.h>
#include <brotli/decode.h>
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
static double cpu_s(void) { struct rusage ru; getrusage(RUSAGE_SELF, &ru);
    return ru.ru_utime.tv_sec + ru.ru_utime.tv_usec*1e-6 + ru.ru_stime.tv_sec + ru.ru_stime.tv_usec*1e-6; }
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
    if (s < 0) return acc << (-s); /* exact; FW<0 only if |w|max>qmax */
    if (s == 0) return acc;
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
    #pragma omp parallel for schedule(static) if(rows > 4)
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
    #pragma omp parallel for schedule(static) if(rows > 4)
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
    const int16_t* w;   /* [out][in], int16 tier */
    const int8_t* w8;   /* [out][in], int8 tier (exactly one set) */
    int out, in, fw;
    int* fw_row;        /* per-output-row FW (int8 tier), else NULL */
    char name[32];
    const int8_t* plane[2]; /* dnnl byte planes, mmap'd, lazy */
    int32_t* wrowsum[2];    /* per-output-row plane sums (b3 bias corr) */
} Mat;
typedef struct {
    char dir[1024];
    Mat layer[LAYERS][7]; /* q k v o gate up down */
    const int16_t* ln1[LAYERS]; int ln1_fw[LAYERS];
    const int16_t* ln2[LAYERS]; int ln2_fw[LAYERS];
    Mat lm; const int16_t* fn; int fn_fw;
    const uint16_t* embed; /* [VOCAB][H] bf16 bits */
    const int8_t* embed8;  /* [VOCAB][H] int8 tier */
    int* embed_fw;         /* per-row FW for embed8 */
    int weight_bits;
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
/* FW registry value: scalar, or [f0,f1,...] per output row. */
static int manifest_fw_rows(const char* man, const char* name, int out,
                            int** fw_row) {
    char pat[64]; snprintf(pat, sizeof pat, "\"%s\":", name);
    const char* p = strstr(man, pat);
    if (!p) { fprintf(stderr, "shard_c: manifest missing %s\n", name); exit(1); }
    p += strlen(pat);
    while (*p == ' ') p++;
    *fw_row = NULL;
    if (*p != '[') return atoi(p);
    int* rows = xmalloc((size_t)out * 4);
    p++;
    for (int i = 0; i < out; i++) {
        char* end; rows[i] = (int)strtol(p, &end, 10);
        if (end == p) die("bad fw list in manifest");
        p = end;
        while (*p == ' ' || *p == ',') p++;
    }
    *fw_row = rows;
    return rows[0];
}
static inline int mat_fw(const Mat* m, int n) {
    return m->fw_row ? m->fw_row[n] : m->fw;
}
static void load_mat(Weights* W, Mat* m, const char* name, int out, int in, const char* man) {
    char path[1200]; snprintf(path, sizeof path, "%s/%s.npy", W->dir, name);
    m->w = NULL; m->w8 = NULL;
    if (W->weight_bits == 8)
        m->w8 = mmap_npy(path, "|i1", (size_t)out * in, 1);
    else
        m->w = mmap_npy(path, "<i2", (size_t)out * in, 2);
    m->out = out; m->in = in;
    m->fw = manifest_fw_rows(man, name, out, &m->fw_row);
    snprintf(m->name, sizeof m->name, "%s", name);
    m->plane[0] = m->plane[1] = NULL;
    m->wrowsum[0] = m->wrowsum[1] = NULL;
}
/* norm vector: int16 tier mmap; int8 tier widened copy (H elems) */
static const int16_t* load_ln(Weights* W, const char* dir, const char* name) {
    char path[1200]; snprintf(path, sizeof path, "%s/%s.npy", dir, name);
    if (W->weight_bits != 8) return mmap_npy(path, "<i2", H, 2);
    const int8_t* src = mmap_npy(path, "|i1", H, 1);
    int16_t* dst = xmalloc(H * 2);
    for (int i = 0; i < H; i++) dst[i] = src[i];
    return dst;
}
static void weights_load(Weights* W, const char* dir, int a, int b, int embed, int head) {
    memset(W, 0, sizeof *W);
    snprintf(W->dir, sizeof W->dir, "%s", dir);
    char path[1200]; snprintf(path, sizeof path, "%s/manifest.json", dir);
    char* man = read_file(path, NULL);
    W->weight_bits = strstr(man, "\"weight_bits\": 8") ? 8 : 16;
    W->loaded_a = a; W->loaded_b = b; W->have_embed = embed; W->have_head = head;
    for (int li = a; li < b; li++) {
        for (int k = 0; k < 7; k++) {
            char name[32]; snprintf(name, sizeof name, "L%d.%s", li, LKEYS[k]);
            load_mat(W, &W->layer[li][k], name, LOUT[k], LIN[k], man);
        }
        char name[32];
        snprintf(name, sizeof name, "L%d.ln1", li);
        W->ln1[li] = load_ln(W, dir, name); W->ln1_fw[li] = manifest_fw(man, name);
        snprintf(name, sizeof name, "L%d.ln2", li);
        W->ln2[li] = load_ln(W, dir, name); W->ln2_fw[li] = manifest_fw(man, name);
    }
    if (embed) {
        int embed_bits = strstr(man, "\"embed_bits\": 8") ? 8 : 16;
        const char* eb = getenv("CIN_EMBED_BITS"); /* A/B override */
        if (eb) embed_bits = atoi(eb);
        if (embed_bits == 8) {
            snprintf(path, sizeof path, "%s/embed_i8.npy", dir);
            W->embed8 = mmap_npy(path, "|i1", (size_t)VOCAB * H, 1);
            manifest_fw_rows(man, "embed_fw", VOCAB, &W->embed_fw);
            if (!W->embed_fw) die("manifest missing embed_fw list");
        } else {
            snprintf(path, sizeof path, "%s/embed_bf16.npy", dir);
            W->embed = mmap_npy(path, "<u2", (size_t)VOCAB * H, 2);
        }
    }
    if (head) {
        load_mat(W, &W->lm, "lm", VOCAB, H, man);
        W->fn = load_ln(W, dir, "fn"); W->fn_fw = manifest_fw(man, "fn");
    }
    free(man);
}
static void embed_rows(Weights* W, const int* toks, int n, int64_t* x) {
    for (int t = 0; t < n; t++) {
        if (toks[t] < 0 || toks[t] >= VOCAB) die("token out of range");
        if (W->embed8) { /* value = w_i8 * 2^(FA-FW[row]), exact */
            const int8_t* row = W->embed8 + (size_t)toks[t] * H;
            int sh = FA - W->embed_fw[toks[t]];
            for (int i = 0; i < H; i++)
                x[(size_t)t * H + i] = sh >= 0
                    ? (int64_t)row[i] << sh
                    : rshift_round(row[i], -sh);
            continue;
        }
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
static int g_dnnl_min_rows = 8;

__attribute__((optimize("O2", "no-tree-vectorize")))
static void lin_scalar(const int64_t* X, const Mat* m, int64_t* Y, int rows) {
    #pragma omp parallel for schedule(static)
    for (int n = 0; n < m->out; n++) {
        for (int r = 0; r < rows; r++) {
            const int64_t* x = X + (size_t)r * m->in;
            __int128 acc = 0;
            if (m->w8) {
                const int8_t* wrow = m->w8 + (size_t)n * m->in;
                for (int k = 0; k < m->in; k++) acc += (__int128)x[k] * wrow[k];
            } else {
                const int16_t* wrow = m->w + (size_t)n * m->in;
                for (int k = 0; k < m->in; k++) acc += (__int128)x[k] * wrow[k];
            }
            Y[(size_t)r * m->out + n] = rshift_round((int64_t)acc, mat_fw(m, n));
        }
    }
}

/* hand kernel; requires |x| < 2^31 (checked by caller).
 * AVX512-VNNI: vpdpwssd. AVX2: _mm256_madd_epi16 (exact int32 pair
 * sums, no saturation; lane bound identical, flush every 31 iters).
 * Scalar fallback otherwise. */
static void lin_hand(const int64_t* X, const Mat* m, int64_t* Y, int rows) {
#if !CIN_AVX512 && !CIN_AVX2
    lin_scalar(X, m, Y, rows);
    return;
#else
    int K = m->in, N = m->out;
    int16_t* ch = xmalloc((size_t)rows * 3 * K * 2);
    #pragma omp parallel for schedule(static) if(rows > 4)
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
#if CIN_AVX512
    const int STEP = 32;
#else
    const int STEP = 16;
#endif
    #pragma omp parallel for schedule(static)
    for (int n = 0; n < N; n++) {
        const int16_t* wrow = m->w ? m->w + (size_t)n * K : NULL;
        const int8_t* wrow8 = m->w8 ? m->w8 + (size_t)n * K : NULL;
        for (int r0 = 0; r0 < rows; r0 += 4) {
            int mb = rows - r0 < 4 ? rows - r0 : 4;
            int64_t acc64[4][3] = {{0}};
            for (int kb = 0; kb < K; kb += 31 * STEP) {
                int kend = kb + 31 * STEP < K ? kb + 31 * STEP : K;
#if CIN_AVX512
                __m512i a32[4][3];
                for (int b = 0; b < mb; b++) for (int c = 0; c < 3; c++) a32[b][c] = _mm512_setzero_si512();
                for (int k = kb; k < kend; k += 32) {
                    /* int8 tier: sign-extend 32 weight bytes to the
                     * int16 lanes vpdpwssd wants. Overflow bound only
                     * tightens (|w|<=127), same flush cadence. */
                    __m512i w = wrow8
                        ? _mm512_cvtepi8_epi16(_mm256_loadu_si256(
                              (const __m256i*)(wrow8 + k)))
                        : _mm512_loadu_si512(wrow + k);
                    for (int b = 0; b < mb; b++)
                        for (int c = 0; c < 3; c++)
                            a32[b][c] = _mm512_dpwssd_epi32(a32[b][c], w,
                                _mm512_loadu_si512(&ch[((size_t)(r0 + b) * 3 + c) * K + k]));
                }
                for (int b = 0; b < mb; b++)
                    for (int c = 0; c < 3; c++)
                        acc64[b][c] += _mm512_reduce_add_epi32(a32[b][c]);
#else /* AVX2 */
                __m256i a32[4][3];
                for (int b = 0; b < mb; b++) for (int c = 0; c < 3; c++) a32[b][c] = _mm256_setzero_si256();
                for (int k = kb; k < kend; k += 16) {
                    __m256i w = wrow8
                        ? _mm256_cvtepi8_epi16(_mm_loadu_si128(
                              (const __m128i*)(wrow8 + k)))
                        : _mm256_loadu_si256((const __m256i*)(wrow + k));
                    for (int b = 0; b < mb; b++)
                        for (int c = 0; c < 3; c++)
                            a32[b][c] = _mm256_add_epi32(a32[b][c],
                                _mm256_madd_epi16(w,
                                    _mm256_loadu_si256((const __m256i*)
                                        &ch[((size_t)(r0 + b) * 3 + c) * K + k])));
                }
                for (int b = 0; b < mb; b++)
                    for (int c = 0; c < 3; c++)
                        acc64[b][c] += reduce256_epi32(a32[b][c]);
#endif
            }
            for (int b = 0; b < mb; b++) {
                int64_t acc = acc64[b][0] + (acc64[b][1] << 11) + (acc64[b][2] << 22);
                Y[(size_t)(r0 + b) * N + n] = rshift_round(acc, mat_fw(m, n));
            }
        }
    }
    free(ch);
#endif
}

/* int8-native hand kernel: vpdpbusd (u8 x s8 -> s32). Activation
 * split into its 4 LE byte planes (b3 biased +128, one correction
 * -128*rowsum(w)<<24); weights are the int8 row itself. Per 64 k
 * and row: 4 vpdpbusd + 256B chunk loads, vs widening path's
 * 6 vpdpwssd + 384B chunk loads + 2 cvt. Overflow: one lane sums
 * 4 products/iter, |prod| <= 255*127, K <= 4608 => 72 iters =>
 * |lane| <= 72*4*255*127 = 9.3e6 << 2^31, no flush needed.
 * Requires K % 64 == 0 (all model matrices) and |x| < 2^31
 * (caller-checked, same as lin_hand). CIN_INT8_KERNEL=widen
 * selects the widening path for A/B. */
static int g_int8_widen = 0;
static void lin_hand8(const int64_t* X, Mat* m, int64_t* Y, int rows) {
#if !CIN_AVX512 && !CIN_AVX2
    lin_scalar(X, m, Y, rows);
    return;
#else
    int K = m->in, N = m->out;
    if (!m->wrowsum[0]) {
        m->wrowsum[0] = xmalloc((size_t)N * 4);
        #pragma omp parallel for schedule(static)
        for (int n = 0; n < N; n++) {
            int32_t ss = 0;
            const int8_t* wrow = m->w8 + (size_t)n * K;
            for (int k = 0; k < K; k++) ss += wrow[k];
            m->wrowsum[0][n] = ss;
        }
    }
    uint8_t* ch = xmalloc((size_t)rows * 4 * K);
    #pragma omp parallel for schedule(static) if(rows > 4)
    for (int r = 0; r < rows; r++)
        for (int k = 0; k < K; k++) {
            uint32_t u = (uint32_t)X[(size_t)r * K + k];
            ch[((size_t)r * 4 + 0) * K + k] = u & 0xff;
            ch[((size_t)r * 4 + 1) * K + k] = (u >> 8) & 0xff;
            ch[((size_t)r * 4 + 2) * K + k] = (u >> 16) & 0xff;
            ch[((size_t)r * 4 + 3) * K + k] = (u >> 24) ^ 0x80;
        }
    #pragma omp parallel for schedule(static)
    for (int n = 0; n < N; n++) {
        const int8_t* wrow = m->w8 + (size_t)n * K;
        for (int r0 = 0; r0 < rows; r0 += 4) {
            int mb = rows - r0 < 4 ? rows - r0 : 4;
#if CIN_AVX512
            __m512i a[4][4];
            for (int b = 0; b < mb; b++)
                for (int c = 0; c < 4; c++) a[b][c] = _mm512_setzero_si512();
            for (int k = 0; k < K; k += 64) {
                __m512i w = _mm512_loadu_si512(wrow + k);
                for (int b = 0; b < mb; b++)
                    for (int c = 0; c < 4; c++)
                        a[b][c] = _mm512_dpbusd_epi32(a[b][c],
                            _mm512_loadu_si512(
                                &ch[((size_t)(r0 + b) * 4 + c) * K + k]), w);
            }
            for (int b = 0; b < mb; b++) {
                __int128 acc = 0;
                for (int c = 0; c < 4; c++)
                    acc += (__int128)_mm512_reduce_add_epi32(a[b][c])
                           << (8 * c);
                acc -= (__int128)128 * m->wrowsum[0][n] << 24;
                Y[(size_t)(r0 + b) * N + n] =
                    rshift_round((int64_t)acc, mat_fw(m, n));
            }
#else /* AVX2: widen u8/s8 to int16 then madd_epi16.
       * _mm256_maddubs_epi16 is NOT usable here: pair sum max
       * 2*255*127 = 64770 > int16 max, saturation would change
       * results. Widened madd pair sums are exact int32; per-lane
       * bound K<=4608: 576 products * 255*127 = 1.87e7 << 2^31. */
            __m256i a[4][4];
            for (int b = 0; b < mb; b++)
                for (int c = 0; c < 4; c++) a[b][c] = _mm256_setzero_si256();
            for (int k = 0; k < K; k += 32) {
                for (int half = 0; half < 2; half++) {
                    __m256i w = _mm256_cvtepi8_epi16(_mm_loadu_si128(
                        (const __m128i*)(wrow + k + 16 * half)));
                    for (int b = 0; b < mb; b++)
                        for (int c = 0; c < 4; c++) {
                            __m256i u = _mm256_cvtepu8_epi16(
                                _mm_loadu_si128((const __m128i*)
                                    &ch[((size_t)(r0 + b) * 4 + c) * K
                                        + k + 16 * half]));
                            a[b][c] = _mm256_add_epi32(a[b][c],
                                _mm256_madd_epi16(u, w));
                        }
                }
            }
            for (int b = 0; b < mb; b++) {
                __int128 acc = 0;
                for (int c = 0; c < 4; c++)
                    acc += (__int128)reduce256_epi32(a[b][c]) << (8 * c);
                acc -= (__int128)128 * m->wrowsum[0][n] << 24;
                Y[(size_t)(r0 + b) * N + n] =
                    rshift_round((int64_t)acc, mat_fw(m, n));
            }
#endif
        }
    }
    free(ch);
#endif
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
    if (m->w8) return m->w8; /* int8 tier: the weight IS the plane */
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
static DnnlPrim* dnnl_get_prim(Weights* W, Mat* m, int j, int rows) {
    char key[96]; snprintf(key, sizeof key, "%s|%d|%d", m->name, j, rows);
    for (DnnlPrim* p = g_prims; p; p = p->next)
        if (!strcmp(p->key, key)) return p;
    const int8_t* plane = mat_plane(W, m, j);
    if (!plane) return NULL;
    dnnl_memory_desc_t sd, wd, dd;
    dnnl_dims_t sdims = {rows, m->in}, wdims = {m->in, m->out}, ddims = {rows, m->out};
    dnnl_dims_t sstr = {m->in, 1}, wstr = {1, m->in}, dstr = {m->out, 1};
    if (dnnl_memory_desc_create_with_strides(&sd, 2, sdims,
            dnnl_u8, sstr) != dnnl_success) return NULL;
    if (dnnl_memory_desc_create_with_strides(&wd, 2, wdims, dnnl_s8, wstr) != dnnl_success) {
        dnnl_memory_desc_destroy(sd); return NULL;
    }
    if (dnnl_memory_desc_create_with_strides(&dd, 2, ddims, dnnl_s32, dstr) != dnnl_success) {
        dnnl_memory_desc_destroy(sd); dnnl_memory_desc_destroy(wd);
        return NULL;
    }
    dnnl_primitive_desc_t pd;
    dnnl_status_t rc = dnnl_matmul_primitive_desc_create(&pd, g_eng, sd, wd, NULL, dd, NULL);
    dnnl_memory_desc_destroy(sd); dnnl_memory_desc_destroy(wd); dnnl_memory_desc_destroy(dd);
    if (rc != dnnl_success) return NULL;
    DnnlPrim* p = xcalloc(1, sizeof *p);
    snprintf(p->key, sizeof p->key, "%s", key);
    const_dnnl_memory_desc_t wdesc = dnnl_primitive_desc_query_md(pd, dnnl_query_weights_md, 0);
    if (!wdesc) { dnnl_primitive_desc_destroy(pd); free(p); return NULL; }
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
            xp[2][(size_t)r*K+k] = (u >> 16) & 0xff; xp[3][(size_t)r*K+k] = (u >> 24) ^ 0x80; /* b3+128 */
            rs[0] += u & 0xff; rs[1] += (u >> 8) & 0xff;
            rs[2] += (u >> 16) & 0xff; rs[3] += (u >> 24) ^ 0x80;
        }
        memcpy(rowsum + (size_t)r * 4, rs, sizeof rs);
    }
    int ok = 1;
    int nw = m->w8 ? 1 : 2; /* weight planes: int8 tier needs half */
    for (int i = 0; i < 4 && ok; i++) for (int j = 0; j < nw && ok; j++) {
        DnnlPrim* p = dnnl_get_prim(W, m, j, rows);
        if (!p) { ok = 0; break; }
        dnnl_memory_desc_t sd, dd;
        dnnl_dims_t sdims = {rows, K}, ddims = {rows, N};
        dnnl_dims_t sstr = {K, 1}, dstr = {N, 1};
        /* S-fix #11: every oneDNN return checked; any failure
         * falls back to the hand kernel, never UB. */
        sd = NULL; dd = NULL;
        dnnl_memory_t smem = NULL, dmem = NULL;
        if (dnnl_memory_desc_create_with_strides(&sd, 2, sdims,
                dnnl_u8, sstr) != dnnl_success) ok = 0;
        if (ok && dnnl_memory_desc_create_with_strides(&dd, 2, ddims,
                dnnl_s32, dstr) != dnnl_success) ok = 0;
        if (ok && dnnl_memory_create(&smem, sd, g_eng, xp[i])
                != dnnl_success) ok = 0;
        if (ok && dnnl_memory_create(&dmem, dd, g_eng, dst[i][j])
                != dnnl_success) ok = 0;
        if (ok) {
            dnnl_exec_arg_t args[3] = {{DNNL_ARG_SRC, smem},
                {DNNL_ARG_WEIGHTS, p->wmem}, {DNNL_ARG_DST, dmem}};
            if (dnnl_primitive_execute(p->prim, g_strm, 3, args)
                    != dnnl_success) ok = 0;
            if (dnnl_stream_wait(g_strm) != dnnl_success) ok = 0;
        }
        if (smem) dnnl_memory_destroy(smem);
        if (dmem) dnnl_memory_destroy(dmem);
        if (sd) dnnl_memory_desc_destroy(sd);
        if (dd) dnnl_memory_desc_destroy(dd);
    }
    if (ok) {
        for (int j = 0; j < nw; j++) if (!m->wrowsum[j]) {
            const int8_t* plane = mat_plane(W, m, j);
            m->wrowsum[j] = xmalloc((size_t)N * 4);
            #pragma omp parallel for schedule(static)
            for (int n = 0; n < N; n++) {
                int32_t ssum = 0;
                const int8_t* prow = plane + (size_t)n * K;
                for (int k = 0; k < K; k++) ssum += prow[k];
                m->wrowsum[j][n] = ssum;
            }
        }
        #pragma omp parallel for schedule(static)
        for (int r = 0; r < rows; r++)
            for (int n = 0; n < N; n++) {
                __int128 acc = 0;
                if (m->w8) {
                    for (int i = 0; i < 4; i++)
                        acc += (__int128)dst[i][0][(size_t)r*N+n] << (8*i);
                    /* b3 fed biased u3=b3+128: remove 128*sum_k w */
                    acc -= (__int128)128 * m->wrowsum[0][n] << 24;
                } else {
                    for (int i = 0; i < 4; i++) {
                        acc += (__int128)(dst[i][0][(size_t)r*N+n] + 128 * rowsum[(size_t)r*4+i]) << (8*i);
                        acc += (__int128)dst[i][1][(size_t)r*N+n] << (8*i+8);
                    }
                    acc -= (__int128)(128 * (int64_t)m->wrowsum[0][n] + 16384LL * K) << 24;
                    acc -= (__int128)128 * m->wrowsum[1][n] << 32;
                }
                Y[(size_t)r * N + n] = rshift_round((int64_t)acc, mat_fw(m, n));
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
    if (m->w8 && !g_int8_widen && m->in % 64 == 0) {
        lin_hand8(X, m, Y, rows);
        return;
    }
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
#if CIN_AVX512
    __m512i acc = _mm512_setzero_si512();
    for (int i = 0; i < n; i += 16) {
        __m512i va = _mm512_loadu_si512(a + i);
        __m512i vb = _mm512_loadu_si512(b + i);
        acc = _mm512_add_epi64(acc, _mm512_mul_epi32(va, vb));
        acc = _mm512_add_epi64(acc, _mm512_mul_epi32(
            _mm512_srli_epi64(va, 32), _mm512_srli_epi64(vb, 32)));
    }
    return _mm512_reduce_add_epi64(acc);
#elif CIN_AVX2
    __m256i acc = _mm256_setzero_si256();
    for (int i = 0; i < n; i += 8) {
        __m256i va = _mm256_loadu_si256((const __m256i*)(a + i));
        __m256i vb = _mm256_loadu_si256((const __m256i*)(b + i));
        acc = _mm256_add_epi64(acc, _mm256_mul_epi32(va, vb));
        acc = _mm256_add_epi64(acc, _mm256_mul_epi32(
            _mm256_srli_epi64(va, 32), _mm256_srli_epi64(vb, 32)));
    }
    return reduce256_epi64(acc);
#else
    int64_t acc = 0;
    for (int i = 0; i < n; i++) acc += (int64_t)a[i] * b[i];
    return acc;
#endif
}

/* av[d] = rshift_round(sum_t p[t]*v_t[d], FA); v_t via callback-free
 * pointer array. acc int64 bound: npos<=512, p<=65537, |v|<2^31
 * => |acc| <= 7.2e16 < 2^63. */
static void att_pv(const int32_t* p32, const int32_t** vptrs, int npos, int64_t* av) {
    int64_t tmp[HD];
#if CIN_AVX512
    __m512i acc[HD / 8];
    for (int i = 0; i < HD / 8; i++) acc[i] = _mm512_setzero_si512();
    for (int t = 0; t < npos; t++) {
        __m512i pv = _mm512_set1_epi32(p32[t]);
        const int32_t* v = vptrs[t];
        for (int c = 0; c < HD / 16; c++) {
            __m512i vv = _mm512_loadu_si512(v + c * 16);
            acc[2*c] = _mm512_add_epi64(acc[2*c], _mm512_mul_epi32(pv, vv));
            acc[2*c+1] = _mm512_add_epi64(acc[2*c+1],
                _mm512_mul_epi32(pv, _mm512_srli_epi64(vv, 32)));
        }
    }
    /* acc[2c] holds even d=16c+2j, acc[2c+1] odd d=16c+2j+1 */
    for (int c = 0; c < HD / 16; c++) {
        int64_t ev[8], od[8];
        _mm512_storeu_si512(ev, acc[2*c]);
        _mm512_storeu_si512(od, acc[2*c+1]);
        for (int j = 0; j < 8; j++) { tmp[c*16+2*j] = ev[j]; tmp[c*16+2*j+1] = od[j]; }
    }
#elif CIN_AVX2
    __m256i acc[HD / 4];
    for (int i = 0; i < HD / 4; i++) acc[i] = _mm256_setzero_si256();
    for (int t = 0; t < npos; t++) {
        __m256i pv = _mm256_set1_epi32(p32[t]);
        const int32_t* v = vptrs[t];
        for (int c = 0; c < HD / 8; c++) {
            __m256i vv = _mm256_loadu_si256((const __m256i*)(v + c * 8));
            acc[2*c] = _mm256_add_epi64(acc[2*c], _mm256_mul_epi32(pv, vv));
            acc[2*c+1] = _mm256_add_epi64(acc[2*c+1],
                _mm256_mul_epi32(pv, _mm256_srli_epi64(vv, 32)));
        }
    }
    /* acc[2c] holds even d=8c+2j, acc[2c+1] odd d=8c+2j+1 */
    for (int c = 0; c < HD / 8; c++) {
        int64_t ev[4], od[4];
        _mm256_storeu_si256((__m256i*)ev, acc[2*c]);
        _mm256_storeu_si256((__m256i*)od, acc[2*c+1]);
        for (int j = 0; j < 4; j++) { tmp[c*8+2*j] = ev[j]; tmp[c*8+2*j+1] = od[j]; }
    }
#else
    for (int d = 0; d < HD; d++) tmp[d] = 0;
    for (int t = 0; t < npos; t++)
        for (int d = 0; d < HD; d++)
            tmp[d] += (int64_t)p32[t] * vptrs[t][d];
#endif
    for (int d = 0; d < HD; d++) av[d] = rshift_round(tmp[d], FA);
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
        /* attention. Block mode: convert K/V to int32 when they fit
         * (checked) so scores/p.v use the SIMD paths; scalar int64
         * fallback otherwise. KV mode K/V are int32 in cache. */
        int32_t* k32buf = NULL; int32_t* v32buf = NULL;
        if (!use_kv) {
            int fits = 1;
            for (size_t i = 0; i < (size_t)nrows * NKV * HD; i++)
                if (kk[i] >= (1LL<<31) || kk[i] < -(1LL<<31) ||
                    v[i] >= (1LL<<31) || v[i] < -(1LL<<31)) { fits = 0; break; }
            if (fits) {
                k32buf = xmalloc((size_t)nrows * NKV * HD * 4);
                v32buf = xmalloc((size_t)nrows * NKV * HD * 4);
                for (size_t i = 0; i < (size_t)nrows * NKV * HD; i++) {
                    k32buf[i] = (int32_t)kk[i]; v32buf[i] = (int32_t)v[i];
                }
            }
        }
        #pragma omp parallel
        {
            int64_t* scores = xmalloc(MAX_POS * 8);
            int64_t* p = xmalloc(MAX_POS * 8);
            int32_t* q32 = xmalloc(HD * 4);
            int32_t* p32 = xmalloc(MAX_POS * 4);
            const int32_t** vptrs = xmalloc(MAX_POS * sizeof(int32_t*));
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
                        const int32_t* kd32 = NULL;
                        if (use_kv) {
                            Seq* sq = rows[r].seq;
                            kd32 = kv_ptr(sq->table[t / KV_BLOCK_POS], 0, li - a, t) + kvh * HD;
                            vptrs[t] = kv_ptr(sq->table[t / KV_BLOCK_POS], 1, li - a, t) + kvh * HD;
                        } else if (k32buf) {
                            kd32 = k32buf + ((size_t)t * NKV + kvh) * HD;
                            vptrs[t] = v32buf + ((size_t)t * NKV + kvh) * HD;
                        }
                        if (kd32 && qfits) acc = dot32(q32, kd32, HD);
                        else if (kd32) { acc = 0; for (int d = 0; d < HD; d++) acc += qv[d] * kd32[d]; }
                        else {
                            const int64_t* kd = kk + ((size_t)t * NKV + kvh) * HD;
                            acc = 0; for (int d = 0; d < HD; d++) acc += qv[d] * kd[d];
                        }
                        int64_t sc = rshift_round(acc, FA);
                        scores[t] = rshift_round(sc * 46341, 19);
                    }
                    softmax_int(scores, npos, p);
                    int64_t* av = att + ((size_t)r * NQ + hd) * HD;
                    if (use_kv || k32buf) {
                        for (int t = 0; t < npos; t++) p32[t] = (int32_t)p[t];
                        att_pv(p32, vptrs, npos, av);
                    } else {
                        for (int d = 0; d < HD; d++) {
                            __int128 acc = 0;
                            for (int t = 0; t < npos; t++)
                                acc += (__int128)p[t] * v[((size_t)t * NKV + kvh) * HD + d];
                            av[d] = rshift_round((int64_t)acc, FA);
                        }
                    }
                }
            }
            free(scores); free(p); free(q32); free(p32); free(vptrs);
        }
        free(k32buf); free(v32buf);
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
/* S-fix #9: network-supplied bits/T/exponent are validated.
 * Wire bits are {8,12,32} (12 stored in int16); 16 accepted for
 * symmetry. Anything else is rejected, never shifted by. */
static int iface_bits_ok(int bits) {
    return bits == 8 || bits == 12 || bits == 16 || bits == 32;
}
static int iface_bytes_per_token(int bits) {
    if (!iface_bits_ok(bits)) return -1;
    if (bits == 32) return H * 4;
    return 1 + 8 * 4 + (H - 8) * (bits == 8 ? 1 : 2);
}
static uint8_t* iface_encode(const int64_t* x, int T, int bits, size_t* out_len) {
    if (!iface_bits_ok(bits) || T < 1 || T > 8192) return NULL;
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
        while ((int64_t)qmax << e < mx) {
            e++; /* ceil(log2(mx/qmax)), exact */
            if (e > 31 - (bits - 1)) { free(buf); return NULL; }
        }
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
    if (!buf || !iface_bits_ok(bits) || T < 1 || T > 8192)
        return NULL;
    if (bits != 32) {
        /* exponent byte is attacker-controlled: qv<<e must stay
         * in int32 residual range (e <= 31-(bits-1)); 12-bit
         * values must fit their declared width. */
        int e_max = 31 - (bits - 1);
        for (int t = 0; t < T; t++)
            if (buf[t] > e_max) return NULL;
        if (bits == 12) {
            const int16_t* q_in = (const int16_t*)
                (buf + T + (size_t)T * 8 * 4);
            for (size_t i = 0; i < (size_t)T * (H - 8); i++)
                if (q_in[i] < -2047 || q_in[i] > 2047) return NULL;
        }
    }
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

/* ---------- ALC1 wire compression (mirror cin/shard.py) ----------
 * Byte-plane split + brotli per plane, lossless, transport-only.
 * Frame: "ALC1" | mode u8 | raw_len u32le | section lens u32le...
 * Encoder policy matches Python: bits32 T==1 mode2 (planes),
 * T>1 mode4 (planes of transpose); bits8/12 mode5 (sections).
 * Decoder validates magic/mode/raw_len/section sum and caps every
 * decompressed section at its exact expected size (bomb guard).
 * Needs CIN_HAVE_BROTLI (shard_c target); the dependency-free
 * shard_c_nodnnl miner build rejects --comp explicitly. */
#ifdef CIN_HAVE_BROTLI
static uint8_t* brotli_comp(const uint8_t* in, size_t n, size_t* out_n) {
    size_t cap = BrotliEncoderMaxCompressedSize(n);
    uint8_t* out = xmalloc(cap ? cap : 1);
    size_t len = cap;
    if (!BrotliEncoderCompress(5, 22, BROTLI_MODE_GENERIC, n, in,
                               &len, out)) { free(out); return NULL; }
    *out_n = len;
    return out;
}
static int brotli_decomp_capped(const uint8_t* in, size_t n,
                                uint8_t* out, size_t expected) {
    size_t len = expected;
    return BrotliDecoderDecompress(n, in, &len, out)
           == BROTLI_DECODER_RESULT_SUCCESS && len == expected;
}
/* planes of an int32 array (count elems) -> 4 compressed sections */
static int planes_comp(const int32_t* a, size_t count,
                       uint8_t** parts, size_t* lens) {
    uint8_t* plane = xmalloc(count ? count : 1);
    for (int i = 0; i < 4; i++) {
        for (size_t j = 0; j < count; j++)
            plane[j] = ((uint32_t)a[j] >> (8 * i)) & 0xff;
        parts[i] = brotli_comp(plane, count, &lens[i]);
        if (!parts[i]) { free(plane); return 0; }
    }
    free(plane);
    return 1;
}
static uint8_t* comp_encode(const int64_t* x, int T, int bits,
                            size_t* out_len) {
    size_t raw_len = (size_t)iface_bytes_per_token(bits) * T;
    uint8_t* parts[6]; size_t lens[6]; int nsec, mode;
    if (bits == 32) {
        mode = T == 1 ? 2 : 4; nsec = 4;
        int32_t* a = xmalloc((size_t)T * H * 4);
        for (int t = 0; t < T; t++)
            for (int i = 0; i < H; i++)
                a[mode == 2 ? (size_t)t * H + i : (size_t)i * T + t] =
                    (int32_t)x[(size_t)t * H + i];
        int ok = planes_comp(a, (size_t)T * H, parts, lens);
        free(a);
        if (!ok) return NULL;
    } else {
        mode = 5; nsec = 6;
        size_t len; uint8_t* raw = iface_encode(x, T, bits, &len);
        if (!raw) return NULL;
        parts[0] = brotli_comp(raw, T, &lens[0]);
        int32_t* exact = xmalloc((size_t)T * 8 * 4);
        memcpy(exact, raw + T, (size_t)T * 8 * 4);
        int ok = parts[0] && planes_comp(exact, (size_t)T * 8,
                                         parts + 1, lens + 1);
        free(exact);
        parts[5] = ok ? brotli_comp(raw + T + (size_t)T * 32,
                                    raw_len - T - (size_t)T * 32,
                                    &lens[5]) : NULL;
        free(raw);
        if (!parts[5]) return NULL;
    }
    size_t total = 9 + 4 * (size_t)nsec;
    for (int i = 0; i < nsec; i++) total += lens[i];
    if (total >= raw_len + 9 + 4) { /* fall back to raw frame */
        for (int i = 0; i < nsec; i++) free(parts[i]);
        uint8_t* raw = iface_encode(x, T, bits, &raw_len);
        if (!raw) return NULL;
        uint8_t* buf = xmalloc(13 + raw_len);
        memcpy(buf, "ALC1", 4); buf[4] = 0;
        memcpy(buf + 5, &(uint32_t){(uint32_t)raw_len}, 4);
        memcpy(buf + 9, &(uint32_t){(uint32_t)raw_len}, 4);
        memcpy(buf + 13, raw, raw_len);
        free(raw); *out_len = 13 + raw_len;
        return buf;
    }
    uint8_t* buf = xmalloc(total);
    memcpy(buf, "ALC1", 4); buf[4] = (uint8_t)mode;
    memcpy(buf + 5, &(uint32_t){(uint32_t)raw_len}, 4);
    size_t off = 9;
    for (int i = 0; i < nsec; i++) {
        memcpy(buf + off, &(uint32_t){(uint32_t)lens[i]}, 4); off += 4;
    }
    for (int i = 0; i < nsec; i++) {
        memcpy(buf + off, parts[i], lens[i]); off += lens[i];
        free(parts[i]);
    }
    *out_len = total;
    return buf;
}
/* compressed frame -> residual x (T,H) int64, or NULL if invalid */
static int64_t* comp_decode(const uint8_t* buf, size_t len, int T,
                            int bits) {
    if (len < 9 || memcmp(buf, "ALC1", 4)) return NULL;
    if (!iface_bits_ok(bits) || bits == 16 || T < 1 || T > 8192)
        return NULL;
    int mode = buf[4];
    if (mode > 5) return NULL;
    uint32_t raw_len; memcpy(&raw_len, buf + 5, 4);
    if (raw_len != (uint32_t)iface_bytes_per_token(bits) * (uint32_t)T)
        return NULL;
    if (mode >= 2 && mode <= 4 && bits != 32) return NULL;
    if (mode == 5 && bits == 32) return NULL;
    int nsec = mode <= 1 ? 1 : mode == 5 ? 6 : 4;
    if (len < 9 + 4 * (size_t)nsec) return NULL;
    if (len > raw_len + 9 + 4 * (size_t)nsec) return NULL;
    size_t lens[6], sum = 9 + 4 * (size_t)nsec;
    for (int i = 0; i < nsec; i++) {
        uint32_t v; memcpy(&v, buf + 9 + 4 * i, 4);
        lens[i] = v; sum += v;
    }
    if (sum != len) return NULL;
    const uint8_t* parts[6];
    size_t off = 9 + 4 * (size_t)nsec;
    for (int i = 0; i < nsec; i++) { parts[i] = buf + off; off += lens[i]; }
    if (mode == 0) return iface_decode(parts[0], T, bits);
    if (mode == 1) {
        uint8_t* raw = xmalloc(raw_len);
        int ok = brotli_decomp_capped(parts[0], lens[0], raw, raw_len);
        int64_t* x = ok ? iface_decode(raw, T, bits) : NULL;
        free(raw);
        return x;
    }
    if (mode >= 2 && mode <= 4) {
        size_t count = (size_t)T * H;
        uint8_t* planes = xmalloc(count * 4);
        for (int i = 0; i < 4; i++)
            if (!brotli_decomp_capped(parts[i], lens[i],
                                      planes + i * count, count)) {
                free(planes); return NULL;
            }
        int64_t* x = xmalloc(count * 8);
        for (size_t j = 0; j < count; j++) {
            uint32_t u = planes[j] | (planes[count + j] << 8)
                       | ((uint32_t)planes[2 * count + j] << 16)
                       | ((uint32_t)planes[3 * count + j] << 24);
            int64_t v = (int32_t)u;
            if (mode == 4) x[(j % T) * H + j / T] = v;
            else x[j] = v;
        }
        free(planes);
        if (mode == 3) { /* xor-delta over tokens */
            for (int t = 1; t < T; t++)
                for (int i = 0; i < H; i++)
                    x[(size_t)t * H + i] = (int32_t)(
                        (uint32_t)x[(size_t)t * H + i]
                        ^ (uint32_t)x[(size_t)(t - 1) * H + i]);
        }
        return x;
    }
    /* mode 5: rebuild canonical iface payload */
    uint8_t* raw = xmalloc(raw_len);
    int ok = brotli_decomp_capped(parts[0], lens[0], raw, T);
    size_t ec = (size_t)T * 8;
    uint8_t* planes = xmalloc(ec * 4);
    for (int i = 0; ok && i < 4; i++)
        ok = brotli_decomp_capped(parts[1 + i], lens[1 + i],
                                  planes + i * ec, ec);
    if (ok) {
        for (size_t j = 0; j < ec; j++) {
            uint32_t u = planes[j] | (planes[ec + j] << 8)
                       | ((uint32_t)planes[2 * ec + j] << 16)
                       | ((uint32_t)planes[3 * ec + j] << 24);
            memcpy(raw + T + j * 4, &u, 4);
        }
        ok = brotli_decomp_capped(parts[5], lens[5],
                                  raw + T + (size_t)T * 32,
                                  raw_len - T - (size_t)T * 32);
    }
    free(planes);
    int64_t* x = ok ? iface_decode(raw, T, bits) : NULL;
    free(raw);
    return x;
}
#endif /* CIN_HAVE_BROTLI */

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
    /* S-fix #10: endptr must advance; values bounded; count
     * capped. Malformed input dies, never loops/OOMs. */
    if (!s || !*s) die("empty csv");
    int cap = 16, n = 0; int* a = xmalloc(cap * 4);
    const char* p = s;
    while (*p) {
        if (n >= 8192) die("csv too long");
        if (n == cap) { cap *= 2; a = realloc(a, cap * 4); if (!a) die("oom"); }
        char* end;
        long v = strtol(p, &end, 10);
        if (end == p) die("bad csv integer");
        if (v < 0 || v > 1000000) die("csv value out of range");
        a[n++] = (int)v;
        if (*end == ',') {
            p = end + 1;
            if (!*p) die("trailing comma in csv");
        } else if (*end == '\0') {
            p = end;
        } else {
            die("bad csv separator");
        }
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
    int comp = arg_flag(argc, argv, "--comp"); /* ALC1 wire frames */
    int bits = arg_val(argc, argv, "--bits") ? atoi(arg_val(argc, argv, "--bits")) : 32;
    if (!cache || !layers || (!tokens && !input)) die("block needs --cache --layers and --tokens or --input");
    int a, b;
    if (sscanf(layers, "%d:%d", &a, &b) != 2 || a < 0 || b > LAYERS || a > b) die("bad --layers");
    if (!iface_bits_ok(bits)) die("bad --bits (want 8, 12, 16 or 32)");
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
        if (T < 1 || T > 8192) die("bad --T");
        size_t len; uint8_t* buf = (uint8_t*)read_file(input, &len);
        if (comp) {
#ifdef CIN_HAVE_BROTLI
            x = comp_decode(buf, len, T, bits);
            if (!x) die("comp_decode rejected input frame");
#else
            die("--comp needs a brotli build (shard_c, not shard_c_nodnnl)");
#endif
        } else {
            if (len != (size_t)iface_bytes_per_token(bits) * T) die("input size mismatch for --T/--bits");
            x = iface_decode(buf, T, bits);
            if (!x) die("iface_decode rejected input (bits/T/exponent)");
        }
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
        size_t len; uint8_t* buf;
        if (comp) {
#ifdef CIN_HAVE_BROTLI
            buf = comp_encode(x, T, bits, &len);
            if (!buf) die("comp_encode failed");
#else
            die("--comp needs a brotli build (shard_c, not shard_c_nodnnl)");
#endif
        } else {
            buf = iface_encode(x, T, bits, &len);
            if (!buf) die("iface_encode rejected (bits/T/range)");
        }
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
        fprintf(stderr, "{\"cmd\":\"gen\",\"no_kv\":1,\"prefill_sec\":%.4f,\"decode_sec\":%.4f,\"decode_steps\":%d,\"cpu_sec\":%.4f}\n",
                t_pre, t_dec, prompts[0].n_new > 0 ? prompts[0].n_new - 1 : 0, cpu_s());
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
                    "\"decode_sec\":%.4f,\"decode_steps\":%d,\"decode_rows\":%d,\"cpu_sec\":%.4f}\n",
            nprompt, max_batch, t_prefill, t_decode, decode_steps, decode_rows, cpu_s());
    return 0;
}
int main(int argc, char** argv) {
    if (!getenv("OMP_WAIT_POLICY")) {
        /* libgomp reads this at library init, before main: re-exec.
         * Active spinning burns the whole cgroup CPU quota. */
        setenv("OMP_WAIT_POLICY", "PASSIVE", 1);
        execv("/proc/self/exe", argv);
    }
    const char* k = getenv("CIN_KERNEL");
    if (k) {
        if (!strcmp(k, "hand")) g_kernel = K_HAND;
        else if (!strcmp(k, "dnnl")) g_kernel = K_DNNL;
        else if (!strcmp(k, "scalar")) g_kernel = K_SCALAR;
        else if (!strcmp(k, "auto")) g_kernel = K_AUTO;
        else die("bad CIN_KERNEL");
    }
    const char* ik = getenv("CIN_INT8_KERNEL");
    if (ik && !strcmp(ik, "widen")) g_int8_widen = 1;
    const char* mr = getenv("CIN_DNNL_MIN_ROWS");
    if (mr) g_dnnl_min_rows = atoi(mr);
    const char* th = arg_val(argc, argv, "--threads");
    if (!th) th = getenv("CIN_THREADS");
    omp_set_num_threads(th ? atoi(th) : 2);
    if (argc < 2) die("usage: shard_c block|gen ...");
    if (!strcmp(argv[1], "block")) return cmd_block(argc, argv);
    if (!strcmp(argv[1], "gen")) return cmd_gen(argc, argv);
    die("unknown subcommand");
    return 1;
}
