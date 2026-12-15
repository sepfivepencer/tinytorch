/*
 * WakeChip reference runtime: integer-only inference of a .wkch model (format v1, see
 * tinytorch/wakechip.py for the byte layout).
 *
 * This is the "golden model" a hardware design is checked against: plain C99, no floats
 * on the inference path, no malloc (the caller passes one scratch buffer), int8 data,
 * int32 accumulators, and a 64-bit product only inside the requantization step.
 *
 *   long wk_scratch_bytes(blob, size)            -> bytes of scratch needed (< 0: error)
 *   int  wk_run(blob, size, input, logits, scratch, scratch_size)   -> 0 on success
 *
 * input:  int8 [in_channels][in_length] (already normalised and quantized MFCCs)
 * logits: int8 [n_classes]  (argmax = predicted class)
 */
#include <stddef.h>
#include <stdint.h>
#include <string.h>

enum { WK_OK = 0, WK_EFORMAT = -1, WK_ECRC = -2, WK_ESCRATCH = -3, WK_EOVERFLOW = -4 };
enum { T_CONV = 1, T_AVGPOOL = 2, T_LINEAR = 3 };

#define HEADER_SIZE 32
#define FRONT_SIZE 32
#define LAYER_SIZE 36

static uint16_t rd16(const uint8_t *p) { return (uint16_t)(p[0] | (p[1] << 8)); }
static uint32_t rd32(const uint8_t *p) {
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) |
           ((uint32_t)p[3] << 24);
}
static int32_t rdi32(const uint8_t *p) { return (int32_t)rd32(p); }

static uint32_t crc32(const uint8_t *p, size_t n) {
    uint32_t c = 0xFFFFFFFFu;
    for (size_t i = 0; i < n; i++) {
        c ^= p[i];
        for (int k = 0; k < 8; k++) c = (c >> 1) ^ (0xEDB88320u & (0u - (c & 1u)));
    }
    return ~c;
}

typedef struct {
    int type, relu, c_in, c_out, k, stride, pad, groups;
    int32_t zp_in, zp_out;
    const int8_t *w;
    const uint8_t *bias, *m0, *shift; /* little-endian int32 arrays */
} layer_t;

/* Parse layer i starting at *off; advances *off. Returns 0 or WK_EFORMAT. */
static int parse_layer(const uint8_t *blob, size_t size, size_t *off, layer_t *L) {
    if (*off + LAYER_SIZE > size) return WK_EFORMAT;
    const uint8_t *p = blob + *off;
    L->type = p[0];
    L->relu = p[1] & 1;
    L->c_in = rd16(p + 4);
    L->c_out = rd16(p + 6);
    L->k = rd16(p + 8);
    L->stride = rd16(p + 10);
    L->pad = rd16(p + 12);
    L->groups = rd16(p + 14);
    L->zp_in = rdi32(p + 20);
    L->zp_out = rdi32(p + 24);
    *off += LAYER_SIZE;
    if (L->type == T_AVGPOOL) return WK_OK;
    if (L->type != T_CONV && L->type != T_LINEAR) return WK_EFORMAT;
    if (L->groups < 1 || L->c_in % L->groups || L->c_out % L->groups || L->stride < 1)
        return WK_EFORMAT;
    size_t nw = (size_t)L->c_out * (L->c_in / L->groups) * L->k;
    size_t need = nw + ((4 - nw % 4) % 4) + 12 * (size_t)L->c_out;
    if (*off + need > size) return WK_EFORMAT;
    L->w = (const int8_t *)(blob + *off);
    *off += nw + ((4 - nw % 4) % 4);
    L->bias = blob + *off;
    L->m0 = L->bias + 4 * L->c_out;
    L->shift = L->m0 + 4 * L->c_out;
    *off += 12 * (size_t)L->c_out;
    return WK_OK;
}

/* zp + round(acc * m0 / 2^shift), clamped to [lo, 127]. Round half up, like Python. */
static int8_t requant(int64_t acc, int32_t m0, int32_t shift, int32_t zp, int32_t lo) {
    int64_t prod = acc * (int64_t)m0;
    int64_t y = (prod + ((int64_t)1 << (shift - 1))) >> shift; /* arithmetic shift */
    y += zp;
    if (y < lo) y = lo;
    if (y > 127) y = 127;
    return (int8_t)y;
}

static int64_t floor_div(int64_t a, int64_t b) { /* b > 0 */
    int64_t q = a / b;
    return (a % b != 0 && a < 0) ? q - 1 : q;
}

typedef struct {
    int n_layers, in_ch, in_len, n_classes;
    size_t layers_off;
} header_t;

static int parse_header(const uint8_t *blob, size_t size, header_t *h) {
    if (size < HEADER_SIZE + FRONT_SIZE + 4 || memcmp(blob, "WKCH", 4) != 0) return WK_EFORMAT;
    if (rd16(blob + 4) != 1 || rd32(blob + 24) != size) return WK_EFORMAT;
    if (crc32(blob, size - 4) != rd32(blob + size - 4)) return WK_ECRC;
    h->n_layers = rd16(blob + 6);
    h->in_ch = rd16(blob + 8);
    h->in_len = rd16(blob + 10);
    h->n_classes = rd16(blob + 12);
    h->layers_off = HEADER_SIZE + FRONT_SIZE + 8 * (size_t)h->in_ch;
    return WK_OK;
}

/* Walk the layers tracking (channels, length); report the largest activation. */
static long plan(const uint8_t *blob, size_t size, const header_t *h) {
    size_t off = h->layers_off;
    long c = h->in_ch, l = h->in_len, biggest = c * l;
    for (int i = 0; i < h->n_layers; i++) {
        layer_t L;
        if (parse_layer(blob, size, &off, &L) != WK_OK) return WK_EFORMAT;
        if (L.type == T_CONV) {
            if (L.c_in != c) return WK_EFORMAT;
            l = (l + 2 * L.pad - L.k) / L.stride + 1;
            c = L.c_out;
        } else if (L.type == T_AVGPOOL) {
            l = 1;
        } else {
            if (L.c_in != c * l) return WK_EFORMAT;
            c = L.c_out;
            l = 1;
        }
        if (l < 1) return WK_EFORMAT;
        if (c * l > biggest) biggest = c * l;
    }
    if (off != size - 4 || c != h->n_classes) return WK_EFORMAT;
    return biggest;
}

long wk_scratch_bytes(const uint8_t *blob, size_t size) {
    header_t h;
    int rc = parse_header(blob, size, &h);
    if (rc != WK_OK) return rc;
    long biggest = plan(blob, size, &h);
    return biggest < 0 ? biggest : 2 * biggest;
}

int wk_run(const uint8_t *blob, size_t size, const int8_t *input, int8_t *logits,
           uint8_t *scratch, size_t scratch_size) {
    header_t h;
    int rc = parse_header(blob, size, &h);
    if (rc != WK_OK) return rc;
    long biggest = plan(blob, size, &h);
    if (biggest < 0) return (int)biggest;
    if (scratch_size < 2 * (size_t)biggest) return WK_ESCRATCH;

    int8_t *buf[2] = {(int8_t *)scratch, (int8_t *)scratch + biggest};
    memcpy(buf[0], input, (size_t)h.in_ch * h.in_len);
    int cur = 0, c = h.in_ch, l = h.in_len;
    size_t off = h.layers_off;

    for (int li = 0; li < h.n_layers; li++) {
        layer_t L;
        parse_layer(blob, size, &off, &L);
        const int8_t *x = buf[cur];
        int8_t *y = buf[cur ^ 1];
        int32_t lo = L.relu ? L.zp_out : -128;

        if (L.type == T_AVGPOOL) {
            for (int ch = 0; ch < c; ch++) {
                int64_t s = 0;
                for (int t = 0; t < l; t++) s += x[ch * l + t] - L.zp_in;
                int64_t v = floor_div(2 * s + l, 2 * (int64_t)l) + L.zp_out;
                y[ch] = (int8_t)(v < lo ? lo : v > 127 ? 127 : v);
            }
            l = 1;
        } else if (L.type == T_CONV) {
            int l_out = (l + 2 * L.pad - L.k) / L.stride + 1;
            int cig = L.c_in / L.groups, cog = L.c_out / L.groups;
            for (int co = 0; co < L.c_out; co++) {
                int g = co / cog;
                const int8_t *w = L.w + (size_t)co * cig * L.k;
                int32_t bias = rdi32(L.bias + 4 * co), m0 = rdi32(L.m0 + 4 * co);
                int32_t sh = rdi32(L.shift + 4 * co);
                for (int t = 0; t < l_out; t++) {
                    int64_t acc = bias;
                    for (int ci = 0; ci < cig; ci++) {
                        const int8_t *xr = x + (size_t)(g * cig + ci) * l;
                        for (int kk = 0; kk < L.k; kk++) {
                            int pos = t * L.stride + kk - L.pad;
                            if (pos < 0 || pos >= l) continue; /* padding = real 0 */
                            acc += (int32_t)(xr[pos] - L.zp_in) * w[ci * L.k + kk];
                        }
                    }
                    if (acc > INT32_MAX || acc < INT32_MIN) return WK_EOVERFLOW;
                    y[co * l_out + t] = requant(acc, m0, sh, L.zp_out, lo);
                }
            }
            c = L.c_out;
            l = l_out;
        } else { /* linear on the flattened (c * l) vector */
            int n_in = c * l;
            for (int co = 0; co < L.c_out; co++) {
                int64_t acc = rdi32(L.bias + 4 * co);
                for (int i = 0; i < n_in; i++)
                    acc += (int32_t)(x[i] - L.zp_in) * L.w[(size_t)co * n_in + i];
                if (acc > INT32_MAX || acc < INT32_MIN) return WK_EOVERFLOW;
                y[co] = requant(acc, rdi32(L.m0 + 4 * co), rdi32(L.shift + 4 * co), L.zp_out,
                                lo);
            }
            c = L.c_out;
            l = 1;
        }
        cur ^= 1;
    }
    memcpy(logits, buf[cur], (size_t)h.n_classes);
    return WK_OK;
}
