/*
 * The photo path's pixel work in C, for the app's Dart code to call through
 * dart:ffi. Every function here is a line-by-line port of the Dart function
 * of the same name in app/lib/inference/image_ops.dart and pipeline.dart,
 * and gives the same bytes. The Dart code stays as the fallback and as the
 * test oracle (integration_test/native_exact_test.dart compares the two).
 *
 * How exactness is kept:
 *  - Dart ints are 64 bit: int64_t here wherever Dart does integer maths.
 *  - Dart doubles are IEEE doubles and every operation rounds on its own, so
 *    this file is built with -ffp-contract=off and every Dart "_f32(x)" is
 *    spelled (float)(double expression). Intermediate values stay double,
 *    exactly where the Dart code keeps them double.
 *  - The colour tables are built by the Dart code and handed over in sg_init,
 *    so they are the Dart values by construction (no libm differences).
 *  - Threads only split independent output rows, tiles or pixels, never a
 *    running sum, so any thread count gives the same bytes.
 */
#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#define SG_API __attribute__((visibility("default")))
#define SG_VERSION 1

/* ------------------------------------------------------------ basics */

static inline uint8_t sat8(int64_t v) { return v < 0 ? 0 : (v > 255 ? 255 : (uint8_t)v); }

/* cvRound as the Dart code has it: round half to even. */
static inline int64_t cv_round(double v) {
  double f = floor(v);
  double d = v - f;
  int64_t fi = (int64_t)f;
  if (d > 0.5) return fi + 1;
  if (d < 0.5) return fi;
  return (fi & 1) == 0 ? fi : fi + 1;
}

static inline double f32d(double v) { return (double)(float)v; }

static inline int64_t descale(int64_t x, int n) { return (x + ((int64_t)1 << (n - 1))) >> n; }

static inline int64_t imin(int64_t a, int64_t b) { return a < b ? a : b; }
static inline int64_t imax(int64_t a, int64_t b) { return a > b ? a : b; }

/* ------------------------------------------------------------ threads */

static int g_threads = 0; /* 0 = automatic */
static int g_enabled = 1;

static int thread_count(void) {
  if (g_threads > 0) return g_threads > 8 ? 8 : g_threads;
  long n = sysconf(_SC_NPROCESSORS_ONLN);
  if (n < 1) n = 1;
  if (n > 4) n = 4;
  return (int)n;
}

typedef void (*range_fn)(void* ctx, int64_t begin, int64_t end);
typedef struct {
  range_fn fn;
  void* ctx;
  int64_t b, e;
} job_t;

static void* job_main(void* p) {
  job_t* j = (job_t*)p;
  j->fn(j->ctx, j->b, j->e);
  return NULL;
}

/* Runs fn over [0, n) in contiguous pieces of at least min_chunk items. */
static void parallel_for(int64_t n, int64_t min_chunk, range_fn fn, void* ctx) {
  if (n <= 0) return;
  int t = thread_count();
  int64_t most = n / (min_chunk > 0 ? min_chunk : 1);
  if (most < 1) most = 1;
  if (t > most) t = (int)most;
  if (t <= 1) {
    fn(ctx, 0, n);
    return;
  }
  job_t jobs[8];
  pthread_t th[8];
  int started[8] = {0};
  int64_t chunk = (n + t - 1) / t;
  for (int i = 1; i < t; i++) {
    jobs[i].fn = fn;
    jobs[i].ctx = ctx;
    jobs[i].b = i * chunk;
    jobs[i].e = imin(n, (i + 1) * chunk);
    if (jobs[i].b >= jobs[i].e) continue;
    if (pthread_create(&th[i], NULL, job_main, &jobs[i]) == 0) {
      started[i] = 1;
    } else {
      fn(ctx, jobs[i].b, jobs[i].e); /* could not start a thread: run it here */
    }
  }
  fn(ctx, 0, imin(n, chunk));
  for (int i = 1; i < t; i++) {
    if (started[i]) pthread_join(th[i], NULL);
  }
}

/* ------------------------------------------------------------ memory and settings */

SG_API int sg_version(void) { return SG_VERSION; }
SG_API void* sg_alloc(size_t n) { return malloc(n ? n : 1); }
SG_API void sg_free(void* p) { free(p); }
SG_API void sg_set_threads(int n) { g_threads = n; }
SG_API int sg_get_threads(void) { return thread_count(); }
/* A process-wide switch the Dart wrappers read, so every isolate sees it. */
SG_API void sg_set_enabled(int on) { g_enabled = on; }
SG_API int sg_get_enabled(void) { return g_enabled; }

/* ------------------------------------------------------------ colour tables (from Dart) */

#define CBRT_N 3072
static int32_t T_gamma[256], T_cbrt[CBRT_N], T_labToY[256], T_labToIfy[256], T_invGamma[4096];
static int32_t T_labC[9], T_rgbC[9];
static volatile int g_ready = 0;
static pthread_mutex_t g_init_lock = PTHREAD_MUTEX_INITIALIZER;

SG_API int sg_init(const int32_t* gamma, const int32_t* cbrt, int cbrt_n, const int32_t* lab_to_y,
                   const int32_t* lab_to_ify, const int32_t* inv_gamma, const int32_t* lab_coeffs,
                   const int32_t* rgb_coeffs) {
  if (cbrt_n != CBRT_N) return -1;
  pthread_mutex_lock(&g_init_lock);
  if (!g_ready) {
    memcpy(T_gamma, gamma, sizeof T_gamma);
    memcpy(T_cbrt, cbrt, sizeof T_cbrt);
    memcpy(T_labToY, lab_to_y, sizeof T_labToY);
    memcpy(T_labToIfy, lab_to_ify, sizeof T_labToIfy);
    memcpy(T_invGamma, inv_gamma, sizeof T_invGamma);
    memcpy(T_labC, lab_coeffs, sizeof T_labC);
    memcpy(T_rgbC, rgb_coeffs, sizeof T_rgbC);
    g_ready = 1;
  }
  pthread_mutex_unlock(&g_init_lock);
  return 0;
}

SG_API int sg_ready(void) { return g_ready; }

/* ------------------------------------------------------------ RGB <-> LAB */

typedef struct {
  const uint8_t* rgb;
  uint8_t *l, *a, *b;
} lab_ctx;

static void rgb_to_lab_range(void* p, int64_t from, int64_t to) {
  lab_ctx* c = (lab_ctx*)p;
  const int64_t lScale = (116 * 255 + 50) / 100;
  const int64_t lShift = -((16 * 255 * ((int64_t)1 << 15) + 50) / 100);
  int64_t k0 = T_labC[0], k1 = T_labC[1], k2 = T_labC[2], k3 = T_labC[3], k4 = T_labC[4], k5 = T_labC[5],
          k6 = T_labC[6], k7 = T_labC[7], k8 = T_labC[8];
  for (int64_t i = from; i < to; i++) {
    int64_t r = T_gamma[c->rgb[i * 3]], g = T_gamma[c->rgb[i * 3 + 1]], bl = T_gamma[c->rgb[i * 3 + 2]];
    int64_t fx = T_cbrt[descale(r * k0 + g * k1 + bl * k2, 12)];
    int64_t fy = T_cbrt[descale(r * k3 + g * k4 + bl * k5, 12)];
    int64_t fz = T_cbrt[descale(r * k6 + g * k7 + bl * k8, 12)];
    c->l[i] = sat8(descale(lScale * fy + lShift, 15));
    c->a[i] = sat8(descale(500 * (fx - fy) + 128 * ((int64_t)1 << 15), 15));
    c->b[i] = sat8(descale(200 * (fy - fz) + 128 * ((int64_t)1 << 15), 15));
  }
}

SG_API int sg_rgb_to_lab(const uint8_t* rgb, int w, int h, uint8_t* l, uint8_t* a, uint8_t* b) {
  if (!g_ready) return -1;
  lab_ctx c = {rgb, l, a, b};
  parallel_for((int64_t)w * h, 65536, rgb_to_lab_range, &c);
  return 0;
}

typedef struct {
  const uint8_t *l, *a, *b;
  uint8_t* out;
} lab2_ctx;

static inline int64_t ab_to_xz(int64_t v) {
  const int64_t base = 1 << 14;
  if (v <= 3390) return (v * 108) / 841 - (base * 16 / 116 * 108 / 841);
  return (v * v / base) * v / base;
}

static void lab_to_rgb_range(void* p, int64_t from, int64_t to) {
  lab2_ctx* c = (lab2_ctx*)p;
  const int64_t base = 1 << 14;
  for (int64_t i = from; i < to; i++) {
    int64_t y = T_labToY[c->l[i]], ify = T_labToIfy[c->l[i]];
    int64_t adiv = ((5 * (int64_t)c->a[i] * 53687 + (1 << 7)) >> 13) - 128 * base / 500;
    int64_t bdiv = (((int64_t)c->b[i] * 41943 + (1 << 4)) >> 9) - 128 * base / 200 + 1;
    int64_t x = ab_to_xz(ify + adiv), z = ab_to_xz(ify - bdiv);
    for (int k = 0; k < 3; k++) {
      int64_t v = descale((int64_t)T_rgbC[k * 3] * x + (int64_t)T_rgbC[k * 3 + 1] * y + (int64_t)T_rgbC[k * 3 + 2] * z, 14);
      v = v < 0 ? 0 : (v > 4095 ? 4095 : v);
      c->out[i * 3 + k] = (uint8_t)T_invGamma[v];
    }
  }
}

SG_API int sg_lab_to_rgb(const uint8_t* l, const uint8_t* a, const uint8_t* b, int w, int h, uint8_t* out) {
  if (!g_ready) return -1;
  lab2_ctx c = {l, a, b, out};
  parallel_for((int64_t)w * h, 65536, lab_to_rgb_range, &c);
  return 0;
}

/* ------------------------------------------------------------ CLAHE */

static inline int64_t reflect101(int64_t i, int64_t n) {
  if (n == 1) return 0;
  while (i < 0 || i >= n) i = i < 0 ? -i : 2 * n - 2 - i;
  return i;
}

typedef struct {
  const uint8_t* src;
  int w, h, tx, ty, tw, th, clip;
  double lutScale; /* holds a float value */
  uint8_t* luts;   /* tx * ty * 256 */
} clahe_tiles_ctx;

static void clahe_tiles_range(void* p, int64_t from, int64_t to) {
  clahe_tiles_ctx* c = (clahe_tiles_ctx*)p;
  for (int64_t t = from; t < to; t++) {
    int j = (int)(t / c->tx), i = (int)(t % c->tx);
    int32_t hist[256];
    memset(hist, 0, sizeof hist);
    for (int64_t y = (int64_t)j * c->th; y < (int64_t)(j + 1) * c->th; y++) {
      int64_t sy = reflect101(y, c->h);
      const uint8_t* row = c->src + sy * c->w;
      for (int64_t x = (int64_t)i * c->tw; x < (int64_t)(i + 1) * c->tw; x++) {
        hist[row[reflect101(x, c->w)]]++;
      }
    }
    int64_t clipped = 0;
    for (int k = 0; k < 256; k++) {
      if (hist[k] > c->clip) {
        clipped += hist[k] - c->clip;
        hist[k] = c->clip;
      }
    }
    int64_t batch = clipped / 256;
    int64_t residual = clipped - batch * 256;
    for (int k = 0; k < 256; k++) hist[k] += (int32_t)batch;
    if (residual != 0) {
      int64_t step = imax(256 / residual, 1);
      for (int64_t k = 0; k < 256 && residual > 0; k += step, residual--) hist[k]++;
    }
    int64_t sum = 0;
    uint8_t* lut = c->luts + t * 256;
    for (int k = 0; k < 256; k++) {
      sum += hist[k];
      lut[k] = sat8(cv_round(f32d((double)sum * c->lutScale)));
    }
  }
}

typedef struct {
  const uint8_t* src;
  uint8_t* out;
  int w, h, tx, ty;
  const uint8_t* luts;
  const int32_t *ind1, *ind2;
  const double *xa, *xa1;
  double invTh;
} clahe_rows_ctx;

static void clahe_rows_range(void* p, int64_t from, int64_t to) {
  clahe_rows_ctx* c = (clahe_rows_ctx*)p;
  for (int64_t y = from; y < to; y++) {
    double tyf = f32d((double)y * c->invTh - 0.5);
    int64_t ty1 = (int64_t)floor(tyf);
    int64_t ty2 = imin(ty1 + 1, c->ty - 1);
    double ya = f32d(tyf - (double)ty1), ya1 = f32d(1.0 - ya);
    ty1 = imax(ty1, 0);
    const uint8_t* l1 = c->luts + ty1 * c->tx * 256;
    const uint8_t* l2 = c->luts + ty2 * c->tx * 256;
    for (int x = 0; x < c->w; x++) {
      int v = c->src[y * c->w + x];
      double xa1 = c->xa1[x], xa = c->xa[x];
      int i1 = c->ind1[x], i2 = c->ind2[x];
      double top = f32d((double)l1[i1 * 256 + v] * xa1 + f32d((double)l1[i2 * 256 + v] * xa));
      double bot = f32d((double)l2[i1 * 256 + v] * xa1 + f32d((double)l2[i2 * 256 + v] * xa));
      double res = f32d(top * ya1 + f32d(bot * ya));
      c->out[y * c->w + x] = sat8(cv_round(res));
    }
  }
}

SG_API int sg_clahe(const uint8_t* src, int w, int h, double clip_limit, int tx, int ty, uint8_t* out) {
  int even = (w % tx == 0 && h % ty == 0);
  int ew = even ? w : w + tx - w % tx;
  int eh = even ? h : h + ty - h % ty;
  int tw = ew / tx, th = eh / ty;
  int64_t tile_area = (int64_t)tw * th;
  double lut_scale = f32d(255.0 / (double)tile_area);
  int64_t clip = (int64_t)(clip_limit * (double)tile_area / 256.0);
  clip = imax(clip, 1);
  uint8_t* luts = (uint8_t*)malloc((size_t)tx * ty * 256);
  int32_t* ind1 = (int32_t*)malloc(sizeof(int32_t) * (size_t)w);
  int32_t* ind2 = (int32_t*)malloc(sizeof(int32_t) * (size_t)w);
  double* xa = (double*)malloc(sizeof(double) * (size_t)w);
  double* xa1 = (double*)malloc(sizeof(double) * (size_t)w);
  if (!luts || !ind1 || !ind2 || !xa || !xa1) {
    free(luts); free(ind1); free(ind2); free(xa); free(xa1);
    return -2;
  }
  clahe_tiles_ctx tc = {src, w, h, tx, ty, tw, th, (int)clip, lut_scale, luts};
  parallel_for((int64_t)tx * ty, 4, clahe_tiles_range, &tc);

  double inv_tw = f32d(1.0 / (double)tw), inv_th = f32d(1.0 / (double)th);
  for (int x = 0; x < w; x++) {
    double txf = f32d((double)x * inv_tw - 0.5);
    int64_t tx1 = (int64_t)floor(txf);
    int64_t tx2 = imin(tx1 + 1, tx - 1);
    xa[x] = f32d(txf - (double)tx1);
    xa1[x] = f32d(1.0 - xa[x]);
    tx1 = imax(tx1, 0);
    ind1[x] = (int32_t)tx1;
    ind2[x] = (int32_t)tx2;
  }
  clahe_rows_ctx rc = {src, out, w, h, tx, ty, luts, ind1, ind2, xa, xa1, inv_th};
  parallel_for(h, 16, clahe_rows_range, &rc);
  free(luts); free(ind1); free(ind2); free(xa); free(xa1);
  return 0;
}

/* Mean of every byte, the way Dart computes it: integer sum, one division. */
SG_API double sg_mean_value(const uint8_t* data, int64_t n) {
  int64_t sum = 0;
  for (int64_t i = 0; i < n; i++) sum += data[i];
  return (double)sum / (double)n;
}

/* The reference's fix_exposure. Returns 0 when the photo is left as it is (out is not
 * written), 1 when out holds the corrected photo. */
SG_API int sg_fix_exposure(const uint8_t* rgb, int w, int h, double below, double above, double clip, int tx,
                           int ty, uint8_t* out) {
  if (!g_ready) return -1;
  double m = sg_mean_value(rgb, (int64_t)w * h * 3);
  if (below <= m && m <= above) return 0;
  size_t n = (size_t)w * h;
  uint8_t* planes = (uint8_t*)malloc(n * 4);
  if (!planes) return -2;
  uint8_t *l = planes, *a = planes + n, *b = planes + 2 * n, *l2 = planes + 3 * n;
  sg_rgb_to_lab(rgb, w, h, l, a, b);
  int rc = sg_clahe(l, w, h, clip, tx, ty, l2);
  if (rc == 0) sg_lab_to_rgb(l2, a, b, w, h, out);
  free(planes);
  return rc == 0 ? 1 : rc;
}

/* ------------------------------------------------------------ resize */

/* OpenCV's bit-exact linear taps: (source index, 8 bit weight of the next pixel). */
static void exact_taps(int64_t src, int64_t dst, int32_t* idx, int32_t* wt) {
  int64_t den = 2 * dst;
  for (int64_t d = 0; d < dst; d++) {
    int64_t num = (2 * d + 1) * src - dst;
    int64_t s = (int64_t)floor((double)num / (double)den);
    int64_t w = ((num - s * den) * 512 + den) / (2 * den);
    if (w == 256) {
      s += 1;
      w = 0;
    }
    if (s < 0) {
      s = 0;
      w = 0;
    }
    if (s >= src - 1) {
      s = src - 1;
      w = 0;
    }
    idx[d] = (int32_t)s;
    wt[d] = (int32_t)w;
  }
}

typedef struct {
  const uint8_t* src;
  uint8_t* out;
  int sw, sh, w, h;
  const int32_t *xs, *ax1, *ys, *ay1;
} lin_ctx;

static void lin_hrow(const lin_ctx* c, int64_t sy, int32_t* r) {
  if (sy >= c->sh) sy = c->sh - 1;
  const uint8_t* base = c->src + sy * c->sw * 3;
  for (int d = 0; d < c->w; d++) {
    const uint8_t* s0 = base + (int64_t)c->xs[d] * 3;
    const uint8_t* s1 = (c->xs[d] + 1 < c->sw) ? s0 + 3 : s0;
    int32_t a1 = c->ax1[d], a0 = 256 - a1;
    for (int k = 0; k < 3; k++) r[d * 3 + k] = s0[k] * a0 + s1[k] * a1;
  }
}

static void lin_range(void* p, int64_t from, int64_t to) {
  lin_ctx* c = (lin_ctx*)p;
  int64_t n = (int64_t)c->w * 3;
  int32_t* buf = (int32_t*)malloc(sizeof(int32_t) * (size_t)n * 2);
  if (!buf) return;
  int32_t* slot[2] = {buf, buf + n};
  int64_t held[2] = {-1, -1}; /* which source row each slot holds */
  for (int64_t d = from; d < to; d++) {
    int64_t want[2];
    want[0] = c->ys[d] >= c->sh ? c->sh - 1 : c->ys[d];
    want[1] = c->ys[d] + 1 >= c->sh ? c->sh - 1 : c->ys[d] + 1;
    int32_t* r[2];
    int used = -1;
    for (int k = 0; k < 2; k++) {
      int at = held[0] == want[k] ? 0 : (held[1] == want[k] ? 1 : -1);
      if (at < 0) {
        at = used == 0 ? 1 : 0; /* not the slot the first row of this output row sits in */
        lin_hrow(c, want[k], slot[at]);
        held[at] = want[k];
      }
      r[k] = slot[at];
      used = at;
    }
    int32_t b1 = c->ay1[d], b0 = 256 - b1;
    uint8_t* o = c->out + d * n;
    for (int64_t i = 0; i < n; i++) {
      o[i] = sat8(((int64_t)r[0][i] * b0 + (int64_t)r[1][i] * b1 + (1 << 15)) >> 16);
    }
  }
  free(buf);
}

static int resize_linear_impl(const uint8_t* src, int sw, int sh, uint8_t* dst, int w, int h) {
  if (w == sw && h == sh) {
    memcpy(dst, src, (size_t)w * h * 3);
    return 0;
  }
  int32_t* t = (int32_t*)malloc(sizeof(int32_t) * (size_t)(2 * w + 2 * h));
  if (!t) return -2;
  int32_t *xs = t, *ax1 = t + w, *ys = t + 2 * w, *ay1 = t + 2 * w + h;
  exact_taps(sw, w, xs, ax1);
  exact_taps(sh, h, ys, ay1);
  lin_ctx c = {src, dst, sw, sh, w, h, xs, ax1, ys, ay1};
  parallel_for(h, 16, lin_range, &c);
  free(t);
  return 0;
}

SG_API int sg_resize_linear(const uint8_t* src, int sw, int sh, uint8_t* dst, int w, int h) {
  return resize_linear_impl(src, sw, sh, dst, w, h);
}

typedef struct {
  int d, s;
  float a;
} tap_t;

/* OpenCV's computeResizeAreaTab. Taps come grouped by destination index. */
static int area_tab(int ssize, int dsize, double scale, tap_t** taps, int32_t** start) {
  size_t cap = (size_t)dsize * ((size_t)scale + 4) + 8;
  tap_t* t = (tap_t*)malloc(sizeof(tap_t) * cap);
  int32_t* st = (int32_t*)malloc(sizeof(int32_t) * ((size_t)dsize + 1));
  if (!t || !st) {
    free(t);
    free(st);
    return -1;
  }
  int n = 0;
  for (int dx = 0; dx < dsize; dx++) {
    st[dx] = n;
    double fsx1 = dx * scale;
    double fsx2 = fsx1 + scale;
    double rest = ssize - fsx1;
    double cell = scale < rest ? scale : rest;
    int64_t sx1 = (int64_t)ceil(fsx1);
    int64_t sx2 = (int64_t)floor(fsx2);
    sx2 = imin(sx2, ssize - 1);
    sx1 = imin(sx1, sx2);
    if ((double)sx1 - fsx1 > 1e-3) {
      t[n].d = dx; t[n].s = (int)(sx1 - 1); t[n].a = (float)(((double)sx1 - fsx1) / cell); n++;
    }
    for (int64_t sx = sx1; sx < sx2; sx++) {
      t[n].d = dx; t[n].s = (int)sx; t[n].a = (float)(1.0 / cell); n++;
    }
    if (fsx2 - (double)sx2 > 1e-3) {
      double part = fsx2 - (double)sx2;
      if (part > 1.0) part = 1.0;
      if (cell < part) part = cell;
      t[n].d = dx; t[n].s = (int)sx2; t[n].a = (float)(part / cell); n++;
    }
  }
  st[dsize] = n;
  *taps = t;
  *start = st;
  return n;
}

typedef struct {
  const uint8_t* src;
  uint8_t* out;
  int sw, w, h;
  const tap_t *xt, *yt;
  const int32_t* ystart;
  int xn;
} area_ctx;

static void area_range(void* p, int64_t from, int64_t to) {
  area_ctx* c = (area_ctx*)p;
  int64_t n = (int64_t)c->w * 3;
  float* buf = (float*)malloc(sizeof(float) * (size_t)n * 2);
  if (!buf) return;
  float *acc = buf, *sum = buf + n;
  for (int64_t dy = from; dy < to; dy++) {
    memset(sum, 0, sizeof(float) * (size_t)n);
    for (int32_t ti = c->ystart[dy]; ti < c->ystart[dy + 1]; ti++) {
      const tap_t* ty = &c->yt[ti];
      memset(acc, 0, sizeof(float) * (size_t)n);
      const uint8_t* base = c->src + (int64_t)ty->s * c->sw * 3;
      for (int k = 0; k < c->xn; k++) {
        const tap_t* tx = &c->xt[k];
        const uint8_t* s = base + (int64_t)tx->s * 3;
        float* dd = acc + (int64_t)tx->d * 3;
        double a = (double)tx->a;
        dd[0] = (float)((double)dd[0] + (double)s[0] * a);
        dd[1] = (float)((double)dd[1] + (double)s[1] * a);
        dd[2] = (float)((double)dd[2] + (double)s[2] * a);
      }
      double ya = (double)ty->a;
      for (int64_t i = 0; i < n; i++) sum[i] = (float)((double)sum[i] + ya * (double)acc[i]);
    }
    uint8_t* o = c->out + dy * n;
    for (int64_t i = 0; i < n; i++) o[i] = sat8(cv_round((double)sum[i]));
  }
  free(buf);
}

typedef struct {
  const uint8_t* src;
  uint8_t* out;
  int sw, w, sx, sy;
} area_fast_ctx;

static void area_fast_range(void* p, int64_t from, int64_t to) {
  area_fast_ctx* c = (area_fast_ctx*)p;
  int area = c->sx * c->sy;
  float inv = (float)(1.0 / (double)area);
  for (int64_t y = from; y < to; y++) {
    for (int x = 0; x < c->w; x++) {
      for (int k = 0; k < 3; k++) {
        int64_t s = 0;
        for (int j = 0; j < c->sy; j++) {
          for (int i = 0; i < c->sx; i++) {
            s += c->src[((y * c->sy + j) * c->sw + (int64_t)x * c->sx + i) * 3 + k];
          }
        }
        c->out[(y * c->w + x) * 3 + k] = area == 4 ? (uint8_t)((s + 2) >> 2) : sat8(cv_round(f32d((double)s * (double)inv)));
      }
    }
  }
}

static int resize_area_impl(const uint8_t* src, int sw, int sh, uint8_t* dst, int w, int h) {
  if (w == sw && h == sh) {
    memcpy(dst, src, (size_t)w * h * 3);
    return 0;
  }
  double scale_x = (double)sw / (double)w, scale_y = (double)sh / (double)h;
  if (scale_x < 1 || scale_y < 1) return resize_linear_impl(src, sw, sh, dst, w, h);
  int ix = (int)round(scale_x), iy = (int)round(scale_y);
  if (fabs(scale_x - ix) < 2.220446049250313e-16 && fabs(scale_y - iy) < 2.220446049250313e-16) {
    area_fast_ctx f = {src, dst, sw, w, ix, iy};
    parallel_for(h, 16, area_fast_range, &f);
    return 0;
  }
  tap_t *xt = NULL, *yt = NULL;
  int32_t *xs = NULL, *ys = NULL;
  int xn = area_tab(sw, w, scale_x, &xt, &xs);
  int yn = area_tab(sh, h, scale_y, &yt, &ys);
  if (xn < 0 || yn < 0) {
    free(xt); free(xs); free(yt); free(ys);
    return -2;
  }
  (void)yn;
  area_ctx c = {src, dst, sw, w, h, xt, yt, ys, xn};
  parallel_for(h, 8, area_range, &c);
  free(xt); free(xs); free(yt); free(ys);
  return 0;
}

SG_API int sg_resize_area(const uint8_t* src, int sw, int sh, uint8_t* dst, int w, int h) {
  return resize_area_impl(src, sw, sh, dst, w, h);
}

/* cv2.resize of a float32 plane with INTER_LINEAR. [src] has row stride [stride]. */
typedef struct {
  const float* src;
  int64_t stride;
  int sw, sh, w, h;
  const int32_t* xs;
  const double* xf;
  double scale_y;
  float* out;       /* full float output, or NULL */
  uint8_t* mask;    /* threshold output, or NULL */
  double threshold;
  int64_t* counts;  /* per range count of mask ones */
} lf_ctx;

static void lf_hrow(const lf_ctx* c, int64_t sy, float* r) {
  if (sy < 0) sy = 0;
  if (sy >= c->sh) sy = c->sh - 1;
  const float* row = c->src + sy * c->stride;
  for (int d = 0; d < c->w; d++) {
    int64_t s0 = c->xs[d];
    int64_t s1 = (c->xs[d] + 1 < c->sw) ? s0 + 1 : s0;
    double xf = c->xf[d];
    r[d] = (float)((double)row[s0] * (1.0 - xf) + (double)row[s1] * xf);
  }
}

static void lf_range(void* p, int64_t from, int64_t to) {
  lf_ctx* c = (lf_ctx*)p;
  float* buf = (float*)malloc(sizeof(float) * (size_t)c->w * 2);
  if (!buf) return;
  float *row0 = buf, *row1 = buf + c->w;
  int64_t ones = 0;
  for (int64_t d = from; d < to; d++) {
    double f = f32d(((double)d + 0.5) * c->scale_y - 0.5);
    int64_t s = (int64_t)floor(f);
    double b1 = f32d(f - (double)s), b0 = 1.0 - b1;
    lf_hrow(c, s, row0);
    lf_hrow(c, s + 1, row1);
    for (int x = 0; x < c->w; x++) {
      float v = (float)((double)row0[x] * b0 + (double)row1[x] * b1);
      if (c->out) c->out[d * c->w + x] = v;
      if (c->mask) {
        uint8_t m = (double)v > c->threshold ? 1 : 0;
        c->mask[d * c->w + x] = m;
        ones += m;
      }
    }
  }
  if (c->counts) c->counts[from] = ones; /* from is unique per range */
  free(buf);
}

static int resize_linear_float_impl(const float* src, int64_t stride, int sw, int sh, int w, int h, float* out,
                                    uint8_t* mask, double threshold, int64_t* ones) {
  int32_t* xs = (int32_t*)malloc(sizeof(int32_t) * (size_t)w);
  double* xf = (double*)malloc(sizeof(double) * (size_t)w);
  if (!xs || !xf) {
    free(xs); free(xf);
    return -2;
  }
  double scale = (double)sw / (double)w;
  for (int d = 0; d < w; d++) {
    double f = f32d(((double)d + 0.5) * scale - 0.5);
    int64_t s = (int64_t)floor(f);
    f = f32d(f - (double)s);
    if (s < 0) { f = 0; s = 0; }
    if (s >= sw - 1) { f = 0; s = sw - 1; }
    xs[d] = (int32_t)s;
    xf[d] = f;
  }
  /* counts are summed per thread range: allocate one slot per row (cheap). */
  int64_t* counts = NULL;
  if (mask) {
    counts = (int64_t*)calloc((size_t)h, sizeof(int64_t));
    if (!counts) { free(xs); free(xf); return -2; }
  }
  lf_ctx c = {src, stride, sw, sh, w, h, xs, xf, (double)sh / (double)h, out, mask, threshold, counts};
  parallel_for(h, 16, lf_range, &c);
  if (ones) {
    int64_t total = 0;
    if (counts) for (int i = 0; i < h; i++) total += counts[i];
    *ones = total;
  }
  free(xs); free(xf); free(counts);
  return 0;
}

SG_API int sg_resize_linear_float(const float* src, int sw, int sh, float* out, int w, int h) {
  return resize_linear_float_impl(src, sw, sw, sh, w, h, out, NULL, 0, NULL);
}

/* ------------------------------------------------------------ letterbox and model inputs */

static void placed_size(int height, int width, int size, int* nw, int* nh) {
  double scale = (double)size / (double)(height > width ? height : width);
  int64_t a = cv_round((double)width * scale), b = cv_round((double)height * scale);
  *nw = (int)imax(1, a);
  *nh = (int)imax(1, b);
}

SG_API int sg_letterbox(const uint8_t* rgb, int w, int h, int size, const int32_t* pad, uint8_t* canvas) {
  int nw, nh;
  placed_size(h, w, size, &nw, &nh);
  double scale = (double)size / (double)(h > w ? h : w);
  uint8_t* resized = (uint8_t*)malloc((size_t)nw * nh * 3);
  if (!resized) return -2;
  int rc = scale < 1 ? resize_area_impl(rgb, w, h, resized, nw, nh) : resize_linear_impl(rgb, w, h, resized, nw, nh);
  if (rc != 0) { free(resized); return rc; }
  for (int64_t i = 0; i < (int64_t)size * size; i++) {
    canvas[i * 3] = (uint8_t)pad[0];
    canvas[i * 3 + 1] = (uint8_t)pad[1];
    canvas[i * 3 + 2] = (uint8_t)pad[2];
  }
  int top = (size - nh) / 2, left = (size - nw) / 2;
  for (int y = 0; y < nh; y++) {
    memcpy(canvas + ((int64_t)(top + y) * size + left) * 3, resized + (int64_t)y * nw * 3, (size_t)nw * 3);
  }
  free(resized);
  return 0;
}

typedef struct {
  const uint8_t* canvas;
  float* out;
  int64_t n;
  float lut[3][256];
} norm_ctx;

static void norm_range(void* p, int64_t from, int64_t to) {
  norm_ctx* c = (norm_ctx*)p;
  for (int64_t i = from; i < to; i++) {
    c->out[i] = c->lut[0][c->canvas[i * 3]];
    c->out[c->n + i] = c->lut[1][c->canvas[i * 3 + 1]];
    c->out[2 * c->n + i] = c->lut[2][c->canvas[i * 3 + 2]];
  }
}

/* uint8 HWC RGB -> float32 NCHW, (x / scale - mean) / std, as the Dart normalise. */
static void normalise_impl(const uint8_t* canvas, int w, int h, const double* mean, const double* std, double scale,
                           float* out) {
  norm_ctx c;
  c.canvas = canvas;
  c.out = out;
  c.n = (int64_t)w * h;
  double s = f32d(scale);
  for (int k = 0; k < 3; k++) {
    double m = f32d(mean[k]), sd = f32d(std[k]);
    for (int v = 0; v < 256; v++) c.lut[k][v] = (float)((f32d((double)v / s) - m) / sd);
  }
  parallel_for(c.n, 65536, norm_range, &c);
}

SG_API int sg_normalise(const uint8_t* canvas, int w, int h, const double* mean, const double* std, double scale,
                        float* out) {
  normalise_impl(canvas, w, h, mean, std, scale, out);
  return 0;
}

static int letterbox_normalise_impl(const uint8_t* rgb, int w, int h, int size, const int32_t* pad,
                                    const double* mean, const double* std, double scale, float* out) {
  uint8_t* canvas = (uint8_t*)malloc((size_t)size * size * 3);
  if (!canvas) return -2;
  int rc = sg_letterbox(rgb, w, h, size, pad, canvas);
  if (rc == 0) normalise_impl(canvas, size, size, mean, std, scale, out);
  free(canvas);
  return rc;
}

SG_API int sg_letterbox_normalise(const uint8_t* rgb, int w, int h, int size, const int32_t* pad, const double* mean,
                                  const double* std, double scale, float* out) {
  return letterbox_normalise_impl(rgb, w, h, size, pad, mean, std, scale, out);
}

/* YOLO's letterbox: INTER_LINEAR, centred with pad_value, RGB / 255, NCHW. */
SG_API int sg_detector_input(const uint8_t* rgb, int w, int h, int size, int pad_value, float* out) {
  double r1 = (double)size / (double)h, r2 = (double)size / (double)w;
  double ratio = r1 < r2 ? r1 : r2;
  int nw = (int)imax(cv_round((double)w * ratio), 1), nh = (int)imax(cv_round((double)h * ratio), 1);
  const uint8_t* res = rgb;
  uint8_t* tmp = NULL;
  if (w != nw || h != nh) {
    tmp = (uint8_t*)malloc((size_t)nw * nh * 3);
    if (!tmp) return -2;
    int rc = resize_linear_impl(rgb, w, h, tmp, nw, nh);
    if (rc != 0) { free(tmp); return rc; }
    res = tmp;
  }
  double dw = (double)(size - nw) / 2.0, dh = (double)(size - nh) / 2.0;
  int64_t top = cv_round(dh - 0.1), left = cv_round(dw - 0.1);
  int64_t n = (int64_t)size * size;
  float pad = (float)((double)pad_value / 255.0);
  for (int64_t i = 0; i < 3 * n; i++) out[i] = pad;
  float lut[256];
  for (int v = 0; v < 256; v++) lut[v] = (float)((double)v / 255.0);
  for (int y = 0; y < nh; y++) {
    int64_t ty = top + y;
    if (ty < 0 || ty >= size) continue;
    for (int x = 0; x < nw; x++) {
      int64_t tx = left + x;
      if (tx < 0 || tx >= size) continue;
      int64_t p = ty * size + tx;
      const uint8_t* s = res + ((int64_t)y * nw + x) * 3;
      out[p] = lut[s[0]];
      out[n + p] = lut[s[1]];
      out[2 * n + p] = lut[s[2]];
    }
  }
  free(tmp);
  return 0;
}

/* ------------------------------------------------------------ mask */

/* The U-Net output's placed window, resized to the photo and thresholded.
 * prob is size x size. Returns 0; *ones is the number of mask pixels. */
SG_API int sg_unletterbox_mask(const float* prob, int size, int height, int width, double threshold, uint8_t* mask,
                               int64_t* ones) {
  int nw, nh;
  placed_size(height, width, size, &nw, &nh);
  int top = (size - nh) / 2, left = (size - nw) / 2;
  return resize_linear_float_impl(prob + (int64_t)top * size + left, size, nw, nh, width, height, NULL, mask,
                                  threshold, ones);
}

/* Same, but the float plane (for the exactness test). */
SG_API int sg_unletterbox_plane(const float* prob, int size, int height, int width, float* out) {
  int nw, nh;
  placed_size(height, width, size, &nw, &nh);
  int top = (size - nh) / 2, left = (size - nw) / 2;
  return resize_linear_float_impl(prob + (int64_t)top * size + left, size, nw, nh, width, height, out, NULL, 0, NULL);
}

typedef struct {
  const uint8_t* in;
  uint8_t* out;
  uint8_t* mid; /* horizontal pass */
  int w, h;
  int dilate;
} morph_ctx;

static void morph_h_range(void* p, int64_t from, int64_t to) {
  morph_ctx* c = (morph_ctx*)p;
  for (int64_t y = from; y < to; y++) {
    const uint8_t* row = c->in + y * c->w;
    uint8_t* o = c->mid + y * c->w;
    for (int x = 0; x < c->w; x++) {
      int lo = x - 2 < 0 ? 0 : x - 2, hi = x + 2 >= c->w ? c->w - 1 : x + 2;
      uint8_t v = c->dilate ? 0 : 1;
      for (int i = lo; i <= hi; i++) {
        if (c->dilate) { if (row[i] != 0) { v = 1; break; } }
        else if (row[i] == 0) { v = 0; break; }
      }
      o[x] = v;
    }
  }
}

static void morph_v_range(void* p, int64_t from, int64_t to) {
  morph_ctx* c = (morph_ctx*)p;
  for (int64_t y = from; y < to; y++) {
    for (int x = 0; x < c->w; x++) {
      uint8_t v = c->dilate ? 0 : 1;
      /* taps: (y-2, x), (y-1..y+1, x-2..x+2), (y+2, x), out-of-image taps skipped */
      for (int dy = -2; dy <= 2; dy++) {
        int64_t yy = y + dy;
        if (yy < 0 || yy >= c->h) continue;
        uint8_t t = (dy == -2 || dy == 2) ? (c->in[yy * c->w + x] != 0) : c->mid[yy * c->w + x];
        if (c->dilate) { if (t) { v = 1; break; } }
        else if (!t) { v = 0; break; }
      }
      c->out[y * c->w + x] = v;
    }
  }
}

/* OpenCV's 5x5 ellipse dilate or erode with the "ignore the border" semantics of the Dart _morph. */
static int morph_impl(const uint8_t* in, int w, int h, int dilate, uint8_t* out) {
  uint8_t* mid = (uint8_t*)malloc((size_t)w * h);
  if (!mid) return -2;
  morph_ctx c = {in, out, mid, w, h, dilate};
  parallel_for(h, 32, morph_h_range, &c);
  parallel_for(h, 32, morph_v_range, &c);
  free(mid);
  return 0;
}

SG_API int sg_morph(const uint8_t* in, int w, int h, int dilate, uint8_t* out) { return morph_impl(in, w, h, dilate, out); }

/* 8- or 4-connected components, depth first with the same visiting order as the Dart code, so the
 * labels are the same. Returns the number of labels (background included), or -1 / -2 on failure
 * (-3 when areas_cap is too small). */
static int64_t cc_impl(const uint8_t* m, int w, int h, int conn, int32_t* labels, int32_t** areas_out,
                       int64_t* areas_n_out) {
  int64_t n = (int64_t)w * h;
  memset(labels, 0, sizeof(int32_t) * (size_t)n);
  int64_t cap = 64, count = 1;
  int32_t* areas = (int32_t*)malloc(sizeof(int32_t) * (size_t)cap);
  int64_t scap = 1024, sp = 0;
  int32_t* stack = (int32_t*)malloc(sizeof(int32_t) * (size_t)scap);
  if (!areas || !stack) { free(areas); free(stack); return -2; }
  areas[0] = 0;
  for (int64_t i = 0; i < n; i++) {
    if (m[i] == 0 || labels[i] != 0) continue;
    int32_t label = (int32_t)count;
    int64_t area = 0;
    labels[i] = label;
    sp = 0;
    stack[sp++] = (int32_t)i;
    while (sp > 0) {
      int32_t pidx = stack[--sp];
      area++;
      int py = pidx / w, px = pidx % w;
      for (int dy = -1; dy <= 1; dy++) {
        for (int dx = -1; dx <= 1; dx++) {
          if (dx == 0 && dy == 0) continue;
          if (conn == 4 && dx != 0 && dy != 0) continue;
          int ny = py + dy, nx = px + dx;
          if (ny < 0 || ny >= h || nx < 0 || nx >= w) continue;
          int64_t q = (int64_t)ny * w + nx;
          if (m[q] != 0 && labels[q] == 0) {
            labels[q] = label;
            if (sp == scap) {
              scap *= 2;
              int32_t* ns = (int32_t*)realloc(stack, sizeof(int32_t) * (size_t)scap);
              if (!ns) { free(areas); free(stack); return -2; }
              stack = ns;
            }
            stack[sp++] = (int32_t)q;
          }
        }
      }
    }
    if (count == cap) {
      cap *= 2;
      int32_t* na = (int32_t*)realloc(areas, sizeof(int32_t) * (size_t)cap);
      if (!na) { free(areas); free(stack); return -2; }
      areas = na;
    }
    areas[count++] = (int32_t)area;
  }
  free(stack);
  *areas_out = areas;
  *areas_n_out = count;
  return count;
}

/* labels: w*h int32; areas: room for areas_cap int32. Returns the label count. */
SG_API int64_t sg_connected_components(const uint8_t* m, int w, int h, int conn, int32_t* labels, int32_t* areas,
                                       int64_t areas_cap) {
  int32_t* a = NULL;
  int64_t cnt = 0;
  int64_t rc = cc_impl(m, w, h, conn, labels, &a, &cnt);
  if (rc < 0) return rc;
  if (cnt > areas_cap) { free(a); return -3; }
  memcpy(areas, a, sizeof(int32_t) * (size_t)cnt);
  free(a);
  return cnt;
}

/* The reference's clean_mask. Returns 1 with out written, 0 when it is null (no part, or the
 * largest part under min_largest_share of the photo). */
static int clean_mask_impl(const uint8_t* mask, int w, int h, int conn, double min_largest_share,
                           double keep_share_of_largest, double keep_share_of_photo, uint8_t* out) {
  size_t n = (size_t)w * h;
  uint8_t* t1 = (uint8_t*)malloc(n * 2);
  if (!t1) return -2;
  uint8_t* t2 = t1 + n;
  morph_impl(mask, w, h, 1, t1);
  morph_impl(t1, w, h, 0, t2);
  int32_t* labels = (int32_t*)malloc(sizeof(int32_t) * n);
  if (!labels) { free(t1); return -2; }
  int32_t* areas = NULL;
  int64_t count = 0;
  int64_t rc = cc_impl(t2, w, h, conn, labels, &areas, &count);
  free(t1);
  if (rc < 0) { free(labels); return (int)rc; }
  if (count <= 1) { free(labels); free(areas); return 0; }
  int64_t largest = 0;
  for (int64_t i = 1; i < count; i++) if (areas[i] > largest) largest = areas[i];
  int64_t total = (int64_t)n;
  if ((double)largest < min_largest_share * (double)total) { free(labels); free(areas); return 0; }
  double a = keep_share_of_largest * (double)largest, b = keep_share_of_photo * (double)total;
  double floor_v = a > b ? a : b;
  uint8_t* keep = (uint8_t*)malloc((size_t)count);
  if (!keep) { free(labels); free(areas); return -2; }
  for (int64_t i = 0; i < count; i++) keep[i] = (double)areas[i] >= floor_v ? 1 : 0;
  keep[0] = 0;
  for (int64_t i = 0; i < total; i++) out[i] = keep[labels[i]];
  free(keep); free(labels); free(areas);
  return 1;
}

SG_API int sg_clean_mask(const uint8_t* mask, int w, int h, int conn, double min_largest_share,
                         double keep_share_of_largest, double keep_share_of_photo, uint8_t* out) {
  return clean_mask_impl(mask, w, h, conn, min_largest_share, keep_share_of_largest, keep_share_of_photo, out);
}

/* (top, bottom, left, right) of the mask's box plus padding. Returns 0 for "whole photo". */
SG_API int sg_crop_window(const uint8_t* mask, int height, int width, double padding, int32_t* out4) {
  int64_t x1 = width, y1 = height, x2 = -1, y2 = -1;
  for (int64_t y = 0; y < height; y++) {
    const uint8_t* row = mask + y * width;
    for (int64_t x = 0; x < width; x++) {
      if (row[x] == 0) continue;
      if (x < x1) x1 = x;
      if (x > x2) x2 = x;
      if (y < y1) y1 = y;
      if (y > y2) y2 = y;
    }
  }
  if (x2 < 0) return 0;
  if (x2 - x1 < 1 || y2 - y1 < 1) return 0;
  int64_t pad_x = (int64_t)((double)(x2 - x1) * padding), pad_y = (int64_t)((double)(y2 - y1) * padding);
  out4[0] = (int32_t)imax(0, y1 - pad_y);
  out4[1] = (int32_t)imin(height, y2 + pad_y + 1);
  out4[2] = (int32_t)imax(0, x1 - pad_x);
  out4[3] = (int32_t)imin(width, x2 + pad_x + 1);
  return 1;
}

/* Everything the Dart afterGate does between the U-Net output and the crop window: the mask, its
 * number of pixels (*ones), and the cleaned mask's crop window. The mask is cleaned when `always`
 * is set (the snake check is the gate) or, with the M4 gate, when conf_ok and the mask's share of
 * the photo is above 0 and at least gate_mask_area.
 * Returns: negative on error, 0 when there is no window (not cleaned, or cleanMask / cropWindow
 * gave null), 1 when window4 is written. */
SG_API int sg_mask_window(const float* prob, int size, int height, int width, double threshold, int always,
                          int conf_ok, double gate_mask_area, int conn, double min_largest_share,
                          double keep_share_of_largest, double keep_share_of_photo, double padding, int64_t* ones,
                          int32_t* window4) {
  size_t n = (size_t)width * height;
  uint8_t* mask = (uint8_t*)malloc(n * 2);
  if (!mask) return -2;
  int rc = sg_unletterbox_mask(prob, size, height, width, threshold, mask, ones);
  if (rc != 0) { free(mask); return rc; }
  double area = (double)*ones / (double)n;
  int clean = always || (conf_ok && area > 0 && area >= gate_mask_area);
  int result = 0;
  if (clean) {
    uint8_t* cleaned = mask + n;
    int ok = clean_mask_impl(mask, width, height, conn, min_largest_share, keep_share_of_largest,
                             keep_share_of_photo, cleaned);
    result = ok < 0 ? ok : 0;
    if (ok == 1) result = sg_crop_window(cleaned, height, width, padding, window4);
  }
  free(mask);
  return result;
}

/* ------------------------------------------------------------ crop and mirror */

SG_API int sg_crop(const uint8_t* rgb, int w, int h, int top, int bottom, int left, int right, uint8_t* out) {
  (void)h;
  int cw = right - left, ch = bottom - top;
  for (int y = 0; y < ch; y++) {
    memcpy(out + (int64_t)y * cw * 3, rgb + ((int64_t)(top + y) * w + left) * 3, (size_t)cw * 3);
  }
  return 0;
}

SG_API int sg_mirror(const uint8_t* rgb, int w, int h, uint8_t* out) {
  for (int y = 0; y < h; y++) {
    const uint8_t* row = rgb + (int64_t)y * w * 3;
    uint8_t* o = out + (int64_t)y * w * 3;
    for (int x = 0; x < w; x++) {
      const uint8_t* s = row + (int64_t)x * 3;
      uint8_t* d = o + (int64_t)(w - 1 - x) * 3;
      d[0] = s[0]; d[1] = s[1]; d[2] = s[2];
    }
  }
  return 0;
}

/* The mean and the standard deviation of a model input, summed in order like the Dart loop. */
SG_API int sg_mean_std(const float* v, int64_t n, double* out2) {
  double sum = 0.0, sq = 0.0;
  for (int64_t i = 0; i < n; i++) {
    double x = (double)v[i];
    sum += x;
    sq += x * x;
  }
  double mean = sum / (double)n;
  double variance = sq / (double)n - mean * mean;
  if (variance < 0) variance = 0;
  out2[0] = mean;
  out2[1] = sqrt(variance);
  return 0;
}

/* One crop's model inputs, as the Dart cropInputs: the classifier's (main), its mirror image's
 * (when mirror != 0), and the snake check's (check_size > 0). window4 is (top, bottom, left, right)
 * or NULL for the whole photo. stats2 (mean, std of main) is optional. */
SG_API int sg_crop_inputs(const uint8_t* rgb, int w, int h, const int32_t* window4, int size, const int32_t* pad,
                          const double* mean, const double* std, double scale, int mirror, int check_size,
                          float* out_main, float* out_mirror, float* out_check, double* stats2) {
  const uint8_t* crop = rgb;
  uint8_t* own = NULL;
  int cw = w, ch = h;
  if (window4) {
    cw = window4[3] - window4[2];
    ch = window4[1] - window4[0];
    own = (uint8_t*)malloc((size_t)cw * ch * 3);
    if (!own) return -2;
    sg_crop(rgb, w, h, window4[0], window4[1], window4[2], window4[3], own);
    crop = own;
  }
  int rc = letterbox_normalise_impl(crop, cw, ch, size, pad, mean, std, scale, out_main);
  if (rc == 0 && stats2) sg_mean_std(out_main, (int64_t)3 * size * size, stats2);
  if (rc == 0 && mirror) {
    uint8_t* m = (uint8_t*)malloc((size_t)cw * ch * 3);
    if (!m) rc = -2;
    else {
      sg_mirror(crop, cw, ch, m);
      rc = letterbox_normalise_impl(m, cw, ch, size, pad, mean, std, scale, out_mirror);
      free(m);
    }
  }
  if (rc == 0 && check_size > 0) rc = letterbox_normalise_impl(crop, cw, ch, check_size, pad, mean, std, scale, out_check);
  free(own);
  return rc;
}
