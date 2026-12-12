/* Tests of the C wrapper on its own, for what Silica cannot show: built with AddressSanitizer and
   run under Metal's API validation, which ends the process at any wrong call the wrapper lets
   through. Run by tools/wrapper_test.sh, in a new folder. It ends with damaged requests: every
   one must be answered, and the process must live. */
#include SILICA_GPU_C
#include <math.h>

typedef struct { int64_t error, value; char text[4096], info[4096]; char *data; size_t len; } answer;
static int failures, checks;
static buffer rq;          /* the request being written */
static uint32_t seed = 12345;
static uint32_t dice(uint32_t n) { seed = seed * 1664525u + 1013904223u; return (seed >> 8) % n; }

static void check(int ok, const char *what) {
    checks++;
    if (!ok) { failures++; printf("FAIL %s\n", what); }
}

static answer send_raw(int64_t op, const char *args, size_t n) {
    static char *kept;
    answer a;
    span in, f;
    int64_t id, o;
    silica_gpu_bytes r = silica_gpu_op(op, 7, (const uint8_t *)args, n);
    memset(&a, 0, sizeof a);
    a.error = -1;
    if (r.text_ptr == 0) return a;
    free(kept);
    kept = (char *)r.text_ptr;
    in = (span){ kept, r.text_len };
    if (!take_int(&in, &id) || !take_int(&in, &o) || id != 7 || o != op) { check(0, "the reply's header"); return a; }
    take_int(&in, &a.error);
    take_int(&in, &a.value);
    take(&in, &f); snprintf(a.text, sizeof a.text, "%.*s", (int)f.len, f.at);
    take(&in, &f); snprintf(a.info, sizeof a.info, "%.*s", (int)f.len, f.at);
    a.data = (char *)in.at;
    a.len = in.len;
    return a;
}

static answer go(int64_t op) { answer a = send_raw(op, rq.at, rq.len); clear(&rq); return a; }
static void n_(int64_t v) { put_int(&rq, v); }
static void s_(const char *s) { put_field(&rq, s, strlen(s)); }
static void y_(const void *p, size_t n) { put_field(&rq, p, n); }

/* Commands are written as a request is, then wrapped. "k" starts one, the rest are numbers. */
static buffer whole;
static void end_command(void) { put_field(&whole, rq.at, rq.len); clear(&rq); }
static answer run(int64_t op) { buffer t = rq; answer a; rq = whole; whole = t; a = go(op); clear(&whole); return a; }

static int64_t floats(const float *x, size_t n) { y_(x, n * 4); return go(OP_BUFFER_OF).value; }
static float at(int64_t h, int i) { float x = NAN; answer a; n_(h); n_(i * 4); n_(4); a = go(OP_READ); if (a.len == 4) memcpy(&x, a.data, 4); return x; }
static int near(float a, float b) { return fabsf(a - b) <= 1e-4f * (1 + fabsf(b)); }
static void is(answer a, int error, const char *what) {
    check(a.error == error, what);
    if (a.error != error) printf("     got %lld: %s\n", (long long)a.error, a.text);
}

static const char SRC[] =
    "#include <metal_stdlib>\nusing namespace metal;\n"
    "constant float K [[function_constant(3)]];\nstruct big { float4 v[4]; };\n"
    "kernel void scale(device float *a [[buffer(0)]], constant float &k [[buffer(1)]], uint i [[thread_position_in_grid]]) { a[i] *= k; }\n"
    "kernel void special(device float *a [[buffer(0)]], uint i [[thread_position_in_grid]]) { a[i] = K; }\n"
    "kernel void local(device float *a [[buffer(0)]], threadgroup float *t [[threadgroup(0)]], uint i [[thread_position_in_grid]], uint l [[thread_position_in_threadgroup]]) { t[l] = i; a[i] = t[l]; }\n"
    "kernel void wants(device big *a [[buffer(2)]], uint i [[thread_position_in_grid]]) { a[i].v[0] = 1; }\n"
    "kernel void paint(texture2d<float, access::write> t [[texture(0)]], uint2 p [[thread_position_in_grid]]) { t.write(float4(p.x, p.y, 0, 1), p); }\n"
    "kernel void volume(texture3d<uint, access::read> t [[texture(0)]], device float *a [[buffer(0)]]) { a[0] = t.read(uint3(0)).x; }\n"
    "kernel void both(texture2d<float, access::read_write> t [[texture(0)]], uint2 p [[thread_position_in_grid]]) { t.write(t.read(p) + 1, p); }\n"
    "kernel void many(array<texture2d<float>, 3> t [[texture(0)]], device float *a [[buffer(0)]]) { a[0] = t[1].read(uint2(0)).x; }\n"
    "struct inner { device float *p; };\nstruct outer { int n; inner in; };\n"
    "kernel void pointers(constant outer &o [[buffer(0)]], uint i [[thread_position_in_grid]]) { o.in.p[i] = 1; }\n"
    "kernel void slow(device float *a [[buffer(0)]], uint i [[thread_position_in_grid]]) { float x = a[i]; for (int j = 0; j < 200000; j++) x = sin(x) + 1; a[i] = x; }\n"
    "kernel void sampled(texture2d<float> t [[texture(0)]], sampler s [[sampler(0)]], device float *a [[buffer(0)]]) { a[0] = t.sample(s, float2(0)).x; }\n"
    "vertex float4 v() { return 0; }\n";

static int64_t kernel(int64_t lib, const char *name) { n_(lib); s_(name); return go(OP_KERNEL).value; }

static void *elsewhere(void *p) {
    answer a;
    n_(*(int64_t *)p); n_(0); n_(4);
    a = go(OP_READ);
    check(a.error == E_BAD_HANDLE, "another thread's handle");
    n_(1 << 20); a = go(OP_NEW_BUFFER);
    check(a.error == 0 && a.value > 0, "another thread's own buffer");
    return 0;
}

int main(int argc, char **argv) {
    float x[5] = { 1, 2, 3, 4, 5 }, y[5] = { 10, 20, 30, 40, 50 }, m[6] = { 1, 2, 3, 4, 5, 6 }, *many;
    int64_t a, b, c, lib, k, tex, big, r1;
    answer r;
    pthread_t thread;
    int i, j, mps;
    FILE *f;

    if (argc > 1) seed = (uint32_t)atoi(argv[1]);
    r = go(OP_DEVICE); is(r, 0, "device"); printf("device: %s\n", r.info); mps = S->mps == 1;
    a = floats(x, 5); b = floats(y, 5);
    n_(20); c = go(OP_NEW_BUFFER).value;
    check(a > 0 && b > 0 && c > 0 && at(c, 4) == 0, "new buffers");
    n_(0); is(go(OP_NEW_BUFFER), E_OUT_OF_RANGE, "a buffer of nothing");
    n_(INT64_C(900000000000000000)); is(go(OP_NEW_BUFFER), E_OUT_OF_RANGE, "a buffer of everything");
    n_(a); n_(18); n_(4); is(go(OP_READ), E_OUT_OF_RANGE, "read past the end");
    n_(a); n_(INT64_C(900000000000000000)); n_(INT64_C(900000000000000000)); is(go(OP_READ), E_OUT_OF_RANGE, "read far past the end");
    n_(a); n_(-4); n_(4); is(go(OP_READ), E_OUT_OF_RANGE, "read before the start");
    n_(a); n_(20); n_(0); is(go(OP_READ), 0, "read nothing at the end");
    n_(a); n_(19); y_("ab", 2); is(go(OP_WRITE), E_OUT_OF_RANGE, "write past the end");

    /* built-in commands */
    s_("b"); s_("add"); n_(5); n_(a); n_(b); n_(c); end_command();
    s_("s"); s_("mul"); n_(5); n_(0x40000000); n_(c); n_(c); end_command();
    s_("u"); s_("neg"); n_(5); n_(c); n_(c); end_command();
    is(run(OP_RUN), 0, "three commands"); check(at(c, 4) == -110, "in order");
    s_("a"); n_(5); n_(0x40000000); n_(a); n_(b); n_(c); end_command(); is(run(OP_RUN), 0, "axpy"); check(at(c, 1) == 24, "axpy value");
    s_("p"); n_(5); n_(a); n_(b); n_(c); end_command(); is(run(OP_RUN), 0, "dot"); check(at(c, 0) == 550, "dot value");
    s_("b"); s_("add"); n_(6); n_(a); n_(b); n_(c); end_command(); is(run(OP_RUN), E_OUT_OF_RANGE, "six elements of five");
    s_("b"); s_("frob"); n_(5); n_(a); n_(b); n_(c); end_command(); is(run(OP_RUN), E_NOT_FOUND, "no such operation");
    s_("f"); n_(c); n_(0); n_(5); n_(0); end_command(); s_("z"); end_command();
    r = run(OP_RUN); is(r, E_BAD_REQUEST, "a bad second command"); check(strcmp(r.info, "1:2") == 0 && at(c, 0) == 550, "nothing was run");
    s_("f"); n_(c); n_(1); n_(2); n_(0x3f800000); end_command(); is(run(OP_RUN), 0, "fill"); check(at(c, 1) == 1 && at(c, 2) == 1 && at(c, 0) == 550, "fill value");
    s_("f"); n_(c); n_(4); n_(2); n_(0); end_command(); is(run(OP_RUN), E_OUT_OF_RANGE, "fill past the end");
    s_("c"); n_(a); n_(4); n_(c); n_(0); n_(16); end_command(); is(run(OP_RUN), 0, "copy"); check(at(c, 0) == 2 && at(c, 3) == 5, "copy value");
    s_("c"); n_(c); n_(0); n_(c); n_(4); n_(8); end_command(); is(run(OP_RUN), E_BAD_REQUEST, "copy over itself");
    s_("c"); n_(a); n_(2); n_(c); n_(0); n_(4); end_command(); is(run(OP_RUN), E_BAD_REQUEST, "copy from between words");
    is(run(OP_RUN), 0, "no commands");

    /* every ready-made operation */
    { static const float u[] = { -2.5f, 0.5f, 3.5f }, v[] = { 2, 0.5f, -1 };
      static const char *un[] = { "neg", "abs", "sqrt", "exp", "log", "sin", "cos", "tanh", "square", "reciprocal", "floor", "ceil", "round", "sign", "relu", "sigmoid" };
      static const char *bn[] = { "add", "sub", "mul", "div", "min", "max", "pow", "rsub", "rdiv" };
      int64_t hu = floats(u, 3), hv = floats(v, 3);
      for (i = 0; i < 16; i++) {
          s_("u"); s_(un[i]); n_(3); n_(hu); n_(c); end_command(); is(run(OP_RUN), 0, un[i]);
          for (j = 0; j < 3; j++) {
              float q = u[j], w[16] = { -q, fabsf(q), sqrtf(q), expf(q), logf(q), sinf(q), cosf(q), tanhf(q), q * q, 1 / q, floorf(q), ceilf(q), rintf(q), (float)((q > 0) - (q < 0)), q > 0 ? q : 0, 1 / (1 + expf(-q)) };
              check(isnan(w[i]) ? isnan(at(c, j)) : near(at(c, j), w[i]), un[i]);
          }
      }
      for (i = 0; i < 9; i++) for (j = 0; j < 3; j++) {
          float q = u[j], z = v[j], w[9] = { q + z, q - z, q * z, q / z, fminf(q, z), fmaxf(q, z), powf(q, z), z - q, z / q }, got;
          uint32_t bits;
          memcpy(&bits, &z, 4);
          s_("s"); s_(bn[i]); n_(3); n_(bits); n_(hu); n_(c); end_command(); is(run(OP_RUN), 0, bn[i]); got = at(c, j);
          check(isnan(w[i]) ? isnan(got) : near(got, w[i]), bn[i]);
          s_("b"); s_(bn[i]); n_(3); n_(hu); n_(hv); n_(c); end_command(); is(run(OP_RUN), i < 7 ? 0 : E_NOT_FOUND, bn[i]); got = at(c, j);
          if (i < 7) check(isnan(w[i]) ? isnan(got) : near(got, w[i]), bn[i]);
      } }
    { float n[3] = { 2, NAN, 1 }; int64_t h = floats(n, 3);
      s_("r"); s_("min"); n_(3); n_(h); n_(c); end_command(); run(OP_RUN); check(at(c, 0) == 1, "min passes over NaN");
      s_("r"); s_("max"); n_(3); n_(h); n_(c); end_command(); run(OP_RUN); check(at(c, 0) == 2, "max passes over NaN");
      s_("r"); s_("sum"); n_(3); n_(h); n_(c); end_command(); run(OP_RUN); check(isnan(at(c, 0)), "sum does not");
      s_("r"); s_("product"); n_(5); n_(a); n_(c); end_command(); run(OP_RUN); check(at(c, 0) == 120, "product"); }

    /* reductions, over sizes around the chunk's */
    many = (float *)malloc(3000000 * 4);
    for (i = 0; i < 3000000; i++) many[i] = (float)(i % 7) - 3;
    many[2999999] = 99; many[1234567] = -99;
    big = floats(many, 3000000);
    for (j = 0; j < 6; j++) {
        static const int sizes[] = { 0, 1, 1024, 1025, 1048577, 3000000 };
        double sum = 0; float hi = -INFINITY, lo = INFINITY;
        for (i = 0; i < sizes[j]; i++) { sum += many[i]; hi = fmaxf(hi, many[i]); lo = fminf(lo, many[i]); }
        s_("r"); s_("sum"); n_(sizes[j]); n_(big); n_(c); end_command(); is(run(OP_RUN), 0, "sum"); check(near(at(c, 0), (float)sum), "sum value");
        s_("r"); s_("max"); n_(sizes[j]); n_(big); n_(c); end_command(); is(run(OP_RUN), 0, "max"); check(at(c, 0) == hi, "max value");
        s_("r"); s_("min"); n_(sizes[j]); n_(big); n_(c); end_command(); is(run(OP_RUN), 0, "min"); check(at(c, 0) == lo, "min value");
    }
    free(many);

    /* matrices */
    { int64_t ma = floats(m, 6), mb = floats(m, 6), mc;
      n_(16); mc = go(OP_NEW_BUFFER).value;
      s_("m"); n_(2); n_(3); n_(2); n_(ma); n_(mb); n_(mc); end_command(); r = run(OP_RUN);
      if (mps) { is(r, 0, "matmul"); check(at(mc, 0) == 22 && at(mc, 1) == 28 && at(mc, 2) == 49 && at(mc, 3) == 64, "matmul value"); }
      else is(r, E_UNSUPPORTED, "matmul without MPS");
      s_("m"); n_(2); n_(3); n_(2); n_(ma); n_(mb); n_(ma); end_command(); is(run(OP_RUN), E_BAD_REQUEST, "matmul over its left matrix");
      s_("m"); n_(0); n_(3); n_(2); n_(ma); n_(mb); n_(mc); end_command(); is(run(OP_RUN), E_OUT_OF_RANGE, "matmul of nothing");
      s_("m"); n_(4294967295); n_(4294967295); n_(4294967295); n_(ma); n_(mb); n_(mc); end_command(); is(run(OP_RUN), E_OUT_OF_RANGE, "matmul of too much");
      s_("t"); n_(2); n_(3); n_(ma); n_(mb); end_command(); is(run(OP_RUN), 0, "transpose"); check(at(mb, 1) == 4 && at(mb, 2) == 2 && at(mb, 5) == 6, "transpose value"); }

    /* Products and transposes of many shapes, against the CPU. */
    for (i = 0; i < (mps ? 60 : 0); i++) {
        int rows = 1 + (int)dice(i < 50 ? 40 : 400), in = 1 + (int)dice(i < 50 ? 40 : 400), columns = 1 + (int)dice(i < 50 ? 40 : 200), p, q, bad = 0;
        float *l = (float *)malloc((size_t)(rows * in) * 4), *h = (float *)malloc((size_t)(in * columns) * 4), *got;
        int64_t hl, hh, hp, ht;
        for (j = 0; j < rows * in; j++) l[j] = (float)dice(2001) / 1000 - 1;
        for (j = 0; j < in * columns; j++) h[j] = (float)dice(2001) / 1000 - 1;
        hl = floats(l, (size_t)(rows * in)); hh = floats(h, (size_t)(in * columns));
        n_(rows * columns * 4); hp = go(OP_NEW_BUFFER).value; n_(rows * in * 4); ht = go(OP_NEW_BUFFER).value;
        s_("m"); n_(rows); n_(in); n_(columns); n_(hl); n_(hh); n_(hp); end_command();
        s_("t"); n_(rows); n_(in); n_(hl); n_(ht); end_command(); is(run(OP_RUN), 0, "product and transpose");
        got = (float *)malloc((size_t)(rows * (in > columns ? in : columns)) * 4);
        n_(hp); n_(0); n_(rows * columns * 4); r = go(OP_READ); memcpy(got, r.data, r.len);
        for (p = 0; p < rows; p++) for (q = 0; q < columns; q++) {
            double sum = 0;
            for (j = 0; j < in; j++) sum += (double)l[p * in + j] * h[j * columns + q];
            bad += fabs(sum - got[p * columns + q]) > 1e-3;
        }
        n_(ht); n_(0); n_(rows * in * 4); r = go(OP_READ); memcpy(got, r.data, r.len);
        for (p = 0; p < rows; p++) for (q = 0; q < in; q++) bad += got[q * rows + p] != l[p * in + q];
        check(bad == 0, "a product or transpose is not the CPU's");
        n_(hl); n_(hh); n_(hp); n_(ht); go(OP_FREE);
        free(l); free(h); free(got);
    }

    /* libraries and kernels */
    s_("kernel void ("); n_(0); r = go(OP_COMPILE); is(r, E_COMPILE, "bad source"); check(strstr(r.text, "error:") != 0, "the compiler's words");
    y_("\xff\xfe", 2); n_(0); is(go(OP_COMPILE), E_BAD_REQUEST, "source that is not text");
    s_(SRC); n_(1); r = go(OP_COMPILE); is(r, 0, "compile"); lib = r.value;
    n_(lib); r = go(OP_FUNCTIONS); check(r.value == 12, "functions");
    n_(lib); s_("nope"); is(go(OP_KERNEL), E_NOT_FOUND, "no such kernel");
    n_(lib); s_("v"); is(go(OP_KERNEL), E_BAD_REQUEST, "a vertex function");
    n_(lib); s_("special"); is(go(OP_KERNEL), E_BAD_REQUEST, "a constant left out");
    n_(lib); s_("sampled"); is(go(OP_KERNEL), E_UNSUPPORTED, "a kernel with a sampler");
    n_(lib); s_("pointers"); is(go(OP_KERNEL), E_UNSUPPORTED, "a buffer of pointers");
    n_(lib); s_("special"); s_("f"); n_(3); n_(0x40e00000); r = go(OP_KERNEL); is(r, 0, "a constant");
    s_("d"); n_(r.value); n_(5); n_(1); n_(1); n_(0); n_(0); n_(0); s_("b"); n_(0); n_(c); n_(0); end_command(); is(run(OP_RUN), 0, "special"); check(at(c, 4) == 7, "special value");
    n_(lib); s_("special"); s_("b"); n_(3); n_(1); r = go(OP_KERNEL); check(r.error == E_COMPILE, "a constant of the wrong type");
    k = kernel(lib, "scale");
#define D(k, x, y, z, g) s_("d"); n_(k); n_(x); n_(y); n_(z); n_(g); n_((g) ? 1 : 0); n_((g) ? 1 : 0)
    D(k, 5, 1, 1, 0); s_("b"); n_(0); n_(a); n_(0); s_("v"); n_(1); y_("\0\0\0\x40", 4); end_command(); is(run(OP_RUN), 0, "scale"); check(at(a, 4) == 10, "scale value");
    D(k, 5, 1, 1, 0); s_("b"); n_(0); n_(a); n_(0); end_command(); r = run(OP_RUN); is(r, E_BAD_REQUEST, "a binding left out"); check(strstr(r.text, "\"k\"") != 0, "which one");
    D(k, 5, 1, 1, 0); s_("b"); n_(0); n_(a); n_(20); s_("v"); n_(1); y_("\0\0\0\x40", 4); end_command(); is(run(OP_RUN), E_OUT_OF_RANGE, "an offset past the end");
    D(k, 5, 1, 1, 0); s_("b"); n_(0); n_(a); n_(2); s_("v"); n_(1); y_("\0\0\0\x40", 4); end_command(); is(run(OP_RUN), E_BAD_REQUEST, "an offset between words");
    D(k, 5, 1, 1, 0); s_("b"); n_(0); n_(a); n_(0); s_("v"); n_(1); y_("ab", 2); end_command(); is(run(OP_RUN), E_OUT_OF_RANGE, "too few bytes in place");
    D(k, 5, 1, 1, 0); s_("v"); n_(0); y_("\0\0\0\x40", 4); s_("v"); n_(1); y_("\0\0\0\x40", 4); end_command(); is(run(OP_RUN), E_BAD_REQUEST, "bytes in place that the kernel writes");
    D(kernel(lib, "wants"), 1, 1, 1, 0); s_("b"); n_(2); n_(big); n_(8); end_command(); is(run(OP_RUN), E_BAD_REQUEST, "an offset the type does not allow");
    D(k, 5, 1, 1, 0); s_("b"); n_(31); n_(a); n_(0); end_command(); is(run(OP_RUN), E_OUT_OF_RANGE, "an index past the end");
    D(k, 5, 1, 1, 1048576); s_("b"); n_(0); n_(a); n_(0); s_("v"); n_(1); y_("\0\0\0\x40", 4); end_command(); is(run(OP_RUN), E_OUT_OF_RANGE, "too large a threadgroup");
    D(k, 0, 1, 1, 0); s_("b"); n_(0); n_(a); n_(0); s_("v"); n_(1); y_("\0\0\0\x40", 4); end_command(); is(run(OP_RUN), 0, "an empty grid");
    { int64_t l = kernel(lib, "local");
      D(l, 5, 1, 1, 4); s_("b"); n_(0); n_(a); n_(0); s_("m"); n_(0); n_(18); end_command(); is(run(OP_RUN), 0, "threadgroup memory"); check(at(a, 4) == 4, "threadgroup memory value");
      D(l, 5, 1, 1, 4); s_("b"); n_(0); n_(a); n_(0); end_command(); is(run(OP_RUN), E_BAD_REQUEST, "threadgroup memory left out");
      D(l, 5, 1, 1, 4); s_("b"); n_(0); n_(a); n_(0); s_("m"); n_(0); n_(1 << 30); end_command(); is(run(OP_RUN), E_OUT_OF_RANGE, "too much threadgroup memory"); }
    { int64_t w = kernel(lib, "wants"); D(w, 1, 1, 1, 0); s_("b"); n_(2); n_(a); n_(0); end_command(); is(run(OP_RUN), E_OUT_OF_RANGE, "a buffer smaller than its type"); }

    /* textures */
    s_("rgba32float"); n_(3); n_(2); n_(1); r = go(OP_NEW_TEXTURE); is(r, 0, "texture"); tex = r.value;
    { int64_t p = kernel(lib, "paint"); D(p, 3, 2, 1, 0); s_("t"); n_(0); n_(tex); end_command(); is(run(OP_RUN), 0, "paint");
      n_(tex); r = go(OP_READ_TEXTURE); check(r.len == 96 && ((float *)(void *)memcpy(malloc(96), r.data, 96))[20] == 2, "paint value");
      D(p, 3, 2, 1, 0); end_command(); is(run(OP_RUN), E_BAD_REQUEST, "a texture left out");
      D(p, 3, 2, 1, 0); s_("t"); n_(0); n_(a); end_command(); is(run(OP_RUN), E_BAD_HANDLE, "a buffer for a texture"); }
    n_(tex); y_("abc", 3); is(go(OP_WRITE_TEXTURE), E_OUT_OF_RANGE, "too few bytes for a texture");
    s_("r8unorm"); n_(3); n_(2); n_(2); r = go(OP_NEW_TEXTURE); is(r, 0, "3D texture"); tex = r.value;
    n_(tex); y_("abcdefghijkl", 12); is(go(OP_WRITE_TEXTURE), 0, "write a 3D texture");
    n_(tex); r = go(OP_READ_TEXTURE); check(r.len == 12 && memcmp(r.data, "abcdefghijkl", 12) == 0, "read a 3D texture");
    s_("r8unorm"); n_(16385); n_(2); n_(1); is(go(OP_NEW_TEXTURE), E_OUT_OF_RANGE, "too wide a texture");
    s_("jpeg"); n_(1); n_(1); n_(1); is(go(OP_NEW_TEXTURE), E_UNSUPPORTED, "no such format");
    { static const char *formats[] = { "r8unorm", "rgba8unorm", "bgra8unorm", "r32uint", "r32sint", "r32float", "rgba16float", "rgba32float" };
      for (i = 0; i < 8; i++) { s_(formats[i]); n_(5); n_(3); n_(1); r = go(OP_NEW_TEXTURE); is(r, 0, formats[i]); n_(r.value); is(go(OP_READ_TEXTURE), 0, formats[i]); } }

    /* submissions: reading a buffer waits for what writes it, and only for that */
    { int64_t v = kernel(lib, "volume"), o = kernel(lib, "both"), u, g;
      n_(lib); s_("many"); is(go(OP_KERNEL), E_UNSUPPORTED, "an array of textures");
      D(v, 1, 1, 1, 0); s_("t"); n_(0); n_(tex); s_("b"); n_(0); n_(c); n_(0); end_command(); is(run(OP_RUN), E_BAD_REQUEST, "a texture of floats for one of uints");
      s_("r32uint"); n_(2); n_(2); n_(1); u = go(OP_NEW_TEXTURE).value;
      D(v, 1, 1, 1, 0); s_("t"); n_(0); n_(u); s_("b"); n_(0); n_(c); n_(0); end_command(); is(run(OP_RUN), E_BAD_REQUEST, "a 2D texture for a 3D one");
      for (i = 0; i < 4; i++) { static const char *f4[] = { "r8unorm", "rgba8unorm", "r32float", "rgba16float" };
        s_(f4[i]); n_(2); n_(2); n_(1); g = go(OP_NEW_TEXTURE).value; D(o, 2, 2, 1, 0); s_("t"); n_(0); n_(g); end_command(); is(run(OP_RUN), 0, f4[i]); }
      s_("bgra8unorm"); n_(2); n_(2); n_(1); g = go(OP_NEW_TEXTURE).value; D(o, 2, 2, 1, 0); s_("t"); n_(0); n_(g); end_command(); is(run(OP_RUN), E_UNSUPPORTED, "bgra8unorm read and written"); }

    k = kernel(lib, "slow");
    { int64_t s1 = floats(x, 5), s2 = floats(x, 5);
      D(k, 5, 1, 1, 0); s_("b"); n_(0); n_(s1); n_(0); end_command(); r = run(OP_SUBMIT); is(r, 0, "submit"); r1 = r.value;
      check(S->flight_count == 1, "under way");
      check(at(s2, 0) == 1 && at(s1, 0) != 1 && S->flight_count == 0, "read waits");
      n_(r1); r = go(OP_WAIT); is(r, 0, "wait"); check(r.value > 0, "time");
      n_(r1); is(go(OP_WAIT), E_BAD_HANDLE, "wait twice");
      D(k, 5, 1, 1, 0); s_("b"); n_(0); n_(s1); n_(0); end_command(); r1 = run(OP_SUBMIT).value;
      n_(s1); n_(r1); r = go(OP_FREE); check(r.error == 0 && r.value == 2, "free what is in use");
      n_(s1); n_(0); n_(4); is(go(OP_READ), E_BAD_HANDLE, "read what is freed"); }

    { int64_t s1 = floats(x, 5), runs[20]; float want = x[4];  /* each needs what the one before wrote */
      for (i = 0; i < 20; i++) { s_("s"); s_(i % 2 ? "add" : "mul"); n_(5); n_(i % 2 ? 0x3f800000 : 0x40000000); n_(s1); n_(s1); end_command(); runs[i] = run(OP_SUBMIT).value; want = i % 2 ? want + 1 : want * 2; }
      check(at(s1, 4) == want, "submissions in order");
      for (i = 0; i < 20; i++) { n_(runs[i]); is(go(OP_WAIT), 0, "wait for each"); } }

    /* files */
    n_(b); n_(4); n_(12); s_("out.bin"); is(go(OP_SAVE_FILE), 0, "save");
    s_("out.bin"); n_(4); n_(-1); r = go(OP_LOAD_FILE); is(r, 0, "load"); check(strcmp(r.info, "1:8") == 0 && at(r.value, 1) == 40, "load value");
    s_("out.bin"); n_(4); n_(9); is(go(OP_LOAD_FILE), E_OUT_OF_RANGE, "load past the end");
    s_("out.bin"); n_(40); n_(-1); is(go(OP_LOAD_FILE), E_OUT_OF_RANGE, "load from past the end");
    s_("none"); n_(0); n_(-1); is(go(OP_LOAD_FILE), E_IO, "load nothing");
    s_("."); n_(0); n_(-1); is(go(OP_LOAD_FILE), E_IO, "load a folder");
    y_("a\0b", 3); n_(0); n_(-1); is(go(OP_LOAD_FILE), E_BAD_REQUEST, "a path with a NUL");
    n_(b); n_(0); n_(4); s_("none/x"); is(go(OP_SAVE_FILE), E_IO, "save nowhere");
    f = fopen("bad.metallib", "w"); fputs("no", f); fclose(f);
    s_("bad.metallib"); is(go(OP_LOAD_LIBRARY), E_COMPILE, "not a library");
    s_("none.metallib"); is(go(OP_LOAD_LIBRARY), E_IO, "no library");
    if (access("good.metallib", R_OK) == 0) { s_("good.metallib"); r = go(OP_LOAD_LIBRARY); is(r, 0, "a library"); check(kernel(r.value, "scale") > 0, "its kernel"); }
    else printf("note: no Metal compiler here, so loading a good library was not tested\n");

    /* threads */
    pthread_create(&thread, 0, elsewhere, &a);
    pthread_join(thread, 0);

    /* Damaged requests. No op that names a file, and no free, which would leave little to hit. */
    { static const int ops[] = { OP_NEW_BUFFER, OP_BUFFER_OF, OP_WRITE, OP_READ, OP_FUNCTIONS, OP_NEW_TEXTURE, OP_WRITE_TEXTURE, OP_READ_TEXTURE, OP_RUN, OP_RUN, OP_RUN, OP_RUN, OP_RUN, OP_RUN, OP_SUBMIT, OP_WAIT, 99, 0, -1 };
      int64_t ks[4] = { kernel(lib, "scale"), kernel(lib, "local"), kernel(lib, "paint"), kernel(lib, "wants") };
      int64_t hs[8] = { a, b, c, big, tex, lib, 0, 12345 }, ns[10] = { 0, 1, 4, 5, 8, 20, -1, 4096, 4294967295, 4294967296 };
      static const char *kinds = "dcfubsarptmdddd", *names[] = { "add", "sum", "mul", "exp", "min", "", "pow" };
      int good = 0, tried = 0;
      for (i = 0; i < 40000; i++) {
          int op = ops[dice(sizeof ops / sizeof ops[0])];
#define N n_(ns[dice(dice(3) ? 6 : 10)])
#define H n_(dice(40) ? hs[dice(dice(12) ? 4 : 8)] : ns[dice(10)])
          if (op == OP_RUN || op == OP_SUBMIT) {
              int count = 1 + (int)dice(3);
              while (count--) {
                  char kind[2] = { kinds[dice(15)], 0 };
                  s_(kind);
                  if (kind[0] == 'd') {
                      int which = (int)dice(4);
                      /* Metal's validation ends the process at a 2D grid for a kernel with a 1D position, which
                         the wrapper cannot see, and which does no harm: tried only without the validation. */
                      n_(ks[which]); n_(dice(6)); n_(which == 2 || !getenv("MTL_DEBUG_LAYER") ? 1 + dice(2) : 1); n_(1);
                      if (dice(3)) { n_(0); n_(0); n_(0); } else { N; n_(1); n_(1); }
                      for (j = (int)dice(5); j > 0; j--) switch (dice(4)) {
                          case 0: s_("b"); n_(dice(3)); H; N; break;
                          case 1: s_("v"); n_(dice(3)); y_("abcdefgh", dice(9)); break;
                          case 2: s_("t"); n_(dice(2)); n_(tex); break;
                          default: s_("m"); n_(dice(2)); N; break;
                      }
                  } else if (kind[0] == 'c') { H; N; H; N; N; }
                  else if (kind[0] == 'f') { H; N; N; N; }
                  else if (kind[0] == 'm') { n_(dice(4)); n_(dice(4)); n_(dice(4)); H; H; H; }
                  else if (kind[0] == 't') { n_(dice(4)); n_(dice(4)); H; H; }
                  else if (kind[0] == 'a') { n_(dice(7)); N; H; H; H; }
                  else if (kind[0] == 'p') { n_(dice(7)); H; H; H; }
                  else { s_(names[dice(7)]); n_(dice(7)); if (kind[0] == 's') N; H; H; if (kind[0] == 'b') H; }
                  if (dice(20) == 0 && rq.len) rq.at[dice((uint32_t)rq.len)] = (char)dice(256);
                  end_command();
              }
              { buffer t = rq; rq = whole; whole = t; clear(&whole); }
          } else if (op == OP_NEW_TEXTURE) { s_("r32float"); N; N; n_(dice(3)); }
          else if (op == OP_NEW_BUFFER) { n_(dice(5000)); }
          else if (op == OP_BUFFER_OF) { y_("0123456789", dice(11)); }
          else if (op == OP_WRITE) { H; N; y_("0123456789", dice(11)); }
          else { H; N; N; if (dice(2)) clear(&rq); if (dice(2)) H; }
          if (dice(16) == 0 && rq.len) rq.at[dice((uint32_t)rq.len)] = (char)dice(256);
          if (dice(16) == 0 && rq.len) rq.len = dice((uint32_t)rq.len);
          r = go(op);
          check(r.error >= 0 && r.error <= E_UNSUPPORTED, "a damaged request is answered");
          tried += op == OP_RUN || op == OP_SUBMIT;
          good += (op == OP_RUN || op == OP_SUBMIT) && r.error == 0;
          if ((op == OP_NEW_BUFFER || op == OP_NEW_TEXTURE || op == OP_BUFFER_OF || op == OP_SUBMIT) && r.error == 0) { n_(r.value); go(OP_FREE); }
      }
      printf("damaged requests: %d of %d runs were still valid\n", good, tried); }

    printf("%d checks, %d failed\n", checks, failures);
    return failures != 0;
}
