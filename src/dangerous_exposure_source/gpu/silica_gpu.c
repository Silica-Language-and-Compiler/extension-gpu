/*
   Copyright 2026 extension-gpu contributors

   Licensed under the Apache License, Version 2.0 (the "License");
   you may not use this file except in compliance with the License.
   You may obtain a copy of the License at

       http://www.apache.org/licenses/LICENSE-2.0

   Unless required by applicable law or agreed to in writing, software
   distributed under the License is distributed on an "AS IS" BASIS,
   WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
   See the License for the specific language governing permissions and
   limitations under the License.
*/

/* The C wrapper of extension-gpu: Metal compute, behind one function.

     silica_gpu_op(op, id, args, args_len) -> { tag, text_ptr, text_len, error_code }

   args is a run of fields, each <decimal length>:<bytes>; SPEC.md §3 says which an operation
   takes. The reply is a malloc'd span, which the runtime copies, zeroes and frees: six fields
   (id, op, error, value, error_text, info), then bytes that only :read and :read_texture give.

   Metal ends the process when it is called wrongly (an offset past the end of a buffer, an empty
   threadgroup, a binding left out), and C cannot catch that. So everything is checked here before
   Metal sees it, and a request that fails a check has done nothing.

   It is C, not Objective-C, because the silica CLI builds a wrapper from <name>.c. Metal is
   reached through the Objective-C runtime (SEND below), with no ARC: what a new... method
   returns is owned here and released here, and everything else belongs to the autorelease pool
   that silica_gpu_op opens for each call.

   Every FFI worker runs on a thread of its own, and its state belongs to that thread: a handle
   means nothing to another worker, and all of it is released when the thread ends. */

#ifndef __APPLE__
#error "extension-gpu needs Metal, so it builds for macos-applesilicon only"
#endif

#include <dlfcn.h>
#include <errno.h>
#include <fcntl.h>
#include <pthread.h>
#include <stdarg.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>
#include <objc/message.h>
#include <objc/runtime.h>

/* Asks the linker for Metal and the Objective-C runtime from inside this object file: a sidecar
   has no way to name a framework. */
__asm__(".linker_option \"-framework\", \"Metal\"\n"
        ".linker_option \"-lobjc\"\n");

extern id MTLCreateSystemDefaultDevice(void);
extern void *objc_autoreleasePoolPush(void);
extern void objc_autoreleasePoolPop(void *pool);
extern id objc_retain(id object);
extern void objc_release(id object);

/* SEND(result type, argument types...)(receiver, SEL_("name:"), arguments...) */
#define SEND(result, ...) ((result (*)(id, SEL, ##__VA_ARGS__))objc_msgSend)
#define SEL_(name) sel_registerName(name)
#define CLASS(name) ((id)objc_getClass(name))

typedef struct { uint64_t x, y, z; } triple;          /* MTLSize, MTLOrigin */
typedef struct { triple origin, size; } region;       /* MTLRegion */
typedef struct { uint64_t location, length; } range;  /* NSRange */

typedef struct silica_gpu_bytes {
    int64_t tag;
    const uint8_t *text_ptr;
    uint64_t text_len;
    int64_t error_code;
} silica_gpu_bytes;

enum {
    OP_DEVICE = 1, OP_NEW_BUFFER, OP_BUFFER_OF, OP_WRITE, OP_READ, OP_LOAD_FILE, OP_SAVE_FILE,
    OP_COMPILE, OP_LOAD_LIBRARY, OP_FUNCTIONS, OP_KERNEL, OP_NEW_TEXTURE, OP_WRITE_TEXTURE,
    OP_READ_TEXTURE, OP_RUN, OP_SUBMIT, OP_WAIT, OP_FREE, OP_WAIT_FOR, OP_RUN_FOR, OP_NEW_SAMPLER,
    OP_NEW_TEXTURE_OF, OP_WRITE_TEXTURE_LEVEL, OP_READ_TEXTURE_LEVEL
};

enum {
    E_NONE = 0, E_NO_DEVICE, E_BAD_REQUEST, E_BAD_HANDLE, E_OUT_OF_RANGE, E_OUT_OF_MEMORY,
    E_COMPILE, E_NOT_FOUND, E_GPU, E_IO, E_UNSUPPORTED, E_TIMEOUT
};

enum { K_NONE = 0, K_BUFFER, K_TEXTURE, K_LIBRARY, K_KERNEL, K_RUN, K_SAMPLER };

/* MTLTextureType */
enum { T_2D = 2, T_2D_ARRAY = 3, T_3D = 7 };

enum { MAX_BUFFERS = 31, MAX_TEXTURES = 128, MAX_SAMPLERS = 16, MAX_INLINE = 4096, REDUCE_CHUNK = 1024, GROUP = 256 };

typedef struct buffer { char *at; size_t len, cap; int failed; } buffer;
typedef struct span { const char *at; size_t len; } span;

/* Something a kernel uses: a buffer (0), threadgroup memory (1), texture (2) or sampler (3) at an
   index; an array of textures or samplers takes count indexes from there. */
typedef struct need {
    int type;
    uint64_t index, count;
    uint64_t size, align;   /* buffer */
    uint64_t shape;         /* texture: T_2D, T_2D_ARRAY or T_3D */
    int numbers;            /* texture: what its pixels are read as ('f', 'i', 'u') */
    int access;             /* 0 read, 1 read and write, 2 write */
    char name[48];
} need;

typedef struct slot {
    int64_t handle;
    int kind;
    id object;
    uint64_t size;          /* buffer: bytes. texture: bytes of the whole image */
    uint64_t used;          /* the last submission that used it */
    uint64_t w, h, d, row;  /* texture: d is the depth of a 3D one, or the layers of an array */
    uint64_t type, levels;  /* texture: T_2D, T_2D_ARRAY or T_3D, and its mip levels */
    uint64_t format, bytes; /* texture: MTLPixelFormat, and the bytes of a pixel */
    int numbers, both;      /* texture: 'f', 'i' or 'u', and whether a kernel may read and write it at once */
    need *needs;            /* kernel */
    size_t need_count;
    uint64_t seq;           /* run */
} slot;

typedef struct flight { id commands; uint64_t seq; } flight;
typedef struct builtin { char name[32]; id pipeline; } builtin;
enum { MAX_BUILTINS = 256 };

typedef struct state {
    id device, queue, library;
    slot *slots;
    size_t slot_count;
    flight *flights;
    size_t flight_count, flight_room;
    uint64_t seq;
    builtin builtins[MAX_BUILTINS];
    size_t builtin_count;
    int mps;                /* 0 not looked for yet, 1 there, -1 not there */
    /* the operation under way */
    int error;
    int64_t value;
    buffer text, info, data;
} state;

static __thread state *S;
static pthread_key_t state_key;
static pthread_once_t state_once = PTHREAD_ONCE_INIT;

/* Handles are never used twice in a process, so a stale one is always noticed: the low 20 bits
   are the slot, the rest counts up. */
static _Atomic int64_t next_serial = 1;
enum { SLOT_BITS = 20 };

/* ---- bytes and fields ---- */

static void reserve(buffer *b, size_t n) {
    size_t cap = b->cap ? b->cap : 256;
    char *grown;
    if (b->failed || n <= b->cap - b->len) return;
    if (n > SIZE_MAX / 4 - b->len) { b->failed = 1; return; }
    while (cap < b->len + n) cap *= 2;
    grown = (char *)realloc(b->at, cap);
    if (grown == 0) { b->failed = 1; return; }
    b->at = grown;
    b->cap = cap;
}

static void put(buffer *b, const void *bytes, size_t n) {
    reserve(b, n);
    if (b->failed || n == 0) return;
    memcpy(b->at + b->len, bytes, n);
    b->len += n;
}

static void put_field(buffer *b, const void *bytes, size_t n) {
    char head[32];
    put(b, head, (size_t)snprintf(head, sizeof head, "%zu:", n));
    put(b, bytes, n);
}

static void put_int(buffer *b, int64_t v) {
    char text[32];
    put_field(b, text, (size_t)snprintf(text, sizeof text, "%lld", (long long)v));
}

static void clear(buffer *b) { b->len = 0; b->failed = 0; }

/* Records a failure; only the first of an operation counts. Returns 0, for "return fail(...)". */
__attribute__((format(printf, 2, 3)))
static int fail(int error, const char *format, ...) {
    char text[512];
    va_list list;
    if (S->error != E_NONE) return 0;
    S->error = error;
    va_start(list, format);
    vsnprintf(text, sizeof text, format, list);
    va_end(list);
    put(&S->text, text, strlen(text));
    return 0;
}

/* A failure with Metal's own words, however many. */
static int fail_with(int error, const char *what, id ns_error) {
    const char *words = 0;
    if (S->error != E_NONE) return 0;
    if (ns_error) {
        id text = SEND(id)(ns_error, SEL_("localizedDescription"));
        if (text) words = SEND(const char *)(text, SEL_("UTF8String"));
    }
    fail(error, "%s%s", what, words ? ": " : "");
    if (words) put(&S->text, words, strlen(words));
    return 0;
}

/* The next field of in, which moves past it. */
static int take(span *in, span *out) {
    size_t i = 0, n = 0;
    while (i < in->len && i < 18 && in->at[i] >= '0' && in->at[i] <= '9') n = n * 10 + (size_t)(in->at[i++] - '0');
    if (i == 0 || i >= in->len || in->at[i] != ':' || in->len - i - 1 < n)
        return fail(E_BAD_REQUEST, "malformed request");
    out->at = in->at + i + 1;
    out->len = n;
    in->at += i + 1 + n;
    in->len -= i + 1 + n;
    return 1;
}

static int take_int(span *in, int64_t *out) {
    span f;
    size_t i = 0;
    uint64_t v = 0;
    int negative;
    if (!take(in, &f)) return 0;
    negative = f.len > 0 && f.at[0] == '-';
    if (negative) i = 1;
    if (i == f.len || f.len - i > 18) return fail(E_BAD_REQUEST, "malformed number");
    for (; i < f.len; i++) {
        if (f.at[i] < '0' || f.at[i] > '9') return fail(E_BAD_REQUEST, "malformed number");
        v = v * 10 + (uint64_t)(f.at[i] - '0');
    }
    *out = negative ? -(int64_t)v : (int64_t)v;
    return 1;
}

/* A number that cannot be negative. */
static int take_count(span *in, const char *what, uint64_t *out) {
    int64_t v;
    if (!take_int(in, &v)) return 0;
    if (v < 0) return fail(E_OUT_OF_RANGE, "%s is negative (%lld)", what, (long long)v);
    *out = (uint64_t)v;
    return 1;
}

/* A number of elements or threads: Metal counts them with 32 bits. */
static int take_small(span *in, const char *what, uint64_t *out) {
    if (!take_count(in, what, out)) return 0;
    if (*out > UINT32_MAX) return fail(E_OUT_OF_RANGE, "%s is over 4294967295", what);
    return 1;
}

static int ends(span *in) {
    return in->len == 0 ? 1 : fail(E_BAD_REQUEST, "the request has more fields than its operation takes");
}

/* A field as a C string of its own; the caller frees it. */
static char *take_path(span *in) {
    span f;
    char *out;
    if (!take(in, &f)) return 0;
    if (f.len == 0 || memchr(f.at, 0, f.len)) { fail(E_BAD_REQUEST, "a path is empty or holds a NUL byte"); return 0; }
    out = (char *)malloc(f.len + 1);
    if (out == 0) { fail(E_OUT_OF_MEMORY, "out of memory"); return 0; }
    memcpy(out, f.at, f.len);
    out[f.len] = 0;
    return out;
}

/* An autoreleased NSString, or nil with the failure recorded. */
static id string(span s) {
    id made = SEND(id, const void *, uint64_t, uint64_t)(SEND(id)(CLASS("NSString"), SEL_("alloc")),
        SEL_("initWithBytes:length:encoding:"), s.at, s.len, 4 /* UTF-8 */);
    if (made == 0) { fail(E_BAD_REQUEST, "text that is not UTF-8"); return 0; }
    return SEND(id)(made, SEL_("autorelease"));
}

/* A new autoreleased object of the class. */
static id fresh(const char *class_name) {
    return SEND(id)(SEND(id)(SEND(id)(CLASS(class_name), SEL_("alloc")), SEL_("init")), SEL_("autorelease"));
}

static id c_string(const char *s) { return string((span){ s, strlen(s) }); }

/* ---- handles ---- */

static const char *kind_name(int kind) {
    static const char *names[] = { "nothing", "buffer", "texture", "library", "kernel", "run", "sampler" };
    return names[kind];
}

/* A free slot, made before whatever goes in it. */
static slot *new_slot(void) {
    size_t i, count;
    slot *grown;
    for (i = 0; i < S->slot_count; i++) if (S->slots[i].kind == K_NONE) return &S->slots[i];
    count = S->slot_count ? S->slot_count * 2 : 64;
    if (count > (size_t)1 << SLOT_BITS) { fail(E_OUT_OF_MEMORY, "over a million handles are in use"); return 0; }
    grown = (slot *)realloc(S->slots, count * sizeof *grown);
    if (grown == 0) { fail(E_OUT_OF_MEMORY, "out of memory"); return 0; }
    memset(grown + S->slot_count, 0, (count - S->slot_count) * sizeof *grown);
    i = S->slot_count;
    S->slots = grown;
    S->slot_count = count;
    return &grown[i];
}

/* Puts object, which the slot now owns, in s, and answers with its handle. */
static void fill_slot(slot *s, int kind, id object) {
    int64_t serial = atomic_fetch_add(&next_serial, 1);
    s->kind = kind;
    s->object = object;
    s->handle = serial << SLOT_BITS | (int64_t)(s - S->slots);
    S->value = s->handle;
}

static void free_slot(slot *s) {
    objc_release(s->object);
    free(s->needs);
    memset(s, 0, sizeof *s);
}

static slot *find(int64_t handle) {
    size_t i = (size_t)(handle & (((int64_t)1 << SLOT_BITS) - 1));
    if (handle <= 0 || i >= S->slot_count || S->slots[i].kind == K_NONE || S->slots[i].handle != handle) {
        fail(E_BAD_HANDLE, "no handle %lld: it was never given out, or has been freed", (long long)handle);
        return 0;
    }
    return &S->slots[i];
}

static slot *take_handle(span *in, int kind) {
    int64_t handle;
    slot *s;
    if (!take_int(in, &handle)) return 0;
    s = find(handle);
    if (s && s->kind != kind) {
        fail(E_BAD_HANDLE, "handle %lld is a %s, not a %s", (long long)handle, kind_name(s->kind), kind_name(kind));
        return 0;
    }
    return s;
}

static int in_range(const char *what, uint64_t offset, uint64_t length, uint64_t size) {
    if (offset <= size && length <= size - offset) return 1;
    return fail(E_OUT_OF_RANGE, "%s: bytes %llu to %llu of %llu", what, (unsigned long long)offset,
                (unsigned long long)offset + length, (unsigned long long)size);
}

/* ---- runs ---- */

static uint64_t now_ns(void) { return clock_gettime_nsec_np(CLOCK_UPTIME_RAW); }

/* Whether the commands are done within ms milliseconds; with ms below 0 it waits as long as they
   take. Metal cannot stop a run once started, so on time running out the run goes on. */
static int done_within(id commands, int64_t ms) {
    uint64_t end, pause = 20000;
    if (ms < 0) { SEND(void)(commands, SEL_("waitUntilCompleted")); return 1; }
    end = now_ns() + (uint64_t)ms * 1000000u;
    while (SEND(uint64_t)(commands, SEL_("status")) < 4 /* completed or error */) {
        uint64_t at = now_ns();
        struct timespec t;
        if (at >= end) return 0;
        if (pause > end - at) pause = end - at;
        t.tv_sec = (time_t)(pause / 1000000000u);
        t.tv_nsec = (long)(pause % 1000000000u);
        nanosleep(&t, 0);
        if (pause < 1000000) pause *= 2;
    }
    return 1;
}

static int run_ended(id commands) {
    SEND(void)(commands, SEL_("waitUntilCompleted"));
    if (SEND(uint64_t)(commands, SEL_("status")) == 4 /* completed */) return 1;
    return fail_with(E_GPU, "the GPU stopped the run", SEND(id)(commands, SEL_("error")));
}

/* Waits for every submission up to seq, so that the CPU may touch what they used. Whether they
   worked is for :wait to say. */
static void settle(uint64_t seq) {
    size_t i, kept = 0;
    for (i = 0; i < S->flight_count; i++) {
        flight f = S->flights[i];
        if (f.seq <= seq) {
            SEND(void)(f.commands, SEL_("waitUntilCompleted"));
            objc_release(f.commands);
        } else S->flights[kept++] = f;
    }
    S->flight_count = kept;
}

/* Lets go of the submissions that are over. */
static void sweep(void) {
    size_t i, kept = 0;
    for (i = 0; i < S->flight_count; i++) {
        if (SEND(uint64_t)(S->flights[i].commands, SEL_("status")) >= 4) objc_release(S->flights[i].commands);
        else S->flights[kept++] = S->flights[i];
    }
    S->flight_count = kept;
}

/* ---- the state of a thread ---- */

static void end_state(void *pointer) {
    void *pool = objc_autoreleasePoolPush();
    size_t i;
    S = (state *)pointer;
    settle(UINT64_MAX);
    for (i = 0; i < S->slot_count; i++) if (S->slots[i].kind != K_NONE) free_slot(&S->slots[i]);
    for (i = 0; i < S->builtin_count; i++) objc_release(S->builtins[i].pipeline);
    objc_release(S->library);
    objc_release(S->queue);
    objc_release(S->device);
    free(S->slots);
    free(S->flights);
    free(S->text.at);
    free(S->info.at);
    free(S->data.at);
    free(S);
    S = 0;
    objc_autoreleasePoolPop(pool);
}

static void make_key(void) { pthread_key_create(&state_key, end_state); }

static int begin(void) {
    if (S == 0) {
        pthread_once(&state_once, make_key);
        S = (state *)calloc(1, sizeof *S);
        if (S == 0) return 0;
        if (pthread_setspecific(state_key, S) != 0) { free(S); S = 0; return 0; }
    }
    S->error = E_NONE;
    S->value = 0;
    clear(&S->text);
    clear(&S->info);
    clear(&S->data);
    return 1;
}

static int have_device(void) {
    if (S->device == 0) S->device = MTLCreateSystemDefaultDevice();
    if (S->device == 0) return fail(E_NO_DEVICE, "this Mac offers no Metal device");
    if (S->queue == 0) S->queue = SEND(id)(S->device, SEL_("newCommandQueue"));
    if (S->queue == 0) return fail(E_NO_DEVICE, "the Metal device gives no command queue");
    return 1;
}

/* ---- the device ---- */

static int have_mps(void) {
    if (S->mps == 0) {
        void *mps = dlopen("/System/Library/Frameworks/MetalPerformanceShaders.framework/MetalPerformanceShaders", RTLD_LAZY);
        _Bool (*supports)(id) = mps ? (_Bool (*)(id))dlsym(mps, "MPSSupportsMTLDevice") : 0;
        S->mps = supports && supports(S->device) ? 1 : -1;
    }
    return S->mps == 1;
}

static int64_t apple_family(void) {
    int64_t n = 0, i;
    for (i = 1; i <= 20; i++) if (SEND(_Bool, int64_t)(S->device, SEL_("supportsFamily:"), 1000 + i)) n = i;
    return n;
}

static void do_device(void) {
    const char *name = SEND(const char *)(SEND(id)(S->device, SEL_("name")), SEL_("UTF8String"));
    triple most = SEND(triple)(S->device, SEL_("maxThreadsPerThreadgroup"));
    put_field(&S->info, name, strlen(name));
    put_int(&S->info, apple_family());
    put_int(&S->info, (int64_t)SEND(uint64_t)(S->device, SEL_("maxBufferLength")));
    put_int(&S->info, (int64_t)SEND(uint64_t)(S->device, SEL_("recommendedMaxWorkingSetSize")));
    put_int(&S->info, (int64_t)SEND(uint64_t)(S->device, SEL_("currentAllocatedSize")));
    put_int(&S->info, (int64_t)most.x);
    put_int(&S->info, (int64_t)SEND(uint64_t)(S->device, SEL_("maxThreadgroupMemoryLength")));
    put_int(&S->info, SEND(_Bool)(S->device, SEL_("hasUnifiedMemory")));
    put_int(&S->info, have_mps());
}

/* ---- buffers ---- */

/* A new buffer of zeros the CPU and the GPU share, in memory the caller owns. */
static id raw_buffer(uint64_t length) {
    uint64_t most = SEND(uint64_t)(S->device, SEL_("maxBufferLength"));
    id made;
    if (length == 0) { fail(E_OUT_OF_RANGE, "a buffer of 0 bytes"); return 0; }
    if (length > most) {
        fail(E_OUT_OF_RANGE, "a buffer of %llu bytes; this device stops at %llu", (unsigned long long)length, (unsigned long long)most);
        return 0;
    }
    made = SEND(id, uint64_t, uint64_t)(S->device, SEL_("newBufferWithLength:options:"), length, 0 /* shared, tracked */);
    if (made == 0) fail(E_OUT_OF_MEMORY, "no memory for a buffer of %llu bytes", (unsigned long long)length);
    return made;
}

static char *contents(id object) { return SEND(char *)(object, SEL_("contents")); }

static char *make_buffer(uint64_t length) {
    slot *s = new_slot();
    id made = s ? raw_buffer(length) : 0;
    if (made == 0) return 0;
    s->size = length;
    fill_slot(s, K_BUFFER, made);
    return contents(made);
}

static void do_new_buffer(span *in) {
    uint64_t length;
    if (take_count(in, "the length", &length) && ends(in)) make_buffer(length);
}

static void do_buffer_of(span *in) {
    span bytes;
    char *to;
    if (!take(in, &bytes) || !ends(in)) return;
    to = make_buffer(bytes.len);
    if (to) memcpy(to, bytes.at, bytes.len);
}

static void do_write(span *in) {
    slot *s = take_handle(in, K_BUFFER);
    uint64_t offset;
    span bytes;
    if (!s || !take_count(in, "the offset", &offset) || !take(in, &bytes) || !ends(in)) return;
    if (!in_range("write past the end of the buffer", offset, bytes.len, s->size)) return;
    settle(s->used);
    memcpy(contents(s->object) + offset, bytes.at, bytes.len);
    S->value = (int64_t)bytes.len;
}

static void do_read(span *in) {
    slot *s = take_handle(in, K_BUFFER);
    uint64_t offset, length;
    if (!s || !take_count(in, "the offset", &offset) || !take_count(in, "the length", &length) || !ends(in)) return;
    if (!in_range("read past the end of the buffer", offset, length, s->size)) return;
    settle(s->used);
    put(&S->data, contents(s->object) + offset, length);
    if (S->data.failed) { fail(E_OUT_OF_MEMORY, "no memory to read %llu bytes", (unsigned long long)length); return; }
    S->value = (int64_t)length;
}

static void do_load_file(span *in) {
    char *path = take_path(in), *to;
    uint64_t offset, length, got = 0;
    int64_t wanted;
    struct stat st;
    int fd = -1;
    if (!path || !take_count(in, "the offset", &offset) || !take_int(in, &wanted) || !ends(in)) goto out;
    fd = open(path, O_RDONLY | O_NONBLOCK | O_CLOEXEC | O_NOCTTY);
    if (fd < 0 || fstat(fd, &st) != 0) { fail(E_IO, "%s", strerror(errno)); goto out; }
    if (!S_ISREG(st.st_mode)) { fail(E_IO, "not a regular file"); goto out; }
    if (wanted < -1) { fail(E_OUT_OF_RANGE, "the length is negative (%lld)", (long long)wanted); goto out; }
    if (offset > (uint64_t)st.st_size) { in_range("load past the end of the file", offset, 0, (uint64_t)st.st_size); goto out; }
    length = wanted == -1 ? (uint64_t)st.st_size - offset : (uint64_t)wanted;
    if (!in_range("load past the end of the file", offset, length, (uint64_t)st.st_size)) goto out;
    to = make_buffer(length);
    while (to && got < length) {
        uint64_t piece = length - got > 1 << 30 ? 1 << 30 : length - got;
        ssize_t n = pread(fd, to + got, piece, (off_t)(offset + got));
        if (n < 0 && errno == EINTR) continue;
        if (n <= 0) {
            fail(E_IO, "%s", n < 0 ? strerror(errno) : "the file became shorter while it was read");
            free_slot(find(S->value));
            break;
        }
        got += (uint64_t)n;
    }
    if (S->error == E_NONE) put_int(&S->info, (int64_t)length);
out:
    if (fd >= 0) close(fd);
    free(path);
}

static void do_save_file(span *in) {
    slot *s = take_handle(in, K_BUFFER);
    uint64_t offset, length, done = 0;
    char *path = 0;
    int fd;
    if (!s || !take_count(in, "the offset", &offset) || !take_count(in, "the length", &length)) return;
    if (!in_range("save past the end of the buffer", offset, length, s->size)) return;
    path = take_path(in);
    if (!path || !ends(in)) { free(path); return; }
    settle(s->used);
    fd = open(path, O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC | O_NOCTTY, 0666);
    free(path);
    if (fd < 0) { fail(E_IO, "%s", strerror(errno)); return; }
    while (done < length) {
        uint64_t piece = length - done > 1 << 30 ? 1 << 30 : length - done;
        ssize_t n = write(fd, contents(s->object) + offset + done, piece);
        if (n < 0 && errno == EINTR) continue;
        if (n < 0) { fail(E_IO, "%s", strerror(errno)); break; }
        done += (uint64_t)n;
    }
    if (close(fd) != 0) fail(E_IO, "%s", strerror(errno));
    S->value = (int64_t)done;
}

/* ---- textures ---- */

typedef struct pixel { const char *name; uint64_t format, bytes; int numbers, both, filter; } pixel;

/* filter: 1 when mipmaps can be made of it, 2 when only on a device that filters 32-bit floats */
static const pixel *find_pixel(span name) {
    static const pixel all[] = {
        { "r8unorm", 10, 1, 'f', 1, 1 }, { "rgba8unorm", 70, 4, 'f', 1, 1 }, { "bgra8unorm", 80, 4, 'f', 0, 1 },
        { "r32uint", 53, 4, 'u', 1, 0 }, { "r32sint", 54, 4, 'i', 1, 0 }, { "r32float", 55, 4, 'f', 1, 2 },
        { "rgba16float", 115, 8, 'f', 1, 1 }, { "rgba32float", 125, 16, 'f', 1, 2 },
    };
    size_t i;
    for (i = 0; i < sizeof all / sizeof all[0]; i++)
        if (strlen(all[i].name) == name.len && memcmp(all[i].name, name.at, name.len) == 0) return &all[i];
    fail(E_UNSUPPORTED, "no texture format of that name");
    return 0;
}

static uint64_t side_at(uint64_t side, uint64_t level) { side >>= level; return side ? side : 1; }

/* Makes a texture: d is the depth of a 3D one and the layers of an array; levels 0 for all. */
static void make_texture(const pixel *p, uint64_t type, uint64_t w, uint64_t h, uint64_t d, uint64_t levels) {
    uint64_t most = type == T_3D ? 2048 : 16384, all = 1, biggest;
    id shape, made;
    slot *s;
    if (w < 1 || h < 1 || d < 1 || w > most || h > most || d > 2048 || (type == T_2D && d != 1)) {
        fail(E_OUT_OF_RANGE, "a texture's sides are 1 to 16384, or 1 to 2048 when it has depth; an array has 1 to 2048 layers");
        return;
    }
    biggest = w > h ? w : h;
    if (type == T_3D && d > biggest) biggest = d;
    while (biggest >> all) all++;
    if (levels == 0) levels = all;
    if (levels > all) { fail(E_OUT_OF_RANGE, "%llu mip levels; a texture of this size has 1 to %llu", (unsigned long long)levels, (unsigned long long)all); return; }
    if (w * h * d * p->bytes > SEND(uint64_t)(S->device, SEL_("maxBufferLength"))) { fail(E_OUT_OF_RANGE, "the texture is larger than this device's largest buffer"); return; }
    s = new_slot();
    if (!s) return;
    shape = fresh("MTLTextureDescriptor");
    SEND(void, uint64_t)(shape, SEL_("setTextureType:"), type);
    SEND(void, uint64_t)(shape, SEL_("setPixelFormat:"), p->format);
    SEND(void, uint64_t)(shape, SEL_("setWidth:"), w);
    SEND(void, uint64_t)(shape, SEL_("setHeight:"), h);
    SEND(void, uint64_t)(shape, SEL_("setDepth:"), type == T_3D ? d : 1);
    SEND(void, uint64_t)(shape, SEL_("setArrayLength:"), type == T_2D_ARRAY ? d : 1);
    SEND(void, uint64_t)(shape, SEL_("setMipmapLevelCount:"), levels);
    SEND(void, uint64_t)(shape, SEL_("setStorageMode:"), 0 /* shared */);
    SEND(void, uint64_t)(shape, SEL_("setUsage:"), 3 /* read and write */);
    made = SEND(id, id)(S->device, SEL_("newTextureWithDescriptor:"), shape);
    if (made == 0) { fail(E_OUT_OF_MEMORY, "no memory for the texture"); return; }
    s->w = w; s->h = h; s->d = d; s->row = w * p->bytes;
    s->size = s->row * h * d;
    s->type = type; s->levels = levels; s->format = p->format; s->bytes = p->bytes;
    s->numbers = p->numbers; s->both = p->both;
    fill_slot(s, K_TEXTURE, made);
}

static void do_new_texture(span *in) {
    span name;
    const pixel *p;
    uint64_t w, h, d;
    if (!take(in, &name) || !(p = find_pixel(name))) return;
    if (!take_count(in, "the width", &w) || !take_count(in, "the height", &h) || !take_count(in, "the depth", &d) || !ends(in)) return;
    make_texture(p, d > 1 ? T_3D : T_2D, w, h, d, 1);
}

/* format, kind (texture2d, texture2d_array, texture3d), width, height, depth or layers, levels */
static void do_new_texture_of(span *in) {
    span name, kind;
    const pixel *p;
    uint64_t w, h, d, levels, type;
    if (!take(in, &name) || !(p = find_pixel(name)) || !take(in, &kind)) return;
    if (kind.len == 9 && memcmp(kind.at, "texture2d", 9) == 0) type = T_2D;
    else if (kind.len == 9 && memcmp(kind.at, "texture3d", 9) == 0) type = T_3D;
    else if (kind.len == 15 && memcmp(kind.at, "texture2d_array", 15) == 0) type = T_2D_ARRAY;
    else { fail(E_UNSUPPORTED, "no kind of texture of that name"); return; }
    if (!take_count(in, "the width", &w) || !take_count(in, "the height", &h) || !take_count(in, "the depth", &d)
        || !take_count(in, "the levels", &levels) || !ends(in)) return;
    make_texture(p, type, w, h, d, levels);
}

/* Bytes of one layer of a level: of all its depth when the texture is 3D. */
static uint64_t level_bytes(const slot *s, uint64_t level) {
    return side_at(s->w, level) * s->bytes * side_at(s->h, level) * (s->type == T_3D ? side_at(s->d, level) : 1);
}

/* Copies a layer of a level in or out, row after row, layer after layer of a 3D one, without gaps. */
static void texture_bytes(const slot *s, uint64_t level, uint64_t layer, char *bytes, int out) {
    uint64_t w = side_at(s->w, level), h = side_at(s->h, level), d = s->type == T_3D ? side_at(s->d, level) : 1;
    region all = { { 0, 0, 0 }, { w, h, d } };
    if (out)
        SEND(void, void *, uint64_t, uint64_t, region, uint64_t, uint64_t)(s->object,
            SEL_("getBytes:bytesPerRow:bytesPerImage:fromRegion:mipmapLevel:slice:"),
            bytes, w * s->bytes, s->type == T_3D ? w * s->bytes * h : 0, all, level, layer);
    else
        SEND(void, region, uint64_t, uint64_t, const void *, uint64_t, uint64_t)(s->object,
            SEL_("replaceRegion:mipmapLevel:slice:withBytes:bytesPerRow:bytesPerImage:"),
            all, level, layer, bytes, w * s->bytes, s->type == T_3D ? w * s->bytes * h : 0);
}

/* All the layers of level 0, one after the other. */
static void do_write_texture(span *in) {
    slot *s = take_handle(in, K_TEXTURE);
    span bytes;
    uint64_t layer, layers;
    if (!s || !take(in, &bytes) || !ends(in)) return;
    if (bytes.len != s->size) {
        fail(E_OUT_OF_RANGE, "%zu bytes for a texture that takes %llu", bytes.len, (unsigned long long)s->size);
        return;
    }
    settle(s->used);
    layers = s->type == T_2D_ARRAY ? s->d : 1;
    for (layer = 0; layer < layers; layer++) texture_bytes(s, 0, layer, (char *)bytes.at + layer * level_bytes(s, 0), 0);
    S->value = (int64_t)bytes.len;
}

static void do_read_texture(span *in) {
    slot *s = take_handle(in, K_TEXTURE);
    uint64_t layer, layers;
    if (!s || !ends(in)) return;
    reserve(&S->data, s->size);
    if (S->data.failed) { fail(E_OUT_OF_MEMORY, "no memory to read the texture"); return; }
    settle(s->used);
    layers = s->type == T_2D_ARRAY ? s->d : 1;
    for (layer = 0; layer < layers; layer++) texture_bytes(s, 0, layer, S->data.at + layer * level_bytes(s, 0), 1);
    S->data.len = s->size;
    S->value = (int64_t)s->size;
}

static int take_level(span *in, const slot *s, uint64_t *level, uint64_t *layer) {
    if (!take_count(in, "the level", level) || !take_count(in, "the layer", layer)) return 0;
    if (*level >= s->levels) return fail(E_OUT_OF_RANGE, "level %llu of a texture with %llu", (unsigned long long)*level, (unsigned long long)s->levels);
    if (*layer >= (s->type == T_2D_ARRAY ? s->d : 1))
        return fail(E_OUT_OF_RANGE, "layer %llu of a texture with %llu", (unsigned long long)*layer, (unsigned long long)(s->type == T_2D_ARRAY ? s->d : 1));
    return 1;
}

static void do_write_texture_level(span *in) {
    slot *s = take_handle(in, K_TEXTURE);
    uint64_t level, layer;
    span bytes;
    if (!s || !take_level(in, s, &level, &layer) || !take(in, &bytes) || !ends(in)) return;
    if (bytes.len != level_bytes(s, level)) {
        fail(E_OUT_OF_RANGE, "%zu bytes for a level that takes %llu", bytes.len, (unsigned long long)level_bytes(s, level));
        return;
    }
    settle(s->used);
    texture_bytes(s, level, layer, (char *)bytes.at, 0);
    S->value = (int64_t)bytes.len;
}

static void do_read_texture_level(span *in) {
    slot *s = take_handle(in, K_TEXTURE);
    uint64_t level, layer, n;
    if (!s || !take_level(in, s, &level, &layer) || !ends(in)) return;
    n = level_bytes(s, level);
    reserve(&S->data, n);
    if (S->data.failed) { fail(E_OUT_OF_MEMORY, "no memory to read the texture"); return; }
    settle(s->used);
    texture_bytes(s, level, layer, S->data.at, 1);
    S->data.len = n;
    S->value = (int64_t)n;
}

/* ---- samplers ---- */

static int take_word(span *in, const char *const *words, int count, const char *what, uint64_t *out) {
    span f;
    int i;
    if (!take(in, &f)) return 0;
    for (i = 0; i < count; i++)
        if (words[i] && strlen(words[i]) == f.len && memcmp(words[i], f.at, f.len) == 0) { *out = (uint64_t)i; return 1; }
    return fail(E_UNSUPPORTED, "no %s of that name", what);
}

/* filter (nearest, linear), mip filter (none, nearest, linear), address mode */
static void do_new_sampler(span *in) {
    static const char *const filters[] = { "nearest", "linear" }, *const mips[] = { "none", "nearest", "linear" };
    static const char *const modes[] = { "clamp_to_edge", "mirror_clamp_to_edge", "repeat", "mirror_repeat", "clamp_to_zero" };
    uint64_t filter, mip, mode;
    id shape, made;
    slot *s;
    if (!take_word(in, filters, 2, "filter", &filter) || !take_word(in, mips, 3, "mip filter", &mip)
        || !take_word(in, modes, 5, "address mode", &mode) || !ends(in)) return;
    if ((s = new_slot()) == 0) return;
    shape = fresh("MTLSamplerDescriptor");
    SEND(void, uint64_t)(shape, SEL_("setMinFilter:"), filter);
    SEND(void, uint64_t)(shape, SEL_("setMagFilter:"), filter);
    SEND(void, uint64_t)(shape, SEL_("setMipFilter:"), mip);
    SEND(void, uint64_t)(shape, SEL_("setSAddressMode:"), mode);
    SEND(void, uint64_t)(shape, SEL_("setTAddressMode:"), mode);
    SEND(void, uint64_t)(shape, SEL_("setRAddressMode:"), mode);
    SEND(void, _Bool)(shape, SEL_("setNormalizedCoordinates:"), 1);
    made = SEND(id, id)(S->device, SEL_("newSamplerStateWithDescriptor:"), shape);
    if (made == 0) { fail(E_OUT_OF_MEMORY, "Metal gives no sampler"); return; }
    fill_slot(s, K_SAMPLER, made);
}

/* ---- libraries and kernels ---- */

/* math: 0 safe (NaN and infinity keep their meaning), 2 fast. */
static id build_library(id source, uint64_t math, id *error) {
    id options = fresh("MTLCompileOptions");
    if (SEND(_Bool, SEL)(options, SEL_("respondsToSelector:"), SEL_("setMathMode:")))
        SEND(void, int64_t)(options, SEL_("setMathMode:"), (int64_t)math);
    else
        SEND(void, _Bool)(options, SEL_("setFastMathEnabled:"), math != 0);
    return SEND(id, id, id, id *)(S->device, SEL_("newLibraryWithSource:options:error:"), source, options, error);
}

static void do_compile(span *in) {
    span source;
    int64_t fast;
    id text, made, error = 0;
    slot *s;
    if (!take(in, &source) || !take_int(in, &fast) || !ends(in)) return;
    if ((text = string(source)) == 0 || (s = new_slot()) == 0) return;
    made = build_library(text, fast ? 2 : 0, &error);
    if (made == 0) { fail_with(E_COMPILE, "the source does not compile", error); return; }
    fill_slot(s, K_LIBRARY, made);
    if (error) {  /* warnings */
        const char *words = SEND(const char *)(SEND(id)(error, SEL_("localizedDescription")), SEL_("UTF8String"));
        if (words) put_field(&S->info, words, strlen(words));
    }
}

static void do_load_library(span *in) {
    char *path = take_path(in);
    id url, made, error = 0, text;
    slot *s;
    if (!path || !ends(in)) { free(path); return; }
    if (access(path, R_OK) != 0) { fail(E_IO, "%s", strerror(errno)); free(path); return; }
    text = c_string(path);
    free(path);
    if (text == 0 || (s = new_slot()) == 0) return;
    url = SEND(id, id)(CLASS("NSURL"), SEL_("fileURLWithPath:"), text);
    made = SEND(id, id, id *)(S->device, SEL_("newLibraryWithURL:error:"), url, &error);
    if (made == 0) { fail_with(E_COMPILE, "not a Metal library this device can use", error); return; }
    fill_slot(s, K_LIBRARY, made);
}

static void do_functions(span *in) {
    slot *s = take_handle(in, K_LIBRARY);
    id names;
    uint64_t i, n;
    if (!s || !ends(in)) return;
    names = SEND(id)(s->object, SEL_("functionNames"));
    n = SEND(uint64_t)(names, SEL_("count"));
    for (i = 0; i < n; i++) {
        const char *name = SEND(const char *)(SEND(id, uint64_t)(names, SEL_("objectAtIndex:"), i), SEL_("UTF8String"));
        put_field(&S->info, name, strlen(name));
    }
    S->value = (int64_t)n;
}

/* What the kernel uses, so that a run that leaves it out is refused instead of reading nothing. */
static int read_needs(slot *s, id reflection) {
    id all = SEND(id)(reflection, SEL_("bindings"));
    uint64_t i, n = SEND(uint64_t)(all, SEL_("count"));
    s->needs = n ? (need *)calloc(n, sizeof(need)) : 0;
    s->need_count = 0;
    if (n && s->needs == 0) return fail(E_OUT_OF_MEMORY, "out of memory");
    for (i = 0; i < n; i++) {
        id one = SEND(id, uint64_t)(all, SEL_("objectAtIndex:"), i);
        const char *name = SEND(const char *)(SEND(id)(one, SEL_("name")), SEL_("UTF8String"));
        int64_t type = SEND(int64_t)(one, SEL_("type"));
        need *to = &s->needs[s->need_count];
        if (!SEND(_Bool)(one, SEL_("isUsed"))) continue;
        if (type < 0 || type > 3) return fail(E_UNSUPPORTED, "the kernel takes \"%s\", which is not a buffer, a texture, a sampler or threadgroup memory", name ? name : "?");
        to->type = (int)type;
        to->index = SEND(uint64_t)(one, SEL_("index"));
        to->count = 1;
        if (type >= 2 && SEND(_Bool, SEL)(one, SEL_("respondsToSelector:"), SEL_("arrayLength"))) {
            uint64_t n = SEND(uint64_t)(one, SEL_("arrayLength"));
            if (n > 1) to->count = n;
        }
        if (to->index + to->count > (uint64_t)(type == 2 ? MAX_TEXTURES : type == 3 ? MAX_SAMPLERS : MAX_BUFFERS))
            return fail(E_UNSUPPORTED, "the kernel's \"%s\" takes indexes past the last", name ? name : "?");
        if (type == 0) {
            /* Its bytes would be addresses, which a program has no way to give. */
            id pointer = SEND(id)(one, SEL_("bufferPointerType"));
            if (pointer && SEND(_Bool)(pointer, SEL_("elementIsArgumentBuffer")))
                return fail(E_UNSUPPORTED, "the kernel's buffer \"%s\" holds pointers or textures, not numbers", name ? name : "?");
        }
        to->access = (int)SEND(uint64_t)(one, SEL_("access"));
        to->size = type == 0 ? SEND(uint64_t)(one, SEL_("bufferDataSize")) : 0;
        to->align = type == 0 ? SEND(uint64_t)(one, SEL_("bufferAlignment")) : 0;
        snprintf(to->name, sizeof to->name, "%s", name ? name : "?");
        if (type == 2) {
            uint64_t data = SEND(uint64_t)(one, SEL_("textureDataType"));
            to->shape = SEND(uint64_t)(one, SEL_("textureType"));
            to->numbers = data == 3 || data == 16 ? 'f' : data == 29 ? 'i' : data == 33 ? 'u' : 0;
            if ((to->shape != T_2D && to->shape != T_2D_ARRAY && to->shape != T_3D) || to->numbers == 0)
                return fail(E_UNSUPPORTED, "the kernel's texture \"%s\" is not a texture2d, texture2d_array or texture3d of float, half, int or uint", to->name);
        }
        s->need_count++;
    }
    return 1;
}

/* Whether given (an NSIndexSet) has every function constant the function cannot do without. Metal
   only says so when its validation is on. */
static int has_constants(id library, id name, id given) {
    id function = SEND(id, id)(library, SEL_("newFunctionWithName:"), name), all;
    uint64_t i, n;
    int ok = 1;
    if (function == 0) return 1;  /* what makes the function for use will say why */
    all = SEND(id)(SEND(id)(function, SEL_("functionConstantsDictionary")), SEL_("allValues"));
    n = SEND(uint64_t)(all, SEL_("count"));
    for (i = 0; i < n && ok; i++) {
        id one = SEND(id, uint64_t)(all, SEL_("objectAtIndex:"), i);
        uint64_t index = SEND(uint64_t)(one, SEL_("index"));
        if (SEND(_Bool)(one, SEL_("required")) && !SEND(_Bool, uint64_t)(given, SEL_("containsIndex:"), index))
            ok = fail(E_BAD_REQUEST, "the kernel needs function constant %llu (\"%s\")", (unsigned long long)index,
                      SEND(const char *)(SEND(id)(one, SEL_("name")), SEL_("UTF8String")));
    }
    objc_release(function);
    return ok;
}

/* A pipeline for the named kernel, owned by the caller; reflection may be null. */
static id build_pipeline(id library, id name, id constants, id given, id *reflection) {
    id function, made, error = 0;
    if (!SEND(_Bool, id)(SEND(id)(library, SEL_("functionNames")), SEL_("containsObject:"), name)) {
        fail(E_NOT_FOUND, "the library has no function \"%s\"", SEND(const char *)(name, SEL_("UTF8String")));
        return 0;
    }
    if (!has_constants(library, name, given)) return 0;
    function = SEND(id, id, id, id *)(library, SEL_("newFunctionWithName:constantValues:error:"), name, constants, &error);
    if (function == 0) { fail_with(E_COMPILE, "the function cannot be made", error); return 0; }
    if (SEND(uint64_t)(function, SEL_("functionType")) != 3 /* kernel */) {
        objc_release(function);
        fail(E_BAD_REQUEST, "the function is not a kernel");
        return 0;
    }
    made = SEND(id, id, uint64_t, id *, id *)(S->device, SEL_("newComputePipelineStateWithFunction:options:reflection:error:"),
        function, reflection ? 3 /* bindings and their types */ : 0, reflection, &error);
    objc_release(function);
    if (made == 0) fail_with(E_COMPILE, "the kernel cannot be made", error);
    return made;
}

static void do_kernel(span *in) {
    slot *library = take_handle(in, K_LIBRARY), *s;
    id from, constants, given, made, reflection = 0, name;
    span text;
    if (!library || !take(in, &text) || (name = string(text)) == 0) return;
    from = library->object;
    constants = fresh("MTLFunctionConstantValues");
    given = fresh("NSMutableIndexSet");
    while (in->len > 0) {
        span type;
        uint64_t index;
        int64_t value;
        uint32_t word;
        uint8_t flag;
        if (!take(in, &type) || !take_count(in, "a constant's index", &index) || !take_int(in, &value)) return;
        if (index > 65535) { fail(E_OUT_OF_RANGE, "a constant's index is over 65535"); return; }
        word = (uint32_t)value;
        flag = value != 0;
        if (type.len != 1 || !strchr("fiub", type.at[0])) { fail(E_BAD_REQUEST, "malformed constant"); return; }
        SEND(void, const void *, uint64_t, uint64_t)(constants, SEL_("setConstantValue:type:atIndex:"),
            type.at[0] == 'b' ? (const void *)&flag : (const void *)&word,
            type.at[0] == 'f' ? 3 : type.at[0] == 'i' ? 29 : type.at[0] == 'u' ? 33 : 53, index);
        SEND(void, uint64_t)(given, SEL_("addIndex:"), index);
    }
    if ((s = new_slot()) == 0) return;  /* library is not used again: the slots may have moved */
    made = build_pipeline(from, name, constants, given, &reflection);
    if (made == 0) return;
    if (!read_needs(s, reflection)) {
        free(s->needs);
        memset(s, 0, sizeof *s);
        objc_release(made);
        return;
    }
    fill_slot(s, K_KERNEL, made);
    put_int(&S->info, (int64_t)SEND(uint64_t)(made, SEL_("maxTotalThreadsPerThreadgroup")));
    put_int(&S->info, (int64_t)SEND(uint64_t)(made, SEL_("threadExecutionWidth")));
    put_int(&S->info, (int64_t)SEND(uint64_t)(made, SEL_("staticThreadgroupMemoryLength")));
}

/* ---- the kernels that come with the wrapper ---- */

static const char BUILTINS[] =
    "#include <metal_stdlib>\n"
    "using namespace metal;\n"
    "#define U(name, e) kernel void u_##name(device const float *a [[buffer(0)]], device float *r [[buffer(1)]], "
    "uint i [[thread_position_in_grid]]) { float x = a[i]; r[i] = e; }\n"
    "U(neg, -x) U(abs, fabs(x)) U(sqrt, sqrt(x)) U(exp, exp(x)) U(log, log(x)) U(sin, sin(x)) U(cos, cos(x))\n"
    "U(tanh, tanh(x)) U(square, x * x) U(reciprocal, 1.0f / x) U(floor, floor(x)) U(ceil, ceil(x))\n"
    "U(round, rint(x)) U(sign, sign(x)) U(relu, max(x, 0.0f)) U(sigmoid, 1.0f / (1.0f + exp(-x)))\n"
    "#define B(name, e) "
    "kernel void b_##name(device const float *a [[buffer(0)]], device const float *b [[buffer(1)]], device float *r [[buffer(2)]], "
    "uint i [[thread_position_in_grid]]) { float x = a[i], y = b[i]; r[i] = e; }\n"
    "#define C(name, e) "
    "kernel void s_##name(device const float *a [[buffer(0)]], constant float &y [[buffer(1)]], device float *r [[buffer(2)]], "
    "uint i [[thread_position_in_grid]]) { float x = a[i]; r[i] = e; }\n"
    "#define BC(name, e) B(name, e) C(name, e)\n"
    "BC(add, x + y) BC(sub, x - y) BC(mul, x * y) BC(div, x / y) BC(min, fmin(x, y)) BC(max, fmax(x, y)) BC(pow, pow(x, y))\n"
    "C(rsub, y - x) C(rdiv, y / x)\n"
    "kernel void k_axpy(constant float &c [[buffer(0)]], device const float *x [[buffer(1)]], device const float *y [[buffer(2)]], "
    "device float *r [[buffer(3)]], uint i [[thread_position_in_grid]]) { r[i] = c * x[i] + y[i]; }\n"
    "kernel void k_fill(constant uint &w [[buffer(0)]], device uint *r [[buffer(1)]], uint i [[thread_position_in_grid]]) { r[i] = w; }\n"
    "kernel void k_transpose(device const float *a [[buffer(0)]], device float *r [[buffer(1)]], constant uint2 &s [[buffer(2)]], "
    "uint2 p [[thread_position_in_grid]]) { r[ulong(p.x) * s.x + p.y] = a[ulong(p.y) * s.y + p.x]; }\n"
    "#define R(name, start, e) "
    "kernel void r_##name(device const float *a [[buffer(0)]], device float *r [[buffer(1)]], constant uint &n [[buffer(2)]], "
    "uint g [[thread_position_in_grid]]) { float x = start; ulong from = ulong(g) * 1024, to = min(from + 1024, ulong(n)); "
    "for (ulong i = from; i < to; i++) { float y = a[i]; x = e; } r[g] = x; }\n"
    "R(sum, 0.0f, x + y) R(product, 1.0f, x * y) R(min, INFINITY, fmin(x, y)) R(max, -INFINITY, fmax(x, y))\n"
    "inline int i_add(int x, int y) { return as_type<int>(as_type<uint>(x) + as_type<uint>(y)); }\n"
    "inline int i_sub(int x, int y) { return as_type<int>(as_type<uint>(x) - as_type<uint>(y)); }\n"
    "inline int i_mul(int x, int y) { return as_type<int>(as_type<uint>(x) * as_type<uint>(y)); }\n"
    "inline int i_div(int x, int y) { return y == 0 ? 0 : y == -1 ? i_sub(0, x) : x / y; }\n"
    "inline int i_rem(int x, int y) { return y == 0 || y == -1 ? 0 : x % y; }\n"
    "inline int i_min(int x, int y) { return min(x, y); }\n"
    "inline int i_max(int x, int y) { return max(x, y); }\n"
    "inline int i_bit_and(int x, int y) { return x & y; }\n"
    "inline int i_bit_or(int x, int y) { return x | y; }\n"
    "inline int i_bit_xor(int x, int y) { return x ^ y; }\n"
    "inline int i_shift_left(int x, int y) { return as_type<int>(as_type<uint>(x) << (as_type<uint>(y) & 31u)); }\n"
    "inline int i_shift_right(int x, int y) { return x >> (as_type<uint>(y) & 31u); }\n"
    "#define IU(name, e) kernel void iu_##name(device const int *a [[buffer(0)]], device int *r [[buffer(1)]], uint i [[thread_position_in_grid]]) { int x = a[i]; r[i] = e; }\n"
    "IU(neg, i_sub(0, x)) IU(abs, x < 0 ? i_sub(0, x) : x) IU(square, i_mul(x, x)) IU(sign, int(x > 0) - int(x < 0)) IU(bit_not, ~x)\n"
    "#define IB(name) kernel void ib_##name(device const int *a [[buffer(0)]], device const int *b [[buffer(1)]], device int *r [[buffer(2)]], uint i [[thread_position_in_grid]]) { r[i] = i_##name(a[i], b[i]); } kernel void is_##name(device const int *a [[buffer(0)]], constant int &y [[buffer(1)]], device int *r [[buffer(2)]], uint i [[thread_position_in_grid]]) { r[i] = i_##name(a[i], y); }\n"
    "IB(add) IB(sub) IB(mul) IB(div) IB(rem) IB(min) IB(max) IB(bit_and) IB(bit_or) IB(bit_xor) IB(shift_left) IB(shift_right)\n"
    "kernel void is_rsub(device const int *a [[buffer(0)]], constant int &y [[buffer(1)]], device int *r [[buffer(2)]], uint i [[thread_position_in_grid]]) { r[i] = i_sub(y, a[i]); }\n"
    "kernel void is_rdiv(device const int *a [[buffer(0)]], constant int &y [[buffer(1)]], device int *r [[buffer(2)]], uint i [[thread_position_in_grid]]) { r[i] = i_div(y, a[i]); }\n"
    "#define IR(name, start, e) kernel void ir_##name(device const int *a [[buffer(0)]], device int *r [[buffer(1)]], constant uint &n [[buffer(2)]], uint g [[thread_position_in_grid]]) { int x = start; ulong from = ulong(g) * 1024, to = min(from + 1024, ulong(n)); for (ulong i = from; i < to; i++) { int y = a[i]; x = e; } r[g] = x; }\n"
    "IR(sum, 0, i_add(x, y)) IR(product, 1, i_mul(x, y)) IR(min, 2147483647, min(x, y)) IR(max, (-2147483647 - 1), max(x, y))\n"
    "kernel void cv_f32_to_i32(device const float *a [[buffer(0)]], device int *r [[buffer(1)]], uint i [[thread_position_in_grid]]) { float x = a[i]; r[i] = isnan(x) ? 0 : x >= 2147483648.0f ? 2147483647 : x <= -2147483648.0f ? (-2147483647 - 1) : int(x); }\n"
    "kernel void cv_f32_to_u32(device const float *a [[buffer(0)]], device uint *r [[buffer(1)]], uint i [[thread_position_in_grid]]) { float x = a[i]; r[i] = isnan(x) || x <= 0.0f ? 0u : x >= 4294967296.0f ? 0xffffffffu : uint(x); }\n"
    "kernel void cv_i32_to_f32(device const int *a [[buffer(0)]], device float *r [[buffer(1)]], uint i [[thread_position_in_grid]]) { r[i] = float(a[i]); }\n"
    "kernel void cv_u32_to_f32(device const uint *a [[buffer(0)]], device float *r [[buffer(1)]], uint i [[thread_position_in_grid]]) { r[i] = float(a[i]); }\n"
    "kernel void k_indexes(device uint *r [[buffer(0)]], uint i [[thread_position_in_grid]]) { r[i] = i; }\n"
    "#define SCAN(N, T, name, z, e) kernel void x_##N##_##name(device const T *a [[buffer(0)]], device T *r [[buffer(1)]], device T *sums [[buffer(2)]], constant uint2 &p [[buffer(3)]], uint i [[thread_position_in_grid]], uint l [[thread_position_in_threadgroup]], uint g [[threadgroup_position_in_grid]]) { threadgroup T m[256]; T x = i < p.x ? a[i] : T(z); m[l] = x; for (uint d = 1; d < 256; d <<= 1) { threadgroup_barrier(mem_flags::mem_threadgroup); T y = l >= d ? m[l - d] : T(z); threadgroup_barrier(mem_flags::mem_threadgroup); x = e; m[l] = x; } threadgroup_barrier(mem_flags::mem_threadgroup); if (i < p.x) r[i] = p.y ? x : l > 0 ? m[l - 1] : T(z); if (l == 255) sums[g] = x; } kernel void xa_##N##_##name(device T *r [[buffer(0)]], device const T *sums [[buffer(1)]], constant uint &n [[buffer(2)]], uint i [[thread_position_in_grid]], uint g [[threadgroup_position_in_grid]]) { if (i < n && g > 0) { T y = sums[g - 1]; T x = r[i]; r[i] = e; } }\n"
    "SCAN(f, float, sum, 0.0f, y + x) SCAN(f, float, product, 1.0f, y * x) SCAN(f, float, min, INFINITY, fmin(y, x)) SCAN(f, float, max, -INFINITY, fmax(y, x))\n"
    "SCAN(i, int, sum, 0, i_add(y, x)) SCAN(i, int, product, 1, i_mul(y, x)) SCAN(i, int, min, 2147483647, min(y, x)) SCAN(i, int, max, (-2147483647 - 1), max(y, x))\n"
    "SCAN(u, uint, sum, 0u, y + x) SCAN(u, uint, product, 1u, y * x) SCAN(u, uint, min, 0xffffffffu, min(y, x)) SCAN(u, uint, max, 0u, max(y, x))\n"
    "inline uint key(float x) { uint b = as_type<uint>(x); return (b & 0x80000000u) != 0 ? ~b : b | 0x80000000u; }\n"
    "inline uint key(int x) { return as_type<uint>(x) ^ 0x80000000u; }\n"
    "inline uint key(uint x) { return x; }\n"
    "#define SORT(N, T) kernel void o_##N(device T *k [[buffer(0)]], device uint *v [[buffer(1)]], constant uint4 &p [[buffer(2)]], uint g [[thread_position_in_grid]]) { ulong h = p.y, t = g, base = t / h * 2 * h, lo = base + t % h, hi = p.z ? base + 2 * h - 1 - t % h : lo + h; if (hi >= p.x) return; T a = k[lo], b = k[hi]; bool swap = (p.w & 1u) ? key(a) < key(b) : key(a) > key(b); if (swap) { k[lo] = b; k[hi] = a; if (p.w & 2u) { uint c = v[lo]; v[lo] = v[hi]; v[hi] = c; } } }\n"
    "SORT(f, float) SORT(i, int) SORT(u, uint)\n"
    "struct vi { float v; uint i; };\n"
    "#define AR(name, op) kernel void g_##name(device const float *a [[buffer(0)]], device vi *r [[buffer(1)]], constant uint &n [[buffer(2)]], uint g [[thread_position_in_grid]]) { vi b = { 0.0f, 0xffffffffu }; ulong from = ulong(g) * 1024, to = min(from + 1024, ulong(n)); for (ulong i = from; i < to; i++) { float x = a[i]; if (!isnan(x) && (b.i == 0xffffffffu || x op b.v)) { b.v = x; b.i = uint(i); } } r[g] = b; } kernel void gg_##name(device const vi *a [[buffer(0)]], device vi *r [[buffer(1)]], constant uint &n [[buffer(2)]], uint g [[thread_position_in_grid]]) { vi b = { 0.0f, 0xffffffffu }; ulong from = ulong(g) * 1024, to = min(from + 1024, ulong(n)); for (ulong i = from; i < to; i++) { vi x = a[i]; if (x.i != 0xffffffffu && (b.i == 0xffffffffu || x.v op b.v || (x.v == b.v && x.i < b.i))) b = x; } r[g] = b; }\n"
    "AR(argmin, <) AR(argmax, >)\n"
    "kernel void k_arg_out(device const vi *a [[buffer(0)]], device uint *r [[buffer(1)]], uint g [[thread_position_in_grid]]) { r[0] = a[0].i; }\n"
    "kernel void k_softmax(device const float *a [[buffer(0)]], device float *r [[buffer(1)]], constant uint &columns [[buffer(2)]], uint row [[threadgroup_position_in_grid]], uint l [[thread_position_in_threadgroup]]) { threadgroup float m[256]; device const float *x = a + ulong(row) * columns; device float *y = r + ulong(row) * columns; float most = -INFINITY, sum = 0.0f; for (uint j = l; j < columns; j += 256) most = fmax(most, x[j]); m[l] = most; for (uint d = 128; d > 0; d >>= 1) { threadgroup_barrier(mem_flags::mem_threadgroup); if (l < d) m[l] = fmax(m[l], m[l + d]); } threadgroup_barrier(mem_flags::mem_threadgroup); most = m[0]; threadgroup_barrier(mem_flags::mem_threadgroup); for (uint j = l; j < columns; j += 256) sum += exp(x[j] - most); m[l] = sum; for (uint d = 128; d > 0; d >>= 1) { threadgroup_barrier(mem_flags::mem_threadgroup); if (l < d) m[l] += m[l + d]; } threadgroup_barrier(mem_flags::mem_threadgroup); sum = m[0]; for (uint j = l; j < columns; j += 256) y[j] = exp(x[j] - most) / sum; }\n"
    "kernel void k_matvec(device const float *a [[buffer(0)]], device const float *x [[buffer(1)]], device float *r [[buffer(2)]], constant uint &columns [[buffer(3)]], uint2 p [[thread_position_in_grid]]) { device const float *row = a + ulong(p.y) * columns; float sum = 0.0f; for (uint j = p.x; j < columns; j += 32) sum += row[j] * x[j]; sum = simd_sum(sum); if (p.x == 0) r[p.y] = sum; }\n";

/* The pipeline of a built-in kernel, <prefix><name>; kept, so not for the caller to release. */
static id builtin_pipeline(const char *prefix, span name) {
    char full[32];
    size_t i;
    id made, text;
    if (name.len == 0 || name.len + strlen(prefix) >= sizeof full || memchr(name.at, 0, name.len)) {
        fail(E_NOT_FOUND, "no built-in operation of that name");
        return 0;
    }
    snprintf(full, sizeof full, "%s%.*s", prefix, (int)name.len, name.at);
    for (i = 0; i < S->builtin_count; i++) if (strcmp(S->builtins[i].name, full) == 0) return S->builtins[i].pipeline;
    if (S->library == 0) {
        id error = 0;
        S->library = build_library(c_string(BUILTINS), 0, &error);
        if (S->library == 0) { fail_with(E_COMPILE, "the built-in kernels do not compile", error); return 0; }
    }
    name.at = full;
    name.len = strlen(full);
    text = string(name);
    if (text == 0) return 0;
    if (!SEND(_Bool, id)(SEND(id)(S->library, SEL_("functionNames")), SEL_("containsObject:"), text)
        || S->builtin_count == sizeof S->builtins / sizeof S->builtins[0]) {
        fail(E_NOT_FOUND, "no built-in operation \"%s\"", full + strlen(prefix));
        return 0;
    }
    made = build_pipeline(S->library, text, fresh("MTLFunctionConstantValues"), fresh("NSIndexSet"), 0);
    if (made == 0) return 0;
    memcpy(S->builtins[S->builtin_count].name, full, sizeof full);
    S->builtins[S->builtin_count++].pipeline = made;
    return made;
}

/* ---- commands ---- */

/* A command buffer being written, with the encoder that is open, if one is. */
typedef struct writer { id commands, compute, blit; uint64_t seq; } writer;

static void close_encoder(writer *w) {
    if (w->compute) SEND(void)(w->compute, SEL_("endEncoding"));
    if (w->blit) SEND(void)(w->blit, SEL_("endEncoding"));
    w->compute = w->blit = 0;
}

/* A compute encoder is serial: each dispatch sees what the one before it wrote. */
static id compute(writer *w) {
    if (w->compute == 0) {
        close_encoder(w);
        w->compute = SEND(id)(w->commands, SEL_("computeCommandEncoder"));
        if (w->compute == 0) fail(E_OUT_OF_MEMORY, "Metal gives no encoder");
    }
    return w->compute;
}

static void set_buffer(id encoder, id object, uint64_t offset, uint64_t index) {
    SEND(void, id, uint64_t, uint64_t)(encoder, SEL_("setBuffer:offset:atIndex:"), object, offset, index);
}

static void set_bytes(id encoder, const void *bytes, uint64_t n, uint64_t index) {
    SEND(void, const void *, uint64_t, uint64_t)(encoder, SEL_("setBytes:length:atIndex:"), bytes, n, index);
}

static void dispatch(id encoder, triple grid, triple group) {
    SEND(void, triple, triple)(encoder, SEL_("dispatchThreads:threadsPerThreadgroup:"), grid, group);
}

/* The threadgroup to use when the caller does not say. */
static triple usual_group(id pipeline, triple grid) {
    uint64_t most = SEND(uint64_t)(pipeline, SEL_("maxTotalThreadsPerThreadgroup"));
    uint64_t wide = SEND(uint64_t)(pipeline, SEL_("threadExecutionWidth"));
    if (grid.y <= 1 && grid.z <= 1) return (triple){ most, 1, 1 };
    return (triple){ wide, most / wide, 1 };
}

/* n threads of a built-in kernel whose bindings are set. */
static void dispatch_builtin(id encoder, id pipeline, uint64_t nx, uint64_t ny) {
    triple grid = { nx, ny, 1 };
    SEND(void, id)(encoder, SEL_("setComputePipelineState:"), pipeline);
    dispatch(encoder, grid, usual_group(pipeline, grid));
}

/* A buffer handle that must hold count 4-byte elements. */
static slot *take_elements(span *in, writer *w, const char *what, uint64_t count) {
    slot *s = take_handle(in, K_BUFFER);
    if (!s) return 0;
    if (s->size / 4 < count) {
        fail(E_OUT_OF_RANGE, "%s holds %llu elements of 4 bytes, and %llu are needed", what,
             (unsigned long long)(s->size / 4), (unsigned long long)count);
        return 0;
    }
    s->used = w->seq;
    return s;
}

/* A view of one level of a texture, kept by the command buffer that uses it. */
static id level_view(const slot *t, uint64_t level) {
    range levels = { level, 1 }, slices = { 0, t->type == T_2D_ARRAY ? t->d : 1 };
    id made = SEND(id, uint64_t, uint64_t, range, range)(t->object, SEL_("newTextureViewWithPixelFormat:textureType:levels:slices:"),
        t->format, t->type, levels, slices);
    if (made == 0) { fail(E_OUT_OF_MEMORY, "Metal gives no view of the texture"); return 0; }
    return SEND(id)(made, SEL_("autorelease"));
}

static const char *shape_name(uint64_t type) { return type == T_3D ? "3D" : type == T_2D_ARRAY ? "a 2D array" : "2D"; }

/* Bindings: b index handle offset, v index bytes, t index handle, l index handle level (one level
   of a texture), z index handle (a sampler), m index length. */
static int bind(writer *w, id encoder, slot *kernel, span *in) {
    uint64_t sizes[MAX_BUFFERS] = { 0 }, offsets[MAX_BUFFERS] = { 0 }, local = SEND(uint64_t)(kernel->object, SEL_("staticThreadgroupMemoryLength"));
    uint64_t most = SEND(uint64_t)(S->device, SEL_("maxThreadgroupMemoryLength"));
    slot *textures[MAX_TEXTURES] = { 0 };
    uint8_t buffers[MAX_BUFFERS] = { 0 }, memories[MAX_BUFFERS] = { 0 }, samplers[MAX_SAMPLERS] = { 0 };
    size_t i;
    uint64_t j;
    while (in->len > 0) {
        span type, bytes;
        uint64_t index, n;
        slot *s;
        if (!take(in, &type) || !take_count(in, "a binding's index", &index)) return 0;
        if (type.len != 1) return fail(E_BAD_REQUEST, "malformed binding");
        if (index >= (uint64_t)(type.at[0] == 't' || type.at[0] == 'l' ? MAX_TEXTURES : type.at[0] == 'z' ? MAX_SAMPLERS : MAX_BUFFERS))
            return fail(E_OUT_OF_RANGE, "a binding's index is %llu; buffers stop at 30, samplers at 15 and textures at 127", (unsigned long long)index);
        switch (type.at[0]) {
        case 'b':
            s = take_handle(in, K_BUFFER);
            if (!s || !take_count(in, "a binding's offset", &n)) return 0;
            if (n >= s->size) return in_range("a binding's offset", n, 1, s->size);
            if (n % 4 != 0) return fail(E_BAD_REQUEST, "a binding's offset is %llu, not a multiple of 4", (unsigned long long)n);
            set_buffer(encoder, s->object, n, index);
            s->used = w->seq;
            sizes[index] = s->size - n;
            offsets[index] = n;
            buffers[index] = 1;
            break;
        case 'v':
            if (!take(in, &bytes)) return 0;
            if (bytes.len == 0 || bytes.len > MAX_INLINE)
                return fail(E_OUT_OF_RANGE, "bytes bound in place are 1 to %d, not %zu; use a buffer", MAX_INLINE, bytes.len);
            set_bytes(encoder, bytes.at, bytes.len, index);
            sizes[index] = bytes.len;
            offsets[index] = 0;
            buffers[index] = 2;  /* in place */
            break;
        case 't':
            s = take_handle(in, K_TEXTURE);
            if (!s) return 0;
            SEND(void, id, uint64_t)(encoder, SEL_("setTexture:atIndex:"), s->object, index);
            s->used = w->seq;
            textures[index] = s;
            break;
        case 'l': {
            id view;
            s = take_handle(in, K_TEXTURE);
            if (!s || !take_count(in, "the level", &n)) return 0;
            if (n >= s->levels) return fail(E_OUT_OF_RANGE, "level %llu of a texture with %llu", (unsigned long long)n, (unsigned long long)s->levels);
            if ((view = level_view(s, n)) == 0) return 0;
            SEND(void, id, uint64_t)(encoder, SEL_("setTexture:atIndex:"), view, index);
            s->used = w->seq;
            textures[index] = s;
            break;
        }
        case 'z':
            s = take_handle(in, K_SAMPLER);
            if (!s) return 0;
            SEND(void, id, uint64_t)(encoder, SEL_("setSamplerState:atIndex:"), s->object, index);
            samplers[index] = 1;
            break;
        case 'm':
            if (!take_count(in, "the threadgroup memory", &n)) return 0;
            if (n == 0 || n > most) return fail(E_OUT_OF_RANGE, "threadgroup memory is 1 to %llu bytes here", (unsigned long long)most);
            n = (n + 15) / 16 * 16;
            if (memories[index]) return fail(E_BAD_REQUEST, "threadgroup memory %llu is bound twice", (unsigned long long)index);
            local += n;
            if (local > most) return fail(E_OUT_OF_RANGE, "more than %llu bytes of threadgroup memory", (unsigned long long)most);
            SEND(void, uint64_t, uint64_t)(encoder, SEL_("setThreadgroupMemoryLength:atIndex:"), n, index);
            memories[index] = 1;
            break;
        default:
            return fail(E_BAD_REQUEST, "malformed binding");
        }
    }
    for (i = 0; i < kernel->need_count; i++) {
        const need *n = &kernel->needs[i];
        static const char *types[] = { "buffer", "threadgroup memory", "texture", "sampler" };
        for (j = n->index; j < n->index + n->count; j++) {
            int there = n->type == 2 ? textures[j] != 0 : n->type == 3 ? samplers[j] != 0 : n->type == 0 ? buffers[j] != 0 : memories[j] != 0;
            if (!there) return fail(E_BAD_REQUEST, "the kernel uses %s %llu (\"%s\"), which is not bound", types[n->type], (unsigned long long)j, n->name);
            if (n->type == 2) {
                const slot *t = textures[j];
                if (t->type != n->shape)
                    return fail(E_BAD_REQUEST, "texture %llu (\"%s\") is %s in the kernel and %s here", (unsigned long long)j, n->name,
                                shape_name(n->shape), shape_name(t->type));
                if (t->numbers != n->numbers)
                    return fail(E_BAD_REQUEST, "texture %llu (\"%s\") holds another type of number than the kernel takes", (unsigned long long)j, n->name);
                if (n->access == 1 && !t->both)
                    return fail(E_UNSUPPORTED, "texture %llu (\"%s\"): a bgra8unorm texture cannot be read and written at once", (unsigned long long)j, n->name);
            }
        }
        if (n->type == 0 && sizes[n->index] < n->size)
            return fail(E_OUT_OF_RANGE, "buffer %llu (\"%s\") needs at least %llu bytes, and %llu are bound", (unsigned long long)n->index,
                        n->name, (unsigned long long)n->size, (unsigned long long)sizes[n->index]);
        if (n->type == 0 && n->access != 0 && buffers[n->index] == 2)
            return fail(E_BAD_REQUEST, "the kernel may write to buffer %llu (\"%s\"), so it cannot be bytes bound in place (or make it constant)",
                        (unsigned long long)n->index, n->name);
        if (n->type == 0 && n->align > 1 && offsets[n->index] % n->align != 0)
            return fail(E_BAD_REQUEST, "buffer %llu (\"%s\") is bound at offset %llu, not a multiple of %llu", (unsigned long long)n->index,
                        n->name, (unsigned long long)offsets[n->index], (unsigned long long)n->align);
    }
    return 1;
}

static int add_dispatch(writer *w, span *in) {
    slot *kernel = take_handle(in, K_KERNEL);
    uint64_t most;
    triple grid, group, limit;
    id encoder;
    if (!kernel) return 0;
    if (!take_small(in, "the grid", &grid.x) || !take_small(in, "the grid", &grid.y) || !take_small(in, "the grid", &grid.z)) return 0;
    if (!take_small(in, "the threadgroup", &group.x) || !take_small(in, "the threadgroup", &group.y) || !take_small(in, "the threadgroup", &group.z)) return 0;
    most = SEND(uint64_t)(kernel->object, SEL_("maxTotalThreadsPerThreadgroup"));
    limit = SEND(triple)(S->device, SEL_("maxThreadsPerThreadgroup"));
    if (group.x == 0 && group.y == 0 && group.z == 0) group = usual_group(kernel->object, grid);
    if (group.x == 0 || group.y == 0 || group.z == 0 || group.x > limit.x || group.y > limit.y || group.z > limit.z || group.x * group.y * group.z > most)
        return fail(E_OUT_OF_RANGE, "a threadgroup of %llu x %llu x %llu; this kernel takes 1 to %llu threads (0 x 0 x 0 chooses)",
                    (unsigned long long)group.x, (unsigned long long)group.y, (unsigned long long)group.z, (unsigned long long)most);
    encoder = compute(w);
    if (!encoder) return 0;
    SEND(void, id)(encoder, SEL_("setComputePipelineState:"), kernel->object);
    if (!bind(w, encoder, kernel, in)) return 0;
    if (grid.x && grid.y && grid.z) dispatch(encoder, grid, group);
    return 1;
}

static id blit(writer *w) {
    if (w->blit == 0) {
        close_encoder(w);
        w->blit = SEND(id)(w->commands, SEL_("blitCommandEncoder"));
        if (w->blit == 0) fail(E_OUT_OF_MEMORY, "Metal gives no encoder");
    }
    return w->blit;
}

static int add_copy(writer *w, span *in) {
    slot *from, *to;
    uint64_t a, b, n;
    if (!(from = take_handle(in, K_BUFFER)) || !take_count(in, "the offset", &a)) return 0;
    if (!(to = take_handle(in, K_BUFFER)) || !take_count(in, "the offset", &b)) return 0;
    if (!take_count(in, "the length", &n)) return 0;
    if (!in_range("copy past the end of the source", a, n, from->size) || !in_range("copy past the end of the target", b, n, to->size)) return 0;
    if (a % 4 || b % 4 || n % 4) return fail(E_BAD_REQUEST, "a copy's offsets and length are multiples of 4");
    if (from == to && a < b + n && b < a + n) return fail(E_BAD_REQUEST, "a copy within a buffer overlaps itself");
    if (n == 0) return 1;
    if (!blit(w)) return 0;
    from->used = to->used = w->seq;
    SEND(void, id, uint64_t, id, uint64_t, uint64_t)(w->blit, SEL_("copyFromBuffer:sourceOffset:toBuffer:destinationOffset:size:"),
        from->object, a, to->object, b, n);
    return 1;
}

static int add_fill(writer *w, span *in) {
    slot *to = take_handle(in, K_BUFFER);
    uint64_t first, count;
    int64_t value;
    uint32_t word;
    id encoder, pipeline;
    if (!to || !take_count(in, "the first element", &first) || !take_small(in, "the count", &count) || !take_int(in, &value)) return 0;
    if (first > to->size / 4 || count > to->size / 4 - first)
        return fail(E_OUT_OF_RANGE, "fill past the end of the buffer: elements %llu to %llu of %llu", (unsigned long long)first,
                    (unsigned long long)(first + count), (unsigned long long)(to->size / 4));
    if (count == 0) return 1;
    if (!(pipeline = builtin_pipeline("k_", (span){ "fill", 4 })) || !(encoder = compute(w))) return 0;
    word = (uint32_t)value;
    set_bytes(encoder, &word, 4, 0);
    set_buffer(encoder, to->object, first * 4, 1);
    to->used = w->seq;
    dispatch_builtin(encoder, pipeline, count, 1);
    return 1;
}

/* u name n from to: to[i] = f(from[i]); prefix says which family of kernels */
static int add_unary_of(writer *w, span *in, const char *prefix) {
    span name;
    uint64_t n;
    slot *a, *r;
    id encoder, pipeline;
    if (!take(in, &name) || !take_small(in, "the count", &n)) return 0;
    if (!(a = take_elements(in, w, "the source", n)) || !(r = take_elements(in, w, "the target", n))) return 0;
    if (!(pipeline = builtin_pipeline(prefix, name)) || !(encoder = compute(w))) return 0;
    if (n == 0) return 1;
    set_buffer(encoder, a->object, 0, 0);
    set_buffer(encoder, r->object, 0, 1);
    dispatch_builtin(encoder, pipeline, n, 1);
    return 1;
}

static int add_binary(writer *w, span *in, const char *prefix) {
    span name;
    uint64_t n;
    slot *a, *b, *r;
    id encoder, pipeline;
    if (!take(in, &name) || !take_small(in, "the count", &n)) return 0;
    if (!(a = take_elements(in, w, "the first source", n)) || !(b = take_elements(in, w, "the second source", n))
        || !(r = take_elements(in, w, "the target", n))) return 0;
    if (!(pipeline = builtin_pipeline(prefix, name)) || !(encoder = compute(w))) return 0;
    if (n == 0) return 1;
    set_buffer(encoder, a->object, 0, 0);
    set_buffer(encoder, b->object, 0, 1);
    set_buffer(encoder, r->object, 0, 2);
    dispatch_builtin(encoder, pipeline, n, 1);
    return 1;
}

static int add_scalar(writer *w, span *in, const char *prefix) {
    span name;
    uint64_t n;
    int64_t bits;
    uint32_t word;
    slot *a, *r;
    id encoder, pipeline;
    if (!take(in, &name) || !take_small(in, "the count", &n) || !take_int(in, &bits)) return 0;
    if (!(a = take_elements(in, w, "the source", n)) || !(r = take_elements(in, w, "the target", n))) return 0;
    if (!(pipeline = builtin_pipeline(prefix, name)) || !(encoder = compute(w))) return 0;
    if (n == 0) return 1;
    word = (uint32_t)bits;
    set_buffer(encoder, a->object, 0, 0);
    set_bytes(encoder, &word, 4, 1);
    set_buffer(encoder, r->object, 0, 2);
    dispatch_builtin(encoder, pipeline, n, 1);
    return 1;
}

static int add_axpy(writer *w, span *in) {
    uint64_t n;
    int64_t bits;
    uint32_t word;
    slot *x, *y, *r;
    id encoder, pipeline;
    if (!take_small(in, "the count", &n) || !take_int(in, &bits)) return 0;
    if (!(x = take_elements(in, w, "x", n)) || !(y = take_elements(in, w, "y", n)) || !(r = take_elements(in, w, "the target", n))) return 0;
    if (!(pipeline = builtin_pipeline("k_", (span){ "axpy", 4 })) || !(encoder = compute(w))) return 0;
    if (n == 0) return 1;
    word = (uint32_t)bits;
    set_bytes(encoder, &word, 4, 0);
    set_buffer(encoder, x->object, 0, 1);
    set_buffer(encoder, y->object, 0, 2);
    set_buffer(encoder, r->object, 0, 3);
    dispatch_builtin(encoder, pipeline, n, 1);
    return 1;
}

/* A buffer for what is between two steps. The command buffer keeps it as long as it needs it. */
static id scratch(uint64_t elements) {
    id made = raw_buffer(elements * 4);
    return made ? SEND(id)(made, SEL_("autorelease")) : 0;
}

/* Reduces n elements of from to one in to: each thread takes 1024 of them, again and again. */
static int reduce(id encoder, id pipeline, id from, id to, uint64_t n) {
    for (;;) {
        uint64_t groups = n <= REDUCE_CHUNK ? 1 : (n + REDUCE_CHUNK - 1) / REDUCE_CHUNK;
        uint32_t count = (uint32_t)n;
        id next = groups == 1 ? to : scratch(groups);
        if (next == 0) return 0;
        set_buffer(encoder, from, 0, 0);
        set_buffer(encoder, next, 0, 1);
        set_bytes(encoder, &count, 4, 2);
        dispatch_builtin(encoder, pipeline, groups, 1);
        if (groups == 1) return 1;
        from = next;
        n = groups;
    }
}

static int add_reduce(writer *w, span *in, const char *prefix) {
    span name;
    uint64_t n;
    slot *a, *r;
    id encoder, pipeline;
    if (!take(in, &name) || !take_small(in, "the count", &n)) return 0;
    if (!(a = take_elements(in, w, "the source", n)) || !(r = take_elements(in, w, "the target", 1))) return 0;
    if (!(pipeline = builtin_pipeline(prefix, name)) || !(encoder = compute(w))) return 0;
    return reduce(encoder, pipeline, a->object, r->object, n);
}

static int add_dot(writer *w, span *in) {
    uint64_t n;
    slot *a, *b, *r;
    id encoder, times, sum, products;
    if (!take_small(in, "the count", &n)) return 0;
    if (!(a = take_elements(in, w, "the first source", n)) || !(b = take_elements(in, w, "the second source", n))
        || !(r = take_elements(in, w, "the target", 1))) return 0;
    if (!(times = builtin_pipeline("b_", (span){ "mul", 3 })) || !(sum = builtin_pipeline("r_", (span){ "sum", 3 }))) return 0;
    if (!(encoder = compute(w))) return 0;
    if (n == 0) return reduce(encoder, sum, a->object, r->object, 0);
    if (!(products = scratch(n))) return 0;
    set_buffer(encoder, a->object, 0, 0);
    set_buffer(encoder, b->object, 0, 1);
    set_buffer(encoder, products, 0, 2);
    dispatch_builtin(encoder, times, n, 1);
    return reduce(encoder, sum, products, r->object, n);
}

/* rows x columns, both at least 1, and their product in elements. */
static int take_shape(span *in, uint64_t *a, uint64_t *b) {
    if (!take_small(in, "a matrix's side", a) || !take_small(in, "a matrix's side", b)) return 0;
    return *a > 0 && *b > 0 ? 1 : fail(E_OUT_OF_RANGE, "a matrix with no elements");
}

static int add_transpose(writer *w, span *in) {
    uint64_t rows, columns;
    uint32_t shape[2];
    slot *a, *r;
    id encoder, pipeline;
    if (!take_shape(in, &rows, &columns)) return 0;
    if (!(a = take_elements(in, w, "the source", rows * columns)) || !(r = take_elements(in, w, "the target", rows * columns))) return 0;
    if (a == r) return fail(E_BAD_REQUEST, "a matrix cannot be transposed in place");
    if (!(pipeline = builtin_pipeline("k_", (span){ "transpose", 9 })) || !(encoder = compute(w))) return 0;
    shape[0] = (uint32_t)rows;
    shape[1] = (uint32_t)columns;
    set_buffer(encoder, a->object, 0, 0);
    set_buffer(encoder, r->object, 0, 1);
    set_bytes(encoder, shape, 8, 2);
    dispatch_builtin(encoder, pipeline, columns, rows);
    return 1;
}

static id matrix(id object, uint64_t batch, uint64_t rows, uint64_t columns) {
    id shape = SEND(id, uint64_t, uint64_t, uint64_t, uint64_t, uint64_t, uint32_t)(CLASS("MPSMatrixDescriptor"),
        SEL_("matrixDescriptorWithRows:columns:matrices:rowBytes:matrixBytes:dataType:"), rows, columns, batch, columns * 4,
        rows * columns * 4, 0x10000000u | 32u /* float32 */);
    id made = SEND(id, id, id)(SEND(id)(CLASS("MPSMatrix"), SEL_("alloc")), SEL_("initWithBuffer:descriptor:"), object, shape);
    return made ? SEND(id)(made, SEL_("autorelease")) : 0;
}

/* to (rows x columns) = a (rows x inner) * b (inner x columns), by Metal Performance Shaders; with
   batched, that many of each, one after the other. */
static int add_matmul(writer *w, span *in, int batched) {
    uint64_t batch = 1, rows, inner, columns;
    slot *a, *b, *r;
    id times, ma, mb, mr;
    if (batched && !take_small(in, "the batch", &batch)) return 0;
    if (!take_shape(in, &rows, &inner) || !take_small(in, "a matrix's side", &columns)) return 0;
    if (columns == 0 || batch == 0) return fail(E_OUT_OF_RANGE, "a matrix with no elements");
    if (rows * inner > UINT64_MAX / batch || inner * columns > UINT64_MAX / batch || rows * columns > UINT64_MAX / batch)
        return fail(E_OUT_OF_RANGE, "matrices of more elements than there are numbers");
    if (!(a = take_elements(in, w, "the left matrix", batch * rows * inner)) || !(b = take_elements(in, w, "the right matrix", batch * inner * columns))
        || !(r = take_elements(in, w, "the target", batch * rows * columns))) return 0;
    if (r == a || r == b) return fail(E_BAD_REQUEST, "a product cannot be written over one of its matrices");
    if (!have_mps()) return fail(E_UNSUPPORTED, "Metal Performance Shaders does not run on this device");
    close_encoder(w);
    times = SEND(id, id, uint64_t, uint64_t, uint64_t)(SEND(id)(CLASS("MPSMatrixMultiplication"), SEL_("alloc")),
        SEL_("initWithDevice:resultRows:resultColumns:interiorColumns:"), S->device, rows, columns, inner);
    ma = matrix(a->object, batch, rows, inner);
    mb = matrix(b->object, batch, inner, columns);
    mr = matrix(r->object, batch, rows, columns);
    if (times == 0 || ma == 0 || mb == 0 || mr == 0) { objc_release(times); return fail(E_OUT_OF_MEMORY, "Metal gives no matrix product"); }
    SEND(void, uint64_t)(times, SEL_("setBatchStart:"), 0);
    SEND(void, uint64_t)(times, SEL_("setBatchSize:"), batch);
    SEND(void, id, id, id, id)(times, SEL_("encodeToCommandBuffer:leftMatrix:rightMatrix:resultMatrix:"), w->commands, ma, mb, mr);
    objc_release(times);
    return 1;
}

/* ---- scans, sorts and the rest ---- */

static void dispatch_groups(id encoder, id pipeline, uint64_t groups, uint64_t per_group) {
    triple grid = { groups, 1, 1 }, group = { per_group, 1, 1 };
    SEND(void, id)(encoder, SEL_("setComputePipelineState:"), pipeline);
    SEND(void, triple, triple)(encoder, SEL_("dispatchThreadgroups:threadsPerThreadgroup:"), grid, group);
}

/* A built-in kernel that must run in threadgroups of GROUP threads. */
static id grouped_pipeline(const char *prefix, span name) {
    id made = builtin_pipeline(prefix, name);
    if (made && SEND(uint64_t)(made, SEL_("maxTotalThreadsPerThreadgroup")) < GROUP) {
        fail(E_UNSUPPORTED, "this device cannot run the operation's %d threads together", GROUP);
        return 0;
    }
    return made;
}

/* The scan of n elements of from into to, in blocks of GROUP; the totals of the blocks are scanned
   the same way, and each block then takes in the total of those before it. */
static int scan(id encoder, id block, id offsets, id from, id to, uint64_t n, uint32_t inclusive) {
    uint64_t groups = (n + GROUP - 1) / GROUP;
    uint32_t p[2] = { (uint32_t)n, inclusive }, count = (uint32_t)n;
    id sums = scratch(groups);
    if (sums == 0) return 0;
    set_buffer(encoder, from, 0, 0);
    set_buffer(encoder, to, 0, 1);
    set_buffer(encoder, sums, 0, 2);
    set_bytes(encoder, p, 8, 3);
    dispatch_groups(encoder, block, groups, GROUP);
    if (groups == 1) return 1;
    if (!scan(encoder, block, offsets, sums, sums, groups, 1)) return 0;
    set_buffer(encoder, to, 0, 0);
    set_buffer(encoder, sums, 0, 1);
    set_bytes(encoder, &count, 4, 2);
    dispatch_groups(encoder, offsets, groups, GROUP);
    return 1;
}

static int take_type(span *in, char *type) {
    span f;
    if (!take(in, &f)) return 0;
    if (f.len != 1 || !strchr("fiu", f.at[0])) return fail(E_NOT_FOUND, "no type of element of that name; f32, i32 and u32 are");
    *type = f.at[0];
    return 1;
}

/* x op type inclusive n from to */
static int add_scan(writer *w, span *in) {
    span name;
    char type, prefix[8];
    int64_t inclusive;
    uint64_t n;
    slot *a, *r;
    id encoder, block, offsets;
    if (!take(in, &name) || !take_type(in, &type) || !take_int(in, &inclusive) || !take_small(in, "the count", &n)) return 0;
    if (n > UINT32_MAX - GROUP) return fail(E_OUT_OF_RANGE, "a scan of over %u elements", UINT32_MAX - GROUP);
    if (!(a = take_elements(in, w, "the source", n)) || !(r = take_elements(in, w, "the target", n))) return 0;
    snprintf(prefix, sizeof prefix, "x_%c_", type);
    if (!(block = grouped_pipeline(prefix, name))) return 0;
    snprintf(prefix, sizeof prefix, "xa_%c_", type);
    if (!(offsets = grouped_pipeline(prefix, name)) || !(encoder = compute(w))) return 0;
    if (n == 0) return 1;
    return scan(encoder, block, offsets, a->object, r->object, n, inclusive != 0);
}

/* o type descending n keys values (0 for none): a bitonic network, run as passes over pairs. */
static int add_sort(writer *w, span *in) {
    char type, name[2] = { 0, 0 };
    int64_t descending, values;
    uint64_t n, padded = 1, block, h;
    slot *k, *v = 0;
    id encoder, pipeline;
    if (!take_type(in, &type) || !take_int(in, &descending) || !take_small(in, "the count", &n)) return 0;
    if (n > (uint64_t)1 << 31) return fail(E_OUT_OF_RANGE, "a sort of over 2147483648 elements");
    if (!(k = take_elements(in, w, "the keys", n)) || !take_int(in, &values)) return 0;
    if (values != 0) {
        if (!(v = find(values))) return 0;
        if (v->kind != K_BUFFER) return fail(E_BAD_HANDLE, "handle %lld is a %s, not a buffer", (long long)values, kind_name(v->kind));
        if (v->size / 4 < n) return fail(E_OUT_OF_RANGE, "the values hold %llu elements of 4 bytes, and %llu are needed", (unsigned long long)(v->size / 4), (unsigned long long)n);
        if (v == k) return fail(E_BAD_REQUEST, "the keys and the values are one buffer");
        v->used = w->seq;
    }
    name[0] = type;
    if (!(pipeline = builtin_pipeline("o_", (span){ name, 1 })) || !(encoder = compute(w))) return 0;
    if (n < 2) return 1;
    while (padded < n) padded <<= 1;
    set_buffer(encoder, k->object, 0, 0);
    set_buffer(encoder, v ? v->object : k->object, 0, 1);
    for (block = 2; block <= padded; block <<= 1)
        for (h = block / 2; h >= 1; h /= 2) {
            uint32_t p[4] = { (uint32_t)n, (uint32_t)h, h == block / 2, (descending ? 1u : 0u) | (v ? 2u : 0u) };
            set_bytes(encoder, p, 16, 2);
            dispatch_builtin(encoder, pipeline, padded / 2, 1);
        }
    return 1;
}

/* i n buffer: buffer[i] = i */
static int add_indexes(writer *w, span *in) {
    uint64_t n;
    slot *r;
    id encoder, pipeline;
    if (!take_small(in, "the count", &n) || !(r = take_elements(in, w, "the target", n))) return 0;
    if (!(pipeline = builtin_pipeline("k_", (span){ "indexes", 7 })) || !(encoder = compute(w))) return 0;
    if (n == 0) return 1;
    set_buffer(encoder, r->object, 0, 0);
    dispatch_builtin(encoder, pipeline, n, 1);
    return 1;
}

/* g name n from to: to[0] = the index of the least or greatest, as uint32; 4294967295 for none */
static int add_arg(writer *w, span *in) {
    span name;
    uint64_t n, groups;
    slot *a, *r;
    id encoder, first, again, out, from, next;
    uint32_t count;
    if (!take(in, &name) || !take_small(in, "the count", &n)) return 0;
    if (!(a = take_elements(in, w, "the source", n)) || !(r = take_elements(in, w, "the target", 1))) return 0;
    if (!(first = builtin_pipeline("g_", name)) || !(again = builtin_pipeline("gg_", name))
        || !(out = builtin_pipeline("k_", (span){ "arg_out", 7 })) || !(encoder = compute(w))) return 0;
    from = a->object;
    for (;;) {
        groups = n <= REDUCE_CHUNK ? 1 : (n + REDUCE_CHUNK - 1) / REDUCE_CHUNK;
        count = (uint32_t)n;
        if (!(next = scratch(groups * 2))) return 0;
        set_buffer(encoder, from, 0, 0);
        set_buffer(encoder, next, 0, 1);
        set_bytes(encoder, &count, 4, 2);
        dispatch_builtin(encoder, from == a->object ? first : again, groups, 1);
        from = next;
        n = groups;
        if (groups == 1) break;
    }
    set_buffer(encoder, from, 0, 0);
    set_buffer(encoder, r->object, 0, 1);
    dispatch_builtin(encoder, out, 1, 1);
    return 1;
}

/* q rows columns from to: each row of to is the softmax of that row of from */
static int add_softmax(writer *w, span *in) {
    uint64_t rows, columns;
    uint32_t c;
    slot *a, *r;
    id encoder, pipeline;
    if (!take_shape(in, &rows, &columns)) return 0;
    if (!(a = take_elements(in, w, "the source", rows * columns)) || !(r = take_elements(in, w, "the target", rows * columns))) return 0;
    if (!(pipeline = grouped_pipeline("k_", (span){ "softmax", 7 })) || !(encoder = compute(w))) return 0;
    c = (uint32_t)columns;
    set_buffer(encoder, a->object, 0, 0);
    set_buffer(encoder, r->object, 0, 1);
    set_bytes(encoder, &c, 4, 2);
    dispatch_groups(encoder, pipeline, rows, GROUP);
    return 1;
}

/* v rows columns a x to: to (rows) = a (rows x columns) times x (columns) */
static int add_matvec(writer *w, span *in) {
    uint64_t rows, columns, most;
    uint32_t c;
    slot *a, *x, *r;
    id encoder, pipeline;
    triple grid, group;
    if (!take_shape(in, &rows, &columns)) return 0;
    if (!(a = take_elements(in, w, "the matrix", rows * columns)) || !(x = take_elements(in, w, "the vector", columns))
        || !(r = take_elements(in, w, "the target", rows))) return 0;
    if (r == a || r == x) return fail(E_BAD_REQUEST, "a product cannot be written over one of its factors");
    if (!(pipeline = builtin_pipeline("k_", (span){ "matvec", 6 })) || !(encoder = compute(w))) return 0;
    most = SEND(uint64_t)(pipeline, SEL_("maxTotalThreadsPerThreadgroup"));
    if (SEND(uint64_t)(pipeline, SEL_("threadExecutionWidth")) != 32 || most < 32)
        return fail(E_UNSUPPORTED, "this device's SIMD groups are not 32 threads wide");
    c = (uint32_t)columns;
    set_buffer(encoder, a->object, 0, 0);
    set_buffer(encoder, x->object, 0, 1);
    set_buffer(encoder, r->object, 0, 2);
    set_bytes(encoder, &c, 4, 3);
    grid = (triple){ 32, rows, 1 };
    group = (triple){ 32, most / 32, 1 };
    SEND(void, id)(encoder, SEL_("setComputePipelineState:"), pipeline);
    dispatch(encoder, grid, group);
    return 1;
}

/* h texture: makes every mip level from level 0 */
static int add_mipmaps(writer *w, span *in) {
    slot *t = take_handle(in, K_TEXTURE);
    const pixel *p = 0;
    static const char *const formats[] = { "r8unorm", "rgba8unorm", "bgra8unorm", "r32uint", "r32sint", "r32float", "rgba16float", "rgba32float" };
    size_t i;
    if (!t) return 0;
    for (i = 0; i < 8 && !p; i++) {
        const pixel *q = find_pixel((span){ formats[i], strlen(formats[i]) });
        if (q && q->format == t->format) p = q;
    }
    if (p == 0 || p->filter == 0 || (p->filter == 2 && !SEND(_Bool)(S->device, SEL_("supports32BitFloatFiltering"))))
        return fail(E_UNSUPPORTED, "mipmaps cannot be made of a texture of this format on this device");
    if (t->levels < 2) return 1;
    if (!blit(w)) return 0;
    t->used = w->seq;
    SEND(void, id)(w->blit, SEL_("generateMipmapsForTexture:"), t->object);
    return 1;
}

static int add_command(writer *w, span in) {
    span kind;
    int ok;
    if (!take(&in, &kind)) return 0;
    if (kind.len != 1) return fail(E_BAD_REQUEST, "malformed command");
    switch (kind.at[0]) {
    case 'd': ok = add_dispatch(w, &in); break;
    case 'c': ok = add_copy(w, &in); break;
    case 'f': ok = add_fill(w, &in); break;
    case 'u': ok = add_unary_of(w, &in, "u_"); break;
    case 'b': ok = add_binary(w, &in, "b_"); break;
    case 's': ok = add_scalar(w, &in, "s_"); break;
    case 'r': ok = add_reduce(w, &in, "r_"); break;
    case 'U': ok = add_unary_of(w, &in, "iu_"); break;
    case 'B': ok = add_binary(w, &in, "ib_"); break;
    case 'S': ok = add_scalar(w, &in, "is_"); break;
    case 'R': ok = add_reduce(w, &in, "ir_"); break;
    case 'k': ok = add_unary_of(w, &in, "cv_"); break;
    case 'a': ok = add_axpy(w, &in); break;
    case 'p': ok = add_dot(w, &in); break;
    case 't': ok = add_transpose(w, &in); break;
    case 'm': ok = add_matmul(w, &in, 0); break;
    case 'n': ok = add_matmul(w, &in, 1); break;
    case 'x': ok = add_scan(w, &in); break;
    case 'o': ok = add_sort(w, &in); break;
    case 'i': ok = add_indexes(w, &in); break;
    case 'g': ok = add_arg(w, &in); break;
    case 'q': ok = add_softmax(w, &in); break;
    case 'v': ok = add_matvec(w, &in); break;
    case 'h': ok = add_mipmaps(w, &in); break;
    default: return fail(E_BAD_REQUEST, "malformed command");
    }
    return ok && ends(&in);
}

static int64_t gpu_time(id commands) {
    double from = SEND(double)(commands, SEL_("GPUStartTime")), to = SEND(double)(commands, SEL_("GPUEndTime"));
    return to > from ? (int64_t)((to - from) * 1e9) : 0;
}

/* Writes every command, and only when all are right starts them, in order. mode: RUN replies when
   they are done, SUBMIT at once with a handle, RUN_FOR when done or, after a time, with a handle. */
enum { RUN, SUBMIT, RUN_FOR };

static void do_run(span *in, int mode) {
    writer w = { 0 };
    slot *s = 0;
    int number = 0;
    int64_t ms = -1;
    sweep();
    if (mode == RUN_FOR) {
        if (!take_int(in, &ms)) return;
        if (ms < 0) { fail(E_OUT_OF_RANGE, "a time of %lld ms", (long long)ms); return; }
    }
    if (mode != RUN && (s = new_slot()) == 0) return;
    if (S->flight_count == S->flight_room) {
        size_t room = S->flight_room ? S->flight_room * 2 : 16;
        flight *grown = (flight *)realloc(S->flights, room * sizeof *grown);
        if (grown == 0) { fail(E_OUT_OF_MEMORY, "out of memory"); return; }
        S->flights = grown;
        S->flight_room = room;
    }
    w.commands = SEND(id)(S->queue, SEL_("commandBuffer"));
    if (w.commands == 0) { fail(E_OUT_OF_MEMORY, "Metal gives no command buffer"); return; }
    w.seq = ++S->seq;
    while (in->len > 0 && S->error == E_NONE) {
        span command;
        number++;
        if (take(in, &command)) add_command(&w, command);
    }
    close_encoder(&w);
    if (S->error != E_NONE) { put_int(&S->info, number); return; }  /* never committed, so never run */
    SEND(void)(w.commands, SEL_("commit"));
    if (mode == RUN || (mode == RUN_FOR && done_within(w.commands, ms))) {
        if (run_ended(w.commands)) S->value = gpu_time(w.commands);
        return;  /* the slot set aside, if any, stays free */
    }
    S->flights[S->flight_count++] = (flight){ objc_retain(w.commands), w.seq };
    s->seq = w.seq;
    fill_slot(s, K_RUN, objc_retain(w.commands));
    if (mode == RUN_FOR) fail(E_TIMEOUT, "the run took over %lld ms; it goes on, and value is its handle for wait", (long long)ms);
}

/* With ms below 0, as long as it takes. A run that is not done in time keeps its handle. */
static void wait_run(span *in, int64_t ms) {
    slot *s = take_handle(in, K_RUN);
    if (!s || !ends(in)) return;
    if (!done_within(s->object, ms)) { fail(E_TIMEOUT, "the run is not done after %lld ms", (long long)ms); return; }
    if (run_ended(s->object)) S->value = gpu_time(s->object);
    free_slot(s);
    sweep();
}

static void do_wait(span *in) { wait_run(in, -1); }

static void do_wait_for(span *in) {
    int64_t ms;
    if (!take_int(in, &ms)) return;
    if (ms < 0) { fail(E_OUT_OF_RANGE, "a time of %lld ms", (long long)ms); return; }
    wait_run(in, ms);
}

static void do_free(span *in) {
    while (in->len > 0) {
        int64_t handle;
        slot *s;
        if (!take_int(in, &handle) || !(s = find(handle))) return;
        free_slot(s);
        S->value++;
    }
}

/* ---- the one way in ---- */

silica_gpu_bytes silica_gpu_op(int64_t op, int64_t id_number, const uint8_t *args_ptr, uint64_t args_len);

silica_gpu_bytes silica_gpu_op(int64_t op, int64_t id_number, const uint8_t *args_ptr, uint64_t args_len) {
    silica_gpu_bytes out = { 0, 0, 0, 0 };
    span in = { (const char *)args_ptr, args_len };
    buffer reply = { 0 };
    void *pool;
    if (!begin()) return out;
    pool = objc_autoreleasePoolPush();
    /* Set aside before anything is done, so that what was made is always told. */
    reserve(&reply, 1024);
    reserve(&S->info, 512);
    reserve(&S->text, 1024);
    if (reply.failed || S->info.failed || S->text.failed) { free(reply.at); objc_autoreleasePoolPop(pool); return out; }
    if (have_device()) switch (op) {
    case OP_DEVICE: if (ends(&in)) do_device(); break;
    case OP_NEW_BUFFER: do_new_buffer(&in); break;
    case OP_BUFFER_OF: do_buffer_of(&in); break;
    case OP_WRITE: do_write(&in); break;
    case OP_READ: do_read(&in); break;
    case OP_LOAD_FILE: do_load_file(&in); break;
    case OP_SAVE_FILE: do_save_file(&in); break;
    case OP_COMPILE: do_compile(&in); break;
    case OP_LOAD_LIBRARY: do_load_library(&in); break;
    case OP_FUNCTIONS: do_functions(&in); break;
    case OP_KERNEL: do_kernel(&in); break;
    case OP_NEW_TEXTURE: do_new_texture(&in); break;
    case OP_WRITE_TEXTURE: do_write_texture(&in); break;
    case OP_READ_TEXTURE: do_read_texture(&in); break;
    case OP_RUN: do_run(&in, RUN); break;
    case OP_SUBMIT: do_run(&in, SUBMIT); break;
    case OP_WAIT: do_wait(&in); break;
    case OP_FREE: do_free(&in); break;
    case OP_WAIT_FOR: do_wait_for(&in); break;
    case OP_RUN_FOR: do_run(&in, RUN_FOR); break;
    case OP_NEW_SAMPLER: do_new_sampler(&in); break;
    case OP_NEW_TEXTURE_OF: do_new_texture_of(&in); break;
    case OP_WRITE_TEXTURE_LEVEL: do_write_texture_level(&in); break;
    case OP_READ_TEXTURE_LEVEL: do_read_texture_level(&in); break;
    default: fail(E_BAD_REQUEST, "no such operation"); break;
    }
    if (S->error != E_NONE && op != OP_FREE && op != OP_SAVE_FILE && !(op == OP_RUN_FOR && S->error == E_TIMEOUT)) S->value = 0;
    if (S->error != E_NONE) clear(&S->data);
    put_int(&reply, id_number);
    put_int(&reply, op);
    put_int(&reply, S->error);
    put_int(&reply, S->value);
    put_field(&reply, S->text.at, S->text.len);
    put_field(&reply, S->info.at, S->info.len);
    put(&reply, S->data.at, S->data.len);
    /* A large read does not stay in memory. */
    if (S->data.cap > 1 << 20) { free(S->data.at); memset(&S->data, 0, sizeof S->data); }
    objc_autoreleasePoolPop(pool);
    if (reply.failed) { free(reply.at); return out; }
    out.text_ptr = (const uint8_t *)reply.at;
    out.text_len = reply.len;
    return out;
}
