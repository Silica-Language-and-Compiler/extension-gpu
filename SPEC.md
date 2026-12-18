# The extension-gpu Specification

## 1. Introduction

### 1.1 Overview

`extension-gpu` runs computations on a Mac's GPU from Silica, through Metal. It has two modules:

- **`gpu`**: pure. Sends requests to the worker, writes the commands a run is made of, decodes replies, and turns numbers into bytes and back.
- **`dangerous_gpu`**: the FFI worker, over the C wrapper `silica_gpu.c`.

It is for computing, not for drawing to a window. "Silica §N" is the language specification (`silica spec`), and "FFI §N" its `silica_ffi_wrapper_specification.md`.

### 1.2 Design Principles

- **Data stays on the GPU.** A program holds handles. Only what it asks to read crosses into Silica.
- **Checked before Metal sees it.** Metal ends the whole process when it is called wrongly. The wrapper checks every request first, and a wrong one is a reply with `ok: false`.
- **All or nothing.** A run with a wrong command runs none of its commands.
- **Fail soft, never silent.** Every request gets a reply, with Metal's own words when there are any.

### 1.3 Supported Compilers and Targets

Compiler 999887 or later; `macos-applesilicon` only. On any other target the C wrapper does not compile, and says why.

### 1.4 Installation

`silica install gpu` unpacks into `./ext/gpu/`, and the CLI builds the C wrapper from there. Nothing else is needed: Metal is part of macOS, and kernels are compiled while the program runs. A project must not have modules of its own named `gpu` or `dangerous_gpu`.

## 2. Modules

| Module | Effects | Exports |
|--------|---------|---------|
| `gpu` | `concurrency` inside the requests (§3.4), `mem(normal)` and `transport` inside some others; otherwise pure | §3.4, §3.5, §4 |
| `dangerous_gpu` | `external_danger`, `concurrency` | `worker/2` |

## 3. The Worker Protocol

### 3.1 Starting the Worker

```silica
_w: dangerous_actor_ref <- spawn_dangerous_registered(0, dangerous_gpu@worker, :dangerous_gpu_worker, stack_policy(0, :release_on_return), state_policy(:keep_state_area));
```

The requests go to the name `:dangerous_gpu_worker`. The worker takes one request at a time, in order, on a thread of its own, so waiting for the GPU holds up no other actor. A module that uses `dangerous_gpu` must be named `dangerous_*` (FFI §3.1); one that uses only `gpu` need not be.

**More workers.** Every request has a twin with `_on` after its name, which takes the worker's name first: `gpu@read_on(:dangerous_gpu_worker_2, me, 6, buffer, 0, 4000)`. The name is `:dangerous_gpu_worker`, or `:dangerous_gpu_worker_2` to `:dangerous_gpu_worker_8`: the compiler accepts only a name it can see in the source (E4049), so `gpu` spells out these eight. For any other name nothing is sent and the function gives `false`. Spawn each worker under its name as above. Workers run side by side, each with its own command queue, and a handle belongs to the worker that gave it (§3.2).

### 3.2 Handles

A buffer, texture, sampler, library, kernel or submitted run is named by its **handle**, an `int64` above 0, which is the `value` of the reply that made it. A handle is good until `gpu@free`, belongs to the worker that gave it, and is never given out twice: using a freed one is `:bad_handle`. When the worker ends, everything it held is released, and its handles are dead.

### 3.3 Replies

The reply is `(:gpu_reply, raw)`. `raw` is external-danger-touched: the handler that receives it must re-create it before anything else (FFI §7.7), with a `max_bytes` larger than the most it reads at once. Do not ask for `utf8`. Then `gpu@decode` gives:

```silica
{ id: int64, op: atom, ok: boolean, error: atom, value: int64, error_text: string, info: string, data: string }
```

| Field | Meaning |
|-------|---------|
| `id` | The request's id; -1 when the reply is malformed |
| `op` | The function that asked, such as `:read`. `kernel_with` answers as `:kernel` |
| `ok` | Whether it worked |
| `error` | `:none` when ok, or why not (§6) |
| `value` | By request (§3.4); 0 on failure, unless §3.4 says otherwise |
| `error_text` | The failure in words. For `compile`, all that the Metal compiler said |
| `info` | More, for the requests that say so; read it with the function they name |
| `data` | Bytes, of `read`, `read_texture` and `read_texture_level` only |

### 3.4 Requests

Each takes `reply_to: actor_ref` and `id: int64` first (left out below), sends the request, and gives `true` when it was queued. Offsets, lengths and sizes are `int64`s, in bytes unless the name says otherwise.

**Device**

| Function | `value` and `info` |
|----------|--------------------|
| `device_info()` | `gpu@device_of(info)`: §4 |

**Buffers**

| Function | Does | `value` |
|----------|------|---------|
| `new_buffer(byte_count)` | Makes a buffer of zeros | Its handle |
| `buffer_of(data: string)` | Makes a buffer holding `data` | Its handle |
| `write(buffer, offset, data: string)` | Writes `data` into it | Bytes written |
| `read(buffer, offset, byte_count)` | The bytes are the reply's `data` | Bytes read |
| `load_file(path: string, offset, byte_count)` | Makes a buffer from part of a file; `byte_count` -1 for all from `offset` on. `gpu@length_of(info)`: how many bytes it holds | Its handle |
| `save_file(buffer, offset, byte_count, path: string)` | Writes part of a buffer to a file, which is made (mode 0666, less the umask) or emptied first. On failure part of it may be written | Bytes written, also on failure |

**Kernels**

| Function | Does | `value` |
|----------|------|---------|
| `compile(source: string, math: atom)` | Compiles Metal Shading Language. `math` is `:safe`, or `:fast`, which supposes that nothing is NaN or infinite. `info` holds the warnings, if any | The library's handle |
| `load_library(path: string)` | Loads a `.metallib` file | The library's handle |
| `functions(library)` | `gpu@names(info)`: its functions' names | How many |
| `kernel(library, name: string)` | Makes a kernel ready to run. `gpu@kernel_of(info)`: its limits (§4) | The kernel's handle |
| `kernel_with(library, name: string, constants: string)` | The same, with function constants (§3.5) | The kernel's handle |

A kernel may use buffers, threadgroup memory, samplers, and `texture2d`, `texture2d_array` or `texture3d` textures, and arrays of textures or samplers (`array<texture2d<float>, 3> t [[texture(0)]]` takes indexes 0 to 2). One that uses anything else (a buffer whose struct holds pointers or textures, an argument buffer) is `:unsupported`. The library may be freed once its kernels are made.

**Textures**

| Function | Does | `value` |
|----------|------|---------|
| `new_texture(format: atom, width, height, depth)` | Makes a texture of one mip level, 2D when `depth` is 1, else 3D. Its contents are undefined until written | Its handle |
| `new_texture_of(shape: string)` | Makes the texture that `gpu@texture_shape(format, kind, width, height, depth, levels)` describes. `kind` is `:texture2d`, `:texture2d_array` or `:texture3d`; `depth` is the depth of a 3D texture, the layers of an array (1 to 2048), and 1 for a 2D one; `levels` is how many mip levels, 0 for all of them down to 1 × 1 | Its handle |
| `write_texture(texture, data: string)` | Writes all of level 0: row after row, then the next layer of an array or 3D texture, without gaps | Bytes written |
| `read_texture(texture)` | Reads all of level 0, the same way, as `data` | Bytes read |
| `write_texture_level(texture, level, layer, data: string)` | Writes one level of one layer: `layer` is 0 unless the texture is an array. Each side of level `n` is the side of level 0 halved `n` times, and at least 1; a 3D texture's level holds all its depth | Bytes written |
| `read_texture_level(texture, level, layer)` | Reads one level of one layer, the same way, as `data` | Bytes read |
| `new_sampler(filter: atom, mip_filter: atom, address: atom)` | Makes a sampler for `bind_sampler`, with normalized coordinates. `filter` is `:nearest` or `:linear`; `mip_filter` is `:none`, `:nearest` or `:linear`; `address` is `:clamp_to_edge`, `:mirror_clamp_to_edge`, `:repeat`, `:mirror_repeat` or `:clamp_to_zero` | Its handle |

Formats, and the bytes each pixel takes: `:r8unorm` 1, `:rgba8unorm` 4, `:bgra8unorm` 4, `:r32uint` 4, `:r32sint` 4, `:r32float` 4, `:rgba16float` 8, `:rgba32float` 16. The kernel's texture must match: `texture2d`, `texture2d_array` or `texture3d` as the texture was made, of `uint` for `:r32uint`, `int` for `:r32sint`, and `float` or `half` for the others. `:bgra8unorm` cannot be `access::read_write`. Sampling with `:linear` needs a format that filters: not `:r32uint` or `:r32sint`, and `:r32float` and `:rgba32float` only where the device filters 32-bit floats (every Apple silicon Mac does).

**Running**

| Function | Does | `value` |
|----------|------|---------|
| `run(commands: string)` | Runs the commands (§3.5) in order, and replies when the last is done | Nanoseconds the GPU took |
| `run_for(commands: string, timeout_ms)` | The same, but when they are not done within `timeout_ms` milliseconds replies `:timeout`; the run goes on, as a submitted run | Nanoseconds the GPU took; on `:timeout`, the run's handle |
| `submit(commands: string)` | Starts them, and replies at once | The run's handle |
| `wait(submitted)` | Replies when a submitted run is done, and frees its handle | Nanoseconds the GPU took |
| `wait_for(submitted, timeout_ms)` | The same, but replies `:timeout` when it is not done within `timeout_ms` milliseconds; the handle then stays good | Nanoseconds the GPU took |
| `free(handle)` | Frees whatever the handle names. A run that still uses it is not disturbed | 1 |

When a command is wrong, `run`, `run_for` and `submit` run nothing, and `gpu@failed_command(info)` says which, counting from 1; it is 0 when the failure was the GPU's. With `submit`, a failure on the GPU is told by `wait`.

**Timeouts.** Metal cannot stop a run once it has started, so a timeout gives the program back control, not the GPU. A run that timed out goes on until it ends; `wait_for` and `wait` tell when. Until then, reading, writing or saving what it uses waits for it, without a time limit (below).

**Submitted runs and the CPU.** Reading, writing or saving a buffer or texture first waits for the submitted runs that use it, so it never sees half a result. Others are not waited for. A program can so prepare one buffer while the GPU works on another.

### 3.5 Commands, Bindings and Constants

These are pure functions that give a `string`. Join several with `concat`; the order is the order they run in, and each sees what those before it wrote.

**Your own kernels**

| Command | Runs the kernel |
|---------|-----------------|
| `dispatch(kernel, count, bindings: string)` | once for each of `count` threads |
| `dispatch_2d(kernel, width, height, bindings: string)` | once for each thread of a grid |
| `dispatch_3d(kernel, x, y, z, gx, gy, gz, bindings: string)` | over an x × y × z grid, in threadgroups of gx × gy × gz; 0, 0, 0 for a size that suits the kernel |

The grid need not be a multiple of the threadgroup. A side of 0 runs nothing.

| Binding | Gives the kernel |
|---------|------------------|
| `bind_buffer(index, buffer, offset)` | `[[buffer(index)]]`: a buffer, from `offset` on: a multiple of 4, and of the parameter type's alignment |
| `bind_bytes(index, data: string)` | `[[buffer(index)]]`: 1 to 4096 bytes, for a `constant` parameter |
| `bind_f32(index, x: float32)` | The same, for one `float` |
| `bind_i32(index, n: int64)` | The same, for one `int` or `uint` |
| `bind_texture(index, texture)` | `[[texture(index)]]`: the whole texture, which reads and writes level 0 unless the kernel names a level |
| `bind_texture_level(index, texture, level)` | `[[texture(index)]]`: one mip level, as a texture of its own; all the layers of an array |
| `bind_sampler(index, sampler)` | `[[sampler(index)]]`, index 0 to 15 |
| `bind_memory(index, byte_count)` | `[[threadgroup(index)]]`: memory for each threadgroup, rounded up to 16 bytes |

Everything the kernel uses must be bound, and a buffer must hold at least one of what its parameter points to. **How far a kernel reaches into a buffer is not checked**: see §7.

| Constant | For `constant T name [[function_constant(index)]]` of type |
|----------|---|
| `constant_f32(index, x: float32)` | `float` |
| `constant_i32(index, n: int64)` | `int` |
| `constant_u32(index, n: int64)` | `uint` |
| `constant_boolean(index, flag: boolean)` | `bool` |

**Ready-made, on buffers of `float32`.** `count` is in elements, from the start of each buffer. The target of an element-by-element command may be one of its sources.

| Command | Does |
|---------|------|
| `map(op: atom, count, source, target)` | `target[i] = op(source[i])`. `:neg :abs :sqrt :exp :log :sin :cos :tanh :square :reciprocal :floor :ceil :round :sign :relu :sigmoid`. `:round` takes halves to the even number |
| `map_with(op: atom, count, source, x: float32, target)` | `target[i] = op(source[i], x)`. `:add :sub :mul :div :min :max :pow`, and `:rsub` (x - source[i]) and `:rdiv` (x / source[i]) |
| `zip(op: atom, count, a, b, target)` | `target[i] = op(a[i], b[i])`. `:add :sub :mul :div :min :max :pow` |
| `axpy(count, alpha: float32, x, y, target)` | `target[i] = alpha * x[i] + y[i]` |
| `reduce(op: atom, count, source, target)` | `target[0]` = the `:sum`, `:product`, `:min` or `:max`. Of no elements: 0, 1, infinity, -infinity. `:min` and `:max` pass over NaN |
| `dot(count, a, b, target)` | `target[0]` = the sum of `a[i] * b[i]` |
| `transpose(rows, columns, source, target)` | `target` (columns × rows) = `source` (rows × columns), another buffer |
| `matmul(rows, inner, columns, a, b, target)` | `target` (rows × columns) = `a` (rows × inner) × `b` (inner × columns). `target` is another buffer. By Metal Performance Shaders; `:unsupported` where `device_of(info).matmul` is false |
| `matmul_batch(batch, rows, inner, columns, a, b, target)` | `batch` products of that shape at once: each buffer holds `batch` matrices, one right after the other. As `matmul` otherwise |
| `matvec(rows, columns, a, x, target)` | `target` (rows) = `a` (rows × columns) × `x` (columns). `target` is another buffer. Needs no Metal Performance Shaders |
| `softmax(rows, columns, source, target)` | Each row of `target` is the softmax of that row of `source`: `exp(x - max) / sum`. The target may be the source. A NaN makes its row NaN; a row of only -infinity is NaN |
| `argmin(count, source, target)` | `target[0]` = the index of the least element, as `uint32`: the first when several are equal. NaN is passed over; 4294967295 when there is no number (also for no elements) |
| `argmax(count, source, target)` | The same for the greatest |
| `scan(type, op, inclusive: boolean, count, source, target)` | Prefix scan: `target[i]` = `op` of `source[0]` to `source[i]`, or with `inclusive` false of `source[0]` to `source[i - 1]`, so `target[0]` is the identity. `type` is `:f32`, `:i32` or `:u32`; `op` is `:sum`, `:product`, `:min` or `:max`. The target may be the source. Integers wrap; `:min` and `:max` of `:f32` pass over NaN. Up to 4294967040 elements |
| `sort(type, descending: boolean, count, keys)` | Sorts `count` elements in place. `type` is `:f32`, `:i32` or `:u32`. `-0.0` is before `0.0`; NaN is after infinity (before -infinity when its sign bit is set). Not stable. Up to 2147483648 elements |
| `sort_by_key(type, descending: boolean, count, keys, values)` | The same, and moves each 4-byte element of `values`, another buffer, with its key. With `indexes` first, `values` says where each key came from |
| `indexes(buffer, count)` | `buffer[i]` = i, as `uint32` |

**Ready-made, on buffers of `int32`.** As those on `float32`. Integers wrap; `x / 0` and `x rem 0` are 0, and dividing the least `int32` by -1 gives it back.

| Command | Does |
|---------|------|
| `map_i32(op: atom, count, source, target)` | `:neg :abs :square :sign :bit_not` |
| `map_with_i32(op: atom, count, source, n, target)` | `target[i] = op(source[i], n)`: the ops of `zip_i32`, and `:rsub` and `:rdiv` |
| `zip_i32(op: atom, count, a, b, target)` | `:add :sub :mul :div :rem :min :max :bit_and :bit_or :bit_xor :shift_left :shift_right`. `:div` and `:rem` round toward 0; shifts take the low 5 bits of the count, and `:shift_right` keeps the sign |
| `reduce_i32(op: atom, count, source, target)` | `target[0]` = the `:sum`, `:product`, `:min` or `:max` |
| `convert(op: atom, count, source, target)` | `:f32_to_i32` and `:f32_to_u32` round toward 0, take NaN to 0 and stop at the type's least and greatest; `:i32_to_f32` and `:u32_to_f32` round to the nearest `float32` |

A matrix is stored row after row, without gaps.

**Memory**

| Command | Does |
|---------|------|
| `copy(source, source_offset, target, target_offset, byte_count)` | Copies bytes. All three numbers are multiples of 4. Within one buffer the two ranges must not overlap |
| `fill_f32(buffer, first, count, x: float32)` | Sets `count` elements, from element `first` on |
| `fill_i32(buffer, first, count, n: int64)` | The same for `int32` or `uint32` |

**Textures**

| Command | Does |
|---------|------|
| `generate_mipmaps(texture)` | Makes every mip level from level 0, each from the one before it. `:unsupported` for formats that do not filter (see §3.4) |

### 3.6 On the Wire

Needed only to send requests without `gpu`. A field is `<decimal length>:<bytes>`, and a number is a field in decimal. The request is `(:gpu_request, reply_to, id, op, args)`: `op` is the number of the request in the order of the requests in `gpu.silica`'s `op_code`, and `args` its arguments as fields in the order above (`math` as 1 for `:fast`, else 0). A run's `args` are its commands, each a field that holds fields; `run_for` and `wait_for` put `timeout_ms` first. `raw` is six fields (id, op, error, value, error_text, info) and then `data` as it is.

## 4. Other Functions of `gpu`

| Function | Result |
|----------|--------|
| `decode(raw: string)` | The reply (§3.3). Never fails: see `id` |
| `device_of(info: string)` | `{ name: string, apple_family: int64, max_buffer_bytes: int64, working_set_bytes: int64, allocated_bytes: int64, max_group_threads: int64, max_group_memory_bytes: int64, unified_memory: boolean, matmul: boolean }`. `working_set_bytes` is how much the GPU can use at once and stay fast |
| `kernel_of(info: string)` | `{ max_group_threads: int64, simd_width: int64, group_memory_bytes: int64 }` |
| `names(info: string)` | `List[string, mem(normal)]` |
| `failed_command(info: string) -> int64` | §3.4 |
| `length_of(info: string) -> int64` | The bytes of a buffer `load_file` made |
| `texture_shape(format, kind, width, height, depth, levels) -> string` | §3.4 |
| `f32_bytes(xs: List[float64, mem(normal)]) -> string` | The numbers, rounded to `float32`, as bytes for a buffer |
| `f32_list(data: string) -> List[float64, mem(normal)]` | The other way round |
| `f32_at(data: string, i: int64) -> float32` | Element `i`; 0.0 when there is none |
| `i32_bytes(xs: List[int64, mem(normal)]) -> string` | The low 32 bits of each |
| `i32_list(data: string) -> List[int64, mem(normal)]` | The other way round, signed |
| `i32_at(data: string, i: int64) -> int64` | Element `i`; 0 when there is none |
| `u32_at(data: string, i: int64) -> int64` | The same, unsigned |
| `decimal(n: int64) -> string` | `n` in decimal |

## 5. Examples

In the repository: [`examples/mandelbrot`](examples/mandelbrot/dangerous_mandelbrot.silica), a kernel of its own, and [`examples/linear_regression`](examples/linear_regression/dangerous_linear_regression.silica), the ready-made commands over a million points. The part that uses the GPU is this:

```silica
1 -> gpu@buffer_of(me, 2, data);                                        // value: the buffer
2 -> gpu@compile(me, 3, source(), :safe);                               // value: the library
3 -> gpu@kernel(me, 4, s.library, "scale");                             // value: the kernel
4 -> gpu@run(me, 5, gpu@dispatch(s.kernel, 1000, concat(gpu@bind_buffer(0, s.buffer, 0), gpu@bind_f32(1, 2.5))));
5 -> gpu@read(me, 6, s.buffer, 0, 4000);                                // data: the results
```

## 6. Errors

| `error` | Meaning |
|---------|---------|
| `:none` | It worked |
| `:no_device` | This Mac offers no GPU to the program |
| `:bad_request` | The request makes no sense, such as a binding left out |
| `:bad_handle` | No such handle, one that was freed, or one of another kind |
| `:out_of_range` | An offset, length, index or size that does not fit |
| `:out_of_memory` | No memory for it |
| `:compile_error` | The source, library or kernel does not compile |
| `:not_found` | No function, or ready-made operation, of that name |
| `:gpu_error` | The GPU stopped the run. Do not count on it to tell of a kernel that reaches outside its buffers (§7) |
| `:io_error` | The file could not be read or written |
| `:unsupported` | This device, or this extension, does not do that |
| `:timeout` | `run_for` or `wait_for` ran out of time; the run goes on |
| `:bad_reply` | `decode` was given something that is not a reply |

A reply that could not be made for want of memory is an empty `raw`, which decodes as `:bad_reply`.

## 7. Limits

- **A kernel can reach outside its buffers**, as C can. What it then reads or writes is undefined, it may be another buffer of the same program, and usually nothing reports it: a read 16 GB past the end of a buffer was seen to answer `ok`. Check indexes in the kernel.
- Nothing here stops a kernel that never ends: Metal has no way to. macOS may, with `:gpu_error`. `run_for` and `wait_for` let the worker answer meanwhile, but reading what such a run uses waits for it, and the screen may stall.
- Metal has no `float64`. All ready-made commands are `float32`.
- A kernel whose position is one number (`uint`) takes `dispatch`. With a grid of two or three sides it is given only the first; this is not noticed.
- Data crosses into Silica by copying, several times over: 256 MB there and back took about 2.3 GB of memory. Use `load_file` and `save_file` for large data, and reduce results on the GPU.
- `f32_bytes` and `f32_list` use `float64` lists because compiler 999887 cannot take a `List[float32]` apart: it writes assembly that does not assemble.
- There are no cube textures, multisampled textures or drawing. `sort` is not stable.
- At most eight workers can be reached through `gpu` (§3.1).
- `atom_name(:none)` is `"efficiency"` with compiler 999887; `gpu` spells `:none` out where it sends it.

## 8. Anti-Patterns

| Must not | Instead |
|----------|---------|
| Use `raw` before `recreate` | Re-create it in the handler that receives it (§3.3) |
| Send one command per `run` in a loop | Join them with `concat` into one run |
| Read a buffer back to write it into another | `copy` |
| Read all the results to add them up | `reduce`, and read 4 bytes |
| Leave handles behind in a program that runs on | `free` them |
| Use `:fast` where NaN or infinity can occur | `:safe` |

## 9. Versions

| Version | Change |
|---------|--------|
| 0.1.0 | First release |
| 0.1.1 | A kernel whose buffer holds pointers is refused, as §3.4 said. 0.1.0 made it, and it then ran with addresses that mean nothing |
| 0.2.0 | `scan`, `sort`, `sort_by_key`, `indexes`, `argmin`, `argmax`, `softmax`, `matvec`, `matmul_batch`, the `int32` commands and `convert`. Textures with mip levels and arrays, `generate_mipmaps`, `read_texture_level`, `write_texture_level`, `bind_texture_level`; samplers, and arrays of textures or samplers, in kernels. `run_for`, `wait_for` and `:timeout`. Every request with `_on`, for up to eight workers. `length_of` |
| 0.2.1 | `f32_bytes` and `f32_list` round on the bits, in integers. They called `float64_to_float32` and `float32_to_float64`, which the compiler no longer has, so 0.2.0 does not compile with a compiler newer than 2026-12-15. What they answer is the same |
