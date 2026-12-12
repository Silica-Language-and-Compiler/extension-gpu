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

### 3.2 Handles

A buffer, texture, library, kernel or submitted run is named by its **handle**, an `int64` above 0, which is the `value` of the reply that made it. A handle is good until `gpu@free`, belongs to the worker that gave it, and is never given out twice: using a freed one is `:bad_handle`. When the worker ends, everything it held is released, and its handles are dead.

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
| `data` | Bytes, of `read` and `read_texture` only |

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
| `load_file(path: string, offset, byte_count)` | Makes a buffer from part of a file; `byte_count` -1 for all from `offset` on. | Its handle |
| `save_file(buffer, offset, byte_count, path: string)` | Writes part of a buffer to a file, which is made (mode 0666, less the umask) or emptied first. On failure part of it may be written | Bytes written, also on failure |

**Kernels**

| Function | Does | `value` |
|----------|------|---------|
| `compile(source: string, math: atom)` | Compiles Metal Shading Language. `math` is `:safe`, or `:fast`, which supposes that nothing is NaN or infinite. `info` holds the warnings, if any | The library's handle |
| `load_library(path: string)` | Loads a `.metallib` file | The library's handle |
| `functions(library)` | `gpu@names(info)`: its functions' names | How many |
| `kernel(library, name: string)` | Makes a kernel ready to run. `gpu@kernel_of(info)`: its limits (§4) | The kernel's handle |
| `kernel_with(library, name: string, constants: string)` | The same, with function constants (§3.5) | The kernel's handle |

A kernel may use buffers, threadgroup memory, and `texture2d` or `texture3d` textures. One that uses anything else (a sampler argument, an array of textures, a buffer whose struct holds pointers or textures) is `:unsupported`; a `constexpr sampler` inside the kernel is fine. The library may be freed once its kernels are made.

**Textures**

| Function | Does | `value` |
|----------|------|---------|
| `new_texture(format: atom, width, height, depth)` | Makes a texture, 2D when `depth` is 1, else 3D. Its contents are undefined until written | Its handle |
| `write_texture(texture, data: string)` | Writes all of it: row after row, layer after layer, without gaps | Bytes written |
| `read_texture(texture)` | Reads all of it, the same way, as `data` | Bytes read |

Formats, and the bytes each pixel takes: `:r8unorm` 1, `:rgba8unorm` 4, `:bgra8unorm` 4, `:r32uint` 4, `:r32sint` 4, `:r32float` 4, `:rgba16float` 8, `:rgba32float` 16. The kernel's texture must match: `texture2d` or `texture3d`, of `uint` for `:r32uint`, `int` for `:r32sint`, and `float` or `half` for the others. `:bgra8unorm` cannot be `access::read_write`.

**Running**

| Function | Does | `value` |
|----------|------|---------|
| `run(commands: string)` | Runs the commands (§3.5) in order, and replies when the last is done | Nanoseconds the GPU took |
| `submit(commands: string)` | Starts them, and replies at once | The run's handle |
| `wait(submitted)` | Replies when a submitted run is done, and frees its handle | Nanoseconds the GPU took |
| `free(handle)` | Frees whatever the handle names. A run that still uses it is not disturbed | 1 |

When a command is wrong, `run` and `submit` run nothing, and `gpu@failed_command(info)` says which, counting from 1; it is 0 when the failure was the GPU's. With `submit`, a failure on the GPU is told by `wait`.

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
| `bind_texture(index, texture)` | `[[texture(index)]]` |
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

A matrix is stored row after row, without gaps.

**Memory**

| Command | Does |
|---------|------|
| `copy(source, source_offset, target, target_offset, byte_count)` | Copies bytes. All three numbers are multiples of 4. Within one buffer the two ranges must not overlap |
| `fill_f32(buffer, first, count, x: float32)` | Sets `count` elements, from element `first` on |
| `fill_i32(buffer, first, count, n: int64)` | The same for `int32` or `uint32` |

### 3.6 On the Wire

Needed only to send requests without `gpu`. A field is `<decimal length>:<bytes>`, and a number is a field in decimal. The request is `(:gpu_request, reply_to, id, op, args)`: `op` is the number of the request in the order of the requests in `gpu.silica`'s `op_code`, and `args` its arguments as fields in the order above (`math` as 1 for `:fast`, else 0). A run's `args` are its commands, each a field that holds fields. `raw` is six fields (id, op, error, value, error_text, info) and then `data` as it is.

## 4. Other Functions of `gpu`

| Function | Result |
|----------|--------|
| `decode(raw: string)` | The reply (§3.3). Never fails: see `id` |
| `device_of(info: string)` | `{ name: string, apple_family: int64, max_buffer_bytes: int64, working_set_bytes: int64, allocated_bytes: int64, max_group_threads: int64, max_group_memory_bytes: int64, unified_memory: boolean, matmul: boolean }`. `working_set_bytes` is how much the GPU can use at once and stay fast |
| `kernel_of(info: string)` | `{ max_group_threads: int64, simd_width: int64, group_memory_bytes: int64 }` |
| `names(info: string)` | `List[string, mem(normal)]` |
| `failed_command(info: string) -> int64` | §3.4 |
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
| `:bad_reply` | `decode` was given something that is not a reply |

A reply that could not be made for want of memory is an empty `raw`, which decodes as `:bad_reply`.

## 7. Limits

- **A kernel can reach outside its buffers**, as C can. What it then reads or writes is undefined, it may be another buffer of the same program, and usually nothing reports it: a read 16 GB past the end of a buffer was seen to answer `ok`. Check indexes in the kernel.
- Nothing here stops a kernel that never ends. macOS may, with `:gpu_error`; until then the worker answers nothing, and the screen may stall.
- Metal has no `float64`. All ready-made commands are `float32`.
- A kernel whose position is one number (`uint`) takes `dispatch`. With a grid of two or three sides it is given only the first; this is not noticed.
- Data crosses into Silica by copying, several times over: 256 MB there and back took about 2.3 GB of memory. Use `load_file` and `save_file` for large data, and reduce results on the GPU.
- `f32_bytes` and `f32_list` use `float64` lists because compiler 999887 cannot take a `List[float32]` apart: it writes assembly that does not assemble.
- Textures have one mip level and no arrays. There is no sorting, prefix sum or drawing.
- There is one worker. `dangerous_gpu@worker` may be spawned again under another name, but the functions of `gpu` only send to `:dangerous_gpu_worker`.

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
