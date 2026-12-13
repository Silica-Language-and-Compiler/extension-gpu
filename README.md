# extension-gpu

> [!IMPORTANT]
> **Cryptography: what this extension uses, and where**
>
> - **[Cryptography](contract/cryptography.md)**: every algorithm, protocol, key and certificate.
> - **[Cryptographic bill of materials (CBOM)](contract/cbom.cdx.json)**: the same facts in machine-readable form (CycloneDX 1.6).

GPU compute from Silica on a Mac with Apple silicon, as an extension a project adds with
`silica install gpu`: run your own kernels, written in Metal Shading Language, or the ready-made
operations on `float32` buffers and matrices.

- **`gpu`**: pure Silica. Builds requests and commands, and decodes replies.
- **`dangerous_gpu`**: the FFI worker that runs them on the GPU.

| | |
|---|---|
| Buffers | make, write, read, copy, fill, load from and save to a file |
| Kernels | compile from source or load a `.metallib`; function constants; 1D, 2D and 3D grids; threadgroup memory; samplers |
| Textures | 2D, 2D arrays and 3D, in eight formats, with mip levels; mipmaps made on the GPU |
| Ready-made, `float32` | 16 functions of one number, 9 of two, `axpy`, `dot`, sum, product, minimum, maximum, argmin, argmax, softmax, transpose, matrix product (also batched), matrix-vector product |
| Scans and sorts | prefix sum, product, minimum and maximum; sort, and sort by key, of `float32`, `int32` and `uint32` |
| Ready-made, `int32` | arithmetic, bitwise operations and shifts, reductions, conversions to and from `float32` |
| Running | many commands in one run, submitted runs, timeouts, GPU times, up to eight workers side by side |

macOS only: it is made on Metal, through a C wrapper
(`src/dangerous_exposure_source/gpu/silica_gpu.c`). Metal ends a program that calls it wrongly, so
the wrapper checks every request first and answers a wrong one with an error. It cannot check what
a kernel does inside: a kernel can reach outside its buffers, as C can.
[`SPEC.md`](SPEC.md) has every function.

## Use it

```bash
silica install gpu                      # into ./ext/gpu/, C wrapper included
```

Spawn the worker once, ask with the functions of `gpu`, and re-create each `(:gpu_reply, raw)` in
the handler that receives it before decoding it with `gpu@decode`. Two complete programs:

- [`examples/mandelbrot`](examples/mandelbrot): a kernel of its own.
- [`examples/linear_regression`](examples/linear_regression): a line through a million points, with
  the ready-made operations.

## Develop

```bash
silica test src                  # gpu_test (pure), dangerous_gpu_test (a real worker, on the GPU)
tools/wrapper_test.sh            # the C wrapper alone, with AddressSanitizer and Metal's validation
tools/package.sh                 # dist/gpu.zip, as the release builds it
python3 -I tools/check_cbom.py   # the CBOM is well formed and agrees with the source

cd examples/mandelbrot           # try the zip the way a user would
silica install ../../dist/gpu.zip
silica run .                     # exits 2 (:ok)
```

The compiler prints warning W4001 for the FFI binding; that is expected.

## Release

Every merge into `main` is released by the [Build and release](.github/workflows/release.yml)
workflow as `vX.Y.Z`, with `gpu.zip` and `SPEC.md`. `main` only accepts pull requests, and the
workflow lints and tests each one. A release bumps the patch number of the newest tag; for a new
minor or major version, raise `version` in `silica.bom`.

## License

Apache License 2.0. See [LICENSE](LICENSE).
