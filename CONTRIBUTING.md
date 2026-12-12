# Contributing to extension-gpu

Thank you for your interest in `extension-gpu`, a Silica extension for GPU
compute on a Mac. This document describes how to participate and what to expect when you open
issues or pull requests.

## License

By contributing code, documentation, or other materials to this repository,
you agree that your contributions are licensed under the **Apache License,
Version 2.0**, the same license as the project. See the [`LICENSE`](LICENSE) file
for the full text. If you add a new file, you may use the standard Apache 2.0
header for that file type (see the appendix in `LICENSE`).

## AI use

Read the [AI policy](AI_POLICY.md) before you contribute. In short: you are responsible for every
change you submit, AI is not accepted as a co-contributor on commits, and issues, comments and
pull request descriptions must be in your own words.

## Before you start

- Read the [README](README.md) for what the extension does and how to build, test and release it.
- Read [`SPEC.md`](SPEC.md), the specification of every module, the worker protocol and the
  rules for its foreign (C) code. A change to behaviour starts as a change to `SPEC.md`.
- Silica itself is specified in the language specification (`silica spec`). Look things up there
  rather than guessing syntax from other languages.

## How to contribute

1. **Issues**: use GitHub issues for bug reports, feature ideas, and design
   discussion. Include enough context to reproduce bugs (platform, `silica version`, commands,
   expected vs. actual behavior).
2. **Pull requests**: keep changes focused on a single concern when possible.
   Reference related issues in the PR description. Update `SPEC.md`, the tests and the
   changelog (`SPEC.md` §9) when your change affects behavior that users rely on.
   A change to the cryptography the extension uses updates `contract/cbom.cdx.json` and
   `contract/cryptography.md` in the same commit.
3. **Commits**: write clear commit messages in plain language. Group related
   edits so reviewers can follow the history.
4. **Continuous Integration**: before a pull request is submitted, all of these must pass:
   - `silica test src`: every `*_test.silica` under `src/`.
   - `tools/wrapper_test.sh`: the C wrapper alone, with AddressSanitizer and Metal's validation.
   - `tools/package.sh`: packaging, which also checks that every exported module is described
     in `SPEC.md`.
   - `python3 -I tools/check_cbom.py`: the cryptography bill of materials (CBOM).
   - Every program under `examples/`, run against the packaged zip
     (`silica install ../../dist/gpu.zip`, then `silica run .`, which must exit 2).

   CI runs the same steps on macOS (Apple silicon), the only platform with Metal.

## The C wrapper

`src/dangerous_exposure_source/gpu/silica_gpu.c` is the only foreign code in the extension, and
every line of it runs outside Silica's safety guarantees. Changes to it get extra scrutiny:

- Check first, then call Metal. A wrong call ends the user's whole program, and C cannot catch it.
  A new operation comes with tests of its wrong uses in `tools/wrapper_test.c`, and with a place in
  the damaged requests at the end of that file, which run under Metal's validation.
- Keep its surface small: new operations go through `silica_gpu_op` as a new op number, and new
  commands as a new letter, not as new exported symbols.
- There is no ARC. What a `new...` or `alloc` method returns is released here; the rest belongs to
  the autorelease pool.
- It must build without warnings (`-Wall -Wextra`), and must never retain a pointer it was given
  or return one it still uses (FFI wrapper specification §11).

## Code and documentation style

- Match the style of surrounding code and files in the same area of the tree.
- Prefer minimal, purposeful changes over large refactors unless coordinated
  through an issue or design discussion.

## Rules

* We have a zero tolerance policy for failure to abide by the Silica
  [code of conduct](https://github.com/Silica-Language-and-Compiler/silica/blob/main/CODE_OF_CONDUCT.md).
  It is very standard, but please make sure you have read it.
* Issues may be opened to propose new ideas, to ask questions, or to file bugs.
* Before working on a feature, please propose it in an issue first. Discussions are best centered
  on the *use case* for a feature rather than the proposed feature itself.
* Before starting work, please comment on the issue so others know it is being handled.

## Questions

If something in this document or the build is unclear, open an issue so the
project can improve these instructions.
