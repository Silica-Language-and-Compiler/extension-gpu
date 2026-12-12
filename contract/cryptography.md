# Cryptography in extension-gpu

**Status: written 2026-12-12, describing version 0.1.0.** This page lists every cryptographic
algorithm, protocol, key, token and certificate this extension uses. It is the readable view of
the cryptographic bill of materials (CBOM), [`cbom.cdx.json`](cbom.cdx.json) (CycloneDX 1.6).

- **Facts only.** Whether each item meets a given standard is kept in
  [PQC-Gap-Analysis](https://github.com/Silica-Language-and-Compiler/PQC-Gap-Analysis).
- **Keep it in step.** A change to any item below updates this page and `cbom.cdx.json` in the
  same commit.

The extension's own code uses no cryptography.

## 1. Libraries

None.

## 2. Protocols

None.

## 3. Algorithms

| Algorithm | Parameters | Where it is used | Source |
|---|---|---|---|
| SHA-256 | | Release checksum | `tools/package.sh` |

## 4. Keys, tokens and identities

None.

## 5. Certificates

None.

## 6. Distribution

| Item | Cryptography | Source |
|---|---|---|
| Release checksum of `gpu.zip` | SHA-256 checksum file; no signature | `tools/package.sh` |

## 7. Owners

| Surface | Owner |
|---|---|
| Release integrity | Not yet named |
| This page and `cbom.cdx.json` | Not yet named |

## 8. Exposure and data lifetime

| Surface | Exposure | What it protects | Data lifetime | Harvest-now-decrypt-later |
|---|---|---|---|---|
| Release checksum | Public | Integrity of a download | Each release, indefinitely | Not applicable; no signature |
