#!/usr/bin/env bash
# Stages and zips a release of this extension, as described by silica.bom.
#
#   tools/package.sh                    # dist/<name>.zip with the version in silica.bom
#   tools/package.sh --version v0.2.3   # stamp that version into the packaged silica.bom
#   tools/package.sh --out build/dist   # write somewhere other than ./dist
#   tools/package.sh --query package name   # print one silica.bom value and stop
#
# The zip is what `silica install <name>` unpacks into a project's ./ext/<name>/:
#
#   <module>.silica ...    every file under [modules].source, keeping its path, except
#                          *_test.silica, *_test/ folders and .silica-build/
#   SPEC.md                the specification ([package].spec)
#   silica.bom             this file, with the release version stamped in
#   contract/              the cryptography bill of materials (CBOM), cbom.cdx.json with the
#                          release version stamped in, and cryptography.md, its readable view
#   README.md, LICENSE     and anything else listed in [release].include
#
# Before zipping it checks that every module in [modules].exports exists and is described in
# the specification, so a release never ships a module its users (or their AI agents) cannot
# read about. Writes <out>/<name>.zip and <out>/<name>.zip.sha256, and prints the zip's path.
#
# Written for bash 3.2 (macOS) as well as Linux. Needs zip, or python3.
set -euo pipefail

root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)"
bom="$root/silica.bom"
out="$root/dist"
version=""
query=()

die() { printf 'package: %s\n' "$*" >&2; exit 1; }

while [ $# -gt 0 ]; do
  case "$1" in
    --version) [ $# -ge 2 ] || die "--version needs a value"; version="$2"; shift 2 ;;
    --out) [ $# -ge 2 ] || die "--out needs a folder"; out="$2"; shift 2 ;;
    --query) [ $# -ge 3 ] || die "--query needs a section and a key"; query=("$2" "$3"); shift 3 ;;
    -h|--help) sed -n '2,23p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'; exit 0 ;;
    *) die "unknown argument: $1" ;;
  esac
done
[ -f "$bom" ] || die "no silica.bom in $root"

# bom_get <section> <key>: the raw value of key in [section] (quotes and comments kept off).
bom_get() {
  awk -v want_section="$1" -v want_key="$2" '
    /^[[:space:]]*#/ || /^[[:space:]]*$/ { next }
    /^[[:space:]]*\[/ { s = $0; gsub(/^[[:space:]]*\[|\][[:space:]]*(#.*)?$/, "", s); section = s; next }
    section == want_section {
      line = $0
      k = line; sub(/[[:space:]]*=.*$/, "", k); gsub(/^[[:space:]]+/, "", k)
      if (k != want_key) next
      v = line; sub(/^[^=]*=[[:space:]]*/, "", v)
      # Drop a trailing comment that is outside any quotes.
      out = ""; q = 0
      for (i = 1; i <= length(v); i++) {
        c = substr(v, i, 1)
        if (c == "\"") q = !q
        if (c == "#" && !q) break
        out = out c
      }
      gsub(/[[:space:]]+$/, "", out)
      print out; exit
    }' "$bom"
}

# bom_string <section> <key>: a "string" value, unquoted.
bom_string() { bom_get "$1" "$2" | sed 's/^"\(.*\)"$/\1/'; }

# bom_array <section> <key>: an ["array"] value, one item per line.
bom_array() {
  bom_get "$1" "$2" | sed 's/^\[//; s/\]$//' | tr ',' '\n' \
    | sed 's/^[[:space:]]*//; s/[[:space:]]*$//; s/^"\(.*\)"$/\1/' | sed '/^$/d'
}

if [ ${#query[@]} -gt 0 ]; then
  bom_string "${query[0]}" "${query[1]}"
  exit 0
fi

name="$(bom_string package name)"
spec="$(bom_string package spec)"; spec="${spec:-SPEC.md}"
source_dir="$(bom_string modules source)"; source_dir="${source_dir:-src}"
bom_version="$(bom_string package version)"

case "$name" in ''|.|..|*[!A-Za-z0-9._-]*) die "[package].name must be letters, digits, . - _ (got \"$name\")" ;; esac
[ -d "$root/$source_dir" ] || die "[modules].source folder $source_dir does not exist"
[ -f "$root/$spec" ] || die "the specification $spec does not exist"
for f in contract/cbom.cdx.json contract/cryptography.md; do
  [ -f "$root/$f" ] || die "$f does not exist; every release needs a CBOM"
done

version="${version:-v${bom_version#v}}"
case "${version#v}" in
  [0-9]*.[0-9]*.[0-9]*) ;;
  *) die "version must look like v1.2.3 (got \"$version\")" ;;
esac

# Every exported module exists and is described in the specification.
exports="$(bom_array modules exports)"
[ -n "$exports" ] || die "[modules].exports lists no modules"
while IFS= read -r mod; do
  found="$(cd "$root/$source_dir" && find . -type f -name "$mod.silica" ! -path '*/.silica-build/*' | head -n 1)"
  [ -n "$found" ] || die "exported module $mod has no $mod.silica under $source_dir/"
  grep -q "\`$mod\`" "$root/$spec" \
    || die "exported module $mod is not described in $spec (mention it as \`$mod\`)"
done <<< "$exports"

stage="$out/$name"
rm -rf "$stage" "$out/$name.zip" "$out/$name.zip.sha256"
mkdir -p "$stage"

# The modules and their sidecar files, without tests or build output.
(cd "$root/$source_dir" && find . \( -name .silica-build -o -name '*_test' \) -prune \
    -o -type f ! -name '*_test.silica' ! -name '.*' -print) | sed 's|^\./||' | LC_ALL=C sort \
  | while IFS= read -r f; do
      mkdir -p "$stage/$(dirname "$f")"
      cp "$root/$source_dir/$f" "$stage/$f"
    done

cp "$root/$spec" "$stage/SPEC.md"
sed "s/^\([[:space:]]*version[[:space:]]*=[[:space:]]*\)\"[^\"]*\"/\1\"${version#v}\"/" "$bom" > "$stage/silica.bom"
mkdir -p "$stage/contract"
cp "$root/contract/cryptography.md" "$stage/contract/"
sed "s/\"version\": \"unreleased\"/\"version\": \"${version#v}\"/" \
  "$root/contract/cbom.cdx.json" > "$stage/contract/cbom.cdx.json"
while IFS= read -r item; do
  [ -n "$item" ] || continue
  [ -e "$root/$item" ] || die "[release].include names $item, which does not exist"
  mkdir -p "$stage/$(dirname "$item")"
  cp -R "$root/$item" "$stage/$item"
done <<< "$(bom_array release include)"

if command -v zip >/dev/null 2>&1; then
  (cd "$stage" && zip -qrX "../$name.zip" .)
else
  python3 -I - "$stage" "$out/$name.zip" <<'PY'
import os, sys, zipfile
stage, dest = sys.argv[1], sys.argv[2]
with zipfile.ZipFile(dest, "w", zipfile.ZIP_DEFLATED) as z:
    for d, dirs, files in os.walk(stage):
        dirs.sort()
        for f in sorted(files):
            p = os.path.join(d, f)
            z.write(p, os.path.relpath(p, stage))
PY
fi

if command -v sha256sum >/dev/null 2>&1; then
  (cd "$out" && sha256sum "$name.zip" > "$name.zip.sha256")
else
  (cd "$out" && shasum -a 256 "$name.zip" > "$name.zip.sha256")
fi

printf 'package: %s %s (%s modules)\n' "$name" "$version" "$(find "$stage" -name '*.silica' | wc -l | tr -d ' ')" >&2
printf '%s\n' "$out/$name.zip"
