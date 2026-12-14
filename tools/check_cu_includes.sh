#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="${1:-$(cd -- "${SCRIPT_DIR}/.." && pwd)}"

if [[ ! -d "${ROOT_DIR}" ]]; then
  echo "error: directory does not exist: ${ROOT_DIR}" >&2
  exit 1
fi

ROOT_DIR="$(cd -- "${ROOT_DIR}" && pwd)"

files=()
while IFS= read -r -d '' file; do
  files+=("${file}")
done < <(
  find "${ROOT_DIR}" -mindepth 1 \
    \( -type d \( -name build -o -name 'build-*' -o -name 'build_*' -o -name .venv -o -name .git \) -prune \) -o \
    \( -type f -name '*.cu' -print0 \)
)

if [[ ${#files[@]} -eq 0 ]]; then
  exit 0
fi

awk '
BEGIN {
  violations = 0
}
FNR == 1 {
  in_block = 0
}
{
  raw = $0
  sub(/\r$/, "", raw)
  line = raw
  out = ""
  in_str = 0
  in_char = 0
  i = 1
  n = length(line)
  while (i <= n) {
    c = substr(line, i, 1)
    c2 = (i < n) ? substr(line, i, 2) : ""
    if (in_block) {
      if (c2 == "*/") {
        in_block = 0
        out = out " "
        i += 2
      } else {
        i += 1
      }
    } else if (in_str) {
      out = out c
      if (c == "\\" && i < n) {
        out = out substr(line, i + 1, 1)
        i += 2
      } else {
        if (c == "\"") {
          in_str = 0
        }
        i += 1
      }
    } else if (in_char) {
      out = out c
      if (c == "\\" && i < n) {
        out = out substr(line, i + 1, 1)
        i += 2
      } else {
        if (c == "\047") {
          in_char = 0
        }
        i += 1
      }
    } else if (c2 == "/*") {
      in_block = 1
      i += 2
    } else if (c2 == "//") {
      break
    } else {
      if (c == "\"") {
        in_str = 1
      } else if (c == "\047") {
        prev = (i > 1) ? substr(line, i - 1, 1) : ""
        nxt = (i < n) ? substr(line, i + 1, 1) : ""
        prev2 = (i > 2) ? substr(line, i - 2, 2) : ""
        if (!(prev ~ /^[0-9a-fA-F]$/ && nxt ~ /^[0-9a-fA-F]$/ && prev2 != "u8")) {
          in_char = 1
        }
      }
      out = out c
      i += 1
    }
  }
  if (out ~ /^[ \t]*#[ \t]*include[ \t]*("[^"]*\.cu"|<[^>]*\.cu>)([ \t]*$|[ \t])/) {
    printf "%s:%d: %s\n", FILENAME, FNR, raw
    violations++
  }
}
END {
  exit (violations > 0 ? 1 : 0)
}
' "${files[@]}"
