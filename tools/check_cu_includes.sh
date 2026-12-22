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
    \( -type d \( -name build -o -name 'build-*' -o -name 'build_*' -o -name target -o -name .venv -o -name .git \) -prune \) -o \
    \( -type f \( -name '*.cu' -o -name '*.cuh' \) -print0 \)
)

if [[ ${#files[@]} -eq 0 ]]; then
  exit 0
fi

awk '
function is_raw_prefix(line, i,   p1, p2, p3) {
  if (i == 1) {
    return 1
  }
  p1 = substr(line, i - 1, 1)
  if (p1 !~ /^[A-Za-z0-9_]$/) {
    return 1
  }
  if (p1 ~ /^[LuU]$/) {
    if (i == 2) {
      return 1
    }
    p2 = substr(line, i - 2, 1)
    if (p2 !~ /^[A-Za-z0-9_]$/) {
      return 1
    }
  }
  if (i >= 3 && substr(line, i - 2, 2) == "u8") {
    if (i == 3) {
      return 1
    }
    p3 = substr(line, i - 3, 1)
    if (p3 !~ /^[A-Za-z0-9_]$/) {
      return 1
    }
  }
  return 0
}

function process_line(fname, lnr, line,   out, in_str, in_char, i, n, c, c2, rem, pos, rest, p, delim, prev, nxt, prev2) {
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
    } else if (in_raw) {
      rem = substr(line, i)
      pos = index(rem, raw_end)
      if (pos > 0) {
        in_raw = 0
        i += pos - 1 + length(raw_end)
        raw_end = ""
      } else {
        break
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
    } else if (c2 == "R\"" && is_raw_prefix(line, i)) {
      rest = substr(line, i + 2)
      p = index(rest, "(")
      if (p > 0) {
        delim = substr(rest, 1, p - 1)
        if (length(delim) <= 16 && delim !~ /[ \t()\\]/) {
          in_raw = 1
          raw_end = ")" delim "\""
          i += 2 + p
          continue
        }
      }
      out = out c
      i += 1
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
    printf "%s:%d: %s\n", fname, lnr, line
    violations++
  }
}

BEGIN {
  violations = 0
  has_pending = 0
  pending_file = ""
  pending_lnr = 0
  pending_line = ""
  in_block = 0
  in_raw = 0
  raw_end = ""
}
FNR == 1 {
  if (has_pending) {
    process_line(pending_file, pending_lnr, pending_line)
    has_pending = 0
    pending_line = ""
  }
  in_block = 0
  in_raw = 0
  raw_end = ""
}
{
  phys = $0
  sub(/\r$/, "", phys)
  if (!has_pending) {
    pending_file = FILENAME
    pending_lnr = FNR
    pending_line = ""
  }
  if (phys ~ /\\$/) {
    pending_line = pending_line substr(phys, 1, length(phys) - 1)
    has_pending = 1
    next
  }
  logical = pending_line phys
  lnr = pending_lnr
  has_pending = 0
  pending_line = ""
  process_line(FILENAME, lnr, logical)
}
END {
  if (has_pending) {
    process_line(pending_file, pending_lnr, pending_line)
  }
  exit (violations > 0 ? 1 : 0)
}
' "${files[@]}"
