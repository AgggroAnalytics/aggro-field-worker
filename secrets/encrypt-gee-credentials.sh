#!/usr/bin/env bash
# Encrypt a plain GEE service-account JSON for the field worker.
# Usage:
#   ./encrypt-gee-credentials.sh [/path/to/service-account.json]
# Default input: ~/gee.json
# Output: <repo>/aggro-field-worker/secrets/gee/credentials.json.enc
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
INPUT="${1:-${HOME}/gee.json}"
OUT_REL="aggro-field-worker/secrets/gee/credentials.json.enc"
OUTPUT="${REPO_ROOT}/${OUT_REL}"
KEY="${REPO_ROOT}/aggro-field-worker/secrets/sops/age.key"
SOPS_CONFIG="${REPO_ROOT}/.sops.yaml"

die() { echo "error: $*" >&2; exit 1; }

command -v sops >/dev/null 2>&1 || die "sops not on PATH"
[[ -f "$SOPS_CONFIG" ]] || die "missing ${SOPS_CONFIG}"
[[ -f "$KEY" ]] || die "missing age key: ${KEY}"
[[ -f "$INPUT" ]] || die "input file not found: ${INPUT}"

export SOPS_AGE_KEY_FILE="$KEY"

mkdir -p "$(dirname "$OUTPUT")"

sops -e \
  --config "$SOPS_CONFIG" \
  --filename-override "$OUT_REL" \
  --output "$OUTPUT" \
  "$INPUT"

echo "Wrote ${OUTPUT}"
