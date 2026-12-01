#!/usr/bin/env bash
# Plan the MovieKG reference baselines without executing tasks.
# Paths are placeholders. kgpipe plan resolves the catalog and does not read them.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
CATALOG="$ROOT/experiments/moviekg/pipeline.conf"
WORKDIR="$(mktemp -d)"
trap 'rm -rf "$WORKDIR"' EXIT

plan_one() {
  local name="$1"
  local source_name="$2"
  mkdir -p "$WORKDIR/$name"
  uv run kgpipe plan "$CATALOG" "$name" \
    --package kgpipe_tasks \
    --input "$WORKDIR/$source_name" \
    --seed "$WORKDIR/seed.nt" \
    --result "$WORKDIR/$name/result.nt" \
    --output "$WORKDIR/$name"
}

cd "$ROOT"
plan_one rdf_base source.nt
plan_one json_base source.json
plan_one text_base source.txt
