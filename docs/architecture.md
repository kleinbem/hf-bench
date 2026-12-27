# Architecture

High-level module map, pipeline flow, and invariants for `hf-bench`.

## System Overview

```mermaid
flowchart LR
  CLI["hf-bench CLI (nix/cli.nix + python/hf_bench/pipeline.py)"] --> Corpus["Calibration Corpus (python/hf_bench/corpus.py)"]
  CLI --> Quant["GGUF Quantization & KL-Divergence (llama.cpp)"]
  CLI --> Parse["Parsers (python/hf_bench/parsers.py)"]
  Parse --> Export["JSON & Parquet Export (python/hf_bench/export.py)"]
  Export --> Data["static/data/benchmarks.json"]
  Data --> Space["Svelte 5 Space UI (src/ + nix/space.nix)"]
```

## Layout & Key Entry Points

| Path | Role | Key Entry Points |
|---|---|---|
| `flake.nix` | Exports `.#space` (static SvelteKit HF Space), `.#hf-bench` (orchestrator CLI), checks (`smoke`, `cli`), and `nixfmt-tree`. | `flake.nix` |
| `nix/space.nix`, `nix/cli.nix` | Nix derivations packaging the static Space (`buildNpmPackage` + Caddy smoke test) and Python + `llama-cpp` CLI wrapper. | `nix/space.nix`, `nix/cli.nix` |
| `python/hf_bench/` | Calibration corpus, GGUF quantization (`quantize.py`), local KL-divergence & CPU orchestration (`pipeline.py`), remote Orin SSH runner (`orin.py`), parsers, and JSON/Parquet/HF exporters. | `python/hf_bench/pipeline.py`, `python/hf_bench/quantize.py`, `python/hf_bench/orin.py`, `python/hf_bench/corpus.py`, `python/hf_bench/parsers.py`, `python/hf_bench/export.py` |
| `python/tests/` | Hermetic unit tests for parsers, memory sizing, and export logic. | `python/tests/test_hf_bench.py` |
| `src/`, `test/` | Static Svelte 5 + `@kleinbem/web-config` Space UI with pure Pareto logic (`src/lib/pareto.ts`), modular components (`src/lib/components/`), and `node --test` unit suite. | `src/routes/+page.svelte`, `src/lib/pareto.ts`, `src/lib/components/ParetoChart.svelte`, `src/lib/components/EdgeSizer.svelte`, `src/lib/components/BenchmarkTable.svelte` |
| `static/data/` | Committed benchmark dataset (`static/data/benchmarks.json`) rendered by the static Space. | `static/data/benchmarks.json` |

## Invariants

1. **No `/tmp` weights:** GGUF weights, logits, and safetensors live strictly under `~/.cache/hf-bench` (or `/persist/cache/hf-bench` on `orin-nano`), never `/tmp`.
2. **Idle-priority local compute:** Local `llama-*` benchmarks run at `chrt --idle 0 ionice -c3` so workstation responsiveness stays unaffected.
3. **Zero `/nix/store/` leaks:** `nix/space.nix` `installCheckPhase` fails if any `/nix/store/` reference appears in the static bundle.
4. **Semantic accessibility tokens:** Status badges and charts use `@kleinbem/web-config` semantic tokens so dark and light themes both meet WCAG AA contrast.
