# Changelog

## [Unreleased]

## [0.4.0+sg.1] - 2026-12-06

Fork release on top of upstream 0.4.0: compare and fix-metadata subcommands, Windows portability, the rebuilt model card, `kl-score`, compare scoring fixes and degenerate-answer flags, and the Llama-3.2-1B end-to-end run fixes. Details below.

### Added (2026-11-01 — fork: compare report says why it exists)

- **The report now opens with "Why this comparison exists."** Perplexity and
  KL divergence measure average drift from the original; the side-by-side
  answers show what that drift does to real answers (wrong numerical answers,
  the wrong language, broken code, loops). The paragraph ends by saying how
  the two work together: KL to rank close files, this page to check the pick.
  When the run has a flagged answer, a sentence generated from the data cites
  it, e.g. "In this run, `…Q4_K_M.gguf` produced a repetition loop on Q16
  (proof), an answer the score does not count."
- **New first bullet in "How to read this":** numerical answers are the most
  sensitive canary, because models produce numbers by learned prediction,
  not exact calculation.
- **README Compare section** gains the same one-sentence rationale.
- **Comparison screenshot refreshed.**
- (2026-11-01; files: magicquant/compare/output.py, README.md,
  tests/compare/test_degeneration.py, CHANGELOG.md; verified: full suite
  passed, `ruff check --select F` clean, report regenerated and inspected.)

### Added (2026-11-01 — fork: compare flags degenerate answers, "How to read this")

- **Degenerate answers are flagged.** New `magicquant/compare/degeneration.py`
  flags three kinds of answer: a repetition loop (a 40-character passage
  repeated 10+ times outside code blocks), the wrong language (for questions
  with `response_language`), or an empty answer. Hitting the token limit is
  deliberately not a flag. Thresholds were calibrated on all 476 saved
  Llama-3.2-1B answers: healthy answers repeat a passage at most 4 times,
  degenerate ones 79-330 times.
- **The flags catch failures the other measures miss.** bartowski Q8_0 looped
  on the Russian question despite the lowest KLD of any quant (0.0013).
  MagicQuant Q4's unscored proof loops ("Since a is an integer…" ×79), which
  its 15/18 score hid.
- **Where flags appear:**
  - The HTML summary has a Flagged column, and flagged answers get ⚠ badges
    in the side-by-side responses.
  - The Markdown report has a Flagged column and a "Flagged answers" table.
  - The raw JSON records `flags` and `response_language`.
  - The card's compare table has a Flagged column.
- **Reports open with "How to read this",** explaining Score (and why a
  1–2 question gap is noise), Mean KLD and its noise floor, Consistency at
  temperature 0, and Flagged. The summary note below the table now only
  states where PPL/KLD came from, instead of repeating the scoring rules.
- **README comparison screenshot refreshed.**
- (2026-11-01; files: magicquant/compare/degeneration.py [new],
  magicquant/compare/output.py, magicquant/compare/cmd_compare.py,
  magicquant/utils/model_card.py, tests/compare/test_degeneration.py [new],
  tests/test_model_card_sections.py, README.md, CLAUDE.md, CHANGELOG.md;
  verified: full suite 1502 passed/30 skipped; `ruff check --select F` clean;
  compare rerun, report and screenshot inspected.)

### Fixed (2026-11-01 — fork: compare scoring review, KL for every file)

I checked every scored answer of the Llama-3.2-1B compare run against its
question. 14 of 18 auto-scored questions were right. These were not:

- **Q04 (multilingual) penalised a correct answer.** The system prompt is
  English and the question never asked for Chinese, so "Beijing" was failed
  against the keyphrase 北京; the F16 reference failed it too. Multilingual
  prompts now state their answer language (Q04 Chinese, Q11 Russian; Q19
  already asked for Persian) and carry `response_language`. A schema test
  requires both.
- **Q08 / numeric extraction.** The last-number heuristic read "$0.05 or 5
  cents" as 5, so correct answers failed.
  - Numeric prompts now ask for a final `Answer: <number>` line (`Ответ:` in
    Russian), and `extract_declared_answer` reads it first.
  - `unit: dollars` questions read "N cents" as dollars.
  - Number parsing tells thousands separators from decimal commas
    (`1,191.02` vs `1,6`; "11,67" used to read as 1167).
- **Q15 (SQL) was scored backwards.** The keyphrase rubric (SELECT + MAX)
  passed queries that return the HIGHEST salary and failed a correct
  window-function answer. The new `sql_exec` scoring type runs the query in a
  sandboxed in-memory SQLite database (ATTACH/DETACH and writes denied,
  time-limited) against five test tables. A query passes when some result
  column holds exactly the expected value. The fifth table has duplicates
  with uneven counts; it catches "second most common salary" queries that
  coincide with the right answer elsewhere, which F16 and bartowski Q8_0
  produced.
- **Unscored answers counted as failures.** Open-ended questions (proof,
  explanation) were counted as failures in every report denominator, so
  every model showed 0/1. They are now counted separately (`—` in an
  all-unscored mode, plus a summary note).
- **New `magicquant kl-score` (`magicquant/kl_score.py`).** It measures PPL
  and KL divergence (mean/median/p99/p99.9, RMS Δp, same-top-token) for
  every GGUF in a directory against one reference, with one build, corpus
  and context, and writes `kl_scores.json`.
  - `--base-logits` reuses an existing logits file and never deletes it.
  - Logits it creates itself are removed unless `--keep-base-logits`.
  - `compare` adds a Mean KLD column and takes reference files' PPL from it.
    `card` lists PPL/KLD/p99/same-top-token for every file, references
    included, and fills tier-table KL from it.
- **Final Llama-3.2-1B result** (auto-scored /18; mean KLD vs F16):

  | File | Score | Mean KLD |
  |---|---:|---:|
  | MQ-Q4 | 15 | 0.0286 |
  | bartowski Q8_0 | 14 | 0.0013 |
  | F16 | 13 | 0.0004 (the noise floor) |
  | MQ-Q8 | 13 | 0.0134 |
  | MQ-Q6 | 13 | 0.0066 |
  | MQ-Q5 | 13 | 0.0158 |
  | bartowski Q4_K_M | 11 | 0.0374 |

  Re-scoring every saved answer with the final scorer reproduces every
  status.
- (2026-11-01; files: magicquant/compare/scoring.py,
  magicquant/compare/output.py, magicquant/compare/cmd_compare.py,
  magicquant/kl_score.py [new], magicquant/__main__.py,
  magicquant/utils/model_card.py, magicquant/data/questions.yaml, README.md,
  tests/compare/test_scoring.py, tests/compare/test_schema.py,
  tests/test_kl_score.py [new], tests/test_compare_identity.py,
  tests/test_model_card_sections.py, CHANGELOG.md; verified: full suite 1494
  passed/30 skipped; `ruff check --select F` clean.)

### Fixed (2026-11-01 — fork: end-to-end Llama-3.2-1B run)

Found by running search → generate → compare → card on Llama-3.2-1B-Instruct.
The run used bartowski's llama.cpp-converted F16 as the source, and that
F16 measured PPL 14.0067 ± 0.104 on this build.

- **A tied-embedding model aborted the v1 search.** A llama.cpp-converted
  tied model has no `output.weight`, but `_detect_search_groups` always
  added group H, so the strict probe raised `ProbeMeasurementError`
  ("contains no tensors classified into that group"). Core groups are now
  included only when the model has tensors in them; MoE/SSM groups already
  worked this way. llama.cpp reuses `token_embd` as the head, so group E's
  scheme and probe cover it.
- **`generate` ignored the search's imatrix.** Every imatrix-weighted tier
  (K-quants, IQ family) shipped as a different file from the one measured.
  It now enables the same imatrix whenever
  `search_results.json["measurement"]["imatrix_active"]`, and exits with an
  error if it can't. New flags: `--imatrix-corpus`, plus `--no-imatrix` to
  opt out (with a warning). After the fix, all four shipped files'
  verification PPL equals their measured PPL exactly.
- **`compare` attributed PPL by filename substring.** A reference
  `ref-bartowski-Q8_0.gguf` showed MagicQuant's Q8 tier PPL (14.222; its own
  is 14.014). PPL is now matched by identity: the file's own verified PPL
  from `generated.json`, then its `magicquant.group_schemes`, then the
  source baseline for ≥14 bpw files. Anything else shows none. The quant
  label now uses the last filename match, so `Model-f16-Q4_K_M` reads
  Q4_K_M, not F16.
- **`rope_freqs.weight` was unclassified.** llama.cpp emits it for every
  Llama 3.x model. It now classifies as group N (F32 passthrough) instead of
  tripping the unknown-tensor warning.
- **Card fixes from the real run:**
  - It read `predictor_tracking` as a bool, but it is persisted as
    `{"is_tracking", "tau", "n_pairs"}`, and the card crashed on it. It now
    shows the verdict plus τ.
  - It claimed "KL divergence: measured" when BF16 logits fed only the
    probes. It now says so.
  - A tier dominated on both size and PPL by a smaller tier is marked "not
    recommended", listed in Caveats, and skipped by the usage snippet. This
    run's Q8 is beaten by Q6.
  - Compare results are summarised per file from `raw_responses`, with
    unscored (manual-review) questions kept out of the pass denominator.
- **Known gaps, not fixed:** MagicQuant's safetensors reader omits
  `rope_freqs.weight` (PPL change at ctx 512: 0.015) and writes a separate
  `output.weight` for tied models (+0.49 GiB on this model). Building from a
  llama.cpp-converted GGUF avoids both. The v1 search seeds no Q8_0
  incumbent, so its Q8 band can come out dominated.
- (2026-11-01; files: magicquant/gguf/tensor_groups.py,
  magicquant/orchestrator.py, magicquant/__main__.py,
  magicquant/compare/cmd_compare.py, magicquant/compare/output.py,
  magicquant/utils/model_card.py, tests/test_tensor_groups.py,
  tests/test_search_groups.py, tests/test_generate_imatrix.py [new],
  tests/test_compare_identity.py [new], tests/test_model_card_sections.py,
  CHANGELOG.md; verified: full suite 1473 passed/30 skipped;
  `ruff check --select F` clean; the Llama-3.2-1B run completed end to end.)

### Added (2026-11-01 — fork: model card rebuilt, review findings C5–C13, P1–P9, R1–R3, D-b1–D-b6)

- `magicquant card` now covers every remaining finding of
  `docs/audits/2026-11-01-model-card-review.md`. `generate_model_card` gains
  keyword-only `inputs` (from the new `collect_card_inputs(output_dir)`:
  shipped `*.gguf` files with exact bytes, SHA-256 and provenance KVs,
  `generated.json`, `v2_results.json`, the latest `comparisons/` run) and
  `front_matter`. New sections:
  - HF YAML front matter (P1): `base_model` when the name is `owner/name`,
    plus `base_model_relation: quantized`, license, `quantized_by`,
    `pipeline_tag`, language and tags.
  - "Which file should I pick?" (P2).
  - A file table matched to tiers via `generated.json`, then the GGUF's
    `magicquant.group_schemes`, then v2 `final_model` (P2).
  - v2 `BUDGET-*` rows (C5), with the block's own baseline. A fresh v2 run
    no longer renders an empty table, and an empty run says "no tiers
    recorded".
  - Mean/p90 KLD columns, plus p99 / same-top-token when recorded (C6).
  - ΔPPL absolute and %, and PPL to 3 decimals ± `ppl_err` (C7, R2).
  - An evaluation-method section that prints ‹not recorded› when conditions
    are absent (C7).
  - A group legend (R1) and a note that BF16 is stored as F16, listing
    per-file fallbacks (C8).
  - A ratio-to-BF16 column and current-band translation in the legacy banner
    (C9).
  - A double-quant callout (C10).
  - A Caveats section listing every degraded flag. It distinguishes "None
    recorded" from "Not recorded (older results file)" (C11).
  - An intro generated from the groups present and the search algorithm
    (C12).
  - Compatibility notes derived from scheme categories (P3), Provenance (P4),
    a speed column when benchmarked (P5), task validation from `compare`
    (P6), all measured candidates with Pareto marks (P7), and a usage snippet
    (P9). Rows are sorted by size (R3).

  `cmd_card` gains `--license`, `--quantized-by`, `--pipeline-tag`,
  `--language`, `--no-front-matter`, `--no-hash`, and an upload gate
  (`upload_blockers`, P8): `--upload` refuses an unverified card unless
  `--allow-unverified-card` is passed, and a double-quantized one unless
  `--acknowledge-double-quant` is passed.
- New persisted provenance (D-b1–D-b6, C10). All of it is additive, and no
  `config_key`, `_serialize_measurement` order, `tiered`/`tiered_survivors`
  split or `v2_results.json` key set changed.
  - `search_results.json` gains the tail keys `baseline_size_gb` and
    `run_info` (MagicQuant version, git commit, argv; new
    `magicquant/utils/provenance.py`).
  - `_parse_kl_output` keeps `median_kl`/`p95_kl`/`p99_kl`/`p999_kl` and,
    on builds that print them, `rms_dp` and `same_top_p` (± err), inside the
    measurement's nested `kl` dict.
  - The writer appends two GGUF KVs after all existing keys:
    `magicquant.source_precision` (`{"dequantized", "source_types"}`) and
    `magicquant.fallbacks` (per-reason count + example). Both are always
    written, so a clean file is distinguishable from an older one.
  - `generate_hybrid_model` records each shipped file (tier, config_key,
    bytes, verification PPL) in a new `generated.json` sidecar.
  - `naming.hf_label_for_tier()` is now public.
  - `tests/test_measured_search_checkpoint_resume.py`'s tail-key pin now
    covers the two appended keys.
- Still open by design: the report's section 3(c) items (calibration/eval
  corpus SHA-256, long-context quality, runtime-memory estimates, per-backend
  throughput) need new measurement work, and a `stale` tier status needs a
  resume/binary-mismatch record that the results do not persist.
- (2026-11-01; files: magicquant/utils/model_card.py,
  magicquant/utils/naming.py, magicquant/utils/provenance.py [new],
  magicquant/utils/llamacpp.py, magicquant/gguf/writer.py,
  magicquant/orchestrator.py, magicquant/__main__.py, README.md,
  docs/audits/2026-11-01-model-card-review.md, tests/test_model_card.py,
  tests/test_model_card_sections.py [new],
  tests/test_card_provenance_persistence.py [new],
  tests/test_llamacpp_measure.py,
  tests/test_measured_search_checkpoint_resume.py, CHANGELOG.md; verified:
  full suite 1459 passed/30 skipped; `ruff check --select F` clean;
  `tests/integration/test_encoder_parity.py` 9 passed (ran, not skipped);
  front matter parsed with PyYAML; qwopus card rendered and inspected.)

### Fixed (2026-11-01 — fork: model card honesty, review findings C1–C4)

- `magicquant card` now discloses that filename quant labels are size bands
  (finding C4). `generate_name` expands tier `Q5` to a `Q5_K_M` filename
  suffix so HuggingFace shows a badge. A tier is a size band, not a recipe,
  though: the qwopus "Q5" is mostly IQ4_NL/MXFP4_MOE, and its "Q6" holds no
  Q6_K. The card now carries an always-present callout saying so, plus a
  **Filename label** column per tier. The label comes from the new
  `naming.hf_label_for_tier()`, which reads the same table `generate_name`
  uses, so the card and the filenames can't drift apart. Filenames are
  unchanged; renaming them is a separate decision, because downstream tools
  consume them. (2026-11-01; files: magicquant/utils/model_card.py,
  magicquant/utils/naming.py, tests/test_model_card.py, CHANGELOG.md;
  verified: `tests/test_model_card.py` + `tests/test_naming.py` 20 passed
  [2 new C4 tests]; full suite 1425 passed/30 skipped; `ruff check --select F`
  clean; qwopus fixture card rendered and inspected.)
- `magicquant card` no longer presents unmeasured numbers as measured ones
  (findings C1–C3 of `docs/audits/2026-11-01-model-card-review.md`).
  **C1:** the baseline line now reads `baseline_provenance`. A `fabricated` /
  `prediction-only` / `unknown` baseline (the orchestrator's 5.0 placeholder)
  prints as "not measured (provenance: …)", and no Loss figure is derived
  from it. Files that predate provenance tracking keep their figures,
  labelled "provenance not recorded". **C2:** every tier row has a Status
  column (`measured`, `measured (KL timed out)`, `invalid measurement`,
  `predicted (not built/measured)`, `not measured`), joined to
  `measurements` via `naming.config_key`. Unmeasured rows show no PPL or
  Loss, and their size is marked `≈` as a prediction. The intro claims
  "measured sensitivity" only when `probing_provenance == "measured"`, and
  otherwise prints a provenance warning. **C3:** `size_gb` is
  bytes / 1024³, so the column is now `Size (GiB)`, with a decimal
  `Size (GB)` column beside it (the unit HuggingFace shows). For example,
  qwopus "Q6" reads 23.15 GiB / 24.86 GB, where it used to read "23.15 GB".
  A Loss definition and units legend follows the table. Read-side only: no
  persisted format changed. (2026-11-01; files: magicquant/utils/model_card.py,
  tests/test_model_card.py, CHANGELOG.md; verified:
  `tests/test_model_card.py` 13 passed [5 existing + 8 new]; full suite
  1423 passed/30 skipped; `ruff check --select F` clean; qwopus fixture card
  rendered and inspected.)

### Added (2026-08-28 — fork: tier comparison harness + GGUF metadata repair)

- **`magicquant compare`** — side-by-side inference comparison across generated
  tiers, scoring each tier's answers against a fixed question set and reporting
  per-tier consistency. `magicquant/compare/` holds the CLI (`cmd_compare`), the
  `llama_cpp.Llama` inference driver (`inference`), reproducibility metadata
  capture (`metadata`), rendering (`output`), passage loading (`passages`), and
  answer scoring (`scoring`); `magicquant/data/` ships the passage corpus and
  `questions.yaml` it scores against. `inference.py` had never been committed on
  this fork despite `cmd_compare` importing it, so a clean clone could not run
  the subcommand at all.
- **`magicquant fix-metadata`** — detects and repairs GGUF metadata that
  disagrees with actual tensor content (motivating case: `block_count` larger
  than the real number of block groups, which makes llama.cpp reject an
  otherwise valid file). `magicquant/gguf/patch.py`, patched in place.
- (2026-08-28; files: magicquant/compare/* [new], magicquant/data/* [new],
  magicquant/gguf/patch.py [new], magicquant/__main__.py, pyproject.toml,
  README.md, tests/compare/* [new]; verified: full suite 1288 passed/39 skipped;
  `ruff check --select F` clean; `python -m magicquant --help` lists both)

### Fixed (2026-08-28 — Windows portability across measurement and encode paths)

- **Measurement subprocess cleanup could not kill orphaned grandchildren on
  Windows.** POSIX process groups have no Windows equivalent covering the case
  the stall cleanup exists for — a child that already exited leaving a grandchild
  holding the pipe, which `taskkill /T` cannot find because it walks a
  parent->child tree that is gone. Replaced with a Job Object via
  ctypes/kernel32: descendants inherit membership and `TerminateJobObject` kills
  every member regardless of tree state. Capability-detected via `hasattr`, never
  platform-sniffed, so POSIX behaviour is byte-for-byte unchanged.
- **`GGUFSource._read_raw_bytes` assumed `os.pread`,** absent on Windows. Falls
  back to `lseek`+`read` under a per-source lock, which is what makes the
  two-syscall pair atomic across the encode pool's threads. This surfaced a
  latent bug on EVERY platform: the unguarded lazy open let N threads each open a
  handle, and the losers' were garbage-collected — closing an fd while another
  thread was mid-read on it (EBADF). Now double-checked under the same lock.
- `ggml_binding` also probes `ggml-base.dll`/`ggml-cpu.dll`; `orchestrator.py`
  and `v2/search.py` quote the resolved binary as `'{path}'` rather than
  `{path!r}`, which renders Windows backslashes unreadably; test fakes use `.cmd`
  shims (a `.sh` is not executable on Windows — WinError 193) and utf-8 is pinned
  where the default would be cp1252.
- (2026-08-28; files: magicquant/gguf/source.py, magicquant/utils/llamacpp.py,
  magicquant/quant/ggml_binding.py, magicquant/orchestrator.py,
  magicquant/v2/search.py, tests/test_calib_corpus_quality.py,
  tests/test_measurement_pipe_stall.py, tests/test_qat_validate.py,
  tests/test_writer_parallel_encode.py; verified: full suite 1288 passed/39
  skipped on Linux; `ruff check --select F` clean; every touched file compiles
  under Python 3.10, the CI matrix floor)

### Changed (2026-08-28 — line endings pinned to LF)

- **`.gitattributes` (new): `* text=auto eol=lf`** plus explicit `binary` for
  png/npy/gguf/safetensors. This tree was reconciled with upstream on a Windows
  box and copied back, returning every text file as CRLF and setting the exec bit
  on 228 of 235 files — 54 files read as rewritten when none had changed. The
  binary markers are load-bearing: the tracked screenshot contains raw CR bytes
  a blind conversion would corrupt.
- `.gitignore`: added `bin/llama.cpp/` and `docs/superpowers/`; the latter is
  also removed from the repo.
- (2026-08-28; files: .gitattributes [new], .gitignore, docs/superpowers/*
  [removed]; verified: 0 CRLF files, 0 non-644 modes; content confirmed
  byte-identical pre/post conversion except CRLF->LF)

## [0.4.0] - 2026-12-01

Six months of work since 0.3.0. Highlights below; the full notes are in
[docs/changelog/0.4.0.md](docs/changelog/0.4.0.md).

### Added
- Streamed-bytes allocation: the v2 bandwidth model prices each tensor by the bytes actually streamed per token (`stream_weights()`), so MoE expert tensors are budgeted by use, not size.
- `Q5_0` and `Q5_1` schemes with shape-aware reachability; `PredictiveScorer(effective_bpw=...)` for real per-scheme cost.
- `LlamaCppTools.verify_model_loads`, a bounded load check, and `proposed_band_histogram` in `search_results.json`.
- Upstream-sync preparer (`tools/check_upstream_drift.py` now drafts the `arch_map` patch) and a tag-triggered release workflow.
- Built-wheel install smoke checks.

### Fixed
- K-quant hybrid renders lost metadata array signedness; `GGUFReader` now keeps each key's on-disk type.
- v2 probes aborted llama.cpp on `nemotron_h_moe` (`ssm_a`/`ssm_d`); the never-quantize mirror now covers all of upstream's rules.
- A measurement subprocess could hang for hours after its child exited; imatrix capture broke after the deadlock fix.
- Active learning fed an invalid residual that collapsed the search; `open_model_source` silently picked one GGUF from a directory of several; the distortion cache keyed on the absolute model path.
- GGUF reads honour `general.alignment` and bound header reads; F16 sampling and expert-imatrix distortion scales are consistent.
- `search` argparse defaults overrode environment settings; Pareto report and rank-correlation diagnostics fixed.

### Changed
- Requires Python >= 3.10 and `gguf>=0.19.0`. The distortion cache key changed, so existing distortion tables are rebuilt.
- Dropped unused `trl` and `datasets` from the `[qat]` extra; dead code removed from the reader, writer and orchestrator.

## [0.3.0] - 2026-06-09

*Backfills everything shipped since the 0.2.0 entry below. `pyproject.toml`'s version jumped straight from 0.1.0 to 0.3.0 in the commit dated here; no further version bump has landed since, so this single entry also covers work that kept shipping under 0.3.0 through 2026-08-07, the day before the cleanup branch started.*

### Added
- **Sub-4-bit IQ-quant family** (PR3): `IQ4_XS`/`IQ3_S`/`IQ3_XXS`/`IQ2_S`/`IQ2_XS`/`IQ2_XXS`/`IQ1_M`/`IQ1_S` added to the scheme registry, opt-in via `enable_iq` so the default search and its seed-42 regression fixture are unaffected; per-scheme `requires_imatrix` is read from the real libggml rather than guessed.
- **imatrix support** (PR4): `magicquant imatrix` captures an importance matrix via `llama-imatrix`; `create_hybrid_gguf(..., imatrix=...)` threads per-tensor importance vectors (true row width) into the encoder; Pass 1 hard-errors when a target type requires an imatrix but none was given; calibration and evaluation corpora are asserted disjoint.
- **v2 budget search** (`--algo v2`, `docs/redesign.md`): per-tensor × per-scheme distortion table (imatrix-weighted encode+decode through libggml), optional group-probe κ fitting, and an exact multiple-choice-knapsack allocator (`v2/allocate.py`) emitting the full predicted quality-size frontier in one solve; `--target-profile q4nx` restricts choices to NPU-packable schemes.
- **QAT-LoRA** (`magicquant qat`, `docs/qat.md`): fake-quant + straight-through-estimator training (`qat/fake_quant.py`) covering BF16/Q8_0/MXFP4/Q4_K/Q5_K/Q6_K/Q3_K/Q2_K/IQ4_NL, `QATLinear` expert-aware wrapping with `live`/`frozen` expert-quant modes, and a merge pipeline (`merge_qat_adapters`) back to a byte-identical GGUF pack.
- Validated end-to-end: QAT recovers 38.1% of quantization loss in the real shipped GGUF pack (B 12.56 / Q 14.21 / QT 11.94 / BT 10.92 PPL); `frozen` mode recovers roughly 55% of `live`'s recovery at about half the compute.
- **ROCmFPX fork schemes**: AMD-native `ROCMFP3/4/6/8` (ggml ids 100-104) registered opt-in via `enable_rocmfpx`; `ggml_binding` probes fork support by type name so a stock libggml raises a clear error instead of silently misencoding.

### Changed
- **libggml binding rewrite**: deleted ~850 lines of pure-Python K-quant encoders; every quantized type now routes through a ctypes binding calling `ggml_quantize_chunk` — the same function `llama-quantize` uses — proven byte-identical by a new encoder-parity test suite (`tests/integration/test_encoder_parity.py`).
- **Measured-search hardening**: added checkpoint/resume for long measured-search runs; `SensitivityProber(strict=True)` now raises `ProbeMeasurementError` on a failed probe instead of silently poisoning the run with heuristic sensitivities; probes measure against Q8_0 rather than BF16 and are scored by KL divergence against saved reference logits rather than raw perplexity.
- **KL probe/objective split**: `probe_kl` (default on) now gates KL-scored sensitivity probing independently of `enable_kl`, which alone controls the measured-search objective blend; falls back to PPL probing when logit capture isn't possible.

## [0.2.0] - 2026-04-03 — Production Hardening

### Bug Fixes
- **CRITICAL**: Added dtype validation guard in `encode_to_ggml_bytes()` — rejects non-floating-point tensors with descriptive error instead of silently producing corrupt output
- **CRITICAL**: Added dtype guard in GGUF writer worker thread before encoding dispatch
- Fixed `general.file_type` metadata mapping — was hardcoded to `1` for all branches, now uses a proper lookup table mapping quantization schemes to llama_ftype enum values

### Added
- `magicquant/config.py` — Pydantic-settings `BaseSettings` (`MagicQuantSettings`) for configuration via environment variables (`MAGICQUANT_` prefix) and `.env` files. Includes `validate_paths()` for startup checks and typed properties for `output_path` / `source_path`.
- `magicquant/logging.py` — Structured logging via structlog with `configure_logging()` (console or JSON output) and `get_logger()` factory. Consistent schema: `event`, `stage`, `tensor_name`, `progress`, etc.
- Tenacity retry wrappers on `calculate_perplexity()` subprocess call — `@retry(stop=stop_after_attempt(3), wait=wait_exponential(min=1, max=10))` handles transient GPU OOM and file-lock failures.
- `tests/test_quantization_guards.py` — 18 tests covering dtype validation, encoder output sizes, and BF16 round-trip correctness.
- `--dry-run` flag on `magicquant search` command — validates configuration, opens source model, verifies tensor count and architecture, checks llama.cpp availability, and reports a summary without running the search.

### Changed
- **Structured logging in orchestrator**: All `print()` statements in `orchestrator.py` replaced with `structlog` logger calls (`log.info`, `log.warning`, `log.error`). Every event includes a `stage` field for filtering (init, baseline, probing, measurement, build, generate, results).
- **Subprocess hardening** (`llamacpp.py`):
  - All `subprocess.run()` calls have explicit `timeout` parameters (30s for `which`/`where`, 600s for perplexity, 1800s for quantization).
  - No `shell=True` usage (verified by audit).
  - Proper error handling for both `CalledProcessError` and `TimeoutExpired` on every call.
  - Extracted `_parse_perplexity_output()` as a standalone function for testability.
- **Pathlib conversion**: Replaced `os.path.join()`, `os.path.exists()`, `os.path.isfile()`, `os.path.getsize()`, `os.makedirs()`, and `os.remove()` with `pathlib.Path` operations in `orchestrator.py`, `writer.py`, `llamacpp.py`, and `__main__.py`. Public APIs still accept `str` paths.
- **Dependencies**: Added `pydantic-settings>=2.0.0`, `structlog>=24.0.0`, `tenacity>=8.2.0`, `python-dotenv>=1.0.0` to core deps. Added `pytest-asyncio>=0.21.0` to dev deps.

## Future work

Surfaced by the 2026-08 cleanup audit but out of scope for a behavior-preserving pass — each needs its own design decision or investigation before anything touches it:

- Atomic-publish (temp-file + `os.replace`) crash-safety is implemented separately 7 times across 4 subsystems, 3-way diverged — needs one shared implementation.
- Two diverged dequant-symbol tables exist in the codebase and need reconciling into one.
- Safetensors shard discovery is implemented twice and needs folding into one.
- "Load `search_results.json` tier" logic is duplicated across 3 call sites and needs unifying.
- Config-signature computation is duplicated across 6 sites and needs unifying.
- The `tests/` tree itself (19.3k LOC) was never audited for dead code or duplication in this pass.
- `run_full_search` constructs its `SensitivityProber` WITHOUT `parameter_counts` — a real behavioral divergence between the measured-search and prediction-only paths (possible bug, needs investigation).
- A latent interaction between v2's `--target-profile q4nx` and `probe_scheme` was found during verification (possible bug, needs investigation).
- v2's scheme filter is missing v1's `IMATRIX_DEPENDENT_SCHEME_NAMES` gate, which compounds with an imatrix probe-cache issue fixed elsewhere in this cleanup pass.
- `SensitivityProber`'s `baseline_ppl_err` field is structurally unreachable.
- Writer metadata copy loses source KVs' on-disk GGUF value types (only the three split.* keys are filtered; a non-default-typed source key outside that set would still re-type). Proper fix: GGUFReader retains per-key types and the writer honors them.
- A llama.cpp load canary on the first probe artifact would convert writer-emits-unloadable failures into a direct named error instead of a KL-parse failure.
- A handful of additional lower-priority items were discussed during the audit but not individually written up (see `docs/cleanup-2026-08-plan.md` for the full notes).
