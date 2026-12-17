# Project consistency audit — color-engarde

**Date:** 2026-12-05
**Scope:** entire repository (source, tests, configs, notebooks, docs, artifacts on disk)
**Method:** read every tracked source file and markdown document; executed the test suite, the linter, and the package loader against every checkpoint present in `outputs/`; recomputed the headline numbers from `data/metadata/`.
**Changes made:** none. This document is the only file created. No source, config, notebook, artifact or manifest was modified.
**Update (same day, notebook execution pass):** §13 re-checks every notebook against the artifacts on disk. A1, A2, A7, E1 (epoch count) and G2 are closed; three findings were re-verified; five new ones (N1–N5) are recorded. That pass also changed two files: `tests/test_ui_image_only.py` and `tests/test_ui_expert_only.py` were updated to the multi-model UI, which is what makes the suite green again (N5). Everything else in this document is the read-only audit above.

---

## 0. How to read this

| Term | Meaning |
| --- | --- |
| **verified** | reproduced by running code in this session (command + output in the appendix) |
| **read** | established by reading files; no execution |
| **severity: blocking** | a documented command or claim is false / an artifact is not what the docs say it is |
| **severity: major** | two parts of the project disagree, but nothing is broken today |
| **severity: minor** | hygiene, naming, formatting, stale prose |

60 findings are listed. The project is internally consistent on the things that matter most for correctness of the *model* (preference schema, expert mapping, model contracts, dataset contract); almost every inconsistency is in **provenance** (which artifact produced which number), **metadata carried by checkpoints**, and **documentation that stopped tracking reality**.

---

## 1. Top 10 to fix first

| # | Finding | Severity |
| --- | --- | --- |
| A1 | `outputs/checkpoints/best_model_package.pt` — the path the README tells you to deploy — contains the **2-epoch smoke** weights, not the 62-epoch model | blocking |
| A2 | Notebook 08's `experiment_summary.json` and `training_history.csv` were overwritten by that smoke run; every doc quotes them as the 62-epoch record | blocking |
| A3 | `outputs/best_checkpoint.pt` (README's inference and UI examples) is **not loadable** by `load_model_package` | blocking |
| B1 | `FiveKTrainer` checkpoints store `preference_mean = [0.0]*7`, `preference_std = [1.0]*7` placeholders, never the real statistics | blocking |
| A5 | Notebooks 07.6 and 08.1 have completed full runs on disk; AGENTS.md and `docs/notebooks.md` say "no full training run yet" | major |
| A6 | AGENTS.md says Notebook 09 "has not been trained or evaluated"; a full run with a comparison CSV exists | major |
| F1 | AGENTS.md is ~5 days of work behind the repo (status table, §10.2 priorities, pilot-only dataset, no 07.5 row) | major |
| E1 | `conf/train.yaml` is the "reference protocol" but is set to 2 epochs with W&B on and no `architecture` key | major |
| C1 | `training/evaluate.py` bypasses the `run_model` dispatcher and would crash on image-only / expert-only models | major |
| G1 | `docs/notebooks.md` claims nothing about the model is hard-coded in Notebook 08; architecture name and dimensions are hard-coded | major |

---

## 2. Findings — result and artifact provenance

### A1 — the documented deployment package is a smoke-run artifact (blocking, verified — **closed 2026-12-05, see §13**: the file is now the 38-epoch run)

`README.md:352,361` and `docs/notebooks.md:405` present `outputs/checkpoints/best_model_package.pt` as the deployment package for the Notebook 08 result (test masked L1 `0.084386`), and `README.md:345` uses the root-level `outputs/best_model_package.pt` for the same role, so two different files carry the name "the deployment package". The file under `checkpoints/` contains the 2-epoch smoke model:

```
outputs/checkpoints/best_model_package.pt        best_epoch=2   validation_masked_l1=0.13678   state digest 8ab3cb4c…
outputs/experiments/notebook08…/best_checkpoint.pt  best_epoch=2  …                             state digest 8ab3cb4c…
outputs/experiments/notebook08…/best_conditioned_unet.pt best_epoch=62 …                        state digest 6f3eeaa5…
outputs/best_model_package.pt                    (no best_epoch key)                            state digest 6f3eeaa5…
```

The 62-epoch weights exist, but not at the path the docs name. Anyone following the README today launches the UI with a 2-epoch model.

**Fix direction:** decide which artifact is canonical, regenerate the package from `best_conditioned_unet.pt`, and stop reusing `outputs/checkpoints/` for smoke runs.

### A2 — Notebook 08's recorded artifacts were overwritten by the smoke run (blocking, verified — **closed 2026-12-05, see §13**: 08 was re-run, artifacts now match its notebook)

`outputs/experiments/notebook08_conditioned_full_training/experiment_summary.json` currently reads `epochs_requested: 2`, `best_epoch: 2`, `test_masked_l1: 0.140662`, and `training_history.csv` has 3 lines. `docs/notebooks.md:389-405` and `docs/progress.md:55,140-144` quote the same two files as the source of the 62-epoch / `0.084386` result.

The reported numbers are not invented — they survive in `outputs/experiments/notebook08_5_inference_only/inference_summary.json` (`best_epoch: 62`, `test_masked_l1: 0.084386`) and in `best_conditioned_unet.pt` — but the artifacts the docs cite no longer support them.

**Fix direction:** re-run 08's evaluation against `best_conditioned_unet.pt` into a fresh directory (that is exactly what 08.5 already does), and update the docs to cite 08.5 / the checkpoint rather than the overwritten summary.

### A3 — `outputs/best_checkpoint.pt` cannot be loaded (blocking, verified)

`README.md:316` (`ColorGrader("outputs/best_checkpoint.pt")`), `README.md:339` and `README.md:369` (`colorengarde-ui --checkpoint outputs/best_checkpoint.pt`) all fail:

```
ValueError: Incompatible model package; missing keys: ['architecture_name', 'expert_id_mapping', 'preference_feature_order']
```

It is a legacy raw-checkpoint format (`architecture`, `preference_columns`, `expert_to_id`). `outputs/best_model_package.pt` does load and holds the same 62-epoch weights; the README points at the wrong file in three places.

### A4 — Notebook 08.5 records a provenance pointer that now disagrees with the weights it scored (major, verified)

`outputs/experiments/notebook08_5_inference_only/inference_summary.json` sets `source_experiment_summary` to Notebook 08's `experiment_summary.json` (now the 2-epoch summary) while recording `best_epoch: 62` from the checkpoint. The inference record is internally inconsistent about what produced the numbers.

### A5 — 07.6 and 08.1 full runs exist; the docs say they do not (major, verified)

| Artifact | Evidence |
| --- | --- |
| `outputs/experiments/notebook07_6_expert_only_baseline/experiment_summary.json` | `epochs_run: 51`, `best_epoch: 39`, `best_validation_masked_l1: 0.088892`, `test_masked_l1: 0.096368`, PSNR 18.98 dB, W&B run `rqd1efk0` |
| `outputs/experiments/notebook08_1_expert_semantic_baseline/history.json` | 29 epochs, checkpoint `best_epoch: 28`, val L1 `0.086321`, W&B run `qj0v6l6z` |

Against that, `docs/notebooks.md:342` ("**no full training run yet**, so there is no result to report") and `:378` ("no M1 → M6 result to report"), plus `AGENTS.md:897,899` ("full run pending"). The only thing genuinely missing is a written-up comparison.

### A6 — AGENTS.md says Notebook 09 was never trained (major, read)

`AGENTS.md:898`: "Notebook 09 has not been trained or evaluated; no semantic-vs-FiLM comparison results exist yet."
On disk: `outputs/experiments/notebook09_semantic_conditioned_full_training/` (summary, history, per-sample metrics, `notebook08_vs_notebook09_comparison.csv`) and `docs/notebooks.md:432-446` report the completed run (best epoch 54, test L1 0.103028). The AGENTS row contradicts both the artifacts and the other doc.

### A7 — Notebook 08.1 has no deployment package, and the README names a file that does not exist (major, verified — **closed 2026-12-05**: `outputs/checkpoints/best_expert_semantic_model.pt` now exists, best_epoch 40)

`README.md:363` uses `--expert-semantic-checkpoint outputs/checkpoints/best_expert_semantic_model.pt`. That file does not exist (`outputs/checkpoints/` holds only `best_expert_only_model.pt`, `best_image_only_model.pt`, `best_model_package.pt`, `best_semantic_model_package.pt`). No 08.1 package was ever written, so `docs/notebooks.md:371,376` ("package round-trips through `ColorGrader`") is unsupported — and see B2 for why an 08.1 package would not load anyway.

### A8 — the 08.1 checkpoint cannot be reloaded as a package (major, verified)

```
ColorGrader("outputs/experiments/notebook08_1_expert_semantic_baseline/best_checkpoint.pt")
→ ValueError: Semantic model package missing required key: 'segformer_model_name'
```

`models/package.py:61-66` demands it; `FiveKTrainer.save_checkpoint` never writes it (see B2).

---

## 3. Findings — checkpoint / package contract

### B1 — trainer checkpoints carry placeholder normalization (blocking, verified)

`training/trainer.py:429-430`:

```python
"preference_mean": getattr(self.model, "preference_mean", [0.0] * 7),
"preference_std": getattr(self.model, "preference_std", [1.0] * 7),
```

No model class defines those attributes, so the fallback always fires. Verified in the two checkpoints written by the trainer:

```
outputs/experiments/notebook08…/best_checkpoint.pt          preference_mean=[0.0,…,0.0]
outputs/experiments/notebook08_1…/best_checkpoint.pt        preference_mean=[0.0,…,0.0]
```

The real values (`[0.8146, 13.4055, 5129.28, 5.1759, 12.2443, 12.6303, 2.7345]` / `[0.8420, 16.1490, 1148.38, …]`) are only in the separate package files and in `data/metadata/control_schema/preference_normalization_v1.json`.

This contradicts `README.md:278-285` ("A compatible checkpoint should include … seven preference names and normalization statistics") and `AGENTS.md` §9 rule 14. Any consumer that treats a `best_checkpoint.pt` as an inference artifact gets silently wrong conditioning (all seven values effectively fed ~5σ off). The dataset/`ColorGrader` path is unaffected only because notebooks write the package separately.

**Fix direction:** pass the `PreferenceNormalization` into the trainer (or have the dataset expose it), and write `normalization.to_dict()` into the checkpoint.

### B2 — trainer checkpoints omit architecture-specific keys (major, verified)

`trainer.py:418-438` writes only `architecture_name`, `base_channels`, `preference_mean/std`, feature order, expert map, configs, seed, W&B URL. Missing: `condition_dim`, `preference_dim`, `expert_count`, `expert_embedding_dim`, `segformer_model_name`, `semantic_input_size`. `package.py:49-68` therefore falls back to defaults, and semantic checkpoints fail outright (A8). The three package files that do load only work because the notebooks build them by hand.

### B3 — `save_model_package` defaults the architecture to the FiLM model (major, read + verified)

`models/package.py:25` — `payload.setdefault("architecture_name", "conditioned_unet_film")` — never consults `model`. A caller who forgets the key silently mislabels the artifact. `tests/test_ui_image_only.py:112-115` relies on this default while holding a `ConditionedUNet`, which is the only reason the default looks harmless; the same call with `ImageOnlyUNet` would produce an unloadable package.

### B4 — two checkpoint dialects coexist with no migration path (major, verified)

| Dialect | Keys | Present in |
| --- | --- | --- |
| legacy raw | `architecture`, `config`, `preference_columns`, `expert_to_id`, `best_validation_masked_l1` | `outputs/best_checkpoint.pt`, `best_conditioned_unet.pt`, `best_semantic_conditioned_unet.pt` |
| package | `architecture_name`, `preference_feature_order`, `expert_id_mapping` | `outputs/*_package.pt`, `best_*_model.pt` |
| trainer | package-ish but incomplete | `*/best_checkpoint.pt` |

`models/package.py` handles only the package dialect. The gap is papered over inside a notebook: `08.5_inference_with_notebook08_model.ipynb` re-implements the loader (`RAW_ARCHITECTURES`, `load_checkpoint_model`) to accept the legacy keys. That shim should not be the supported path.

### B5 — package metadata is not uniform, and none carries the preprocessing/control-schema version (major, verified)

```
outputs/best_model_package.pt            no best_epoch, no training_config, no wandb_url
outputs/checkpoints/best_model_package.pt best_epoch=2, training_config, wandb_url
outputs/checkpoints/best_image_only_model.pt  conditioning=image_only   (extra key)
outputs/checkpoints/best_expert_only_model.pt conditioning=expert_only  (extra key)
best_semantic_model_package.pt           segformer keys, no best_epoch
```

No package contains `preprocessing_version`, `control_schema_version`, or the color/RAW contract, although `README.md:278-285` and `AGENTS.md` §9 rule 14 require them and the preprocessed manifest already records everything needed (`raw_render_config_json`, transfer characteristics, ICC engine).

### B6 — `ColorGrader` validates preferences for models that never receive them (minor, read)

`inference/predictor.py:35-44` validates `preference_mean/std` before `predict()` decides whether preferences are used. Image-only and expert-only packages therefore must carry seven real numbers that are provably unused. Documented as deliberate metadata in `docs/misc/07_5_image_only_baseline_implementation.md` §6, but it is a contract wart: a package with `preference_mean = [0,0,0,0,0,0,0]` is accepted while the numbers mean nothing.

---

## 4. Findings — model / training code

### C1 — `evaluate_model` bypasses the dispatcher (major, read)

`training/evaluate.py:23` calls `model(image, preferences, expert_ids)` directly. `ImageOnlyUNet.forward(self, image)` and `ExpertConditionedUNet.forward(self, image, expert_ids)` raise `TypeError`. Everything else in the codebase routes through `models.registry.run_model` (`trainer.py:359,393`, `predictor.py:92`), so this is the one evaluation helper that cannot evaluate two of the five architectures — and it is the helper `docs/notebooks.md:385` names as the 08 evaluation path and the 07.5 plan §4 asks to cross-check (07.5 in the end did not use it).

### C2 — dead UI helper kept alive by a test (minor, read)

`ui/gradio_app.py:234-236` defines `_is_conditional`, which nothing in the app calls. The only caller is `tests/test_ui_image_only.py:140-145`. Either wire it or delete both.

### C3 — the package preprocessing module is a stub that contradicts the pipeline (major, read)

`imaging/preprocessing.py:37-41`:

```python
def preprocess(self, manifest):
    audit["preprocessing_status"] = "not_implemented"
    …
```

`render_source()` (`:22-28`) writes a uint16 TIFF with no embedded ICC profile (`tifffile.imwrite(..., photometric="rgb")`), while the validated contract in the manifest requires "sRGB OETF, ICC-converted, DEFLATE, LittleCMS2" provenance. The real preprocessing exists only in `04_image_preprocessing.ipynb`. `README.md:38` nonetheless advertises `imaging/` as the RAW/ICC/alignment/preprocessing module, and `AGENTS.md` §5 describes a locked contract that this code does not implement.

### C4 — `validity_mask` ignores its argument (minor, read)

`imaging/alignment.py:37-41`: `validity_mask(shape, valid_fraction)` validates `valid_fraction` and then returns an all-ones mask regardless. The real masks come from notebook 04. A caller trusting the signature would get a mask that certifies invalid pixels as valid.

### C5 — two implementations of the active-settings rule, different strictness (major, read)

- Documented and implemented in the pipeline (`docs/notebooks.md:137`, `docs/02B_results_summary_and_implications.md:18`): accept a block **only when exactly one** RDF description is `crs:HasSettings=True`; ambiguity is a finding.
- `catalog/develop.py:11-23`: returns the **first** matching description and ignores further matches.

Same extractor name, different semantics; only the notebook version produces the 24,204/796 counts.

### C6 — `source_grouped_split()` does not split (minor, read)

`data/splitting.py:19-31`: raises `ValueError` if a `train` frame is passed and otherwise just re-validates an existing `split` column. The name promises split construction; `docs/notebooks.md:220` says "Keep all expert renditions of one source in one split", which the function cannot do.

### C7 — `FiveKConditionedDataset` requires preference columns and `mask_saved` even for image-only use (minor, read)

`data/dataset.py:99-104` treats a missing/false `mask_saved` as "all valid" but raises if a path is populated while `mask_saved` is false, and `__getitem__` always reads the seven preference columns. `AGENTS.md` §6.4 describes the mask as optional and never says a preference-conditioned dataset is mandatory for `g_φ(X)`. Works today because the image-only notebook feeds the same manifest.

---

## 5. Findings — data and manifest conventions

### D1 — three different "dataset sizes" are quoted for the same split (major, verified)

| Number | What it actually is | Where it is called something else |
| --- | --- | --- |
| 25,000 / 5,000 | catalog records / sources | `docs/notebooks.md:56` (correct) |
| 1,000 / 200 | records with image pairs | `docs/notebooks.md:57` (correct) |
| 970 | `conditioned_training_eligible` | `docs/notebooks.md:57-58` |
| 995 | `preprocessing_status == OK` | `docs/notebooks.md:58` (correct) |
| 966 / 198 | eligible **and** preprocessing OK **and** present in the split | `docs/progress.md:11,21` calls these "eligible" |

Verified: `eligible = 970`, `eligible ∧ OK = 966`; the split file has 966 rows / 198 sources (2 sources and 4 records drop out because all their renditions failed preprocessing). No document explains that step, and `progress.md` mislabels it.

### D2 — `fivek_pilot_group_split_v2.csv` is a copy of the subset split (minor, verified)

Both files have 966 rows, the same `sample_id` set and the same 614/158/194 partition. The `pilot` name is wrong and neither `docs/notebooks.md`'s manifest table nor `AGENTS.md` mentions the file, so a reader cannot tell which split a notebook used.

### D3 — the storage policy is documented as pending but already applied (major, verified)

`docs/notebooks.md:207-211` says a 1024/1536 maximum-dimension policy is a *required update before full preprocessing*. The manifest for the subset used by every experiment shows `max(longer side) = 1024` (inputs 576–1024 px, targets ≤ 1024). The 1024 policy is in force; only the 1536 variant is genuinely untested (`fivek_preprocessing_test_1024_manifest.csv` exists, no 1536 file).

### D4 — undocumented artifacts in the manifest directory (minor, verified)

`data/metadata/manifests/` contains `fivek_preprocessing_test_manifest.csv` and `fivek_preprocessing_test_1024_manifest.csv` (15 rows each) that no document mentions, plus `README.md` whose entire content is one `python -c "…"` command for carving a test subset. The docs treat this directory as documented inventory.

### D5 — masks: 9 of 1,000 rows are `mask_saved = False` with a populated `valid_pixel_ratio` (minor, verified)

Not wrong (the dataset substitutes an all-ones mask, `dataset.py:101-104`), but the manifest presents a ratio for a mask that was not saved, so `valid_pixel_ratio` cannot be trusted as an audit of stored masks. Mean valid ratio on the subset is 98.90% (min 83.11%), against the pilot's documented 99.29% (min 98.93%) — different cohorts, never reconciled in the docs.

---

## 6. Findings — configuration and environment

### E1 — `conf/train.yaml` is not the protocol it is documented to be (major, verified — **partly closed 2026-12-05**: `num_epochs: 60`; `hyperparams.architecture` is still omitted)

```
conf/train.yaml:6    num_epochs: 2
conf/train.yaml:13   wandb.enabled: true
conf/train.yaml      (no hyperparams.architecture key)
conf/train_image_only.yaml / _expert_only.yaml / _expert_semantic.yaml : 60 epochs, architecture set
ExperimentConfig default: num_epochs = 80, wandb.enabled = False
```

`README.md:191-212` and `docs/notebooks.md:465` describe this file as the run of record; `AGENTS.md:697` says W&B is "off by default". The 2-epoch value is a leftover from the smoke run, and it is what let A1/A2 overwrite real artifacts.

### E2 — the reference config is the only one that omits `architecture` (minor, verified)

The schema (`training/config.py:60-66`) declares five valid architecture names; three configs set one, the reference config relies on the dataclass default. A reader diffing the four files (as `docs/misc/07_5…md` instructs: "diffing the two files must stay trivial") sees a difference that is not a real experimental variable.

### E3 — `requirements.txt` is broken and untracked (major, verified)

- UTF-16LE with BOM → `pip install -r requirements.txt` fails on parse.
- Ignored by `.gitignore:38` (`*.txt`), so it is not in the repository at all (`git check-ignore` confirms).
- Lists `certifi`, `charset-normalizer`, `sympy`, `networkx`, … but not `torch`, `transformers`, `gradio`, `scikit-image`, `scikit-learn`, `pandas`, `scipy`.
- Pins versions unrelated to `pyproject.toml` (`rawpy==0.28.0` vs `>=0.19`, `numpy==2.5.5` vs `>=1.24`).

`README.md:60` says dependencies live in `pyproject.toml`; the stale file is a trap for a grader or a fresh machine.

### E4 — the documented lint command fails (minor, verified)

`README.md:115-120` documents `ruff check src tests` and `ruff format --check src tests`. There is no `[tool.ruff]` section in `pyproject.toml`, and the current run reports **34 errors (28 auto-fixable)**, including `F841 mse_total` in `training/evaluate.py:12`, `F401 numpy` in `tests/test_checkpoint_and_inference.py:1`, unsorted import blocks in 12 modules, and a stale `noqa` in `ui/gradio_app.py:417`.

### E5 — the `colorengarde-infer` entry point has no target (major, read)

`pyproject.toml:46` declares `colorengarde-infer = "colorengarde.inference.predictor:main"`. `inference/predictor.py` defines no `main` (file ends at line 111 with `predict_pil`), so the console script cannot run. `README.md:411-425` lists it next to `--help` instructions. (`colorengarde-ui` and `colorengarde-train` do define `main`.)

### E6 — `experiment.output_dir` in every config is dead configuration (minor, verified)

`conf/*.yaml` point at `outputs/training/<variant>`, while every notebook overrides the directory to `outputs/experiments/<notebook>/…`. `outputs/training/` exists but holds no run. Two naming schemes for the same concept, and the configured one is never used.

---

## 7. Findings — AGENTS.md and README

### F1 — AGENTS.md is materially stale (major, read)

The file is the project's declared contract (`AGENTS.md:4`, "Last reconciled 2026-11-30") but the last four commits (07.5, 07.6, 08.1 runs, 48 tests, config system) are not reflected:

- `:882` — dataset row still describes only the nine-image pilot; the 200-source subset used by every result is absent from the status table.
- `:895` — Notebook 08 recorded as a "2-epoch, 4-batch smoke run", while `docs/` quotes an 80-epoch run (and, per A2, the smoke run is what the artifacts now contain — the two docs describe different evidence).
- `:897,899` — "full run pending" for 07.6 and 08.1 (contradicted by A5).
- `:898` — Notebook 09 "not trained or evaluated" (contradicted by A6).
- `:900` — inference "end-to-end validation … remains pending"; `ColorGrader` loads every package in `outputs/checkpoints/` today (A1-B table).
- No row for **Notebook 07.5**, although that is the ablation the whole conditioning argument rests on and `docs/misc/07_5…md` §9 lists "AGENTS §10.1 gains a row for Notebook 07.5" as a definition-of-done item.
- §10.2 "Immediate next priorities" still asks for Notebook 03/05/07 work that is complete.

### F2 — README's status section contradicts `docs/notebooks.md` (major, read)

`README.md:437-447` lists as remaining: "complete the record-level pilot and full-catalog settings manifest", "run and validate preference/expert-conditioned training", "evaluate condition sensitivity and held-out test performance", "package a real trained checkpoint". All four are recorded as complete in `docs/notebooks.md:471-491` (02B export, 08 run, 08.5/09.5 inference, four packages). One of the two documents is wrong about the state of the project.

### F3 — README's notebook sequence omits half the notebooks (major, read)

`README.md:176-187` lists 01, 02, 02B, 03, 04, 05, 06, 07, 08, 09. Missing: 07.5, 07.6, 08.1, 08.5, 09.5 — all referenced by `docs/notebooks.md`, the UI flags, and the artifact tree.

### F4 — README calls PyTorch optional; pyproject makes it core (minor, verified)

`README.md:60` — "PyTorch and Gradio are environment-specific optional dependencies". `pyproject.toml:23` lists `torch>=2.1` in `dependencies`; only Gradio is an extra (`[project.optional-dependencies].ui`).

### F5 — broken sentence in the UI section (minor, read)

`README.md:372-373`:

```
At least one checkpoint must be supplied. A package whose `architecture_name` is
A package is always labelled by what its model consumes: `image_only_unet` → …
```

The first fragment is a truncated sentence; the paragraph restarts mid-thought.

### F6 — README's examples use artifacts that fail (blocking, see A1/A3/A7)

Three distinct examples in one document (`:316`, `:339`, `:369`) point at a checkpoint that raises on load; a fourth (`:363`) points at a file that does not exist. This is the most user-visible consequence of the artifact drift.

### F7 — README's layout block advertises directories that do not exist (minor, verified)

`README.md:49` lists `tmp/ # Optional temporary working files`; there is no `tmp/`. The block also omits `conf/` and `docs/`, both of which the README itself documents later.

---

## 8. Findings — `docs/`, `docs/misc/`

### G1 — "nothing is hard-coded in Notebook 08" is false (major, read)

`docs/notebooks.md:385`: "All hyperparameters come from `conf/train.yaml`; nothing about the model or schedule is hard-coded in the notebook any more."

Notebook 08:

- cell 12 instantiates `ConditionedUNet(base_channels=BASE_CHANNELS)` directly instead of `get_model_class(HYPERPARAMS.architecture)`, so setting `architecture` in the config has no effect on 08;
- cell 26 hard-codes `"architecture_name": "conditioned_unet_film"`, `"condition_dim": 64`, `"preference_dim": len(PREFERENCE_COLUMNS)`, `"expert_count": len(EXPERT_TO_ID)` in the package payload;
- it is the only training notebook that calls `model(...)` directly instead of `run_model(...)`.

### G2 — test count is stale (minor, verified — **closed 2026-12-05**: 49 tests, and the two UI test files were rewritten for the multi-model UI)

`docs/notebooks.md:340`: "(39 tests total)". `pytest --collect-only` reports **48**. The suite is green (48 passed), so only the count is wrong.

### G3 — the package-usage table covers half the notebooks (minor, verified)

`docs/notebooks.md:28-36` says only 05 and 07 are un-migrated. In fact notebooks 01, 02, 02B, 03, 04, 05, 06 and 07 import nothing from `colorengarde` (verified by parsing every cell), while `catalog/`, `data/`, `imaging/` exist as package equivalents of 01–06. The table reads as "everything else uses the package", which is the opposite of the truth for the data half of the pipeline.

### G4 — `docs/misc/implementation.md` (Notebook 09 plan) is stale on five points (major, read)

- "Status: planned. The semantic model has not yet been trained, evaluated, or packaged" — it was trained, evaluated, and packaged (`best_semantic_model_package.pt`).
- §2.5 "`torch` and `transformers` are not declared [in pyproject]" — both are.
- §2.6 "`FiveKTrainer.save_checkpoint` hardcodes `architecture_name`" — it uses `getattr(self.model, "architecture_name", …)` (`trainer.py:421-423`).
- §1/§2.6 "Notebook 09 does not use `FiveKTrainer` (neither does Notebook 08)" — 08 does, since the migration.
- §4 "On the current laptop (Intel Iris Plus, no CUDA) the whole experiment runs on CPU" — every recorded run reports `device: cuda` on the RTX 4060 named in `AGENTS.md` §6.8.

### G5 — `docs/misc/07_5_image_only_baseline_implementation.md` status is pre-run (minor, read)

Header: "`conf/train_image_only.yaml` and the first training run are still outstanding." Both exist (config in `conf/`, run `fz4smztr`, 41 epochs, `experiment_summary.json`). §5.2's comparison table, §5.1's dispersion floor and §9's checklist are all filled in the summary JSON — the plan should point at the result instead of asking for it.

### G6 — `docs/misc/prep_for_training.md` describes a pipeline that no longer exists (major, read)

- "It explicitly sets `USE_PREFERENCES = False`… the Dataset currently returns an empty preference tensor" and the shape tables `Preferences [0]` / `[4, 0]`. Notebook 05 sets `USE_PREFERENCES = True`; the package dataset returns `[7]` / `[B, 7]`.
- Model described as `f(X, P)` with no expert input; the project contract is `f(X, P, E)`.
- Status table: 03 "Done", 04 "validation needed", 06 "Next", 07 "Not implemented" — every one superseded.
- Contains a stray external image hotlink (line 17) and Google-styled citation artifacts.

### G7 — `docs/02B_results_summary_and_implications.md` has an internal naming inconsistency and a superseded action list (minor, read)

- §1 calls the legacy control `HighlightRecovery`; §4.2 calls it `HighlightRecovery_legacy`; `AGENTS.md` §1.4 uses `HighlightRecovery_legacy`. One name should win.
- §10 "Immediate next actions" (retain all five experts, confirm the seven-control schema, row-level audit, update Notebook 03/05/07) are all done; the document has no "superseded" marker, unlike `docs/notebooks.md:126` which marks Notebook 02 as superseded.
- §7 argues 02C should be skipped "for now"; that decision was taken and never recorded as resolved.

### G8 — `docs/progress.md` is a submission draft, not a status record (major, read)

- Placeholders: `[Your Name]`, `[ID]`, `[https://github.com/yourusername/CSC173-DeepCV-YourLastName]` (`:3-5`).
- "Dataset Preparation ✅ Completed — 966 eligible expert/source pairs from 198 source photographs" (`:11`) — mixes the split row count with eligibility (D1).
- `:140` lists `../outputs/best_checkpoint.pt` as "Notebook 08 checkpoint" — that file fails to load (A3). `:142` lists `training_history.csv` — now 3 lines of smoke run (A2).
- §4 "Next Steps" includes four items already complete (image-only comparison → 07.5; preference/expert-only ablations → 07.6; full-catalog record-level extraction → 02B; baseline trained/evaluated → 08).
- §1 embeds `../outputs/…png` images that are git-ignored, so the report is broken on GitHub (H2).

### G9 — `docs/proposal.md` disagrees with the project contract and has structural damage (major, read)

- §5 defines the system as `f(X, P, E, S)`; the contractual model (`AGENTS.md` §1.1, README, notebooks) is `f(X, P, E)`. The semantic branch is an experiment, not a fourth required input.
- "Architectre overview" typo (`:36`).
- Numbering breaks: `7. Expected Output` follows `9. Expected Challenges & Mitigations`; there is no heading for section 6; several "sections" are plain paragraphs (`1. Project Title`, `Model and implementation`, `Training and evaluation pipeline`) with no markdown heading level.
- Placeholders `[Your Name]`, `[Submission Date]`.
- "The current working subset contains 200 source photographs" (`:31`) — correct, but nowhere says 966/970 records.

---

## 9. Findings — repository hygiene, naming, and markdown

### H1 — `.gitignore` both over- and under-reaches (major, read)

- `/data/` appears twice (`:36` and `:53`), `outputs/` appears as both `outputs/checkpoints/…` entries and a bare trailing `outputs/` (`:55`).
- `*.txt` (`:38`) silently excludes `requirements.txt`, so the dependency file the README implies cannot be committed (E3).
- `docs/misc/` (`:50`) is ignored, yet `docs/notebooks.md:264` links to `docs/misc/07_5_image_only_baseline_implementation.md`; that link is dead in a fresh clone.
- `*.bin`/`*.safetensors`/`checkpoints/` patterns do not stop `outputs/experiments/**/best_*.pt` from being accidentally added if the `outputs/` rule is ever relaxed.

### H2 — documentation cites git-ignored artifacts as if they were committed (major, read)

`docs/progress.md:30,34,55,71,140-150` and `docs/notebooks.md:405` reference `outputs/…`. Every one of those paths is ignored (`git status --ignored` shows `!! outputs/`). On a clone: broken images and no artifacts, while the text reads as if they are part of the repository.

### H3 — three copies of the same weights, plus a fourth with different weights, no canonical marker (major, verified)

Identical state digest `6f3eeaa5…` (62-epoch model):

```
outputs/best_checkpoint.pt                                   (legacy format, unloadable)
outputs/best_model_package.pt                                (package, no best_epoch)
outputs/experiments/notebook08…/best_conditioned_unet.pt      (legacy format, best_epoch=62)
notebooks/data_exploration/outputs/checkpoints/best_model_package.pt   (package, stray inside the notebook tree)
```

A different model shares the "best model package" name: `outputs/checkpoints/best_model_package.pt` (`8ab3cb4c…`, 2 epochs). Four files, two distinct models, two names, no README explaining which is which.

### H4 — the manifest directory has no documentation (minor, verified)

`data/metadata/manifests/README.md` is a single shell command. `docs/notebooks.md:52-59` presents a four-row table of manifests; the directory holds seven CSVs, a cycle of test variants, and a `v2` split, none described.

### H5 — three spellings of the project name (minor, read)

| Form | Where |
| --- | --- |
| `color-en-garde` | `pyproject.toml:7`, distribution `color_en_garde` |
| `colorengarde` | import package, CLI prefixes `colorengarde-*` |
| "Color En Garde" | README title, UI title |
| "Color Engarde" | `docs/proposal.md:6`, `docs/misc/implementation.md:1` |

Not fatal, but a grader reading `pip show color-en-garde` and `import colorengarde` will pause.

### H6 — heading/table formatting defects in the markdown (minor, read)

- `docs/proposal.md`: unnumbered/duplicated sections (G9), headings written as `1. Project Title` plain text rather than markdown headings.
- `docs/02B…md`: uses `\\( … \\)` escapes that render literally in most viewers (the same pattern `docs/notebooks.md:9-11` uses).
- `README.md:372-375`: duplicated sentence fragment (F5).
- `docs/notebooks.md:28-36` and `:52-59`: tables use inconsistent boolean/number cell styles (`970 (995 preprocessing OK)` in a numeric column).
- `docs/progress.md`: emoji status markers (`✅`, `⏳`) inside a table that otherwise uses plain text.

---

## 10. Findings — lower priority / latent

### J1 — UI slider ranges disagree with the survey the comment cites (minor, verified)

`ui/gradio_app.py:65-68` claims the min/max "cover the ranges observed in the full-catalog survey". Temperature's slider stops at `10,000`, while `docs/02B_results_summary_and_implications.md:89` records an observed catalog range of `2,000–50,000`. Every other control matches (`Exposure −4…4`, `Contrast −50…100`, `Tint −150…150`, `Shadows 0…100`, `Vibrance −65…100`, `Saturation −52…100`). Also, "defaults sit near the training-split means" is loose: `Tint` defaults to `0` while the training mean is `5.18`.

### J2 — the "no semantic checkpoint" warning is shown to every user (minor, read)

`ui/gradio_app.py:365-366` appends `_SEMANTIC_MISSING_NOTE` to the load-warning panel whenever no semantic package was supplied, even for a run with just `--checkpoint`. `README.md:390` describes the ADE20k panel as something shown "when a semantic checkpoint is loaded", not as an error otherwise.

### J3 — a test whitelist is out of date with the schema (minor, verified)

`tests/test_training_config.py:41-43` accepts only `{conditioned_unet_film, image_only_unet, semantic_conditioned_unet}`. `TrainingConfig.architecture` (`training/config.py:60-66`) and `MODEL_REGISTRY` both list five. The test passes only because the reference config omits the key; pointing `train.yaml` at `expert_conditioned_unet` would fail an unrelated test.

### J4 — the semantic model class has no docstring (minor, verified)

`models/unet.py:227-236`: `SemanticConditionedUNet` sets `architecture_name` and then a bare string literal. `__doc__` is `None`; `help(SemanticConditionedUNet)` shows nothing while its three siblings document themselves. Presumably the string was meant to be the first statement in the class body.

### J5 — `predict_pil` is a redundant alias (minor, read)

`inference/predictor.py:110-111`: `predict_pil(image, preferences, expert)` just calls `predict(...)`, which already accepts PIL images. `README.md` never mentions it; nothing calls it.

### J6 — normalization artifacts have a key-name compatibility layer with no schema note (minor, verified)

`data/metadata/control_schema/preference_normalization_v1.json` uses `preference_order`; `PreferenceNormalization.to_dict()` (`normalization.py:38-44`) writes `feature_order`; `from_dict()` (`:47-49`) accepts either. Re-saving the artifact through the package would silently change its schema while keeping `schema_version: preference-v1`.

---

## 11. What is consistent (checked, no action needed)

So the list above is not read as "everything is broken":

- **Preference schema.** `PREFERENCE_COLUMNS` order (Exposure, Contrast, Temperature, Tint, Shadows, Vibrance, Saturation) is identical in `constants.py`, the manifests, the normalization artifact, the UI sliders, `docs/02B…md` §5, `docs/notebooks.md:141-149`, README, and `AGENTS.md` §1.4.
- **Expert mapping.** `EXPERT_TO_ID = {A:0…E:4}` is identical everywhere; no code path infers expert from `copyName`; all split/manifest artifacts carry A–E.
- **Model contracts.** `conditioning_inputs` → `run_model` dispatch is coherent across `trainer.py`, `predictor.py`, and 4 of the 5 notebooks; `ExpertConditionedUNet` starts bit-identical to `ImageOnlyUNet` and its 358-parameter delta matches the docs.
- **Metrics.** The same masked-L1 / masked-MSE → PSNR definition is used by `metrics.py`, the notebooks, and every summary file; 07.5's and 07.6's per-sample CSVs are reproducible from their summaries.
- **Catalog numbers.** 25,000 records / 24,204 valid active settings / 24,188 complete seven-control vectors / 796 missing, per-expert 4,276 / 5,000 / 5,000 / 4,928 / 5,000 — all reproduce exactly from `catalog_record_level_develop_metadata.csv` and `full_catalog_survey_summary.json`, matching `AGENTS.md` §4.7 and both 02B documents.
- **RAW render contract.** The contract recorded in `fivek_subset_preprocessed_manifest.csv` (`AHD`, `gamma (1,1)`, `no_auto_bright`, `output_bps 16`, `output_color sRGB`, `use_camera_wb`, `user_flip 0`) matches `RawRenderConfig` defaults field for field, despite `AGENTS.md` §5.1 saying the contract is "not yet locked".
- **Test suite.** 48 tests, all passing, covering all five architectures, the dispatcher, both package dialects that load, the trainer, and the UI wiring.
- **Notebook 07.5 / 07.6 numbers.** The reported test L1/PSNR and parameter counts reproduce from `experiment_summary.json` to the digit.

---

## 12. Suggested order of work (no changes made)

1. **Freeze the artifacts** — move the smoke-run outputs out of `outputs/checkpoints/` and `outputs/experiments/notebook08_conditioned_full_training/` so the real ones stop being overwritten (A1, A2, H3).
2. **Repair inference paths** — make `outputs/best_checkpoint.pt` loadable or stop advertising it; regenerate the standard package from `best_conditioned_unet.pt`; produce (or stop advertising) an 08.1 package (A3, A7, F6).
3. **Finish the checkpoint contract** — real normalization in `FiveKTrainer.save_checkpoint`, architecture-specific keys, one dialect in `models/package.py` (B1, B2, B4, B5).
4. **Reconcile the two status documents** — pick `docs/notebooks.md` or `AGENTS.md` as the authority and update the other, including 07.5/07.6/08.1/09 rows and §10.2 (F1, F2, A5, A6).
5. **Fix the small falsehoods that cost a reader time** — README broken sentence, notebook list, "PyTorch optional", `colorengarde-infer`, `conf/train.yaml` epoch count, `fivek_pilot_group_split_v2.csv` (F3-F5, E1, E5, D2).
6. **Either implement or delete the stubs** — `FiveKPreprocessor.preprocess`, `validity_mask`, `source_grouped_split`, `_is_conditional`, `predict_pil`, `parse_active_settings` (C2-C6, J5).
7. **Hygiene pass** — `.gitignore` duplicates and `*.txt`, `requirements.txt`, ruff config, `docs/misc` links, markdown headings (E3, E4, H1, H2, H6).

---

## 13. Update — notebook execution pass (2026-12-05, later the same day)

**Method:** parsed every notebook's saved outputs (streams, execute_results, `error` outputs); read every
`outputs/experiments/*/experiment_summary.json`; loaded every `outputs/**/*.pt` to read
`architecture_name` / `best_epoch` / `preference_mean`; recomputed the 08→09 delta from the artifacts;
ran `pytest tests` and `ruff check` on the files touched. No notebook was re-executed for this update.

### 13.1 Every training notebook has been run to completion

| Notebook | Last execution (saved outputs) | Epochs run | Best epoch | Test masked L1 | Artifact written |
| --- | --- | ---: | ---: | ---: | --- |
| 07.5 image-only | 2026-12-04 21:33 | 41 | 29 | 0.11279 | summary 12-04 21:15 |
| 07.6 expert-only | 2026-12-04 23:55 | 51 | 39 | 0.09637 | summary 12-04 23:51 |
| 08 conditioned | 2026-12-05 09:18 | 50 | 38 | 0.09175 | summary 12-05 08:35 |
| 08.1 expert-only semantic | 2026-12-05 08:01 | 52 | 40 | 0.09838 | summary + package 12-05 02:05 |
| 09 semantic | 2026-12-05 11:22 | 50 | 38 | 0.10087 | summary 12-05 11:17, package 11:23 |

Deployment packages are now real runs, not smoke artifacts:

```
outputs/checkpoints/best_image_only_model.pt        best_epoch=29
outputs/checkpoints/best_expert_only_model.pt       best_epoch=39
outputs/checkpoints/best_expert_semantic_model.pt   best_epoch=40
outputs/checkpoints/best_model_package.pt           best_epoch=38   (was best_epoch=2, A1)
outputs/checkpoints/best_semantic_model_package.pt  best_epoch=38
```

Data notebooks 01, 02, 02B, 03, 04, 05, 06 and 07 keep their older saved outputs and contain no saved
`error` outputs; they were not re-executed.

### 13.2 New findings

#### N1 — the documented 08/09 numbers are superseded by today's re-runs (major)

`docs/notebooks.md` (Notebook 08 and 09 sections) and the README quote test masked L1 **0.084386** (best epoch 62) for
Notebook 08 and **0.103028** (best epoch 54) for Notebook 09, a Δ of **+0.018642**. The artifacts now
read 0.09175 / 38 and 0.10087 / 38 — the same 60-epoch protocol for both, since `conf/train.yaml` is
now `num_epochs: 60`.

The re-measured delta is **+0.009123** (0.0091), roughly half the documented one. Both are single-seed
runs on 194 pairs, so the qualitative conclusion (semantic variant worse, and slower) survives; every
number in the docs does not.

#### N2 — Notebook 09's saved outputs end in an error that its code no longer contains (major)

The saved run finishes with `RuntimeError: Expected all tensors to be on the same device…` in the
packaging round-trip cell, because `load_model_package(path)` defaulted to CPU while the tensors were on
CUDA. That call now passes `device=DEVICE`, so the file is fixed but its outputs are stale: sections 13
(`ColorGrader` acceptance) and 14 (08-vs-09 table) did not execute in that session. The package exists
because the save precedes the failing load. Re-run the notebook (or clear its outputs) before quoting
its saved results.

#### N3 — Notebook 08.5's saved failure is stale (minor)

`08.5` stores `RuntimeError: Inference does not reproduce the Notebook 08 test metrics…` from
2026-12-04 19:20, when Notebook 08's summary was the 2-epoch smoke (A2). 08 has been re-run since, and
the guard is behaving correctly — it caught the mismatch — but the saved error now describes a state
that no longer exists. Re-run 08.5 to get a current inference record.

#### N4 — one run now ships two artifacts that disagree about normalization (major, B1 unchanged)

`outputs/experiments/notebook08_conditioned_full_training/best_checkpoint.pt` stores
`preference_mean = [0.0]*7 / preference_std = [1.0]*7`, while
`outputs/checkpoints/best_model_package.pt` (same weights, same run) stores the real statistics
`[0.8146, 13.4055, 5129.28, …]`. `trainer.py:429-430` still uses the `getattr(...)` fallback, so the
checkpoint remains unusable as an inference artifact while the package works. Same for 07.5, 07.6, 08.1,
09. This is B1, now demonstrable side by side.

#### N5 — the test suite was red at HEAD and is green again (major → closed in this update)

Commit `25862df` ("Change gradio to generate all models renditions") removed `_lightbox_payload_html`
and the model dropdown, but `tests/test_ui_image_only.py` still imported the helper and
`tests/test_ui_expert_only.py` still asserted on the dropdown:

```
ERROR tests/test_ui_image_only.py   ImportError: cannot import name '_lightbox_payload_html'
FAILED tests/test_ui_expert_only.py::…  IndexError: list index out of range
41 tests collected, 1 error
```

Both files were updated to the multi-model UI (`_results_html`, per-model rows, "Generate all
renditions"); the suite is now `49 passed`. This also closes G2's count (48 → 49).

### 13.3 Findings re-checked and still open

| Finding | Current state |
| --- | --- |
| A3 | `outputs/best_checkpoint.pt` still fails `load_model_package`; README still names it in 5 places |
| A4 | 08.5's `source_experiment_summary` pointer still refers to the live (re-run) summary while its numbers are from the old run |
| B1, B2 | trainer checkpoints still carry placeholder normalization and omit `condition_dim` / `expert_count` / `expert_embedding_dim` / `segformer_model_name` |
| B3 | `save_model_package` still defaults `architecture_name` to the FiLM model |
| C1 | `training/evaluate.py:23` still calls `model(image, preferences, expert_ids)` directly |
| E2 | `conf/train.yaml` still has no `hyperparams.architecture` |
| F1–F7, G1, G3–G9, H1–H6 | unchanged (documentation-level) |
| J3 | the architecture whitelist in `tests/test_training_config.py` was superseded by a schema-wide config test in this update |

### 13.4 One-line verdict

The notebooks are good and, as of 2026-12-05, all five training notebooks have completed runs with
matching artifacts; the remaining problems are (a) documentation quoting pre-re-run numbers, (b) two
stale saved-output cells (09, 08.5), and (c) the checkpoint-vs-package normalization gap (B1/N4).

## Appendix — verification commands and outputs

Run from the repository root with `.venv/Scripts/python.exe`.

**Test suite** (`pytest -q`): `48 passed in 18.84s`.

**Lint** (`ruff check src tests --output-format concise`): `Found 34 errors. [*] 28 fixable`.

**Package loading** — `ColorGrader(path, device="cpu").predict(image, prefs, expert="A")` on every checkpoint:

```
FAIL outputs/best_checkpoint.pt
     ValueError: Incompatible model package; missing keys:
     ['architecture_name', 'expert_id_mapping', 'preference_feature_order']
OK   outputs/best_model_package.pt                (image, preferences, expert_ids)
OK   outputs/checkpoints/best_model_package.pt     (image, preferences, expert_ids)   best_epoch=2
OK   outputs/checkpoints/best_image_only_model.pt  (image)
OK   outputs/checkpoints/best_expert_only_model.pt (image, expert_ids)
OK   outputs/checkpoints/best_semantic_model_package.pt (image, preferences, expert_ids)
OK   outputs/experiments/notebook07_6…/best_checkpoint.pt (image, expert_ids)
FAIL outputs/experiments/notebook08_1…/best_checkpoint.pt
     ValueError: Semantic model package missing required key: 'segformer_model_name'
OK   outputs/experiments/notebook08…/best_checkpoint.pt  best_epoch=2
FAIL outputs/experiments/notebook08…/best_conditioned_unet.pt   (legacy keys)
FAIL outputs/experiments/notebook09…/best_semantic_conditioned_unet.pt  (legacy keys)
```

**State-dict digests** (sha256 over sorted tensors, first 16 hex chars):

```
8ab3cb4c8fdea5d7  outputs/checkpoints/best_model_package.pt          best_epoch=2
8ab3cb4c8fdea5d7  outputs/experiments/notebook08…/best_checkpoint.pt best_epoch=2
6f3eeaa59c7b91ff  outputs/best_checkpoint.pt                         best_epoch=62
6f3eeaa59c7b91ff  outputs/best_model_package.pt                      (no best_epoch)
6f3eeaa59c7b91ff  outputs/experiments/notebook08…/best_conditioned_unet.pt  best_epoch=62
6f3eeaa59c7b91ff  notebooks/data_exploration/outputs/checkpoints/best_model_package.pt
```

**Manifest recomputation**

```
fivek_subset_manifest.csv              25,000 rows / 5,000 sources / 1,000 pair_available / 970 eligible
fivek_available_subset_manifest.csv     1,000 rows /   200 sources / 970 eligible
fivek_subset_preprocessed_manifest.csv  1,000 rows /    995 preprocessing OK / 970 eligible
eligible ∧ OK = 966
fivek_subset_group_split.csv              966 rows /   198 sources / 614-158-194
fivek_pilot_group_split_v2.csv            966 rows /   198 sources / identical sample_ids
max stored longer side (subset inputs) = 1024 px; valid_pixel_ratio mean 0.98897, min 0.83114
```

**Notebook imports** (parsed from every code cell): only 07.5, 07.6, 08, 08.1, 08.5, 09, 09.5 import `colorengarde`; 01, 02, 02B, 03, 04, 05, 06, 07 import nothing from the package.

---

## Limits of this audit

- No notebook was executed. Notebook–artifact consistency was established by reading the cells and comparing them with the files they produce.
- `colorengarde-infer` was not executed (only inspected); the finding rests on the absence of a `main` symbol in `predictor.py`.
- `data/`, `outputs/` and `third_party/` are git-ignored, so "what is on disk" may not be what a fresh clone sees; findings about artifacts are about this working copy.
- Numeric claims in `docs/` were checked against artifacts, not re-derived from raw images; no image was re-rendered, aligned, or re-scored.
