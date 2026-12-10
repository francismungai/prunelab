# prunelab

Does a pruned network need its inherited weights? This repo compares fine-tuning against training from
scratch after pruning VGG-16 (with BatchNorm) on CIFAR-10, for structured (filter) and unstructured
(weight) pruning, and measures what each pruned model costs to deploy on a CPU after INT8 quantization.

Results, tables and figures are in [results/](results/). [results/summary.md](results/summary.md) has the
main findings with numbers, and [results/README.md](results/README.md) lists every table and figure with
its caption.

## Setup

Python 3.11 on Windows was used locally; anything that runs torch 2.11 should work.

```powershell
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python -m pip install -e .
copy .env.example .env    # only needed for the Kaggle scripts
```

On Linux/macOS use `.venv/bin/python` instead.

## Tests and a local smoke run

```powershell
.venv\Scripts\python -m pytest                                      # about 70 s on a CPU
.venv\Scripts\python -m prunelab.runner --job J00 --local --smoke   # every code path, 200 images, 1 epoch per run
```

The smoke run writes to `_local_smoke/` and downloads CIFAR-10 to `~/.cache/prunelab/data` the first time.

## Regenerating the results

The tables, figures and summary are built from the CSV files in `results/raw/`, so they can be
regenerated without any model checkpoints:

```powershell
python scripts/make_tables.py
python scripts/make_figures.py
python scripts/make_results_index.py
```

`scripts/aggregate.py` rebuilds `results/raw/` itself from the raw job outputs in `artifacts/`. Those
(checkpoints and logs, several GB) are not in git.

## Experiments

| Condition | Starting weights | Schedule |
| --- | --- | --- |
| Baseline | random init | 160 epochs, SGD, LR 0.1, x0.1 at epochs 80 and 120 |
| FT-small | pruned baseline | 40 epochs, constant LR 0.001 (Liu et al. 2019) |
| FT-large | pruned baseline | 40 epochs, one-cycle, peak LR 0.1, cosine decay |
| FT-rewind-160 | pruned baseline | same as Scratch-E (added after the main runs) |
| Scratch-E | random init | 160 epochs, LR 0.1, x0.1 at 50% and 75% |
| Scratch-B | random init | epochs scaled by MACs saved, `min(round(160 * MACs_full / MACs_pruned), 320)` |

All runs use SGD (momentum 0.9, weight decay 1e-4), batch size 128, standard crop and flip augmentation
and fp16 autocast. Every number reported is the final-epoch test accuracy; there is no early stopping and
the test set is never used to choose anything. Seeds 0, 1 and 2 for every cell.

- Structured pruning removes 30, 50 or 70% of the filters of every conv layer (L1 norm,
  [Torch-Pruning](https://github.com/VainF/Torch-Pruning) 1.6.1).
- Unstructured pruning removes 50, 80 or 95% of all conv and linear weights by global magnitude. The
  masks are kept fixed during recovery training, including for the scratch runs.
- As an extension, layer-wise magnitude pruning at 95% (the same fraction from every layer) is used as a
  control, because global pruning at 95% empties the last conv layers.
- Deployment: FX post-training static quantization (x86 backend, 32 calibration batches), then FP32 and
  INT8 accuracy, model size (raw and gzip) and batch-1 latency on one CPU thread (median of 500 runs
  after 100 warm-up runs, two passes in shuffled order, all models in one session).

Differences from the original plan that matter for the paper:

- Scratch-B is capped at 320 epochs (2x), so at every structured ratio it gets less than a matched
  budget. For unstructured pruning the budget is computed from effective MACs, which only exist on paper:
  dense hardware runs a sparse model at full cost.
- FT-large uses one-cycle instead of rewinding the last 40 epochs of the step schedule, because that
  would have put the LR back at 0.001 and made it the same as FT-small. FT-rewind-160 was added later to
  test inherited weights under exactly the Scratch-E schedule.
- Batch size 128 instead of the 64 used by Liu et al.
- Training ran on a Colab NVIDIA L4 instead of Kaggle T4s. Deployment sweeps ran on Kaggle CPU
  sessions; the CPU Kaggle assigned differed between sweeps (see `results/raw/deploy_crosscheck.csv`).
  The final numbers come from one sweep (C03) over all 99 models.
- Seed 2 for the unstructured cells, layer-wise pruning and the FT-rewind-160 / layer-wise Scratch-B runs
  were added after the first results. They are labelled post-hoc wherever they appear.

## Code layout

- `src/prunelab/`: the library. `registry.py` defines every run, `train.py` the training loop with
  checkpoint/resume, `prune.py` both pruning types, `quantize.py`, `latency.py` and `deploy_sweep.py` the
  CPU measurements, `runner.py` and `worker.py` run a job (one worker per GPU) within a time budget.
- `jobs/`: job manifests (which runs go together on one machine).
- `scripts/`: pushing jobs to Kaggle or Colab, pulling outputs back, and building `results/`.
- `kaggle/entry.py`: entry script for Kaggle kernels.
- `tests/`: unit tests (CPU only).

## Running jobs on Colab or Kaggle

Training was done on Colab through Google Drive for desktop:

```powershell
python scripts/push_colab.py --jobs J01,J02     # copies the code bundle to Drive, writes the notebook
# open "Colab Notebooks/prunelab_colab.ipynb" in Colab with an L4 GPU and Run all
python scripts/pull_colab.py --status           # progress of every job folder on Drive
python scripts/pull_colab.py --job J02          # copy outputs into artifacts/ and verify them
```

Re-running the notebook resumes every run from its last checkpoint. Set `PRUNELAB_MY_DRIVE` if Drive is
not mounted as a drive letter.

The deployment sweeps (and, optionally, training) run as Kaggle kernels. Fill in `.env` with your Kaggle
username and API token first; the scripts pass the token to the Kaggle CLI and never print it.

```powershell
python scripts/push_code.py                     # upload the code bundle as a private dataset
python scripts/push_models.py --yes            # upload trained models for the CPU sweep
python scripts/push_job.py --job C03            # dry run: prints the estimate
python scripts/push_job.py --job C03 --yes
python scripts/job_status.py --job C03 --wait
python scripts/pull_job.py --job C03
```

`python scripts/status.py` prints how many runs are done per tier from whatever is in `artifacts/`.
