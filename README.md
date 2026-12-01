# CARMEN-Numeric

UniTTab-style encoder for **perioperative numerical data** — minute-level vital-sign
trends, ventilator and anesthetic-depth readings, TCI concentrations, intra-operative
labs and pre-operative demographics — as the numerical branch that will later be fused
with the [CARMEN](https://github.com/dlcjfgmlnasa/CARMEN) waveform encoder by
cross-attention.

The model follows **UniTTab** (Luetto et al., *One Transformer for All Time Series:
Representing and Training with Time-Dependent Heterogeneous Tabular Data*,
[arXiv 2302.06375](https://arxiv.org/abs/2302.06375); official code
[fabriziogaruti/UniTTab](https://github.com/fabriziogaruti/UniTTab)).

## What is implemented

| Paper component | Here |
| --- | --- |
| Heterogeneous rows (row types with different fields) | `TableSchema` / `RowType`; VitalDB uses `static`, `monitor` (1/min), `lab` (per blood draw) |
| Frequency-based numerical embedding γ(v), L = 8 | `FrequencyEncoding` + one Linear(2L, d) per field |
| Categorical embedding | per-field lookup |
| Field Transformer (1 layer, 8 heads, d = 72) | shared by all row types, run per type on dense blocks |
| Row-type projection W_h (Eq. 1) and S_h | `row_in[h]`, `row_out[h]` |
| Sequence Transformer (12 layers, 12 heads, m = 1080) + [CLS] | `seq_encoder` (`--preset paper`; smaller presets for quick runs) |
| Masked Token pretext task: field p_f = 0.15, row p_r = 0.1, joint time-stamp masking | `sample_mask` |
| Quantized numerical targets + neighborhood label smoothing (±5 bins, ε = 0.1) | `Normalizer` (quantile bins), `soft_targets`, `masked_token_loss` |

Deliberate choices where the paper is silent or the clinical setting differs:

* **Missing values** get a learned per-field `[MISSING]` embedding and are never
  prediction targets (clinical rows are sparse: NIBP every few minutes, ART only with an
  arterial line, labs a few times per case).
* **Input scaling** uses a *global* robust range ([0.5, 99.5] percentile of the training
  data) — not per patient — so the absolute physiological level is kept, the same
  principle as CARMEN's loc/scale conditioning.
* **Time** is relative (`t_min` since anesthesia start, `dt_min` since the previous
  row), frequency-encoded, instead of calendar fields.
* **Artifacts** outside a physically possible `valid_range` become missing; the
  physiological tails (hypotension, desaturation) are kept.
* Splits are **patient-level** (`subjectid`).
* **Span masking** (optional, `--span-p`): contiguous stretches of 5–30 rows are hidden,
  either whole rows or a single field (a variable-level gap such as a missing arterial
  line). Minute-level vitals are smooth, so isolated masked values are recovered by
  copying a neighbor; spans make the model infer from other variables and longer
  context. Every evaluation reports both regimes (UniTTab masks and spans), and
  `scripts/eval_ckpt.py` re-scores any checkpoint on val/test with both.
* **Forecast masking** (optional, `--fore-p`): the last 5–30 rows of a window are hidden
  (time stays visible), so the model predicts the next minutes from the past only — spans
  still see both ends of a gap. Evaluation adds a forecast regime (last 15 rows) and a
  **linear-interpolation** baseline next to `nearest` (under forecast masks both are
  persistence). `--select all` picks `best.pt` by the mean val loss of the three regimes.
* **Signal-only profile** (`scripts/derive_subset.py --profile signal`): keeps only values
  measured from the patient — HR (ECG), SpO2 (PPG), arterial and cuff pressures, EtCO2 /
  RR (capnogram), temperature, TV / PIP (airway) — the counterparts of the CARMEN waveform
  channels. Anesthetic drugs (TCI Ce, MAC), BIS, clinician settings (FiO2, PEEP), labs and
  pre-operative data are dropped. Bin edges are copied, so MAE stays comparable.

## Layout

```
carmen_numeric/
  schema.py        fields, row types
  normalize.py     input scaling, quantile bins, decoding
  model.py         UniTTab, masking, loss
  evaluate.py      reconstruction MAE in physical units vs. baselines
  data/vitaldb.py  VitalDB -> rows (static / monitor / lab)
  data/dataset.py  windows, collate, patient split
  data/subset.py   field profiles (signal-only) and derived caches
  data/trackmap.py device track names (IntelliVue, Datex-Ohmeda, Masimo ...) -> monitor fields
  data/vital_generic.py  any .vital recording -> monitor-only rows (no clinical table)
scripts/
  prepare_vitaldb.py   build the row cache (API download or local .vital files)
  pretrain.py          masked-token pre-training (CPU, 1 GPU or torchrun DDP)
  eval_ckpt.py         score checkpoints on splits / all of VitalDB, three mask regimes
  derive_subset.py     field-subset cache from a prepared one (no re-parsing)
  prepare_vital_dir.py monitor-only cache from a folder of .vital files of any hospital
                       (--discover lists the tracks first)
  orch/orchctl.py      주경야독 GPU API client (from Biosignal-Foundation-Model)
  orch/node_pretrain.sh  prepare + train on the GPU node
tests/
```

## Quick start (VitalDB open data)

```bash
pip install -e ".[vitaldb,dev]"
python scripts/prepare_vitaldb.py --out data/vitaldb_numeric --max-cases 600 --workers 8
python scripts/pretrain.py --data data/vitaldb_numeric --out runs/small --preset small \
    --steps 3000 --batch-size 32 --lr 3e-4
pytest -q
```

Evaluation prints, for masked values of each field, the MAE in the field's unit for the
model (bin mode and expectation) next to two baselines on the same masks — the
training median and the **nearest observed value** in the sequence (forward/backward
fill). Beating `nearest` on dense vitals is the real bar.

## On the 주경야독 GPU node

`scripts/orch/orchctl.py` reads `ORCH_PAT` (a `pat_…` token) from the environment or
`~/.orch/orch.env`; the base URL defaults to `https://koreahealth.io/compute`.
`vital-lab-1` is a shared lab account: check `orchctl.py ps` and use only the GPUs
assigned to your own session.

```bash
python scripts/orch/orchctl.py me
python scripts/orch/orchctl.py up --gpus 0          # CPU session: code + data prep
python scripts/orch/orchctl.py runfile --raw scripts/orch/node_pretrain.sh   # STEP=code
# STEP=prep, then in a GPU session (up --gpus 1) STEP=train — see the script header
python scripts/orch/orchctl.py down
```

Score checkpoints on all of VitalDB (train/val/test separately, then pooled; train is
in-sample) with `STEP=eval SPLIT=all CKPTS="runs/<run>/best.pt ..."`, or directly:

```bash
python scripts/eval_ckpt.py --data <cache> --split all runs/<run>/best.pt
```

Point estimates are the predictive expectation, except SpO2 and MAC (`POINT_DECODE`),
whose values pile up at one end of the range and use the predictive median.

Since the 2026-11 service move `$ORCH_HOME` is unset inside sessions; the script falls
back to the account's old path, which holds `vitaldb/raw/*.vital`,
`aki/csv/{clinical,lab}_data.csv` and `venvs/carmen` (torch 2.11 + cu130). The node has
no git, so code comes in as the GitHub branch tarball. Everything of this repo lives in
`carmen_numeric_unittab/` (the neighbouring `carmen_numeric/` is a different project).
Patient data stays on the node.

## Next

* downstream probes (e.g. intra-operative hypotension, post-op AKI) on the `[CLS]` /
  row embeddings;
* SNUH OR numerical tracks with the same schema;
* cross-attention fusion with frozen CARMEN patch tokens on a shared time axis.
