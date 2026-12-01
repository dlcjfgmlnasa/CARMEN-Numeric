"""Build a monitor-only UniTTab cache from a folder of ``.vital`` files (any hospital).

    # 1) which tracks does the data have? (names and counts only, no values)
    python scripts/prepare_vital_dir.py --raw E:/202501 --discover --out cache/kmimic_signal
    # 2) build the cache: same schema as data/vitaldb_signal (13 signal fields)
    python scripts/prepare_vital_dir.py --raw E:/202501 --out cache/kmimic_signal --workers 8
    # optional: --subject-map files_to_patient.csv (columns file,subjectid) for a patient split;
    #           --normalizer-from data/vitaldb_signal to reuse the VitalDB bins (transfer runs)

Each file becomes one case: the whole recording, one row per minute (medians of the 1 s
values), fields chosen with ``carmen_numeric.data.trackmap``. Outputs ``cases/<id>.npz``,
``files.csv`` (case id -> file, tracks used), ``index.csv``, ``split.json`` (by subject),
``schema.json`` and ``normalizer.json`` (training-split bins) — the layout of
``prepare_vitaldb.py`` / ``derive_subset.py``, so ``pretrain.py`` reads it as is.
Without ``--subject-map`` every file is its own subject; files of one patient can then land
on both sides of the split.
"""
from __future__ import annotations

import argparse
import collections
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from carmen_numeric.data.dataset import (  # noqa: E402
    collect_field_values,
    load_cases,
    patient_split,
)
from carmen_numeric.data.subset import FIELD_PROFILES, subset_schema  # noqa: E402
from carmen_numeric.data.trackmap import NUMERIC_CANDIDATES  # noqa: E402
from carmen_numeric.data.vital_generic import (  # noqa: E402
    build_monitor_case,
    monitor_names,
    read_monitor_tracks,
)
from carmen_numeric.data.vitaldb import MONITOR_TRACKS, save_case, vitaldb_schema  # noqa: E402
from carmen_numeric.normalize import Normalizer  # noqa: E402

PROFILES = {**FIELD_PROFILES, "monitor": list(MONITOR_TRACKS)}


def list_files(args) -> list[Path]:
    if args.from_list:
        lines = Path(args.from_list).read_text().splitlines()
        files = [Path(x.strip()) for x in lines if x.strip()]
    else:
        files = sorted(Path(args.raw).rglob("*.vital"))
    return files[: args.max_files] if args.max_files else files


def _discover_one(path: str) -> tuple[str, list[str], str | None]:
    import vitaldb

    try:
        return path, list(vitaldb.VitalFile(path, header_only=True).get_track_names()), None
    except Exception as exc:  # unreadable file: report, keep going
        return path, [], f"{type(exc).__name__}: {exc}"[:200]


def discover(files: list[Path], out: Path, workers: int) -> None:
    count: collections.Counter[str] = collections.Counter()
    bad = []
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for path, names, err in ex.map(_discover_one, [str(f) for f in files], chunksize=8):
            count.update(set(names))
            if err:
                bad.append((path, err))
    out.mkdir(parents=True, exist_ok=True)
    tab = pd.DataFrame(sorted(count.items(), key=lambda x: (-x[1], x[0])),
                       columns=["track", "files"])
    tab.to_csv(out / "tracks.csv", index=False)
    print(f"{len(files)} files, {len(tab)} distinct tracks, {len(bad)} unreadable "
          f"-> {out / 'tracks.csv'}")
    print("\nmonitor fields: candidates found (files with the track)")
    for field, cands in NUMERIC_CANDIDATES.items():
        hits = [f"{t} ({count[t]})" for t in cands if count[t]]
        print(f"  {field:9s} {', '.join(hits) if hits else '-- none --'}")
    used = {t for c in NUMERIC_CANDIDATES.values() for t in c}
    other = tab[~tab.track.isin(used)]
    print("\nother tracks (not mapped; check for monitor fields under new names), top 60:")
    print(other.head(60).to_string(index=False))
    for path, err in bad[:10]:
        print(f"  unreadable: {path}: {err}")


def _build_one(job: tuple) -> tuple[int, str, dict | None]:
    caseid, path, subjectid, schema_json, out_dir, min_rows = job
    schema = TableSchemaCache.get(schema_json)
    try:
        arr, sqi, chosen = read_monitor_tracks(path, monitor_names(schema))
        if arr is None:
            return caseid, "no_monitor_tracks", None
        rows = build_monitor_case(arr, sqi, schema, caseid, subjectid, min_rows=min_rows)
        if rows is None:
            return caseid, "too_short", None
        save_case(rows, Path(out_dir) / "cases")
        return caseid, "ok", {"n_monitor": len(rows.row_type), "n_sec": len(arr), **chosen}
    except Exception as exc:  # keep going; report at the end
        return caseid, f"error:{type(exc).__name__}:{exc}"[:200], None


class TableSchemaCache:
    """One parsed schema per worker process."""

    _cache: dict[str, object] = {}

    @classmethod
    def get(cls, path: str):
        from carmen_numeric.schema import TableSchema

        if path not in cls._cache:
            cls._cache[path] = TableSchema.load(path)
        return cls._cache[path]


def fit_normalizer(schema, train: dict[int, dict], num_bins: int, seed: int):
    """Training-split bins; fields never observed get placeholder bins over their valid range."""
    values = collect_field_values(train, schema, seed=seed)
    empty = []
    for f in schema.fields:
        if f.kind == "num" and not f.is_time:
            fid = schema.field_id[f.name]
            v = np.asarray(values.get(fid, np.empty(0)), dtype=np.float64)
            if not np.isfinite(v).any():
                lo, hi = f.valid_range
                values[fid] = np.linspace(lo, hi, 1001)
                empty.append(f.name)
    return Normalizer.fit(schema, values, {}, num_bins=num_bins), empty


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--raw", help="folder searched recursively for *.vital")
    ap.add_argument("--from-list", help="text file, one .vital path per line (instead of --raw)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--discover", action="store_true", help="only list the tracks, then exit")
    ap.add_argument("--profile", default="signal", choices=sorted(PROFILES))
    ap.add_argument("--subject-map", help="CSV with columns file,subjectid (file = name or path)")
    ap.add_argument("--normalizer-from",
                    help="cache dir whose normalizer.json (same profile) to reuse")
    ap.add_argument("--num-bins", type=int, default=100)
    ap.add_argument("--min-rows", type=int, default=10, help="minimum minutes with data per file")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--max-files", type=int, default=None)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    if not (args.raw or args.from_list):
        ap.error("give --raw or --from-list")

    files = list_files(args)
    out = Path(args.out)
    if args.discover:
        discover(files, out, args.workers)
        return

    schema = subset_schema(vitaldb_schema(), PROFILES[args.profile])
    (out / "cases").mkdir(parents=True, exist_ok=True)
    schema.save(out / "schema.json")
    subj = {}
    if args.subject_map:
        sm = pd.read_csv(args.subject_map)
        subj = {str(k): int(v) for k, v in zip(sm.file, sm.subjectid, strict=True)}
    jobs, rows = [], []
    for caseid, f in enumerate(files, start=1):
        sid = subj.get(str(f), subj.get(f.name, subj.get(f.stem, caseid)))
        jobs.append((caseid, str(f), int(sid), str(out / "schema.json"), str(out), args.min_rows))
        rows.append({"caseid": caseid, "file": str(f), "subjectid": int(sid)})
    files_tab = pd.DataFrame(rows).set_index("caseid")

    status: collections.Counter[str] = collections.Counter()
    info: dict[int, dict] = {}
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(_build_one, j) for j in jobs]
        for i, fut in enumerate(as_completed(futs), 1):
            cid, st, meta = fut.result()
            status[st.split(":")[0]] += 1
            if meta:
                info[cid] = meta
            elif st.startswith("error"):
                print(f"  case {cid} ({files_tab.loc[cid, 'file']}): {st}", flush=True)
            if i % 200 == 0 or i == len(futs):
                print(f"  {i}/{len(futs)} {dict(status)} {time.time() - t0:.0f}s", flush=True)
    meta = pd.DataFrame.from_dict(info, orient="index")
    files_tab = files_tab.join(meta)
    files_tab.to_csv(out / "files.csv")

    names = monitor_names(schema)
    print("\ntrack used per field (number of files):")
    for n in names:
        used = files_tab[n].value_counts() if n in files_tab else pd.Series(dtype=int)
        print(f"  {n:9s} " + (", ".join(f"{t} ({c})" for t, c in used.items()) or "-- none --"))

    all_cases = load_cases(out)
    if not all_cases:
        print("no case built")
        return
    index = pd.DataFrame([{"caseid": cid, "subjectid": c["subjectid"], "n_rows": len(c["row_type"]),
                           "n_monitor": len(c["row_type"]), "n_lab": 0}
                          for cid, c in all_cases.items()])
    index.to_csv(out / "index.csv", index=False)
    split = patient_split(all_cases, seed=args.seed)
    (out / "split.json").write_text(json.dumps(split))
    if args.normalizer_from:
        src = Path(args.normalizer_from)
        if TableSchemaCache.get(str(src / "schema.json")).to_dict() != schema.to_dict():
            raise ValueError(f"{src}: schema differs from profile {args.profile!r}")
        (out / "normalizer.json").write_text((src / "normalizer.json").read_text())
        empty = []
    else:
        norm, empty = fit_normalizer(schema, {c: all_cases[c] for c in split["train"]},
                                     args.num_bins, args.seed)
        norm.save(out / "normalizer.json")
    mon = np.concatenate([c["values"][:, 2 : 2 + len(names)] for c in all_cases.values()])
    cover = np.isfinite(mon).mean(0)
    print(f"\ndone: {len(all_cases)} cases, {len(mon)} minutes; split train/val/test = "
          f"{len(split['train'])}/{len(split['val'])}/{len(split['test'])}")
    print("minutes with a value: "
          + ", ".join(f"{n} {c:.0%}" for n, c in zip(names, cover, strict=True)))
    if empty:
        print(f"never observed in training (placeholder bins): {empty}")
    if not args.subject_map:
        print("note: no --subject-map, so every file is its own subject in the split")


if __name__ == "__main__":
    main()
