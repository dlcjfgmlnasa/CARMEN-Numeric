"""Any ``.vital`` recording -> monitor rows in the UniTTab cache format.

``vitaldb.py`` builds VitalDB cases from fixed Solar8000/Primus track names plus the clinical
table (anesthesia window, static row, labs). Recordings from other hospitals have other
devices and usually no clinical table, so this module

* picks, per monitor field, the first candidate track of ``trackmap.NUMERIC_CANDIDATES`` that
  has data in the recording,
* keeps only new readings of intermittent fields that a monitor repeats every second (NIBP),
* turns the whole recording into per-minute median rows (``vitaldb.minute_medians``),

and writes monitor-only cases with the same schema as a ``derive_subset.py`` cache, so the
pre-training and fine-tuning scripts read them unchanged.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from ..schema import TableSchema
from .trackmap import EVENT_GROUPS, NUMERIC_CANDIDATES, keep_new_readings
from .vitaldb import BIS_SQI_TRACK, CaseRows, minute_medians


def monitor_names(schema: TableSchema) -> list[str]:
    """Monitor field names of a monitor-only schema, in slot order (time fields excluded)."""
    if [rt.name for rt in schema.row_types] != ["monitor"]:
        raise ValueError("expected a schema with a single 'monitor' row type")
    return [f for f in schema.row_types[0].fields if not schema.get_field(f).is_time]


def read_monitor_tracks(
    path: str | Path, names: list[str]
) -> tuple[np.ndarray | None, np.ndarray | None, dict[str, str | None]]:
    """(n_sec, len(names)) monitor values at 1 s, BIS SQI (or None), and the track per field."""
    import vitaldb

    wanted = sorted({t for n in names for t in NUMERIC_CANDIDATES[n]} | {BIS_SQI_TRACK})
    vf = vitaldb.VitalFile(str(path), wanted)
    present = set(vf.get_track_names())
    cols: dict[str, np.ndarray] = {}
    chosen: dict[str, str | None] = {}
    for name in names:
        chosen[name] = None
        for track in NUMERIC_CANDIDATES[name]:
            if track not in present:
                continue
            x = vf.to_numpy([track], 1)
            if x is not None and len(x) and np.isfinite(x[:, 0].astype(np.float64)).any():
                cols[name], chosen[name] = x[:, 0].astype(np.float64), track
                break
    if not cols:
        return None, None, chosen
    n_sec = max(len(c) for c in cols.values())
    arr = np.full((n_sec, len(names)), np.nan)
    for j, name in enumerate(names):
        if name in cols:
            arr[: len(cols[name]), j] = cols[name]
    for group in EVENT_GROUPS:
        idx = [names.index(f) for f in group if f in names and chosen.get(f)]
        if idx:
            arr[:, idx] = keep_new_readings(arr[:, idx])
    sqi = None
    if "bis" in names:
        s = vf.to_numpy([BIS_SQI_TRACK], 1) if BIS_SQI_TRACK in present else None
        sqi = np.full(n_sec, np.nan)
        if s is not None:
            sqi[: len(s)] = s[:n_sec, 0]
    return arr, sqi, chosen


def build_monitor_case(
    arr: np.ndarray,  # (n_sec, F) at 1 s, columns = monitor_names(schema)
    sqi: np.ndarray | None,  # (n_sec,) BIS SQI or None
    schema: TableSchema,
    caseid: int,
    subjectid: int,
    min_rows: int = 10,
) -> CaseRows | None:
    """Whole recording -> per-minute monitor rows (t_min from the recording start)."""
    names = monitor_names(schema)
    n_min = len(arr) // 60
    if n_min < min_rows:
        return None
    mon = minute_medians(arr[: n_min * 60], names, sqi=sqi)
    keep = np.isfinite(mon).any(1)
    if keep.sum() < min_rows:
        return None
    t = (np.arange(n_min) + 0.5)[keep]  # minute centers since the recording start
    values = np.full((int(keep.sum()), schema.max_fields_per_row), np.nan, dtype=np.float32)
    values[:, 0] = t
    values[:, 1] = np.diff(t, prepend=t[0])
    values[:, 2 : 2 + len(names)] = mon[keep]
    row_type = np.full(len(values), schema.row_type_id["monitor"], dtype=np.int8)
    return CaseRows(caseid=caseid, subjectid=subjectid, values=values, row_type=row_type)
