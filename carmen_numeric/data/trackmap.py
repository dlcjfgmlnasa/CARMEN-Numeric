"""Device track names -> the canonical monitor fields of ``vitaldb.MONITOR_TRACKS``.

VitalDB records one fixed device set (Solar8000, Primus, BIS, Orchestra). Other hospitals
record the same quantities from other devices, under other track names. Each canonical field
lists candidate tracks in priority order; per recording, the first candidate that has any
finite value is used. The VitalDB track always comes first, so VitalDB caches are unchanged.

Candidates beyond VitalDB were taken from Philips IntelliVue / GE Datex-Ohmeda / Masimo Root
recordings (K-MIMIC style ``.vital`` files). Names that do not occur in a recording are simply
skipped; ``prepare_vital_dir.py --discover`` lists the names a dataset really has, so the
table can be checked before parsing.
"""
from __future__ import annotations

import numpy as np

from .vitaldb import MONITOR_TRACKS

# canonical field -> candidate tracks (first present wins). Units must match MONITOR_TRACKS:
# Datex-Ohmeda reports ETCO2 in % and mmHg (use the mmHg track), airway pressures in cmH2O
# (1 cmH2O = 0.98 mbar, kept as is).
NUMERIC_CANDIDATES: dict[str, list[str]] = {
    "hr": ["Solar8000/HR", "Intellivue/ECG_HR"],
    "spo2": ["Solar8000/PLETH_SPO2", "Intellivue/PLETH_SAT_O2", "ROOT/SPO2"],
    "art_sbp": ["Solar8000/ART_SBP", "Intellivue/ABP_SYS", "Intellivue/ART_SYS"],
    "art_dbp": ["Solar8000/ART_DBP", "Intellivue/ABP_DIA", "Intellivue/ART_DIA"],
    "art_mbp": ["Solar8000/ART_MBP", "Intellivue/ABP_MEAN", "Intellivue/ART_MEAN"],
    "nibp_sbp": ["Solar8000/NIBP_SBP", "Intellivue/NIBP_SYS"],
    "nibp_dbp": ["Solar8000/NIBP_DBP", "Intellivue/NIBP_DIA"],
    "nibp_mbp": ["Solar8000/NIBP_MBP", "Intellivue/NIBP_MEAN"],
    "etco2": ["Solar8000/ETCO2", "Intellivue/AWAY_CO2_ET", "Datex-Ohmeda/ETCO2_MMHG"],
    # respiratory rate from the capnogram, as Solar8000/RR_CO2; Intellivue/RR may come from
    # chest impedance instead, so it is the last resort
    "rr": ["Solar8000/RR_CO2", "Datex-Ohmeda/RRCO2", "Intellivue/AWAY_RR", "Intellivue/RR"],
    "bt": ["Solar8000/BT", "Intellivue/TEMP", "Intellivue/TEMP_ESOPH", "Intellivue/TEMP_BLD"],
    "bis": ["BIS/BIS"],
    "tv": ["Primus/TV", "Datex-Ohmeda/TV_EXP"],
    "peep": ["Primus/PEEP_MBAR", "Datex-Ohmeda/PEEP_E"],
    "pip": ["Primus/PIP_MBAR", "Datex-Ohmeda/PIP"],
    "fio2": ["Primus/FIO2", "Datex-Ohmeda/FIO2"],
    "mac": ["Primus/MAC", "Datex-Ohmeda/MAC", "Intellivue/MAC"],
    "ppf_ce": ["Orchestra/PPF20_CE"],
    "rftn_ce": ["Orchestra/RFTN20_CE"],
}
assert set(NUMERIC_CANDIDATES) == set(MONITOR_TRACKS), "every monitor field needs candidates"
assert all(c[0] == MONITOR_TRACKS[k][0] for k, c in NUMERIC_CANDIDATES.items())

# Intermittent measurements. Some monitors repeat the last cuff reading every second; for
# these fields only the samples where a new reading appears are kept (see ``keep_new_readings``).
EVENT_GROUPS: list[tuple[str, ...]] = [("nibp_sbp", "nibp_dbp", "nibp_mbp")]
HELD_MAX_GAP_S = 5.0  # median gap between samples at or below this = value is being repeated
READING_MERGE_S = 30  # changes this close are one reading (its fields update ~20 s apart)


def all_candidates() -> list[str]:
    return sorted({t for c in NUMERIC_CANDIDATES.values() for t in c})


def keep_new_readings(x: np.ndarray) -> np.ndarray:  # (n_sec, k) one event group at 1 s
    """Keep only the seconds where a new reading appears in a held (repeated) event group.

    Each field is carried forward over its own gaps; a reading is new when any carried value
    changes. The fields of one cuff reading can appear a second or two apart, so changes within
    ``READING_MERGE_S`` seconds are one reading, kept at its last second (all fields updated).
    A new reading with exactly the previous values cannot be told apart and is dropped.
    Groups that are already sparse (median gap > ``HELD_MAX_GAP_S``) are returned unchanged,
    so a recording that stores only the measurement times is not altered.
    """
    have = np.isfinite(x).any(1)
    idx = np.flatnonzero(have)
    if len(idx) < 3 or np.median(np.diff(idx)) > HELD_MAX_GAP_S:
        return x
    ff = x[idx].copy()
    for j in range(ff.shape[1]):  # carry each field forward over its own gaps
        col = ff[:, j]
        ok = np.isfinite(col)
        if ok.any():
            pos = np.where(ok, np.arange(len(col)), -1)
            np.maximum.accumulate(pos, out=pos)
            ff[:, j] = np.where(pos >= 0, col[np.maximum(pos, 0)], np.nan)
    v = np.nan_to_num(ff, nan=-1e9)
    change = idx[np.r_[True, (v[1:] != v[:-1]).any(1)]]
    last = np.r_[np.diff(change) > READING_MERGE_S, True]  # last change of each burst
    keep = change[last]
    out = np.full_like(x, np.nan)
    out[keep] = ff[np.searchsorted(idx, keep)]
    return out
