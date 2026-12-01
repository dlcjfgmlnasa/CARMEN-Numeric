"""Merge the per-split CARMEN token files of one extraction into a single pool.

Cross-validation folds draw train / val / test from every split of the original extraction,
so the tokens of all splits go into one ``train_*`` set, with ``val_*`` and ``test_*`` linked
to it; ``finetune_fusion.TokenSource`` then picks each fold's samples by (caseid, t).

    python scripts/merge_tokens.py --src $R/carmen_tokens_case --out $R/carmen_tokens_case_all
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path

import numpy as np

PARTS = ("train", "val", "test")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--src", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    src, out = Path(args.src), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    metas = [np.load(src / f"{p}_meta.npz") for p in PARTS]
    n = [len(m["caseid"]) for m in metas]
    keys = [k for k in metas[0].files if all(k in m.files and len(m[k]) == len(m["caseid"])
                                            for m in metas)]
    np.savez(out / "train_meta.npz", **{k: np.concatenate([m[k] for m in metas]) for k in keys})
    names = sorted({f.name[len("train_"):] for f in src.glob("train_*.npy")})
    for name in names:  # <subset>_tokens.npy, <subset>_valid.npy (or tokens.npy / valid.npy)
        arrs = [np.load(src / f"{p}_{name}", mmap_mode="r") for p in PARTS]
        merged = np.lib.format.open_memmap(out / f"train_{name}", mode="w+", dtype=arrs[0].dtype,
                                           shape=(sum(n), *arrs[0].shape[1:]))
        s = 0
        for a in arrs:
            merged[s:s + len(a)] = a
            s += len(a)
        merged.flush()
        del merged
    for f in out.glob("train_*"):
        for p in ("val", "test"):
            link = out / f"{p}_{f.name[len('train_'):]}"
            if link.is_symlink() or link.exists():
                link.unlink()
            os.symlink(f.name, link)
    print(f"merged {n} samples ({sum(n)}), meta keys {keys}, {len(names)} arrays -> {out}")


if __name__ == "__main__":
    main()
