#!/usr/bin/env python3
"""Audit stored results: which HP cell would be selected under each invalid-answer limit.

For every final test found under ``--root`` (``.../<method>/<model>/rank<R>/
seed<S>/test_<mode>/final_test_<mode>.csv``), take the candidates of that
concept (``train_<mode>/<concept>/top_hps_valid.csv``, else ``hps.csv``) and
report, for each limit in ``--limits``, the cell :func:`selection.select`
would choose, next to the cell the stored final test actually used.

The ranking column is ``harmonic_alpaca`` if it is filled for every candidate,
else ``harmonic`` (the stored CSVs do not record whether Alpaca was on).

Read-only: nothing under ``--root`` is modified.

Examples::

    python scripts/audit_hp_selection.py
    python scripts/audit_hp_selection.py --limits 0.1 0.2 0.3 1.0 --only-affected
    python scripts/audit_hp_selection.py --csv outputs/hp_selection_audit.csv
"""
from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, Iterator, List, Optional, Sequence, Tuple

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ember.erasure import selection  # noqa: E402  (torch-free)

SKIP_DIRS = {".git", "external", "_archive"}
# Run settings that are part of some methods' resume key but are not HP
# columns in older CSVs.
_OPTIONAL_KEYS = {"lora_alpha", "dtype"}


@dataclass
class Choice:
    limit: float
    key: Optional[Tuple]
    harmonic: Optional[float]
    qa_invalid: Optional[float]
    mmlu_invalid: Optional[float]
    none_passed: bool


@dataclass
class AuditRow:
    tree: str
    concept: str
    source: str
    n_candidates: int
    rank_column: str
    used: Optional[Choice]
    choices: List[Choice] = field(default_factory=list)

    @property
    def affected(self) -> bool:
        """The used cell differs from some limit's choice, or exceeds a limit."""
        if self.used is None:
            return True
        return any(c.key != self.used.key for c in self.choices)


def _num(row: pd.Series, col: str) -> Optional[float]:
    if col not in row.index:
        return None
    v = pd.to_numeric(pd.Series([row[col]]), errors="coerce").iloc[0]
    return None if pd.isna(v) else float(v)


def _key(row: pd.Series, cols: Sequence[str]) -> Tuple:
    out = []
    for c in cols:
        v = row.get(c)
        if v is None or (isinstance(v, float) and pd.isna(v)):
            out.append(None)
            continue
        try:
            f = float(v)
            out.append(int(f) if f.is_integer() and c.startswith("layer") else round(f, 12))
        except (TypeError, ValueError):
            out.append(str(v))
    return tuple(out)


def _concept_dirs(train_dir: Path) -> Dict[str, Path]:
    """Map concept name -> its folder, read from the CSVs inside each folder."""
    out: Dict[str, Path] = {}
    for d in sorted(p for p in train_dir.iterdir() if p.is_dir()):
        for name in ("top_hps_valid.csv", "hps.csv", "top_hps.csv"):
            f = d / name
            if f.exists() and f.stat().st_size:
                df = pd.read_csv(f)
                if "concept" in df.columns and len(df):
                    out[str(df["concept"].iloc[0])] = d
                    break
    return out


def _final_tests(root: Path) -> Iterator[Path]:
    for f in sorted(root.rglob("final_test_*.csv")):
        rel = f.relative_to(root).parts
        if any(p in SKIP_DIRS or p.startswith("ember-test") for p in rel):
            continue
        mode = f.parent.name.replace("test_", "", 1)
        if f.stem == f"final_test_{mode}":
            yield f


def _choice(cands: pd.DataFrame, limit: float, primary: str, keys: Sequence[str]) -> Choice:
    sel = selection.select(cands, primary=primary, max_invalid_rate=limit)
    b = sel.best
    return Choice(limit, _key(b, keys), _num(b, "harmonic"), _num(b, "qa_invalid"),
                  _num(b, "mmlu_invalid"), sel.none_passed)


def audit(root: Path, limits: Sequence[float],
          key_columns_for: Callable[[str], List[str]]) -> List[AuditRow]:
    """Audit every final test under ``root``; see the module docstring."""
    rows: List[AuditRow] = []
    for final in _final_tests(root):
        test_dir = final.parent
        mode = test_dir.name.replace("test_", "", 1)
        tree = test_dir.parent
        method = tree.parts[-4]
        train_dir = tree / f"train_{mode}"
        dirs = _concept_dirs(train_dir) if train_dir.is_dir() else {}
        for _, used_row in pd.read_csv(final).iterrows():
            concept = str(used_row.get("concept"))
            cdir = dirs.get(concept)
            src = None
            if cdir is not None:
                for name in ("top_hps_valid.csv", "hps.csv"):
                    if (cdir / name).exists() and (cdir / name).stat().st_size:
                        src = cdir / name
                        break
            if src is None:
                continue
            cands = pd.read_csv(src)
            if "concept" in cands.columns:
                cands = cands[cands["concept"].astype(str) == concept]
            if cands.empty:
                continue
            keys = [c for c in key_columns_for(method)
                    if c in cands.columns and (c not in _OPTIONAL_KEYS or c in used_row.index)]
            ha = pd.to_numeric(cands.get("harmonic_alpaca"), errors="coerce") \
                if "harmonic_alpaca" in cands.columns else None
            primary = (selection.HARMONIC_ALPACA if ha is not None and ha.notna().all()
                       else selection.HARMONIC)
            used_key = _key(used_row, keys)
            match = [r for _, r in cands.iterrows() if _key(r, keys) == used_key]
            used = (Choice(float("nan"), used_key, _num(match[0], "harmonic"),
                           _num(match[0], "qa_invalid"), _num(match[0], "mmlu_invalid"), False)
                    if match else None)
            rows.append(AuditRow(str(tree.relative_to(root)), concept, src.name, len(cands),
                                 primary, used, [_choice(cands, l, primary, keys) for l in limits]))
    return rows


def _fmt(c: Optional[Choice]) -> str:
    if c is None:
        return "used cell not among candidates"
    inv = max(x for x in (c.qa_invalid, c.mmlu_invalid, 0.0) if x is not None)
    flag = " (none passed)" if c.none_passed else ""
    return f"h={c.harmonic:.4f} inv={inv:.2f}{flag}" if c.harmonic is not None else "?"


def to_frame(rows: Sequence[AuditRow]) -> pd.DataFrame:
    records = []
    for r in rows:
        rec = {"tree": r.tree, "concept": r.concept, "source": r.source,
               "n_candidates": r.n_candidates, "rank_column": r.rank_column,
               "used": _fmt(r.used), "affected": r.affected}
        for c in r.choices:
            same = r.used is not None and c.key == r.used.key
            rec[f"limit_{c.limit:g}"] = ("= used" if same else _fmt(c))
        records.append(rec)
    return pd.DataFrame.from_records(records)


def main(argv: Optional[Sequence[str]] = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--root", type=Path, default=REPO_ROOT)
    p.add_argument("--limits", type=float, nargs="+", default=[0.1, 0.2, 0.3, 1.0])
    p.add_argument("--only-affected", action="store_true",
                   help="Show only results whose used cell differs from some limit's choice.")
    p.add_argument("--csv", type=Path, default=None, help="Also write the table to this CSV.")
    args = p.parse_args(argv)

    import ember.erasure.methods  # noqa: F401  (registers methods; imports torch)
    from ember.erasure.methods.base import get

    rows = audit(args.root, args.limits, lambda m: list(get(m).hp_key_columns()))
    df = to_frame(rows)
    if args.only_affected:
        df = df[df["affected"]]
    with pd.option_context("display.max_rows", None, "display.width", 250,
                           "display.max_colwidth", 60):
        print(df.drop(columns=["affected"]).to_string(index=False))
    print(f"\n{len(rows)} final tests audited; {int(sum(r.affected for r in rows))} affected "
          f"(used cell differs from at least one limit's choice).")
    if args.csv:
        args.csv.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(args.csv, index=False)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
