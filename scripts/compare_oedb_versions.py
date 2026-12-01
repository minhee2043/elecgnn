"""Compare the OEDB version used in the paper (2026-05-11) with a later release.

Compositions are matched by chemistry (cation, anion SMILES, solvent SMILES, molality), because
the experiment IDs changed between releases. For every property the script reports how many
matched compositions changed by more than a relative tolerance, whether the changed rows were
already excluded by our quality check (oedb_qc.csv), and the rank agreement between versions.
For the Raman set it reports what the new release adds, in particular new solvents.

    python scripts/compare_oedb_versions.py \\
        --old data/oedb-electrolytes-v2026-05-11_1.csv --new data/oedb-electrolytes-v2026-11-03.csv \\
        --old-raman data/oedb-experimental-v2026-05-11.csv \\
        --new-raman data/oedb-experimental-v2026-11-03.csv \\
        --qc data/oedb_qc.csv --out results/oedb_version_check
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

PROPS = {"Ionic Conductivity (mS/cm)": "sigma", "Viscosity (mPa·s)": "eta",
         "Cation's Diffusivity (m²/s)": "D_cation", "Anion's Diffusivity (m²/s)": "D_anion",
         "Solvent's Diffusivity (m²/s)": "D_solvent", "Coordination (Cation←Anion)": "CN_anion",
         "Coordination (Cation ← Solvent)": "CN_solvent"}  # fmt: skip
KEY = ["Cation", "Anion SMILES", "Solvent SMILES", "molality"]


def _rho(x: pd.Series, y: pd.Series) -> float:
    return float(spearmanr(x, y)[0]) if len(x) > 2 else float("nan")


def load_md(path: Path) -> pd.DataFrame:
    d = pd.read_csv(path)
    d["molality"] = d["Concentration (mol/kg)"].round(3)
    return d


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--old", type=Path, required=True)
    ap.add_argument("--new", type=Path, required=True)
    ap.add_argument("--old-raman", type=Path)
    ap.add_argument("--new-raman", type=Path)
    ap.add_argument("--qc", type=Path, default=Path("data/oedb_qc.csv"))
    ap.add_argument("--tol", type=float, default=0.02, help="relative change counted as a change")
    ap.add_argument("--out", type=Path, default=Path("results/oedb_version_check"))
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)

    old, new = load_md(a.old), load_md(a.new)
    print(f"MD rows: old {len(old)}, new {len(new)}; Li rows: old {(old.Cation == 'Li').sum()}, "
          f"new {(new.Cation == 'Li').sum()}")  # fmt: skip
    dup_old, dup_new = old.duplicated(KEY).sum(), new.duplicated(KEY).sum()
    if dup_old or dup_new:
        print(f"note: duplicated composition keys, old {dup_old}, new {dup_new}; first occurrence used")
    m = old.drop_duplicates(KEY).merge(new.drop_duplicates(KEY), on=KEY, suffixes=("_old", "_new"))
    print(
        f"matched compositions: {len(m)}; only in old: {len(old) - len(m)}; only in new: {len(new) - len(m)}"
    )

    excluded = set()
    if a.qc.exists():
        q = pd.read_csv(a.qc)
        excluded = set(q.loc[q["qc_flag"], "ID"].astype(str))
    m["qc_excluded_in_paper"] = m["ID_old"].astype(str).isin(excluded)

    rows, changed_any = [], np.zeros(len(m), bool)
    for col, short in PROPS.items():
        x, y = m[f"{col}_old"].astype(float), m[f"{col}_new"].astype(float)
        ok = x.notna() & y.notna()
        rel = (y - x).abs() / x.abs().clip(lower=1e-12)
        ch = ok & (rel > a.tol)
        changed_any |= ch.to_numpy()
        li = m["Cation"] == "Li"
        rows.append({"property": short, "matched": int(ok.sum()), "changed": int(ch.sum()),
                     "changed_Li": int((ch & li).sum()),
                     "changed_Li_used_in_paper": int((ch & li & ~m.qc_excluded_in_paper).sum()),
                     "median_rel_change_of_changed": float(rel[ch].median()) if ch.any() else 0.0,
                     "spearman_old_new_Li": _rho(x[ok & li], y[ok & li])})  # fmt: skip
    summary = pd.DataFrame(rows)
    summary.to_csv(a.out / "md_property_changes.csv", index=False)
    print("\nMD property changes (relative change > %.0f%%):" % (100 * a.tol))
    print(summary.round(3).to_string(index=False))

    m["any_change"] = changed_any
    cols = KEY + ["ID_old", "ID_new", "qc_excluded_in_paper"]
    for col in PROPS:
        cols += [f"{col}_old", f"{col}_new"]
    m.loc[m["any_change"], cols].to_csv(a.out / "md_changed_rows.csv", index=False)
    li_used = m[(m.Cation == "Li") & ~m.qc_excluded_in_paper]
    n_changed = int(li_used.any_change.sum())
    print(f"\nLi compositions used in the paper with any change: {n_changed} of {len(li_used)}")
    by_solvent = li_used[li_used.any_change].groupby("Solvent SMILES").size().sort_values(ascending=False)
    if len(by_solvent):
        print("changed rows per solvent (top 10):")
        print(by_solvent.head(10).to_string())

    if a.old_raman and a.new_raman:
        meta = ["cation", "anion", "solvent", "Concentration (mol/kg)"]
        ro = pd.read_csv(a.old_raman, usecols=meta)
        rn = pd.read_csv(a.new_raman, usecols=meta)
        so, sn = set(ro.solvent), set(rn.solvent)
        sys_o = ro.groupby(["anion", "solvent"]).ngroups
        sys_n = rn.groupby(["anion", "solvent"]).ngroups
        print(
            f"\nRaman spectra: old {len(ro)}, new {len(rn)}; salt-solvent systems: old {sys_o}, new {sys_n}"
        )
        print(f"solvents: old {len(so)}, new {len(sn)}; new solvents: {sorted(sn - so)}")
        print(f"anions: old {sorted(ro.anion.unique())}, new {sorted(rn.anion.unique())}")
        pd.DataFrame({"new_solvent": sorted(sn - so)}).to_csv(a.out / "raman_new_solvents.csv", index=False)


if __name__ == "__main__":
    main()
