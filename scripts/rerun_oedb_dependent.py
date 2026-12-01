"""Find every run that depends on OEDB and write its exact original command to a job list.

A run depends on OEDB if it trains on the OEDB task, pretrains its encoder on OEDB, or uses
OEDB-predicted properties as input features. Each command is rebuilt from the arguments saved
in the run's run.json and the option definitions of the elecgnn parser, so a rerun differs from
the original only in the OEDB data underneath (after unified_md.csv, oedb_qc.csv and the OEDB
predictor features have been rebuilt from the new release).

    python scripts/rerun_oedb_dependent.py --results results --jobs scripts/slurm/jobs_oedb_rerun.txt
    python scripts/rerun_oedb_dependent.py --results results --backup results_oedb_v2026-05-11
"""

import argparse
import ast
import json
import shlex
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from elecgnn.cli import _build_parser  # noqa: E402


def train_actions() -> list:
    parser = _build_parser()
    sub = next(a for a in parser._actions if a.dest == "cmd")
    return [a for a in sub.choices["train"]._actions if a.option_strings and a.dest != "help"]


def depends_on_oedb(args: dict) -> str | None:
    if args.get("task") == "oedb":
        return "OEDB task"
    if args.get("pretrain") == "oedb":
        return "OEDB pretraining"
    if "oedb_features" in str(args.get("extra_features") or ""):
        return "OEDB-predicted features"
    return None


# files and folders renamed since older runs were recorded (see migrate_legacy_names.py)
LEGACY_PATHS = {"data/folds_thesis.csv": "data/folds_inhouse.csv",
                "results/thesis_reproduction": "results/original_protocol"}  # fmt: skip
# arguments that name input files, checked for existence before the job list is written
INPUT_ARGS = ("data", "folds_file", "extra_features", "pretrain_data", "test_file", "scalar_db")


def _rename(v: str) -> str:
    for old, new in LEGACY_PATHS.items():
        v = v.replace(old, new)
    return v


def _value(v):
    """Undo the text form that older run.json files used for lists and booleans."""
    if isinstance(v, str):
        t = v.strip()
        if t.startswith("[") and t.endswith("]"):
            try:
                parsed = ast.literal_eval(t)
            except (ValueError, SyntaxError):
                return v
            return list(parsed) if isinstance(parsed, list | tuple) else v
        if t in ("True", "False"):
            return t == "True"
        return _rename(v)
    return v


def rebuild(args: dict, actions: list) -> str:
    parts = ["elecgnn", "train"]
    for act in actions:
        if act.dest not in args:
            continue
        v = _value(args[act.dest])
        flag = act.option_strings[-1]
        if act.nargs == 0:  # store_true / store_false
            if v and act.const is True:
                parts.append(flag)
            continue
        if v is None or v == [] or v == "None":
            continue
        if isinstance(v, list):
            parts += [flag, *(shlex.quote(str(x)) for x in v)]
        else:
            parts += [flag, shlex.quote(str(v))]
    return " ".join(parts)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--results", type=Path, default=Path("results"))
    ap.add_argument("--jobs", type=Path, help="write the rebuilt commands here")
    ap.add_argument("--backup", type=Path, help="copy the OEDB-dependent run folders here before rerunning")
    a = ap.parse_args()

    actions = train_actions()
    runs = []
    for f in sorted(a.results.rglob("run.json")):
        try:
            info = json.loads(f.read_text())
        except json.JSONDecodeError:
            continue
        args = info.get("args", {})
        if args.get("cmd", "train") != "train" or info.get("model") == "chemprop":
            continue
        why = depends_on_oedb(args)
        if why:
            runs.append((f.parent, why, rebuild(args, actions)))

    print(f"{len(runs)} OEDB-dependent runs under {a.results}:")
    for d, why, _ in runs:
        print(f"  [{why}] {d}")
    if a.backup:
        for d, _, _ in runs:
            dest = a.backup / d.relative_to(a.results)
            if dest.exists():
                print(f"backup exists, not overwritten: {dest}")
                continue
            shutil.copytree(d, dest)
        print(f"backed up {len(runs)} run folders to {a.backup}")
    missing = set()
    for _, _, cmd in runs:
        argv = shlex.split(cmd)
        for act in actions:
            if act.dest in INPUT_ARGS and act.option_strings[-1] in argv:
                f = Path(argv[argv.index(act.option_strings[-1]) + 1])
                if not f.exists():
                    missing.add(str(f))
    if missing:
        print("input files that do not exist (fix before submitting):")
        for f in sorted(missing):
            print(f"  {f}")
        if a.jobs:
            raise SystemExit("job list not written")
    if a.jobs:
        a.jobs.parent.mkdir(parents=True, exist_ok=True)
        header = (
            "# Rerun of every OEDB-dependent run with the corrected OEDB release, generated by\n"
            "# scripts/rerun_oedb_dependent.py from each run.json. One command per array task.\n"
        )
        a.jobs.write_text(header + "\n".join(cmd for _, _, cmd in runs) + "\n")
        print(f"wrote {len(runs)} commands to {a.jobs}")


if __name__ == "__main__":
    main()
