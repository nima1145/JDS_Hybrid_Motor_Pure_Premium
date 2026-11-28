#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
run_all.py: One-command scientific replication pipeline.

Prerequisites:
  1. Python >= 3.10 with dependencies installed:
       pip install -r 代码/requirements.txt
  2. Export raw CSV files from CASdatasets into 论文资料/01_数据/:
       Rscript 代码/00_export_casdatasets.R [optional_local_CASdatasets_data_dir]

Usage:
  python run_all.py --stage all        # Full France + Belgium + Extensions + Figures
  python run_all.py --stage france     # Replicate France (freMTPL2) core pipeline
  python run_all.py --stage belgium    # Replicate Belgium (beMTPL97) 9-paradigm pipeline
  python run_all.py --stage extensions # Replicate French post-calibration/monotonicity + B=1000 paired tests
  python run_all.py --stage figures    # Regenerate all 5 vector PDF & 300 DPI PNG English figures
"""
import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "论文资料" / "01_数据"


def run_step(rel_script: str):
    script = ROOT / rel_script
    print("\n" + "=" * 76)
    print(f"[RUN] {rel_script}")
    print("=" * 76)
    res = subprocess.run([sys.executable, str(script)], cwd=str(ROOT))
    if res.returncode != 0:
        raise SystemExit(f"[ERROR] Step failed ({res.returncode}): {rel_script}")


def check_raw_data(need_fr: bool, need_be: bool):
    missing = []
    if need_fr:
        for fn in ("freMTPL2freq.csv", "freMTPL2sev.csv"):
            if not (DATA_DIR / fn).exists():
                missing.append(str(DATA_DIR / fn))
    if need_be:
        if not (DATA_DIR / "beMTPL97.csv").exists():
            missing.append(str(DATA_DIR / "beMTPL97.csv"))
    if missing:
        print("[ERROR] Missing raw CSV dataset(s):")
        for m in missing:
            print(f"  - {m}")
        print("\nPlease export them first from CASdatasets via:")
        print("  Rscript 代码/00_export_casdatasets.R [optional_path_to_CASdatasets_data_dir]")
        raise SystemExit(1)


def main():
    parser = argparse.ArgumentParser(description="One-command replication pipeline.")
    parser.add_argument(
        "--stage",
        choices=["all", "france", "belgium", "extensions", "figures"],
        default="all",
        help="Pipeline stage to execute (default: all).",
    )
    args = parser.parse_args()

    if args.stage in ("all", "france"):
        check_raw_data(need_fr=True, need_be=False)
        for s in (
            "代码/france/01_prepare.py",
            "代码/france/02_freq_models.py",
            "代码/france/03_sev_models.py",
            "代码/france/04_pure_premium.py",
            "代码/france/05_shap_consistency.py",
            "代码/france/06_eval.py",
        ):
            run_step(s)

    if args.stage in ("all", "belgium"):
        check_raw_data(need_fr=False, need_be=True)
        for s in (
            "代码/01_be_prepare.py",
            "代码/02_be_freq_sev_models.py",
            "代码/03_be_pure_premium_and_monotone.py",
            "代码/04_be_shap_and_eval.py",
        ):
            run_step(s)

    if args.stage in ("all", "extensions"):
        run_step("代码/08_fr_extensions.py")

    if args.stage in ("all", "figures"):
        run_step("代码/05_plot_english_figures.py")

    print("\n[DONE] Requested replication stage(s) completed successfully.")


if __name__ == "__main__":
    main()
