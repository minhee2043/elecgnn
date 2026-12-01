# Data

## Included

| File | Content |
| --- | --- |
| `solvent_db_1_clean.csv` | In-house MD dataset after cleaning: 268 compositions (31 solvents x LiFSI/LiPF6/LiTFSI x salt:solvent 1:2, 1:3, 1:5), ionic conductivity at 363 K and molecular descriptors |
| `solvent_db_changelog.csv` | Every change made to the original table during cleaning |
| `folds_inhouse.csv` | Fold assignments shared by every model: `fold_random_s0` to `fold_random_s2` (random, three shuffles), `fold_solvent`, `fold_class`, `fold_ethers` and `fold_carbonates` |
| `unified_md.csv` | In-house and OEDB lithium compositions in one table with quality-control flags (OEDB release 2026-11-03, redistributed with permission) |
| `LCE_test13.csv` | The 13 external Coulombic-efficiency test electrolytes, reconstructed from the supporting information of Kim et al. |

Ionic conductivity (`Ion_Con`) is stored in S/m; the code converts it to mS/cm.

MD details: GROMACS 2020.6; OPLS-AA for solvents and CL&P for Li+ and anions, ionic charges
scaled by 0.8; ~5 x 5 x 5 nm boxes, NPT equilibration, NVT production at 363 K, final 10 ns
analysed; conductivity from the Einstein relation including cation-anion cross terms.

## Downloaded separately

These datasets are published by others; download them into this folder.

| File | Source | Used for |
| --- | --- | --- |
| `oedb-electrolytes-v2026-11-03.csv` | OEDB, https://oedb.jp (Nakamura et al., *npj Comput. Mater.* 2026, 12, 215), release of 3 November 2026; also in the Zenodo data deposit | OEDB MD data |
| `oedb-experimental-v2026-11-03.csv` | OEDB experimental set (Raman spectra), same release; also in the Zenodo data deposit | Raman analysis |
| `Ref_LCEdata.xlsx` | Supporting information of Sharma et al., *J. Chem. Inf. Model.* 2023, 63, 6998 (file `ci3c01030_si_004.xlsx`); data of Kim et al., *PNAS* 2023, 120, e2214357120 | Coulombic-efficiency task |
| `HOMO_LUMO_data.xlsx` | Supporting information of Sharma et al. 2023 (file `ci3c01030_si_002.xlsx`) | Molecular pretraining |

## Generated

```bash
python scripts/compare_oedb.py --base data --qc-only   # OEDB QC flags
python scripts/build_unified_and_folds.py --base data  # unified_md.csv (keeps folds_inhouse.csv)
python scripts/compare_oedb.py --base data             # in-house/OEDB overlap table
python scripts/build_kim_test_set.py --out data/LCE_test13.csv   # 13 external CE electrolytes
```

`build_unified_and_folds.py` keeps an existing `folds_inhouse.csv` and only creates it when it is
missing (or with `--rebuild-folds`); the copy included here, with the carbonate hold-out column added by
`scripts/add_family_fold.py`, is the one used for all results in the paper. The result folders of the
paper are in the Zenodo data deposit (see the main README).
