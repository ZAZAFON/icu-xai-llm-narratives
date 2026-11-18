# SQL of the previous study: derived tables built from MIMIC-IV

**Source:** the handoff package of the previous study (Lin, Yeh, Chao; INQUIRY 2026), unchanged. The comments and some file names are in Chinese; the code itself is standard PostgreSQL. Folder names were translated for this repository (`[2]DNR_related/` = 「DNR相關」).

**Purpose:** besides the original MIMIC-IV v2.0 tables, the study database contains derived tables built with these SQL files. With the public MIMIC-IV only, you need them to build `data_9.*` (e.g. `icu_detail`, `chart`, `vent`) and `pj_dnr.*` (e.g. `target`, `target_select`).

- `[1]Main_Extraction/[0]mimic derived/`:
  - ventilation, oxygen, SBT, height and weight, and other derived tables;
  - some are built on the `mimiciv_derived` schema, which comes from the public MIT-LCP mimic-code (https://github.com/MIT-LCP/mimic-code, mimic-iv/concepts) and must be built first.
- `[1]Main_Extraction/[1]main/`: run in file-number order `[0]` → `[22]`; the last step produces the daily data (`final_target`).
- `[2]DNR_related/`: DNR-related derived tables and selection (`[1]full[skip_not_run].sql` was not needed; `[3]mini_chart_date_for_statistics.sql` is only for statistics).

**Notes:**
- **We did not re-run these SQL files from scratch.** The study used the already-built database dump and checked in `experiments/rebuild_8169/` that the previous study's `full.csv` is reproduced. If you build the tables from scratch, compare the counts the same way (9,513 patients and 54,140 rows; 8,169 patients after the ICU-day fix).
- **ICU-day bug:** in `[0]icustay_detail.sql`, line 29 computes the ICU length of stay from the day-of-month numbers only, ignoring month changes. The study does not use that column; it selects patients with at least 4 days of daily records instead.
