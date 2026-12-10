# Cohort photographs

600 initial/reaction photograph pairs of the dual H2/humidity sensor, 200 from each experiment (H2-only, RH-only, simultaneous exposure), used for the four-state and concentration readout results.

## Files

| File | Content |
|---|---|
| `cases.csv` | pairing and reference: `case_id`, `reaction`, `initial`, `reference_state`, `reference_h2_stage`, `reference_rh_percent`, `reference_rh_band` |
| `source_mapping.csv` | origin of each pair: `recording` and `time_s` of the frame; SHA-256 of both photographs (`initial_sha256`, `reaction_sha256`) |
| `figure_cohort_answers.csv` | app readout of each pair, written by `reproduce/figure_cohort.py`: `case_id`, `status`, `state`, `h2_stage`, `rh_band`, `h2_setting`, `rh_percent` |

Each reaction photograph must be read with the initial photograph given in `cases.csv`; initial photographs are specific to their recording. File names do not imply random sampling.

## Selection rule

The frames are fixed by the rule below, not chosen after inspecting readouts.

- **H2-only experiment**: seven dry H2 recordings (RH 20 or 30 %), named like the H2-stage training recordings of the same setup (`dual_sensor/models/h2_balanced/model.json`: `H2_only`, `80_H2_only_1`, `90_H2_only_1-2`, `90_H2_only_1`) with `_2` in place of `_1`: `H2_only_2` (three recordings), `80_H2_only_2` (two), `90_H2_only_2-2` and `90_H2_only_2` (one each). Recordings that share a name are counted as one video joined end to end: `time_s` of each later recording runs on from the last frame used of the one before plus 1 s (`H2_only_2`: 0, +172, +351 s; `80_H2_only_2`: 0, +264 s), not from the real video lengths. They are told apart by their initial photograph (`cases.csv`). Reference H2 stage = per-frame H2 flow setting rounded to 0-4; the initial photograph is the recording's initial frame.
- **RH-only experiment**: seven stepped-humidity recordings (logger RH, frames with a 10 s RH range of at most 1.5 %RH, 20-91.5 %RH) and one RH-only hold-out recording (stable frames of its logger timeline), named `H2O_only` ... `H2O_only_7` and `H2O_only_test`. Reference RH = logger value; the initial photograph is the recording's reference frame.
- **Simultaneous experiment**: four Sim chips, RH 50, 60, 70 and 80 % × H2 1-4 %, last 15 s of each 60 s H2 step; one cell (chip 80_2 at RH 80 % / 4 % H2) is anomalous and left out. The initial photograph of each chip is its RH 40 % video at 25 s (dry). Recordings are named `RH<level>_<chip>` with the chips 90_2, 90_4, 80_2, 80_4; the video files carry the original chip names `test`, `test_2`, `test_80`, `test_80_2` (for example `RH50_80_2` = `RH50_test_80.mp4`).
- 200 pairs per experiment are split over the recordings in proportion to the number of eligible frames (largest remainder; Sim: equally over the 16 RH × H2 cells) and taken evenly spaced in time within each recording (Sim: chips in turn).
- Reference state: RH < 45 % is dry; with H2 0 the pair is `initial`, otherwise `H2_only` (dry) or `simultaneous`/`H2O_only` (humid). Reference RH band: `<45`, else the nearest of `~50` ... `~90` (cuts 57.5, 67.5, 77.5, 87.5).

## Notes

- The pairs come from recordings used for model development: the state step (`dual_sensor/app/state_step.py`) and the Sim chip reader were fitted to these recordings. Readouts of these pairs therefore describe a demonstration set, not independent test accuracy.
- Reference labels of the Sim recordings are nominal timeline labels without synchronized concentration logs.
