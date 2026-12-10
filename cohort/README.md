# Cohort photographs

600 initial/reaction photograph pairs of the dual H2/humidity sensor, 200 from each experiment (H2-only, RH-only, simultaneous exposure), used for the four-state and concentration readout results.

## Files

| File | Content |
|---|---|
| `cases.csv` | pairing and reference: `case_id`, `reaction`, `initial`, `reference_state`, `reference_h2_stage`, `reference_rh_percent`, `reference_rh_band` |
| `source_mapping.csv` | origin of each pair: `recording` and `time_s` of the frame; SHA-256 of both photographs (`initial_sha256`, `reaction_sha256`) |
| `figure_cohort_answers.csv` | app readout of each pair, written by `reproduce/figure_cohort.py`: `case_id`, `status`, `state`, `h2_stage`, `rh_band`, `h2_setting`, `rh_percent` |

Each reaction photograph must be read with the initial photograph given in `cases.csv`; initial photographs are specific to their recording. File names do not imply random sampling.

