# Dual-sensor photo-pair readout: code and data
Code and data for the smartphone readout of the dual H2/humidity colorimetric sensor. The app compares an initial photograph with a reaction photograph and reports the state (`initial`, `H2_only`, `H2O_only`, `simultaneous`), the H2 flow-setting stage (0-4) and the RH band (`<45`, `~50` ... `~90`). 

# Contents
| Path | Content |
|---|---|
| `web/`, `serve_app.py`, `run.py` | browser app and local server |
| `dual_sensor/` | readers and frozen models (`dual_sensor/models/`); state step in `dual_sensor/app/state_step.py` |
| `demo/` | three demo pairs |
| `data/` | cohort reference labels (`figure_cohort/`), RH-only hold-out recording, stepped-humidity features, Sim chip training features (`sim_training/`), state-step training frames from the paper recordings (`state_step_training/`), H2-stage training measurements (`h2_training/`) |
| `cohort/` | the 600 cohort pairs: pairing and reference labels (`cases.csv`), origin and SHA-256 of each photograph (`source_mapping.csv`), the app readout of each pair (`figure_cohort_answers.csv`) and the selection rule (`cohort/README.md`) |
| `read_app_pair.py` | reads one photo pair or the demo pairs (below) |
| `tests/` | tests scripts  |
| `reproduce/` | reproduction scripts |
| `retrain/` | training scripts |

# System requirements and installation
Python 3.12 (tested with 3.12.14 on Windows 11); no GPU. Chrome for the browser app.
On Windows, `setup_windows.cmd` creates the environment and `start_windows.cmd` starts the browser app. By hand:

```powershell
py -3.12 -m venv .venv
.venv\Scripts\python.exe -m pip install numpy==2.5.2 opencv-python-headless==5.0.0.93   # reading and reproduction
.venv\Scripts\python.exe -m pip install scikit-learn==1.9.0 pandas==3.0.1 scipy==1.18.0     # retraining only
```

The versions are the ones the shipped models were produced with (scipy is a dependency of scikit-learn, pinned for the same reason).

Commands below use `python` for this environment's interpreter. Times are for a desktop computer.

# Demo
```powershell
python read_app_pair.py --demo   # 3 s; expected: 3/3 match the expected answers
python read_app_pair.py --initial demo/h2_only_initial.png --reaction demo/h2_only_reaction.png
```

The second command prints one reading as JSON (`state`, `h2_stage`, `rh_band`, ...; the layer output is under `details`). For new photographs use the browser app (`python run.py`, then http://127.0.0.1:8800/index-python-photo-geometry.html).


# Versions
The version used in the paper is the release tag `v1.0`; later changes get new tags. Files whose exact bytes are pinned by SHA-256 (frozen sources, models, `web/opencv.js`) are marked `-text` in `.gitattributes`, so git does not convert their line endings.

# Licence
MIT (`LICENSE`), except `web/opencv.js`: OpenCV.js 4.9.0, Apache License 2.0 (`web/OPENCV_LICENSE.txt`).
