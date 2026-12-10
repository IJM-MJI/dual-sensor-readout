import hashlib
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def file_hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


STATE_STEP_SOURCES = [
    "dual_sensor/app/state_step.py",
    "dual_sensor/geometry.py",
    "dual_sensor/reference_regions.py",
    "dual_sensor/segment.py",
]
RH_SOURCES = [
    "dual_sensor/rh_reader.py",
    "dual_sensor/color.py",
    "dual_sensor/geometry.py",
    "dual_sensor/reference_regions.py",
    "dual_sensor/segment.py",
]


def source_hashes(names):
    return {name: file_hash(ROOT / name) for name in names}


def verify_sources(model, label):
    recorded = model.get("source_sha256")
    if not recorded:
        raise ValueError(f"{label} records no source_sha256; create a new model version")
    for name, expected in recorded.items():
        path = ROOT / name
        if not path.is_file() or file_hash(path) != expected:
            raise ValueError(f"frozen source changed: {name}; create a new model version of {label}")
    return model
