import json
from pathlib import Path

import cv2
import numpy as np

from dual_sensor.geometry import auto_rectangles, crop_pair
from dual_sensor.provenance import file_hash
from dual_sensor.reference_regions import printed_ink
from dual_sensor.segment import resize

SCHEMA = "h2-balanced-two-photo"
SOURCE_FILES = [
    "dual_sensor/h2_reader.py",
    "dual_sensor/reference_regions.py",
    "dual_sensor/segment.py",
]
READER_VERSION = "initial-background-guard"


def load_model(path, *, verify_source=True):
    model = json.loads(Path(path).read_text(encoding="utf-8"))
    if model.get("schema") != SCHEMA:
        raise ValueError("unsupported H2 balanced model")
    if verify_source:
        root = Path(__file__).resolve().parent.parent
        for name, expected in model["source_sha256"].items():
            if file_hash(root / name) != expected:
                raise ValueError(f"frozen source changed: {name}; create a new model version")
    return model


def fit_prototypes(rows):
    keys = sorted({(r["group"], r["stage"]) for r in rows})
    values = [float(np.median([r["delta"] for r in rows if (r["group"], r["stage"]) == key])) for key in keys]
    if {k[1] for k in keys} != set(range(5)):
        raise ValueError("training must contain all five stages")
    scale = float(np.std(values))
    return dict(keys=keys, prototypes=values, scale=scale if scale >= 1e-8 else 1.0)


def classify_delta(model, delta):
    if not np.isfinite(delta):
        raise ValueError("nonfinite color change")
    distance = ((np.asarray(model["prototypes"]) - delta) / model["scale"]) ** 2
    labels = np.array([k[1] for k in model["keys"]])
    costs = [float(np.sort(distance[labels == s])[:2].mean()) for s in range(5)]
    return dict(stage=int(np.argmin(costs)), stage_costs=costs)


def ink_mask(lab, box, name):
    x0, y0, x1, y1 = box
    local = printed_ink(lab, box)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(local, 8)
    if count < 2:
        raise LookupError(f"no reference ink in {name}")
    largest = stats[1:, cv2.CC_STAT_AREA].max()
    dominant = stats[1:, cv2.CC_STAT_AREA].argmax() + 1
    left, top, width, height, _ = stats[dominant]
    touched = sum([left == 0, top == 0, left + width == local.shape[1], top + height == local.shape[0]])
    if touched >= 2:
        raise LookupError(f"{name} reference component touches multiple ROI edges; review mask")
    keep = [
        i
        for i in range(1, count)
        if stats[i, cv2.CC_STAT_AREA] >= max(12, 0.05 * largest)
        and stats[i, cv2.CC_STAT_WIDTH] < 0.95 * local.shape[1]
        and stats[i, cv2.CC_STAT_HEIGHT] < 0.95 * local.shape[0]
    ]
    local = cv2.erode(np.isin(labels, keep).astype(np.uint8), np.ones((3, 3), np.uint8))
    mask = np.zeros(lab.shape[:2], np.uint8)
    mask[y0:y1, x0:x1] = local
    if mask.sum() < 20:
        raise LookupError(f"insufficient reference ink in {name}")
    return mask


class FlameRegions:
    def __init__(self, frame, rectangles):
        small = resize(frame)
        self.shape = small.shape[:2]
        height, width = self.shape
        lab = cv2.cvtColor(small, cv2.COLOR_BGR2LAB).astype(float)
        self.boxes = {}
        self.masks = {}
        self.auxiliary_reason = "not provided"
        for name in ("flame", "drop"):
            if name == "drop" and name not in rectangles:
                continue
            box = tuple(np.rint(np.array(rectangles[name]) * [width, height, width, height]).astype(int))
            x0, y0, x1, y1 = box
            if not (0 <= x0 < x1 <= width and 0 <= y0 < y1 <= height):
                raise ValueError("reference rectangle outside image")
            self.boxes[name] = box
            try:
                self.masks[name] = ink_mask(lab, box, name)
                if name == "drop":
                    self.auxiliary_reason = "optional ink exclusion"
            except LookupError as error:
                if name == "flame":
                    raise
                mask = np.zeros(self.shape, np.uint8)
                mask[y0:y1, x0:x1] = 1
                self.masks[name] = mask
                self.auxiliary_reason = "rectangle exclusion fallback: " + str(error)
        boxes = list(self.boxes.values())
        x0 = max(0, min(b[0] for b in boxes) - 8)
        y0 = max(0, min(b[1] for b in boxes) - 8)
        x1 = min(width, max(b[2] for b in boxes) + 8)
        y1 = min(height, max(b[3] for b in boxes) + 8)
        self.bounds = (x0, y0, x1, y1)
        self.template = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        support = np.zeros(self.shape, np.uint8)
        support[y0:y1, x0:x1] = 1
        excluded = self.masks["flame"].copy()
        if "drop" in self.masks:
            excluded |= self.masks["drop"]
        ink = cv2.dilate(excluded, np.ones((9, 9), np.uint8))
        chroma = np.hypot(lab[:, :, 1] - 128, lab[:, :, 2] - 128)
        self.background = ((support > 0) & (ink == 0) & (chroma < 12)).astype(np.uint8)
        if self.background.sum() < 50:
            raise LookupError("insufficient reference background")

    def measure(self, frame):
        small = resize(frame)
        if small.shape[:2] != self.shape:
            return None, dict(reason="image_size_changed")
        height, width = self.shape
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        x0, y0, x1, y1 = self.bounds
        patch = self.template[y0:y1, x0:x1]
        best = None
        for factor in np.linspace(0.7, 1.3, 13):
            candidate = cv2.resize(patch, None, fx=factor, fy=factor)
            if candidate.shape[0] >= height or candidate.shape[1] >= width:
                continue
            _, confidence, _, position = cv2.minMaxLoc(cv2.matchTemplate(gray, candidate, cv2.TM_CCOEFF_NORMED))
            if best is None or confidence > best[0]:
                best = (confidence, factor, position, candidate.shape)
        if best is None:
            return None, dict(reason="registration_patch_too_large")
        confidence, factor, (px, py), (ph, pw) = best
        matrix = np.float32([[factor, 0, px - factor * x0], [0, factor, py - factor * y0]])
        registration_mask = np.zeros(self.shape, np.uint8)
        registration_mask[py : py + ph, px : px + pw] = 255
        try:
            score, matrix = cv2.findTransformECC(
                self.template,
                gray,
                matrix,
                cv2.MOTION_AFFINE,
                (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 60, 1e-5),
                registration_mask,
                5,
            )
        except cv2.error:
            return None, dict(reason="registration_failed")
        scale = float(np.linalg.det(matrix[:, :2]))
        info = dict(score=float(score), warp=matrix.tolist(), area_scale=scale, match_score=float(confidence))
        if not np.isfinite(matrix).all() or not np.isfinite(score) or score < 0.85 or not 0.5 < scale < 2:
            return None, dict(**info, reason="tracking_unreliable")
        flame = cv2.warpAffine(self.masks["flame"], matrix, (width, height), flags=cv2.INTER_NEAREST).astype(bool)
        background = cv2.warpAffine(self.background, matrix, (width, height), flags=cv2.INTER_NEAREST).astype(bool)
        if flame.sum() < 0.90 * scale * self.masks["flame"].sum():
            return None, dict(**info, reason="mask_clipped")
        if background.sum() < 50:
            return None, dict(**info, reason="insufficient_background")
        lab = cv2.cvtColor(small, cv2.COLOR_BGR2LAB).astype(float)
        values = lab[flame].mean(axis=0) - lab[background].mean(axis=0)
        reading = {f"flame_{c}": float(v) for c, v in zip(("L", "a", "b"), values)}
        reading["flame_area"] = int(flame.sum())
        return reading, dict(**info, reason="ok")


def aligned_views(frame, regions, quality):
    if quality.get("reason") != "ok":
        raise ValueError("valid registration required")
    im = resize(frame)
    h, w = regions.shape
    m = np.float32(quality["warp"])
    bgmask = cv2.warpAffine(regions.background, m, (w, h), flags=cv2.INTER_NEAREST).astype(bool)
    if bgmask.sum() < 50:
        raise ValueError("insufficient background")
    lab = cv2.cvtColor(im, cv2.COLOR_BGR2LAB).astype(float)
    bg = np.median(lab[bgmask], axis=0)
    lab[:, :, 0] *= np.clip(210 / max(bg[0], 1), 0.5, 2)
    lab[:, :, 1:] += 128 - bg[1:]
    corrected = cv2.cvtColor(np.clip(lab, 0, 255).astype(np.uint8), cv2.COLOR_LAB2BGR)
    return {
        name: cv2.warpAffine(pic, m, (w, h), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)
        for name, pic in [("raw", im), ("balanced", corrected)]
    }


class BackgroundGuardReader:
    def __init__(self, initial, *, policy="ink_halo_guard"):
        if policy != "ink_halo_guard":
            raise ValueError("unknown guard policy")
        self.original_shape = initial.shape[:2]
        rect = auto_rectangles(initial)["rectangles"]
        first, _, mapped = crop_pair(initial, initial, rect)
        h, w = initial.shape[:2]
        original = np.asarray(rect["flame"]) * [w, h, w, h]
        transformed = np.asarray(mapped["flame"]) * [first.shape[1], first.shape[0], first.shape[1], first.shape[0]]
        a, b = np.rint(original[:2] - transformed[:2]).astype(int)
        self.crop_box = (int(a), int(b), int(a + first.shape[1]), int(b + first.shape[0]))
        self.rectangles = mapped
        crop = self.crop(initial)
        if crop.dtype != np.uint8:
            raise ValueError("initial must be readable uint8 BGR")
        self.regions = FlameRegions(crop, mapped)
        self.background_diagnostics = self.guard_background(crop, policy)
        self.initial, self.initial_quality = self.measure(crop)

    def crop(self, image):
        a, b, c, d = self.crop_box
        return image[b:d, a:c]

    def guard_background(self, crop, policy):
        regions = self.regions
        lab = cv2.cvtColor(resize(crop), cv2.COLOR_BGR2LAB).astype(float)
        original = regions.background.astype(bool)
        centre = np.median(lab[original], axis=0)
        keep = np.abs(lab[:, :, 0] - centre[0]) <= 15
        ink = np.zeros(regions.shape, np.uint8)
        for mask in regions.masks.values():
            ink |= mask
        _, y0, _, y1 = regions.boxes["flame"]
        radius = max(4, round(0.08 * (y1 - y0)))
        halo = cv2.dilate(ink, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1, 2 * radius + 1)))
        keep &= halo == 0
        support = (original & keep).astype(np.uint8)
        if support.sum() < 50:
            raise LookupError("insufficient guarded initial background")
        regions.background = support
        return dict(
            policy=policy,
            initial_reference_lab=centre.tolist(),
            selected_pixels=int(support.sum()),
            original_pixels=int(original.sum()),
        )

    def measure(self, image):
        if image is None or image.dtype != np.uint8:
            raise ValueError("reaction must be a readable uint8 BGR photograph")
        _, quality = self.regions.measure(image)
        if quality["reason"] != "ok":
            raise ValueError("photo registration rejected: " + quality["reason"])
        balanced = aligned_views(image, self.regions, quality)["balanced"]
        _, green, red = balanced.astype(float).transpose(2, 0, 1)
        indicator = (green - red) / (green + red + 1e-6)
        return float(indicator[self.regions.masks["flame"].astype(bool)].mean()), quality

    def read(self, reaction, model):
        if reaction.shape[:2] != self.original_shape:
            raise ValueError("initial and reaction dimensions differ")
        try:
            observed, quality = self.measure(self.crop(reaction))
        except ValueError as error:
            answer = dict(status="rejected", reason=str(error), h2_stage=None)
        else:
            delta = observed - self.initial
            stage = classify_delta(model, delta)
            answer = dict(
                status="ok",
                h2_stage=stage["stage"],
                green_delta=delta,
                initial_green=self.initial,
                reaction_green=observed,
                stage_costs=stage["stage_costs"],
                registration=quality,
                model_version=model.get("version"),
                independent_validation=model.get("independent_validation", False),
            )
        answer.update(
            reader_version=READER_VERSION,
            auxiliary_background_exclusion=self.regions.auxiliary_reason,
            crop_xyxy=list(self.crop_box),
            initial_rectangles=self.rectangles,
            background_diagnostics=self.background_diagnostics,
        )
        return answer
