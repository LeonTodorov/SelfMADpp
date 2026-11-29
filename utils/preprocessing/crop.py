#!/usr/bin/env python3
"""Crop images for SelfMAD++ evaluation with a 6% margin per side.

The script has no imports from this repository. It performs the complete crop:

1. Decode with OpenCV in color mode (alpha is discarded).
2. Detect the primary face with SCRFD-10G.
3. Predict 81 dlib landmarks inside the SCRFD rectangle.
4. Form the rectangular 81-point landmark bounding box.
5. Add 6% of its width on the left and right and 6% of its height on the top
   and bottom, preserving the box aspect ratio.
6. Zero-pad portions outside the source image.
7. Stretch the result to 512 x 512 with OpenCV INTER_LANCZOS4.
8. Save losslessly as PNG.

The external resources are ``det_10g.onnx`` and
``shape_predictor_81_face_landmarks.dat``. The official InsightFace
``buffalo_l`` archive is downloaded and SHA-256 verified automatically when
SCRFD is missing. The pinned codeniko dlib-81 predictor is likewise downloaded
and verified when it is missing.
"""

from __future__ import annotations

import argparse
import hashlib
import math
import os
import sys
import tempfile
import urllib.request
import zipfile
from pathlib import Path
from typing import Optional, Sequence

import cv2
import numpy as np

# dlib is required when this file is executed as the complete detector/cropper.
# Keeping the import optional also lets an evaluator reuse the pure crop function
# in an environment where the already-extracted 81-point landmarks are present.
try:
    import dlib
except ImportError:
    dlib = None

# Some ONNX Runtime GPU builds do not locate their CUDA/cuDNN libraries until
# PyTorch has loaded them.  PyTorch is optional: CPU inference remains fully
# supported when it is absent.
try:
    import torch as _torch  # noqa: F401
except ImportError:
    _torch = None

import onnxruntime as ort


IMAGE_SUFFIXES = frozenset({".bmp", ".jpg", ".jpeg", ".png", ".jp2", ".jpf"})
DETECTION_STAGES = (
    (0.10, 640, 0.50),
    (0.10, 640, 0.75),
    (0.02, 640, 0.50),
    (0.01, 1024, 0.50),
)
DEFAULT_MARGIN = 0.06
DEFAULT_OUTPUT_SIZE = 512
SCRFD_URL = (
    "https://github.com/deepinsight/insightface/releases/download/"
    "v0.7/buffalo_l.zip"
)
SCRFD_SHA256 = "5838f7fe053675b1c7a08b633df49e7af5495cee0493c7dcf6697200b85b5b91"
DLIB81_URL = (
    "https://raw.githubusercontent.com/codeniko/"
    "shape_predictor_81_face_landmarks/"
    "186619fa3ea10c9e3384f5c9bcfa9b77f6cea343/"
    "shape_predictor_81_face_landmarks.dat"
)
DLIB81_SHA256 = "8cae4375589dd915d9a0a881101bed1bbb4e9887e35e63b024388f1ca25ff869"


# SCRFD decoder and NMS adapted from Jia Guo's InsightFace Python implementation
# (insightface/model_zoo/scrfd.py). Copyright the InsightFace authors.
# MIT License:
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.
def distance_to_bbox(points: np.ndarray, distance: np.ndarray) -> np.ndarray:
    """Decode SCRFD distances into x1, y1, x2, y2 boxes."""
    return np.stack(
        (
            points[:, 0] - distance[:, 0],
            points[:, 1] - distance[:, 1],
            points[:, 0] + distance[:, 2],
            points[:, 1] + distance[:, 3],
        ),
        axis=-1,
    )


def distance_to_keypoints(
    points: np.ndarray, distance: np.ndarray
) -> np.ndarray:
    """Decode SCRFD five-point landmark offsets."""
    coordinates = []
    for index in range(0, distance.shape[1], 2):
        coordinates.append(points[:, 0] + distance[:, index])
        coordinates.append(points[:, 1] + distance[:, index + 1])
    return np.stack(coordinates, axis=-1)


class SCRFD:
    """Minimal InsightFace-compatible runtime for the SCRFD-10G ONNX model."""

    def __init__(self, session: ort.InferenceSession):
        self.session = session
        self.input_name = session.get_inputs()[0].name
        self.output_names = [output.name for output in session.get_outputs()]
        if len(self.output_names) != 9:
            raise ValueError(
                "det_10g.onnx must expose 9 outputs; "
                f"found {len(self.output_names)}"
            )
        self.batched = len(session.get_outputs()[0].shape) == 3
        self.feature_strides = (8, 16, 32)
        self.num_anchors = 2
        self.center_cache: dict[tuple[int, int, int], np.ndarray] = {}
        self.det_thresh = DETECTION_STAGES[0][0]
        self.nms_thresh = 0.40

    def forward(
        self, image: np.ndarray, threshold: float
    ) -> tuple[list[np.ndarray], list[np.ndarray], list[np.ndarray]]:
        input_size = tuple(image.shape[:2][::-1])
        blob = cv2.dnn.blobFromImage(
            image,
            1.0 / 128.0,
            input_size,
            (127.5, 127.5, 127.5),
            swapRB=True,
        )
        outputs = self.session.run(
            self.output_names, {self.input_name: blob}
        )
        input_height, input_width = blob.shape[2:]
        score_groups = []
        box_groups = []
        keypoint_groups = []

        for index, stride in enumerate(self.feature_strides):
            if self.batched:
                scores = outputs[index][0]
                box_predictions = outputs[index + 3][0] * stride
                keypoint_predictions = outputs[index + 6][0] * stride
            else:
                scores = outputs[index]
                box_predictions = outputs[index + 3] * stride
                keypoint_predictions = outputs[index + 6] * stride

            height = input_height // stride
            width = input_width // stride
            cache_key = (height, width, stride)
            anchor_centers = self.center_cache.get(cache_key)
            if anchor_centers is None:
                anchor_centers = np.stack(
                    np.mgrid[:height, :width][::-1], axis=-1
                ).astype(np.float32)
                anchor_centers = (anchor_centers * stride).reshape((-1, 2))
                anchor_centers = np.stack(
                    [anchor_centers] * self.num_anchors, axis=1
                ).reshape((-1, 2))
                self.center_cache[cache_key] = anchor_centers

            positive = np.where(scores >= threshold)[0]
            score_groups.append(scores[positive])
            box_groups.append(
                distance_to_bbox(anchor_centers, box_predictions)[positive]
            )
            keypoints = distance_to_keypoints(
                anchor_centers, keypoint_predictions
            ).reshape((-1, 5, 2))
            keypoint_groups.append(keypoints[positive])

        return score_groups, box_groups, keypoint_groups

    def nms(self, detections: np.ndarray) -> list[int]:
        x1, y1 = detections[:, 0], detections[:, 1]
        x2, y2 = detections[:, 2], detections[:, 3]
        scores = detections[:, 4]
        areas = (x2 - x1 + 1) * (y2 - y1 + 1)
        order = scores.argsort()[::-1]
        keep = []

        while order.size > 0:
            selected = int(order[0])
            keep.append(selected)
            xx1 = np.maximum(x1[selected], x1[order[1:]])
            yy1 = np.maximum(y1[selected], y1[order[1:]])
            xx2 = np.minimum(x2[selected], x2[order[1:]])
            yy2 = np.minimum(y2[selected], y2[order[1:]])
            width = np.maximum(0.0, xx2 - xx1 + 1)
            height = np.maximum(0.0, yy2 - yy1 + 1)
            overlap = width * height
            iou = overlap / (
                areas[selected] + areas[order[1:]] - overlap
            )
            remaining = np.where(iou <= self.nms_thresh)[0]
            order = order[remaining + 1]

        return keep

    def detect(
        self, image: np.ndarray, input_size: tuple[int, int], max_num: int = 1
    ) -> tuple[np.ndarray, Optional[np.ndarray]]:
        image_ratio = float(image.shape[0]) / image.shape[1]
        model_ratio = float(input_size[1]) / input_size[0]
        if image_ratio > model_ratio:
            new_height = input_size[1]
            new_width = int(new_height / image_ratio)
        else:
            new_width = input_size[0]
            new_height = int(new_width * image_ratio)

        detection_scale = float(new_height) / image.shape[0]
        resized = cv2.resize(image, (new_width, new_height))
        detector_input = np.zeros(
            (input_size[1], input_size[0], 3), dtype=np.uint8
        )
        detector_input[:new_height, :new_width] = resized

        score_groups, box_groups, keypoint_groups = self.forward(
            detector_input, self.det_thresh
        )
        scores = np.vstack(score_groups)
        if scores.size == 0:
            return np.empty((0, 5), dtype=np.float32), None

        order = scores.ravel().argsort()[::-1]
        boxes = np.vstack(box_groups) / detection_scale
        keypoints = np.vstack(keypoint_groups) / detection_scale
        detections = np.hstack((boxes, scores)).astype(
            np.float32, copy=False
        )[order]
        keypoints = keypoints[order]
        keep = self.nms(detections)
        detections = detections[keep]
        keypoints = keypoints[keep]

        if max_num > 0 and len(detections) > max_num:
            areas = (
                (detections[:, 2] - detections[:, 0])
                * (detections[:, 3] - detections[:, 1])
            )
            selected = np.argsort(areas)[::-1][:max_num]
            detections = detections[selected]
            keypoints = keypoints[selected]

        return detections, keypoints


def read_image(path: Path) -> np.ndarray:
    """Read a three-channel BGR image, including non-ASCII paths."""
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        encoded = np.fromfile(path, dtype=np.uint8)
        image = cv2.imdecode(encoded, cv2.IMREAD_COLOR) if encoded.size else None
    if image is None or image.ndim != 3 or image.shape[2] != 3:
        raise ValueError("OpenCV could not decode a three-channel image")
    return image


def detection_canvas(
    image: np.ndarray, input_size: int, source_fraction: float
) -> tuple[np.ndarray, float, int, int]:
    """Place the image on the neutral context used in the experiments."""
    height, width = image.shape[:2]
    target_long_side = max(1, int(round(input_size * source_fraction)))
    scale = target_long_side / float(max(height, width))
    resized_width = max(1, int(round(width * scale)))
    resized_height = max(1, int(round(height * scale)))
    resized = cv2.resize(
        image,
        (resized_width, resized_height),
        interpolation=cv2.INTER_LINEAR,
    )
    offset_x = (input_size - resized_width) // 2
    offset_y = (input_size - resized_height) // 2
    canvas = np.full((input_size, input_size, 3), 127, dtype=np.uint8)
    canvas[
        offset_y : offset_y + resized_height,
        offset_x : offset_x + resized_width,
    ] = resized
    return canvas, scale, offset_x, offset_y


def detect_primary_face(detector: SCRFD, image: np.ndarray) -> np.ndarray:
    """Run the exact four-stage SCRFD retry schedule."""
    errors = []
    for threshold, input_size, source_fraction in DETECTION_STAGES:
        detector.det_thresh = threshold
        canvas, scale, offset_x, offset_y = detection_canvas(
            image, input_size, source_fraction
        )
        try:
            boxes, _ = detector.detect(
                canvas, input_size=(input_size, input_size), max_num=1
            )
        except Exception as error:
            errors.append(f"{type(error).__name__}: {error}")
            continue
        if boxes is None or len(boxes) == 0:
            continue

        box = np.asarray(boxes[0, :4], dtype=np.float32)
        if box.shape != (4,) or not np.isfinite(box).all():
            continue
        box[[0, 2]] = (box[[0, 2]] - offset_x) / scale
        box[[1, 3]] = (box[[1, 3]] - offset_y) / scale
        return box

    detail = f" ({'; '.join(errors)})" if errors else ""
    raise RuntimeError(f"SCRFD detected no face{detail}")


def scrfd_to_dlib_rectangle(
    box: Sequence[float], image_width: int, image_height: int
) -> dlib.rectangle:
    """Convert SCRFD's half-open float box to dlib's inclusive rectangle."""
    if dlib is None:
        raise ImportError("dlib is required for landmark prediction")
    left, top, right, bottom = box
    return dlib.rectangle(
        max(0, int(round(left))),
        max(0, int(round(top))),
        min(image_width - 1, int(round(right)) - 1),
        min(image_height - 1, int(round(bottom)) - 1),
    )


def predict_landmarks(
    predictor: dlib.shape_predictor, rgb: np.ndarray, box: Sequence[float]
) -> np.ndarray:
    """Predict and return the 81 landmark coordinates as float64."""
    height, width = rgb.shape[:2]
    rectangle = scrfd_to_dlib_rectangle(box, width, height)
    if rectangle.right() <= rectangle.left() or rectangle.bottom() <= rectangle.top():
        raise ValueError("SCRFD returned a degenerate face rectangle")
    shape = predictor(rgb, rectangle)
    if shape.num_parts != 81:
        raise ValueError(
            f"The supplied dlib model returned {shape.num_parts} points, not 81"
        )
    return np.asarray(
        [(shape.part(index).x, shape.part(index).y) for index in range(81)],
        dtype=np.float64,
    )


def crop_isotropic(
    rgb: np.ndarray,
    landmarks: np.ndarray,
    margin: float = DEFAULT_MARGIN,
    output_size: int = DEFAULT_OUTPUT_SIZE,
) -> np.ndarray:
    """Apply the locked rectangular landmark crop and black boundary padding."""
    landmarks = np.asarray(landmarks, dtype=np.float64)
    if landmarks.shape != (81, 2) or not np.isfinite(landmarks).all():
        raise ValueError("Expected a finite 81 x 2 landmark array")
    if not 0.0 <= margin < 0.5:
        raise ValueError("margin must be a fraction in [0, 0.5)")
    if output_size <= 0:
        raise ValueError("output_size must be positive")

    minimum = landmarks.min(axis=0)
    maximum = landmarks.max(axis=0)
    center = (minimum + maximum) / 2.0
    box_width, box_height = maximum - minimum
    if box_width <= 0 or box_height <= 0:
        raise ValueError("Landmarks form a degenerate bounding box")

    half_width = box_width * (0.5 + margin)
    half_height = box_height * (0.5 + margin)
    left = int(math.floor(center[0] - half_width))
    top = int(math.floor(center[1] - half_height))
    right = int(math.ceil(center[0] + half_width))
    bottom = int(math.ceil(center[1] + half_height))
    if right <= left or bottom <= top:
        raise ValueError("Crop has non-positive dimensions")

    crop = np.zeros((bottom - top, right - left, 3), dtype=np.uint8)
    image_height, image_width = rgb.shape[:2]
    source_left = max(0, left)
    source_top = max(0, top)
    source_right = min(image_width, right)
    source_bottom = min(image_height, bottom)
    if source_right <= source_left or source_bottom <= source_top:
        raise ValueError("Crop does not intersect the source image")

    destination_left = source_left - left
    destination_top = source_top - top
    crop[
        destination_top : destination_top + source_bottom - source_top,
        destination_left : destination_left + source_right - source_left,
    ] = rgb[source_top:source_bottom, source_left:source_right]

    return cv2.resize(
        crop,
        (output_size, output_size),
        interpolation=cv2.INTER_LANCZOS4,
    )


def create_detector(
    model_path: Path, device: int, force_cpu: bool
) -> tuple[SCRFD, str]:
    """Create SCRFD with CUDA when available, or CPU when requested/needed."""
    available = ort.get_available_providers()
    use_cuda = not force_cpu and "CUDAExecutionProvider" in available
    if use_cuda:
        providers = [
            (
                "CUDAExecutionProvider",
                {
                    "device_id": str(device),
                    "arena_extend_strategy": "kNextPowerOfTwo",
                    "cudnn_conv_algo_search": "DEFAULT",
                    "do_copy_in_default_stream": "1",
                },
            ),
            "CPUExecutionProvider",
        ]
    else:
        providers = ["CPUExecutionProvider"]

    ort.set_default_logger_severity(3)
    options = ort.SessionOptions()
    options.log_severity_level = 3
    session = ort.InferenceSession(
        str(model_path), sess_options=options, providers=providers
    )
    active = session.get_providers()
    provider = active[0] if active else "unknown"
    detector = SCRFD(session)
    detector.forward(np.full((640, 640, 3), 127, dtype=np.uint8), 1.1)
    return detector, provider


def checkpoint_candidates(filename: str) -> list[Path]:
    script_dir = Path(__file__).resolve().parent
    weights_dir = script_dir.parents[1] / "weights"
    home = Path.home()
    if filename == "det_10g.onnx":
        return [
            script_dir / filename,
            weights_dir / filename,
            home / ".insightface" / "models" / "buffalo_l" / filename,
        ]
    return [
        script_dir / filename,
        weights_dir / filename,
        weights_dir / "dlib" / filename,
        home / ".cache" / "selfmadpp" / filename,
    ]


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(8 * 1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def download_url(url: str, destination: Path, description: str) -> Path:
    """Stream a URL to a local path while reporting deterministic progress."""
    request = urllib.request.Request(
        url, headers={"User-Agent": "SelfMADpp-crop-isotropic/1.0"}
    )
    with urllib.request.urlopen(request, timeout=60) as response, destination.open(
        "wb"
    ) as output:
        expected_bytes = int(response.headers.get("Content-Length", "0") or 0)
        downloaded = 0
        while True:
            chunk = response.read(8 * 1024 * 1024)
            if not chunk:
                break
            output.write(chunk)
            downloaded += len(chunk)
            if expected_bytes:
                print(
                    f"\rDownloading {description}: "
                    f"{100.0 * downloaded / expected_bytes:5.1f}%",
                    end="",
                    file=sys.stderr,
                    flush=True,
                )
        if expected_bytes:
            print(file=sys.stderr)
    return destination


def download_scrfd(destination: Path, url: str = SCRFD_URL) -> Path:
    """Download and verify det_10g.onnx from the official InsightFace pack."""
    destination = destination.expanduser().resolve()
    destination.parent.mkdir(parents=True, exist_ok=True)
    print(f"SCRFD checkpoint was not found; downloading {url}", file=sys.stderr)

    with tempfile.TemporaryDirectory(
        prefix=".scrfd-download-", dir=str(destination.parent)
    ) as temporary_directory:
        temporary = Path(temporary_directory)
        archive_path = temporary / "buffalo_l.zip"
        download_url(url, archive_path, "buffalo_l.zip")

        extracted_path = temporary / "det_10g.onnx"
        try:
            with zipfile.ZipFile(archive_path) as archive:
                matches = [
                    member
                    for member in archive.infolist()
                    if not member.is_dir()
                    and Path(member.filename).name.casefold() == "det_10g.onnx"
                ]
                if len(matches) != 1:
                    raise RuntimeError(
                        "The official buffalo_l archive did not contain exactly one "
                        f"det_10g.onnx (found {len(matches)})"
                    )
                with archive.open(matches[0]) as source, extracted_path.open("wb") as output:
                    while chunk := source.read(8 * 1024 * 1024):
                        output.write(chunk)
        except zipfile.BadZipFile as error:
            raise RuntimeError("Downloaded buffalo_l.zip is not a valid ZIP archive") from error

        actual_sha256 = sha256_file(extracted_path)
        if actual_sha256 != SCRFD_SHA256:
            raise RuntimeError(
                "Downloaded det_10g.onnx failed its SHA-256 check: "
                f"expected {SCRFD_SHA256}, got {actual_sha256}"
            )
        os.replace(extracted_path, destination)

    print(f"Installed verified SCRFD checkpoint: {destination}", file=sys.stderr)
    return destination


def download_dlib81(destination: Path, url: str = DLIB81_URL) -> Path:
    """Download and verify the pinned codeniko 81-point dlib predictor."""
    destination = destination.expanduser().resolve()
    destination.parent.mkdir(parents=True, exist_ok=True)
    print(f"dlib-81 predictor was not found; downloading {url}", file=sys.stderr)

    with tempfile.TemporaryDirectory(
        prefix=".dlib81-download-", dir=str(destination.parent)
    ) as temporary_directory:
        downloaded_path = Path(temporary_directory) / destination.name
        download_url(url, downloaded_path, destination.name)
        actual_sha256 = sha256_file(downloaded_path)
        if actual_sha256 != DLIB81_SHA256:
            raise RuntimeError(
                "Downloaded dlib-81 predictor failed its SHA-256 check: "
                f"expected {DLIB81_SHA256}, got {actual_sha256}"
            )
        os.replace(downloaded_path, destination)

    print(f"Installed verified dlib-81 predictor: {destination}", file=sys.stderr)
    return destination


def resolve_checkpoint(
    supplied: Optional[Path], filename: str, argument: str,
    allow_download: bool = True,
) -> Path:
    candidates = [supplied] if supplied is not None else checkpoint_candidates(filename)
    for candidate in candidates:
        if candidate is not None:
            resolved = candidate.expanduser().resolve()
            if resolved.is_file():
                return resolved
    if supplied is None and filename == "det_10g.onnx" and allow_download:
        destination = (
            Path.home() / ".insightface" / "models" / "buffalo_l" / filename
        )
        return download_scrfd(destination)
    if (supplied is None and filename == "shape_predictor_81_face_landmarks.dat"
            and allow_download):
        destination = Path.home() / ".cache" / "selfmadpp" / filename
        return download_dlib81(destination)
    checked = "\n".join(f"  - {path.expanduser()}" for path in candidates if path)
    raise FileNotFoundError(
        f"Could not find {filename}. Pass {argument} explicitly. Checked:\n{checked}"
    )


def crop_jobs(input_path: Path, output: Path, forget: bool = False) -> list[tuple[Path, Path]]:
    """Keep the dataset layout and assign one lossless PNG to every source."""
    if input_path.is_file():
        if input_path.suffix.lower() not in IMAGE_SUFFIXES:
            raise ValueError(f"Unsupported input extension: {input_path.suffix}")
        destination = output
        if output.is_dir() or output.suffix.lower() != ".png":
            if output.is_file():
                raise ValueError(f"Single-image output must be a directory or PNG: {output}")
            destination = output / input_path.with_suffix(".png").name
        if destination.resolve() == input_path:
            raise ValueError("The output would overwrite the input image")
        return [(input_path, destination)]

    if not input_path.is_dir():
        raise ValueError(f"Input must be an existing image or directory: {input_path}")
    if output.is_relative_to(input_path):
        raise ValueError("Input and output directory trees must be separate")
    if output.exists() and not output.is_dir():
        raise ValueError(f"Dataset output must be a directory: {output}")

    def raise_walk_error(error):
        raise error

    jobs = []
    for root, _, files in os.walk(input_path, onerror=raise_walk_error):
        directory = output / Path(root).relative_to(input_path)
        sources = [Path(root) / name for name in files if Path(name).suffix.lower() in IMAGE_SUFFIXES]
        # Reserve the natural PNG names before disambiguating same-stem inputs.
        names = {source.with_suffix(".png").name.casefold() for source in sources}
        used = set()
        for source in sorted(sources, key=lambda path: (path.suffix != ".png", path.name)):
            name = source.with_suffix(".png").name
            if name.casefold() in used:
                name = source.name + ".png"
                while name.casefold() in used or name.casefold() in names:
                    name += ".png"
            used.add(name.casefold())
            destination = directory / name
            if destination.resolve().is_relative_to(input_path):
                raise ValueError(f"Output points into the input tree: {destination}")
            old_output = directory / source.name
            if not forget and old_output != destination and old_output.is_file() and not (
                destination.exists() and destination.samefile(old_output)
            ):
                raise ValueError(f"Older crop already exists: {old_output}. "
                                 "Choose a fresh output directory with -o.")
            jobs.append((source, destination))

    if not jobs:
        raise ValueError(f"No supported images found under {input_path}")
    return jobs


def process_image(source, destination, detector, predictor, margin, output_size, forget):
    bgr = read_image(source)
    box = detect_primary_face(detector, bgr)
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    landmarks = predict_landmarks(predictor, rgb, box)
    crop = crop_isotropic(rgb, landmarks, margin, output_size)
    if forget:
        return

    destination.parent.mkdir(parents=True, exist_ok=True)
    # Keep a failed or interrupted write from replacing a complete crop.
    with tempfile.TemporaryDirectory(dir=destination.parent) as tmp:
        temporary = Path(tmp) / "crop.png"
        if not cv2.imwrite(str(temporary), cv2.cvtColor(crop, cv2.COLOR_RGB2BGR)):
            raise OSError(f"OpenCV could not write {destination}")
        os.replace(temporary, destination)


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("-i", "--input_path", "--input", type=Path, required=True,
                        help="Input image or dataset directory (searched recursively).")
    parser.add_argument("-o", "--output", type=Path,
                        help="Output directory or, for a single image, a PNG filename.")
    parser.add_argument("-f", "--forget", action="store_true",
                        help="Run detection, landmarks and cropping without saving images.")
    parser.add_argument("--detector", type=Path, help="Path to SCRFD-10G det_10g.onnx.")
    parser.add_argument("--predictor", type=Path, help="Path to the 81-point dlib predictor.")
    parser.add_argument("--no-download", action="store_true", help="Only use local checkpoints.")
    parser.add_argument("--device", type=int, default=0, help="CUDA device index (default: 0).")
    parser.add_argument("--cpu", action="store_true", help="Force CPU inference.")
    parser.add_argument("--margin", type=float, default=DEFAULT_MARGIN * 100,
                        help="Margin per side as a percentage of the landmark box (default: 6).")
    parser.add_argument("--size", type=int, default=DEFAULT_OUTPUT_SIZE,
                        help="Square output size in pixels (default: 512).")
    args = parser.parse_args(argv)
    margin = args.margin / 100
    if not 0 <= margin < 0.5 or args.size <= 0:
        parser.error("--margin must be in [0, 50) and --size must be positive")

    input_path = args.input_path.expanduser().resolve()
    if args.output is not None:
        output = args.output.expanduser().resolve()
    elif input_path.is_file():
        output = input_path.with_name(f"{input_path.stem}_cropped.png")
    else:
        output = input_path.with_name(input_path.name + "_cropped")

    jobs = crop_jobs(input_path, output, args.forget)
    if dlib is None:
        raise ImportError("Install dlib to run the SelfMAD++ cropper (see README.md)")
    detector_path = resolve_checkpoint(args.detector, "det_10g.onnx", "--detector",
                                       allow_download=not args.no_download)
    predictor_path = resolve_checkpoint(args.predictor, "shape_predictor_81_face_landmarks.dat",
                                        "--predictor", allow_download=not args.no_download)
    cv2.setNumThreads(1)
    detector, provider = create_detector(detector_path, args.device, args.cpu)
    predictor = dlib.shape_predictor(str(predictor_path))
    print(f"{provider}, {len(jobs)} images, {args.margin:g}% margin, {args.size} x {args.size}",
          flush=True)
    failed = 0
    for index, (source, destination) in enumerate(jobs, start=1):
        try:
            process_image(source, destination, detector, predictor, margin, args.size, args.forget)
        except (OSError, RuntimeError, ValueError, cv2.error) as error:
            failed += 1
            print(f"FAILED {source}: {error}", file=sys.stderr, flush=True)
        if index % 100 == 0:
            print(f"Processed {index}/{len(jobs)}, failed={failed}", flush=True)

    print(f"Processed {len(jobs)} images, failed={failed}, saved={0 if args.forget else len(jobs) - failed}")
    return int(failed > 0)


if __name__ == "__main__":
    raise SystemExit(main())
