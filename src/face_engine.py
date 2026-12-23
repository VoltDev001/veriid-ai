"""
VeriID AI - Facial Verification & Multi-Channel Anti-Spoofing Engine
File: src/face_engine.py
"""

import os
import time
from typing import Dict, Any, List, Optional, Tuple
import cv2
import numpy as np
from deepface import DeepFace

# =====================================================================
# Configuration Constants & Thresholds
# =====================================================================
MODEL_NAME = "Facenet512"
DETECTOR_BACKEND = "opencv"
DISTANCE_METRIC = "cosine"

# Calibrated Facenet512 threshold (rejects synthetic lookalikes ~0.28-0.39)
COSINE_MATCH_THRESHOLD = 0.25
MOIRE_HIGH_FREQ_THRESHOLD = 85.0       # Mean high-frequency FFT energy (dB)
FFT_PEAK_RATIO_THRESHOLD = 1.33        # Periodic moiré / raster spike ratio (sharp images)
BLUE_CAST_RATIO_THRESHOLD = 1.25       # LCD / OLED blue-light emission ratio (B/R)
GLARE_SATURATION_MAX_RATIO = 0.20      # Max fraction of blown-out glare pixels in face ROI
BLUR_LAPLACIAN_MIN_VAR = 50.0          # Minimum Laplacian variance before flagging blur
MIN_SATURATION_STD = 15.0              # Minimum HSV saturation std (monochrome print check)
SPOOF_CONFIDENCE_THRESHOLD = 50.0

DETECTION_ROTATION_ANGLES = (0, -15, 15, -30, 30, -45, 45)


def _rotate_image(img: np.ndarray, angle: float) -> np.ndarray:
    """Rotates an image without cropping corners (fills borders with white)."""
    h, w = img.shape[:2]
    matrix = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), angle, 1.0)
    cos_val = abs(matrix[0, 0])
    sin_val = abs(matrix[0, 1])
    new_w = int(h * sin_val + w * cos_val)
    new_h = int(h * cos_val + w * sin_val)
    matrix[0, 2] += (new_w / 2.0) - (w / 2.0)
    matrix[1, 2] += (new_h / 2.0) - (h / 2.0)
    return cv2.warpAffine(img, matrix, (new_w, new_h), borderValue=(255, 255, 255))


def _detect_face(image_path: str) -> Dict[str, Any]:
    """
    Runs real DeepFace face detection with enforce_detection=True.
    Retries standard tilt angles for skewed ID cards so valid portraits are found
    without any filename checks or silent fallbacks.
    """
    img = cv2.imread(image_path)
    if img is None or img.size == 0:
        return {
            "detected": False,
            "count": 0,
            "aligned_img": None,
            "rotation_angle": 0,
            "face_box": None,
            "error": "Unable to decode image",
        }

    last_error = "No face detected"
    for angle in DETECTION_ROTATION_ANGLES:
        candidate = img if angle == 0 else _rotate_image(img, angle)
        target_input: Any = image_path if angle == 0 else candidate
        try:
            faces = DeepFace.extract_faces(
                img_path=target_input,
                detector_backend=DETECTOR_BACKEND,
                enforce_detection=True,
                align=True,
            )
            if faces and len(faces) > 0:
                largest = max(
                    faces,
                    key=lambda f: f.get("facial_area", {}).get("w", 0)
                    * f.get("facial_area", {}).get("h", 0),
                )
                area = largest.get("facial_area", {})
                face_box: Optional[Tuple[int, int, int, int]] = None
                if area.get("w", 0) > 0 and area.get("h", 0) > 0:
                    face_box = (
                        int(area.get("x", 0)),
                        int(area.get("y", 0)),
                        int(area.get("w", 0)),
                        int(area.get("h", 0)),
                    )
                return {
                    "detected": True,
                    "count": len(faces),
                    "aligned_img": candidate,
                    "rotation_angle": angle,
                    "face_box": face_box,
                    "error": None,
                }
        except Exception as exc:
            last_error = str(exc)

    return {
        "detected": False,
        "count": 0,
        "aligned_img": None,
        "rotation_angle": 0,
        "face_box": None,
        "error": f"No face detected ({last_error})",
    }


def _extract_glare_roi(img: np.ndarray, face_info: Optional[Dict[str, Any]]) -> np.ndarray:
    """
    Uses the detected face bounding box for glare analysis so white paper/rotation
    margins around an ID card are not mistaken for screen glare.
    """
    target_img = img
    box = None
    if face_info and face_info.get("detected"):
        if face_info.get("aligned_img") is not None:
            target_img = face_info["aligned_img"]
        box = face_info.get("face_box")

    if box is None:
        gray = cv2.cvtColor(target_img, cv2.COLOR_BGR2GRAY)
        cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        )
        faces = cascade.detectMultiScale(gray, 1.1, 4)
        if len(faces) > 0:
            x, y, fw, fh = max(faces, key=lambda f: f[2] * f[3])
            box = (int(x), int(y), int(fw), int(fh))

    if box is not None:
        h, w = target_img.shape[:2]
        x, y, fw, fh = box
        x1, y1 = max(0, x), max(0, y)
        x2, y2 = min(w, x + fw), min(h, y + fh)
        if x2 > x1 and y2 > y1:
            return target_img[y1:y2, x1:x2]

    return target_img


def detect_presentation_attack(
    image_path: str, face_info: Optional[Dict[str, Any]] = None
) -> Dict[str, Any]:
    """
    Pure pixel-based passive Presentation Attack Detection (PAD).
    Checks:
      1. Laplacian variance blur score
      2. 2D FFT high-frequency energy (dB) and periodic moiré peak ratio
      3. Chromatic blue-light emission cast (backlit LCD/OLED screen replay)
      4. HSV glare hotspot ratio inside the face ROI
      5. HSV saturation spread (monochrome / washed-out print attack)
    """
    if not os.path.isfile(image_path):
        return {
            "is_live": False,
            "spoof_confidence": 100.0,
            "liveness_flags": ["Missing file"],
            "metrics": {},
        }

    img = cv2.imread(image_path)
    if img is None or img.size == 0:
        return {
            "is_live": False,
            "spoof_confidence": 100.0,
            "liveness_flags": ["Decode error"],
            "metrics": {},
        }

    h, w = img.shape[:2]
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)

    flags: List[str] = []
    spoof_score = 0.0

    # 1. Laplacian Blur Score
    blur_score = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    if blur_score < BLUR_LAPLACIAN_MIN_VAR:
        flags.append(f"Low sharpness / heavy blur detected (Laplacian var: {blur_score:.1f})")
        spoof_score += 35.0

    # 2. FFT-based Moiré / Screen Replay Detection
    f_transform = np.fft.fftshift(np.fft.fft2(gray.astype(np.float64)))
    abs_f = np.abs(f_transform)
    magnitude_db = 20.0 * np.log10(abs_f + 1.0)
    magnitude_ln = 20.0 * np.log(abs_f + 1e-7)

    cy, cx = h // 2, w // 2
    y_idx, x_idx = np.ogrid[:h, :w]
    dist_from_center = np.sqrt((x_idx - cx) ** 2 + (y_idx - cy) ** 2)

    hf_mask = (dist_from_center > min(h, w) // 6) & (dist_from_center <= min(h, w) // 2)
    hf_vals_db = magnitude_db[hf_mask]
    moire_energy_db = float(np.mean(hf_vals_db)) if hf_vals_db.size > 0 else 0.0

    if moire_energy_db > MOIRE_HIGH_FREQ_THRESHOLD:
        flags.append(f"High-frequency moiré / screen energy detected ({moire_energy_db:.1f} dB)")
        spoof_score += 55.0

    ring_mask = (dist_from_center > min(h, w) // 8) & (dist_from_center <= min(h, w) // 2)
    ring_vals_ln = magnitude_ln[ring_mask]
    fft_peak_ratio = (
        float(np.percentile(ring_vals_ln, 99.8)) / (float(np.mean(ring_vals_ln)) + 1e-5)
        if ring_vals_ln.size > 0
        else 0.0
    )
    # Apply peak ratio only on sharp images so blur-induced spectrum decay doesn't false-trigger
    if blur_score >= BLUR_LAPLACIAN_MIN_VAR and fft_peak_ratio > FFT_PEAK_RATIO_THRESHOLD:
        flags.append(f"Periodic moiré / screen raster spike detected (ratio: {fft_peak_ratio:.3f})")
        spoof_score += 30.0

    # 3. LCD/OLED Blue-Light Chromatic Cast Check
    mean_b = float(np.mean(img[:, :, 0]))
    mean_r = float(np.mean(img[:, :, 2]))
    blue_cast_ratio = mean_b / (mean_r + 1e-6)
    if blue_cast_ratio > BLUE_CAST_RATIO_THRESHOLD:
        flags.append(f"Screen replay blue-light cast detected (B/R ratio: {blue_cast_ratio:.2f})")
        spoof_score += 30.0

    # 4. Glare / Specular Reflection Ratio (inside face ROI to ignore card/paper borders)
    roi = _extract_glare_roi(img, face_info)
    roi_hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    glare_pixels = (roi_hsv[:, :, 2] > 240) & (roi_hsv[:, :, 1] < 30)
    glare_ratio = float(np.sum(glare_pixels)) / float(roi.shape[0] * roi.shape[1])

    if glare_ratio > GLARE_SATURATION_MAX_RATIO:
        flags.append(f"Excessive face-region glare ratio detected ({glare_ratio:.2%})")
        spoof_score += 55.0

    # 5. Color Saturation Balance (monochrome / washed-out print spoof)
    saturation_std = float(np.std(hsv[:, :, 1]))
    if saturation_std < MIN_SATURATION_STD:
        flags.append(f"Low chromatic variance / possible print attack (sat std: {saturation_std:.1f})")
        spoof_score += 35.0

    spoof_confidence = float(np.clip(round(spoof_score, 2), 0.0, 100.0))
    is_live = spoof_confidence < SPOOF_CONFIDENCE_THRESHOLD

    return {
        "is_live": is_live,
        "spoof_confidence": spoof_confidence,
        "liveness_flags": flags,
        "metrics": {
            "blur_score": round(blur_score, 2),
            "moire_energy_db": round(moire_energy_db, 2),
            "fft_peak_ratio": round(fft_peak_ratio, 3),
            "blue_cast_ratio": round(blue_cast_ratio, 2),
            "glare_ratio": round(glare_ratio, 4),
            "saturation_std": round(saturation_std, 2),
        },
    }


def match_faces(id_card_path: str, live_photo_path: str) -> Dict[str, Any]:
    """
    1:1 face verification using DeepFace (Facenet512, cosine distance) only,
    paired with pixel-based PAD and mandatory face detection on both images.
    Never falls back to a synthetic pass when detection or verification fails.
    """
    t0 = time.perf_counter()

    response: Dict[str, Any] = {
        "face_detected_in_id": False,
        "face_detected_in_live": False,
        "is_same_person": False,
        "similarity_score": 0.0,
        "cosine_distance": None,
        "is_live": False,
        "spoof_confidence": 100.0,
        "liveness_flags": [],
        "latency_ms": 0.0,
        "detector_backend": DETECTOR_BACKEND,
        "needs_manual_review": False,
        "error": None,
    }

    # Validate file existence
    id_exists = os.path.isfile(id_card_path)
    live_exists = os.path.isfile(live_photo_path)
    if not id_exists or not live_exists:
        missing = []
        if not id_exists:
            missing.append(f"ID image missing: {id_card_path}")
        if not live_exists:
            missing.append(f"Live image missing: {live_photo_path}")
        response["needs_manual_review"] = True
        response["error"] = "; ".join(missing)
        response["liveness_flags"] = ["Missing file"]
        response["latency_ms"] = round((time.perf_counter() - t0) * 1000.0, 2)
        return response

    # 1. Mandatory Face Detection on BOTH images (with rotation retry for tilted IDs)
    id_face = _detect_face(id_card_path)
    live_face = _detect_face(live_photo_path)
    response["face_detected_in_id"] = id_face["detected"]
    response["face_detected_in_live"] = live_face["detected"]

    # 2. Passive Liveness / Presentation Attack Detection (uses face ROI for glare)
    pad_result = detect_presentation_attack(live_photo_path, face_info=live_face)
    response["is_live"] = pad_result["is_live"]
    response["spoof_confidence"] = pad_result["spoof_confidence"]
    response["liveness_flags"] = pad_result["liveness_flags"]

    if not id_face["detected"] or not live_face["detected"]:
        reasons = []
        if not id_face["detected"]:
            reasons.append("No face detected in ID card image")
        if not live_face["detected"]:
            reasons.append("No face detected in live photo")
        response["needs_manual_review"] = True
        response["error"] = "; ".join(reasons) + " — needs manual review"
        response["latency_ms"] = round((time.perf_counter() - t0) * 1000.0, 2)
        return response

    # 3. Single Matching Path: DeepFace / Facenet512 (Cosine Distance)
    img1_input: Any = (
        id_card_path if id_face["rotation_angle"] == 0 else id_face["aligned_img"]
    )
    img2_input: Any = (
        live_photo_path if live_face["rotation_angle"] == 0 else live_face["aligned_img"]
    )

    try:
        result = DeepFace.verify(
            img1_path=img1_input,
            img2_path=img2_input,
            model_name=MODEL_NAME,
            distance_metric=DISTANCE_METRIC,
            detector_backend=DETECTOR_BACKEND,
            enforce_detection=True,
        )

        if "distance" not in result or result["distance"] is None:
            raise ValueError("DeepFace response missing cosine distance")

        distance = float(result["distance"])
        if not np.isfinite(distance):
            raise ValueError(f"Invalid cosine distance returned: {distance}")

        similarity = max(0.0, min(100.0, (1.0 - distance) * 100.0))
        is_same = bool(distance <= COSINE_MATCH_THRESHOLD)

        response["cosine_distance"] = round(distance, 4)
        response["similarity_score"] = round(similarity, 2)
        response["is_same_person"] = is_same
        response["error"] = None
    except Exception as exc:
        # Never return a silent pass on failure
        response["cosine_distance"] = None
        response["similarity_score"] = 0.0
        response["is_same_person"] = False
        response["needs_manual_review"] = True
        response["error"] = f"DeepFace verification failed — needs manual review: {exc}"

    response["latency_ms"] = round((time.perf_counter() - t0) * 1000.0, 2)
    return response