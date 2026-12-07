"""Kalibrasi pasangan foto chessboard dan simpan bukti rectification."""

import argparse
import json
from pathlib import Path

import cv2 as cv
import numpy as np


def image_index(directory, prefix):
    files = {}
    for path in sorted(directory.iterdir()):
        if path.is_file() and path.suffix.lower() in {".png", ".jpg", ".jpeg", ".bmp"}:
            key = path.stem.removeprefix(prefix + "_")
            if key in files:
                raise ValueError(f"ID foto ganda {key} di {directory}")
            files[key] = path
    return files


def load_corners(directory, size, pattern):
    left = image_index(directory / "left", "left")
    right = image_index(directory / "right", "right")
    pairs = []
    skipped = {}
    for key in sorted(left.keys() | right.keys()):
        if key not in left or key not in right:
            skipped[key] = "pasangan tidak lengkap"
            continue
        paths = left[key], right[key]
        images = [cv.imread(str(path), cv.IMREAD_GRAYSCALE) for path in paths]
        if any(im is None or im.shape[::-1] != size for im in images):
            skipped[key] = "foto tak terbaca atau resolusi berbeda"
            continue
        detections = [
            cv.findChessboardCornersSB(im, pattern, cv.CALIB_CB_NORMALIZE_IMAGE)
            for im in images
        ]
        if not all(ok for ok, _ in detections):
            views = [name for name, (ok, _) in zip(("kiri", "kanan"), detections) if not ok]
            skipped[key] = "sudut tidak terdeteksi di " + " dan ".join(views)
            continue
        a, b = [corners for _, corners in detections]
        # Pola genap-genap dapat terdeteksi dalam dua orientasi 180 derajat.
        direction_a = a[pattern[0] - 1, 0] - a[0, 0]
        direction_b = b[pattern[0] - 1, 0] - b[0, 0]
        if np.dot(direction_a, direction_b) < 0:
            b = b[::-1].copy()
        pairs.append((key, paths, a, b))
    return pairs, skipped


def calibrate(pairs, board, size):
    objects = [board] * len(pairs)
    left = [pair[2] for pair in pairs]
    right = [pair[3] for pair in pairs]
    err_l, kl, dl, *_ = cv.calibrateCamera(objects, left, size, None, None, flags=cv.CALIB_USE_LU)
    err_r, kr, dr, *_ = cv.calibrateCamera(objects, right, size, None, None, flags=cv.CALIB_USE_LU)
    err_stereo, kl, dl, kr, dr, rotation, translation, *_ = cv.stereoCalibrate(
        objects, left, right, kl, dl, kr, dr, size, flags=cv.CALIB_FIX_INTRINSIC
    )
    return {
        "K_left": kl, "D_left": dl, "K_right": kr, "D_right": dr,
        "R": rotation, "T": translation,
    }, {"left": err_l, "right": err_r, "stereo": err_stereo}


def rectify(model, size):
    rl, rr, pl, pr, q, roi_l, roi_r = cv.stereoRectify(
        model["K_left"], model["D_left"], model["K_right"], model["D_right"],
        size, model["R"], model["T"], flags=cv.CALIB_ZERO_DISPARITY, alpha=0,
    )
    if abs(pr[0, 3]) <= abs(pr[1, 3]):
        raise ValueError("Baseline hasil kalibrasi tidak horizontal. Periksa posisi dan pasangan kamera.")
    return dict(R_left=rl, R_right=rr, P_left=pl, P_right=pr, Q=q,
                roi_left=roi_l, roi_right=roi_r)


def rectified_corners(pair, model):
    return [
        cv.undistortPoints(points, model[f"K_{view}"], model[f"D_{view}"],
                           R=model[f"R_{view}"], P=model[f"P_{view}"]).reshape(-1, 2)
        for points, view in zip(pair[2:], ("left", "right"))
    ]


def rectification_maps(model, size):
    return [
        cv.initUndistortRectifyMap(
            model[f"K_{view}"], model[f"D_{view}"], model[f"R_{view}"],
            model[f"P_{view}"], size, cv.CV_16SC2,
        )
        for view in ("left", "right")
    ]


def vertical_errors(points):
    return np.abs(points[0].reshape(-1, 2)[:, 1] - points[1].reshape(-1, 2)[:, 1])


def statistics(values):
    return {
        "mean": float(np.mean(values)),
        "median": float(np.median(values)),
        "p95": float(np.percentile(values, 95)),
        "max": float(np.max(values)),
    }


def draw_proof(pair, model, size, pattern):
    raw = [cv.imread(str(path)) for path in pair[1]]
    rectified = [
        cv.remap(image, *maps, cv.INTER_LINEAR)
        for image, maps in zip(raw, rectification_maps(model, size))
    ]
    width, height = size
    indices = (0, pattern[0] - 1, pattern[0] * (pattern[1] // 2), pattern[0] * pattern[1] - 1)
    colors = ((0, 230, 255), (255, 200, 0), (200, 120, 255), (70, 255, 70))
    panels = []
    for title, images, points in (
        ("SEBELUM", raw, pair[2:]),
        ("SETELAH", rectified, rectified_corners(pair, model)),
    ):
        canvas = cv.hconcat(images)
        a, b = [pts.reshape(-1, 2) for pts in points]
        for i, color in zip(indices, colors):
            lx, ly = np.rint(a[i]).astype(int)
            rx, ry = np.rint(b[i]).astype(int)
            cv.line(canvas, (0, ly), (2 * width - 1, ly), color, 1, cv.LINE_AA)
            cv.circle(canvas, (lx, ly), 6, color, 2, cv.LINE_AA)
            cv.circle(canvas, (width + rx, ry), 6, color, 2, cv.LINE_AA)
            cv.putText(canvas, str(i + 1), (lx + 7, ly - 6), cv.FONT_HERSHEY_SIMPLEX, .48, color, 1)
            cv.putText(canvas, str(i + 1), (width + rx + 7, ry - 6), cv.FONT_HERSHEY_SIMPLEX, .48, color, 1)
        label = f"{title} | Pasangan uji {pair[0]} | Rerata |y kiri - y kanan| = {np.mean(vertical_errors(points)):.2f} px"
        footer = np.zeros((32, 2 * width, 3), np.uint8)
        cv.putText(footer, label, (10, 22), cv.FONT_HERSHEY_SIMPLEX, .54, (255, 255, 255), 1)
        panels.append(cv.vconcat([canvas[:height], footer]))
    return cv.vconcat(panels)


def run(args):
    size = args.width, args.height
    pattern = args.cols, args.rows
    pairs, skipped = load_corners(args.images, size, pattern)
    if len(pairs) < 12:
        raise ValueError(f"Hanya {len(pairs)} pasangan terdeteksi. Periksa resolusi, pola, dan foto (minimal 12 pasangan).")
    board = np.zeros((args.cols * args.rows, 3), np.float32)
    board[:, :2] = np.mgrid[:args.cols, :args.rows].T.reshape(-1, 2)

    fit = [pair for i, pair in enumerate(pairs) if i % 5 != 4]
    holdout = [pair for i, pair in enumerate(pairs) if i % 5 == 4]
    model, rms = calibrate(fit, board, size)
    model.update(rectify(model, size))
    fit_errors = np.array([np.mean(vertical_errors(rectified_corners(pair, model))) for pair in fit])
    median = np.median(fit_errors)
    mad = np.median(np.abs(fit_errors - median))
    cutoff = float(max(1.0, median + 3.5 * 1.4826 * mad))
    rejected = {}
    if np.count_nonzero(fit_errors <= cutoff) >= 10 and np.any(fit_errors > cutoff):
        rejected = {pair[0]: float(error) for pair, error in zip(fit, fit_errors) if error > cutoff}
        fit = [pair for pair, error in zip(fit, fit_errors) if error <= cutoff]
        model, rms = calibrate(fit, board, size)

    # Menyetel skala fisik tidak mengubah solusi geometri dalam piksel.
    if args.square_mm is not None:
        model["T"] *= args.square_mm
    model.update(rectify(model, size))
    before = [vertical_errors(pair[2:]) for pair in holdout]
    after = [vertical_errors(rectified_corners(pair, model)) for pair in holdout]
    means = np.array([np.mean(values) for values in after])
    example = holdout[int(np.argmin(np.abs(means - np.median(means))))]
    report = {
        "image_size": size, "inner_corners": pattern, "square_mm": args.square_mm,
        "baseline": float(np.linalg.norm(model["T"])),
        "baseline_unit": "mm" if args.square_mm is not None else "sisi kotak",
        "rectified_focal_px": float(model["P_left"][0, 0]),
        "detected_pairs": len(pairs), "fit_pairs": [pair[0] for pair in fit],
        "skipped": skipped, "rejected_fit_pairs_mean_y_px": rejected,
        "fit_outlier_cutoff_px": cutoff, "reprojection_rms_px": rms,
        "holdout_abs_y_px": {
            "before": statistics(np.concatenate(before)),
            "after": statistics(np.concatenate(after)),
            "per_pair": {
                pair[0]: {"before_mean": float(np.mean(a)), "after_mean": float(np.mean(b))}
                for pair, a, b in zip(holdout, before, after)
            },
        },
        "proof_pair": example[0],
    }
    args.output.mkdir(parents=True, exist_ok=True)
    proof_path = args.output / "rectification.png"
    if not cv.imwrite(str(proof_path), draw_proof(example, model, size, pattern)):
        raise ValueError(f"Gagal menyimpan {proof_path}")
    np.savez_compressed(args.output / "kalibrasi.npz", **model, image_size=size,
                        square_mm=args.square_mm or 0.0)
    (args.output / "kalibrasi.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Kalibrasi: {len(fit)} pasangan fit, {len(holdout)} pasangan uji, "
          f"{len(rejected)} outlier fit, {len(skipped)} pasangan dilewati.")
    print(f"RMS kiri/kanan/stereo (px): {rms['left']:.3f} / {rms['right']:.3f} / {rms['stereo']:.3f}")
    print(f"Rerata selisih baris uji: {np.mean(before):.3f} -> {np.mean(after):.3f} px")
    if args.square_mm is None:
        print("Skala masih dalam sisi kotak. Jalankan ulang dengan --square-mm sebelum pengukuran cm.")
    print(f"Hasil disimpan di {args.output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--images", type=Path, default=Path("data/calib"))
    parser.add_argument("--output", type=Path, default=Path("hasil/kalibrasi"))
    parser.add_argument("--cols", type=int, default=8, help="jumlah sudut dalam per baris")
    parser.add_argument("--rows", type=int, default=6, help="jumlah sudut dalam per kolom")
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--square-mm", type=float, help="panjang satu sisi kotak yang diukur (mm)")
    args = parser.parse_args()
    if min(args.cols, args.rows) < 3 or min(args.width, args.height) < 1:
        parser.error("Ukuran pola atau foto tidak valid.")
    if args.square_mm is not None and not (np.isfinite(args.square_mm) and args.square_mm > 0):
        parser.error("--square-mm harus berupa angka positif.")
    try:
        cv.setNumThreads(4)
        run(args)
    except (OSError, ValueError, cv.error) as exc:
        parser.exit(1, f"Gagal: {exc}\n")


if __name__ == "__main__":
    main()
