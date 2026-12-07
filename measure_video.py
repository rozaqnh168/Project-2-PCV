"""Ukur orang dan objek dari sepasang video stereo yang direkam bersamaan."""

import argparse
import csv
import json
import os
import sys
from pathlib import Path

import cv2 as cv
import numpy as np

from calibrate_stereo import rectification_maps
from stereo_geometry import BOX_POINTS, fit_box, scene_vertical


LANDMARKS = {
    "head": "Puncak kepala",
    "foot": "Bagian bawah tumit, tepat di bawah kepala",
    "torso": "Titik bertekstur pada dada",
    "origin": "Sudut objek yang menjadi pangkal semua rusuk",
    "length": "Ujung rusuk panjang",
    "width": "Ujung rusuk lebar",
    "height": "Ujung rusuk tinggi",
}
EDGES = {
    "tinggi_subjek_cm": ("head", "foot"),
    "panjang_objek_cm": ("origin", "length"),
    "lebar_objek_cm": ("origin", "width"),
    "tinggi_objek_cm": ("origin", "height"),
}
EDGE_COLORS = {
    "tinggi_subjek_cm": (40, 240, 40),
    "panjang_objek_cm": (0, 230, 255),
    "lebar_objek_cm": (255, 180, 50),
    "tinggi_objek_cm": (220, 100, 255),
}
METRICS = {
    "tinggi_subjek_cm": "Tinggi subjek",
    "panjang_objek_cm": "Panjang objek",
    "lebar_objek_cm": "Lebar objek",
    "tinggi_objek_cm": "Tinggi objek",
    "jarak_subjek_cm": "Jarak subjek (kedalaman dada)",
    "jarak_objek_cm": "Jarak objek (kedalaman sudut acuan)",
}


def open_pair(left, right):
    captures = [cv.VideoCapture(str(path)) for path in (left, right)]
    if not all(cap.isOpened() for cap in captures):
        for cap in captures:
            cap.release()
        raise ValueError("Video kiri atau kanan tidak dapat dibuka.")
    return captures


def read_pair(captures, maps, size):
    result = [cap.read() for cap in captures]
    if not any(ok for ok, _ in result):
        return None
    if not all(ok for ok, _ in result):
        raise ValueError("Video berakhir pada frame yang berbeda.")
    if any(image.shape[:2][::-1] != size for _, image in result):
        raise ValueError(f"Resolusi tiap video harus sama dengan kalibrasi ({size[0]}x{size[1]}).")
    return [cv.remap(image, *view_maps, cv.INTER_LINEAR) for (_, image), view_maps in zip(result, maps)]


def pick_landmarks(images):
    if sys.platform.startswith("linux") and not (os.getenv("DISPLAY") or os.getenv("WAYLAND_DISPLAY")):
        raise ValueError("Buka program dari desktop untuk klik titik, atau gunakan --annotations.")
    window = "Tandai titik (KIRI | KANAN)"
    height, width = images[0].shape[:2]
    base = cv.hconcat(images)
    points = {}
    names = list(LANDMARKS)
    pending = []
    index = 0
    cursor = None
    zoom = None
    cv.namedWindow(window, cv.WINDOW_AUTOSIZE)

    def click(event, x, y, flags, userdata):
        nonlocal cursor, zoom
        if not (0 <= x < 2 * width and 0 <= y < height):
            cursor = None
            return
        view, local_x = divmod(x, width)
        cursor = (view, local_x, y)
        if event != cv.EVENT_LBUTTONDOWN or index >= len(names) or view != len(pending):
            return
        if zoom is not None and zoom[0] == view:
            _, zx, zy, zw, zh = zoom
            local_x = round(np.clip(zx + (local_x + .5) * zw / width - .5, 0, width - 1).item(), 2)
            y = round(np.clip(zy + (y + .5) * zh / height - .5, 0, height - 1).item(), 2)
        pending.append([local_x, y])
        zoom = None

    cv.setMouseCallback(window, click)
    try:
        while True:
            canvas = cv.copyMakeBorder(base, 0, 68, 0, 0, cv.BORDER_CONSTANT)
            for pair in points.values():
                for view, (x, y) in enumerate(pair):
                    cv.circle(canvas, (round(x) + view * width, round(y)), 4, (0, 240, 0), 1)
            if pending:
                x, y = pending[0]
                cv.circle(canvas, (round(x), round(y)), 5, (0, 230, 255), 2)
                cv.line(canvas, (width, round(y)), (2 * width - 1, round(y)), (0, 180, 255), 1)
            if zoom is not None:
                view, zx, zy, zw, zh = zoom
                start_x = view * width
                crop = canvas[zy:zy + zh, start_x + zx:start_x + zx + zw]
                canvas[:height, start_x:start_x + width] = cv.resize(crop, (width, height))
            if index == len(names):
                message = "Enter untuk mulai mengukur"
            else:
                view = "KIRI" if not pending else "KANAN"
                message = f"{LANDMARKS[names[index]]} | Klik di panel {view}"
            cv.putText(canvas, message, (10, height + 24), cv.FONT_HERSHEY_SIMPLEX, .62, (255, 255, 255), 1)
            cv.putText(canvas, "Z: zoom di kursor | U: ulang titik | B: kembali | S: lewati rusuk | Esc: batal",
                       (10, height + 51), cv.FONT_HERSHEY_SIMPLEX, .53, (220, 220, 220), 1)
            cv.imshow(window, canvas)
            key = cv.waitKey(20) & 0xFF
            if key == 27 or cv.getWindowProperty(window, cv.WND_PROP_VISIBLE) < 1:
                raise ValueError("Penandaan dibatalkan.")
            if len(pending) == 2:
                if abs(pending[0][1] - pending[1][1]) <= 2.5:
                    points[names[index]] = pending.copy()
                    index += 1
                else:
                    print(f"{LANDMARKS[names[index]]}: baris berbeda lebih dari 2,5 px, klik ulang.")
                pending.clear()
            if key == ord("z") and cursor is not None:
                if zoom is None:
                    view, x, y = cursor
                    zw, zh = max(1, width // 3), max(1, height // 3)
                    zoom = (view, min(max(0, x - zw // 2), width - zw),
                            min(max(0, y - zh // 2), height - zh), zw, zh)
                else:
                    zoom = None
            elif key == ord("u"):
                pending.clear()
                zoom = None
            elif key == ord("b") and index:
                index -= 1
                points.pop(names[index], None)
                pending.clear()
                zoom = None
            elif key == ord("s") and 4 <= index < len(names):
                index += 1
                pending.clear()
                zoom = None
            elif key in (10, 13) and index == len(names):
                return points
    finally:
        try:
            cv.destroyWindow(window)
        except cv.error:
            pass  # Pengguna dapat menutup jendela anotasi dari desktop.


def validate_annotations(points, size):
    if not isinstance(points, dict) or not points or points.keys() - LANDMARKS.keys():
        raise ValueError("Anotasi kosong atau berisi nama penanda yang tidak dikenal.")
    person = {"head", "foot", "torso"}
    object_edges = {"length", "width", "height"}
    if points.keys() & person and not person <= points.keys():
        raise ValueError("Anotasi subjek wajib memuat head, foot, dan torso.")
    if points.keys() & (object_edges | {"origin"}):
        if "origin" not in points or not points.keys() & object_edges:
            raise ValueError("Anotasi objek wajib memuat origin dan setidaknya satu rusuk.")
    coords = np.array(list(points.values()), dtype=np.float32)
    if coords.shape != (len(points), 2, 2) or not np.isfinite(coords).all():
        raise ValueError("Setiap titik harus berisi [[x_kiri,y_kiri],[x_kanan,y_kanan]].")
    if np.any(coords < 0) or np.any(coords >= size):
        raise ValueError("Ada titik di luar frame.")
    return coords


def load_annotations(path):
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError("Format anotasi harus berupa objek JSON.")
    entries = data.get("keyframes", [data])
    if not isinstance(entries, list) or not entries:
        raise ValueError("Sediakan setidaknya satu frame acuan.")
    marks = {}
    for entry in entries:
        if not isinstance(entry, dict):
            raise ValueError("Setiap acuan harus berisi frame dan points.")
        frame = entry["frame"]
        if type(frame) is not int or frame < 0 or frame in marks:
            raise ValueError("Indeks frame acuan harus unik dan tidak negatif.")
        marks[frame] = entry["points"]
    return marks


def track(reference, current, anchor):
    options = dict(winSize=(21, 21), maxLevel=3)
    target, forward, error = cv.calcOpticalFlowPyrLK(reference, current, anchor, None, **options)
    back, backward, _ = cv.calcOpticalFlowPyrLK(current, reference, target, None, **options)
    consistency = np.linalg.norm((anchor - back).reshape(-1, 2), axis=1)
    valid = (forward.ravel() == 1) & (backward.ravel() == 1) & (consistency <= 1.0) & (error.ravel() <= 25)
    return target.reshape(-1, 2), valid


def reconstruct(left, right, good, q, size):
    disparity = left[:, 0] - right[:, 0]
    epipolar_error = np.abs(left[:, 1] - right[:, 1])
    inputs = np.column_stack([left[:, 0], (left[:, 1] + right[:, 1]) / 2, disparity])
    xyz_cm = cv.perspectiveTransform(inputs.reshape(-1, 1, 3), q).reshape(-1, 3) / 10
    inside = np.all((left >= 0) & (left < size) & (right >= 0) & (right < size), axis=1)
    valid = good & inside & (epipolar_error <= 2.5) & (np.abs(disparity) >= 1.0)
    valid &= np.isfinite(xyz_cm).all(axis=1) & (xyz_cm[:, 2] > 0)
    return xyz_cm, disparity, valid


def measurements(xyz, disparity, valid, names, up=None):
    points = {name: point for name, point, ok in zip(names, xyz, valid) if ok}
    disparities = {name: float(d) for name, d, ok in zip(names, disparity, valid) if ok}
    row = {}
    for metric, (start, end) in EDGES.items():
        if start in points and end in points:
            edge = points[start] - points[end]
            distance = (float(abs(edge @ up)) if up is not None and metric == "tinggi_subjek_cm"
                        else float(np.linalg.norm(edge)))
            if distance > 0:
                row[metric] = distance
    for group, name in (("subjek", "torso"), ("objek", "origin")):
        if name in points:
            row[f"jarak_{group}_cm"] = float(points[name][2])
            row[f"disparity_{group}_px"] = disparities[name]
    return row


def disparity_view(left, right, matcher):
    pixels = matcher.compute(left, right).astype(np.float32) / 16
    minimum = matcher.getMinDisparity()
    span = matcher.getNumDisparities()
    valid = (pixels > minimum - 1) & (np.abs(pixels) >= 1)
    scale = np.clip(np.abs(pixels) * 255 / span, 0, 255).astype(np.uint8)
    vis = cv.applyColorMap(scale, cv.COLORMAP_TURBO)
    vis[~valid] = 0
    return vis


def draw_frame(images, disparity, names, coordinates, valid, values, frame, disparity_span, box_fit):
    marked = [image.copy() for image in images]
    disparity = disparity.copy()
    for image, pts in ((marked[0], coordinates[0]), (marked[1], coordinates[1]), (disparity, coordinates[0])):
        visible = {name: tuple(np.rint(pt).astype(int)) for name, pt, ok in zip(names, pts, valid) if ok}
        for metric, (start, end) in EDGES.items():
            if metric in values:
                cv.line(image, visible[start], visible[end], EDGE_COLORS[metric], 2, cv.LINE_AA)
        for pt in visible.values():
            cv.circle(image, pt, 3, (255, 255, 255), -1, cv.LINE_AA)
    for image, label in zip([*marked, disparity], ("KIRI", "KANAN", "DISPARITY | hitam: tidak valid")):
        cv.rectangle(image, (0, 0), (image.shape[1] - 1, 27), (0, 0, 0), -1)
        cv.putText(image, label, (8, 19), cv.FONT_HERSHEY_SIMPLEX, .52, (255, 255, 255), 1)
    info = np.zeros_like(disparity)
    white = (255, 255, 255)
    lines = [(f"Frame {frame}", white)] + [
        (f"{label}: {values[metric]:.1f} cm" if metric in values else f"{label}: -",
         EDGE_COLORS.get(metric, white))
        for metric, label in METRICS.items()
    ]
    for i, (line, color) in enumerate(lines):
        cv.putText(info, line, (16, 38 + i * 32), cv.FONT_HERSHEY_SIMPLEX, .65, color, 1, cv.LINE_AA)
    if info.shape[0] >= 315 and info.shape[1] >= 288:
        palette = np.tile(np.arange(256, dtype=np.uint8), (12, 1))
        info[276:288, 16:272] = cv.applyColorMap(palette, cv.COLORMAP_TURBO)
        for label, x in (("0", 16), ("|d| (px)", 120), (str(disparity_span), 248)):
            cv.putText(info, label, (x, 310), cv.FONT_HERSHEY_SIMPLEX, .44, white, 1, cv.LINE_AA)
    if box_fit is not None:
        dims, _ = box_fit
        cv.putText(info, f"Model kardus (P x L x T): {dims[0]:.2f} x {dims[1]:.2f} x {dims[2]:.2f} cm",
                   (16, 356), cv.FONT_HERSHEY_SIMPLEX, .52, white, 1, cv.LINE_AA)
    return cv.vconcat([cv.hconcat(marked), cv.hconcat([disparity, info])])


def save_results(output, rows, actual, baseline_mm, up, box_fit):
    fields = ["frame", "waktu_s", *METRICS, "disparity_subjek_px", "disparity_objek_px"]
    with (output / "pengukuran.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: f"{val:.4f}" if isinstance(val, float) else val for key, val in row.items()})
    lines = [
        "# Evaluasi pengukuran video", "",
        f"Frame {rows[0]['frame']}–{rows[-1]['frame']} ({len(rows)} pasangan, indeks mulai dari 0).",
        f"Baseline rekonstruksi {baseline_mm:.2f} mm.",
        "", "| Ukuran | Frame valid | Median (cm) | Q1–Q3 (cm) | Manual (cm) | Galat absolut (cm) | Galat (%) |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for metric, label in METRICS.items():
        samples = [row[metric] for row in rows if metric in row]
        truth = actual.get(metric)
        manual = f"{truth:.2f}" if truth is not None else "—"
        if samples:
            low, median, high = np.percentile(samples, [25, 50, 75])
            error = abs(median - truth) if truth is not None else None
            absolute = f"{error:.2f}" if error is not None else "—"
            percent = f"{100 * error / truth:.2f}" if error is not None else "—"
            result = f"{median:.2f} | {low:.2f}–{high:.2f} | {manual} | {absolute} | {percent}"
        else:
            result = f"— | — | {manual} | — | —"
        lines.append(f"| {label} | {len(samples)}/{len(rows)} | {result} |")
    if up is not None:
        lines += ["", "Tinggi subjek diproyeksikan pada arah vertikal adegan yang ditaksir dari garis tegak."]
    if box_fit is not None:
        dims, rms = box_fit
        lines += [
            "", "## Ukuran bersama dari model kardus", "",
            f"RMS reproyeksi model terhadap titik acuan {rms:.2f} px per koordinat.",
            "", "| Ukuran | Model (cm) | Manual (cm) | Galat absolut (cm) | Galat (%) |",
            "| --- | ---: | ---: | ---: | ---: |",
        ]
        for metric, dimension in zip(list(EDGES)[1:], dims):
            truth = actual.get(metric)
            if truth is None:
                comparison = "— | — | —"
            else:
                error = abs(dimension - truth)
                comparison = f"{truth:.2f} | {error:.2f} | {100 * error / truth:.2f}"
            lines.append(f"| {METRICS[metric]} | {dimension:.2f} | {comparison} |")
    (output / "evaluasi.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def load_metric_calibration(path, baseline_override=None):
    with np.load(path, allow_pickle=False) as data:
        model = dict(data)
    if not float(model["square_mm"]) > 0:
        raise ValueError("Kalibrasi belum memiliki skala fisik. Jalankan calibrate_stereo.py dengan --square-mm.")
    projection_right = model["P_right"]
    baseline_mm = float(np.linalg.norm(np.linalg.solve(projection_right[:, :3], projection_right[:, 3])))
    if not np.isfinite(baseline_mm) or baseline_mm <= 0:
        raise ValueError("Baseline kalibrasi tidak valid.")
    if baseline_override is not None:
        scale = baseline_override / baseline_mm
        model["Q"][3, :] /= scale
        for view in ("left", "right"):
            model[f"P_{view}"][:, 3] *= scale
        baseline_mm = baseline_override
    return model, baseline_mm


def run(args):
    model, baseline_mm = load_metric_calibration(args.calibration, args.baseline_mm)
    size = tuple(map(int, model["image_size"]))
    if args.num_disparities >= size[0]:
        raise ValueError("--num-disparities harus lebih kecil daripada lebar frame.")
    up = scene_vertical(args.vertical_lines, model["P_left"]) if args.vertical_lines else None
    maps = rectification_maps(model, size)
    args.output.mkdir(parents=True, exist_ok=True)
    if (args.output / "video_hasil.mp4").resolve() in (args.left.resolve(), args.right.resolve()):
        raise ValueError("Lokasi video hasil bertabrakan dengan video masukan.")
    marks = load_annotations(args.annotations) if args.annotations else {}
    start = args.start_frame if args.start_frame is not None else 0
    if marks:
        marked_frame = min(marks)
        if args.start_frame is not None and start != marked_frame:
            raise ValueError("Frame awal tidak cocok dengan frame pada anotasi.")
        start = marked_frame
        if max(marks) >= start + args.frames:
            raise ValueError("Tambah --frames agar semua frame acuan tercakup.")
    captures = open_pair(args.left, args.right)
    writer = None
    try:
        fps, fps_r = [cap.get(cv.CAP_PROP_FPS) for cap in captures]
        counts = [int(cap.get(cv.CAP_PROP_FRAME_COUNT)) for cap in captures]
        if not (np.isfinite(fps) and fps > 0 and abs(fps - fps_r) <= 0.05):
            raise ValueError("FPS video kiri dan kanan harus sama.")
        if min(counts) > 0 and counts[0] != counts[1]:
            raise ValueError("Jumlah frame berbeda. Gunakan dua video dari satu sesi perekaman.")
        for _ in range(start):
            grabbed = [cap.grab() for cap in captures]
            if not all(grabbed):
                raise ValueError("Frame awal melewati akhir video.")
        images = read_pair(captures, maps, size)
        if images is None:
            raise ValueError("Frame awal tidak tersedia.")
        if not marks:
            marks[start] = pick_landmarks(images)
        coordinates = {frame: validate_annotations(points, size) for frame, points in marks.items()}
        box_pixels, box_xyz = [], []
        for frame, coords in coordinates.items():
            xyz, _, valid = reconstruct(coords[:, 0], coords[:, 1], np.ones(len(coords), bool), model["Q"], size)
            if not np.all(valid):
                invalid = ", ".join(LANDMARKS[name] for name, ok in zip(marks[frame], valid) if not ok)
                raise ValueError(f"Titik acuan frame {frame} gagal direkonstruksi: {invalid}. "
                                 "Cek urutan kamera dan pasangan klik.")
            if args.fit_box and all(name in marks[frame] for name in BOX_POINTS):
                order = [list(marks[frame]).index(name) for name in BOX_POINTS]
                box_pixels.append(coords[order])
                box_xyz.append(xyz[order])
        box_fit = None
        if args.fit_box:
            if len(box_pixels) < 2:
                raise ValueError("Model kardus perlu tiga rusuk lengkap pada setidaknya dua frame acuan.")
            projections = np.stack([model["P_left"], model["P_right"]])
            projections[:, :, 3] /= 10  # Koordinat 3D di sini memakai sentimeter.
            box_fit = fit_box(projections, np.array(box_pixels), np.array(box_xyz))
        minimum = 0 if model["P_right"][0, 3] < 0 else 1 - args.num_disparities
        matcher = cv.StereoSGBM_create(
            minDisparity=minimum, numDisparities=args.num_disparities, blockSize=5,
            P1=8 * 5**2, P2=32 * 5**2, disp12MaxDiff=1, uniquenessRatio=10,
            speckleWindowSize=60, speckleRange=2, mode=cv.STEREO_SGBM_MODE_SGBM_3WAY,
        )
        writer = cv.VideoWriter(
            str(args.output / "video_hasil.mp4"), cv.VideoWriter_fourcc(*"mp4v"),
            fps, (2 * size[0], 2 * size[1]),
        )
        if not writer.isOpened():
            raise ValueError("Codec MP4V tidak tersedia untuk video hasil.")
        rows = []
        for offset in range(args.frames):
            frame = start + offset
            if offset:
                images = read_pair(captures, maps, size)
                if images is None:
                    break
            gray = [cv.cvtColor(image, cv.COLOR_BGR2GRAY) for image in images]
            if frame in coordinates:
                coords = coordinates[frame]
                names = list(marks[frame])
                anchor = [np.ascontiguousarray(coords[:, i, :].reshape(-1, 1, 2)) for i in (0, 1)]
                reference = gray
                left, right, good = coords[:, 0], coords[:, 1], np.ones(len(coords), bool)
            else:
                (left, good_l), (right, good_r) = [
                    track(a, b, pts) for a, b, pts in zip(reference, gray, anchor)
                ]
                good = good_l & good_r
            xyz, disparity, valid = reconstruct(left, right, good, model["Q"], size)
            values = measurements(xyz, disparity, valid, names, up)
            rows.append({"frame": frame, "waktu_s": frame / fps, **values})
            vis = disparity_view(*gray, matcher)
            writer.write(draw_frame(images, vis, names, (left, right), valid, values, frame,
                                    args.num_disparities, box_fit))
        if rows[-1]["frame"] < max(marks):
            raise ValueError("Video berakhir sebelum frame acuan terakhir.")
        entries = [{"frame": frame, "points": marks[frame]} for frame in sorted(marks)]
        data = entries[0] if len(entries) == 1 else {"keyframes": entries}
        (args.output / "titik.json").write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
        save_results(args.output, rows, args.actual, baseline_mm, up, box_fit)
    finally:
        for cap in captures:
            cap.release()
        if writer is not None:
            writer.release()
    print(f"{len(rows)} pasangan frame diproses. Buka {args.output / 'evaluasi.md'}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--left", required=True, type=Path)
    parser.add_argument("--right", required=True, type=Path)
    parser.add_argument("--calibration", type=Path, default=Path("hasil/kalibrasi/kalibrasi.npz"))
    parser.add_argument("--output", type=Path, default=Path("hasil/video"))
    parser.add_argument("--start-frame", type=int, help="frame pertama, indeks mulai 0 (bawaan 0)")
    parser.add_argument("--frames", type=int, default=50)
    parser.add_argument("--num-disparities", type=int, default=96)
    parser.add_argument("--annotations", type=Path, help="ulang pengukuran tanpa klik memakai titik.json")
    parser.add_argument("--baseline-mm", type=float, help="jarak antarpusat lensa dari pengukuran terpisah")
    parser.add_argument("--vertical-lines", type=Path, help="JSON berisi garis tegak [x1,y1,x2,y2] di gambar kiri")
    parser.add_argument("--fit-box", action="store_true", help="fit dimensi kardus bersama dari titik acuan")
    parser.add_argument("--actual-height-cm", type=float, help="tinggi subjek dari pengukuran manual")
    parser.add_argument("--actual-length-cm", type=float, help="panjang objek dari pengukuran manual")
    parser.add_argument("--actual-width-cm", type=float, help="lebar objek dari pengukuran manual")
    parser.add_argument("--actual-object-height-cm", type=float, help="tinggi objek dari pengukuran manual")
    args = parser.parse_args()
    if args.frames < 1 or (args.start_frame is not None and args.start_frame < 0):
        parser.error("Gunakan --frames positif dan --start-frame minimal 0.")
    if args.num_disparities < 16 or args.num_disparities % 16:
        parser.error("--num-disparities harus kelipatan positif 16.")
    if args.baseline_mm is not None and not (np.isfinite(args.baseline_mm) and args.baseline_mm > 0):
        parser.error("--baseline-mm harus berupa angka positif.")
    args.actual = {
        metric: actual for metric, actual in zip(EDGES, (
            args.actual_height_cm, args.actual_length_cm, args.actual_width_cm, args.actual_object_height_cm,
        )) if actual is not None
    }
    if any(not np.isfinite(value) or value <= 0 for value in args.actual.values()):
        parser.error("Ukuran manual harus berupa angka positif dalam cm.")
    try:
        cv.setNumThreads(4)
        run(args)
    except (OSError, ValueError, KeyError, TypeError, cv.error) as exc:
        parser.exit(1, f"Gagal: {exc}\n")


if __name__ == "__main__":
    main()
