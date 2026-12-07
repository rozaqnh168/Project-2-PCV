"""Ukur tinggi badan dan dimensi objek dari dua webcam terkalibrasi."""

import argparse
from collections import deque
from itertools import product
import os
from pathlib import Path

import cv2 as cv
import numpy as np

from calibrate_stereo import rectification_maps
from cap_stereo import configure_focus, open_camera
from measure_video import load_metric_calibration, measurements, pick_landmarks, reconstruct, track, validate_annotations
from stereo_geometry import BOX_POINTS, scene_vertical


WINDOW = "Pengukuran stereo langsung"
PERSON_COLOR = (70, 245, 145)
OBJECT_COLOR = (50, 220, 255)
OBJECT_METRICS = ("panjang_objek_cm", "lebar_objek_cm", "tinggi_objek_cm")
BOX_VERTICES = np.array(list(product((0, 1), repeat=3)))


def capture_pair(cameras, maps, size):
    ready = [camera.grab() for camera in cameras]
    if not all(ready):
        return None
    decoded = [camera.retrieve() for camera in cameras]
    if not all(ok and frame is not None for ok, frame in decoded):
        return None
    if any(frame.shape[:2][::-1] != size for _, frame in decoded):
        raise ValueError(f"Resolusi kedua kamera harus {size[0]}x{size[1]} sesuai kalibrasi.")
    return [cv.remap(frame, *view_maps, cv.INTER_LINEAR)
            for (_, frame), view_maps in zip(decoded, maps)]


def labels(values):
    dims = [f"{values[key]:.1f}" if key in values else "?" for key in OBJECT_METRICS]
    person = f"Tinggi badan {values['tinggi_subjek_cm']:.1f} cm" if "tinggi_subjek_cm" in values else None
    obj = f"Objek {' x '.join(dims)} cm" if any(key in values for key in OBJECT_METRICS) else None
    return person, obj


def bounds(points, size, margin=0):
    low = np.floor(np.min(points, axis=0)) - margin
    high = np.ceil(np.max(points, axis=0)) + margin
    x1, y1 = np.clip(low, 0, np.asarray(size) - 1).astype(int)
    x2, y2 = np.clip(high, 0, np.asarray(size) - 1).astype(int)
    return (x1, y1, x2, y2) if x2 > x1 and y2 > y1 else None


class StereoTracking:
    def __init__(self, images, points, person_roi, model, up):
        self.names = list(points)
        self.size = images[0].shape[1], images[0].shape[0]
        self.anchor = validate_annotations(points, self.size)
        self.reference = self.grayscale(images)
        self.previous = self.reference
        self.coords = self.anchor.copy()
        self.q = model["Q"]
        self.projections = (model["P_left"], model["P_right"])
        self.up = up
        self.samples = {}
        self.xyz, self.disparity, self.valid = self.reconstruct(self.coords, np.ones(len(self.names), bool))
        if not self.valid.all():
            raise ValueError("Sebagian titik acuan gagal. Periksa urutan kamera dan kesesuaian kedua klik.")
        head, foot = [self.names.index(name) for name in ("head", "foot")]
        self.body_indices = [head, foot]
        x, y, width, height = person_roi
        body = self.anchor[self.body_indices, 0]
        self.body_center = body.mean(axis=0)
        self.body_span = float(np.linalg.norm(body[0] - body[1]))
        if self.body_span < 4:
            raise ValueError("Titik kepala dan kaki terlalu dekat.")
        roi_corners = np.array([[x, y], [x + width, y + height]])
        if np.any(body < roi_corners[0]) or np.any(body > roi_corners[1]):
            raise ValueError("Kotak badan harus mencakup titik kepala dan tumit.")
        self.body_roi = roi_corners - self.body_center

    @staticmethod
    def grayscale(images):
        return [cv.cvtColor(image, cv.COLOR_BGR2GRAY) for image in images]

    def reconstruct(self, coordinates, good):
        return reconstruct(coordinates[:, 0], coordinates[:, 1], good, self.q, self.size)

    def follow(self, before, after, points):
        tracks = [
            track(first, last, np.ascontiguousarray(coords.reshape(-1, 1, 2)))
            for first, last, coords in zip(before, after, points.transpose(1, 0, 2))
        ]
        left, right = tracks
        return np.stack([left[0], right[0]], axis=1), left[1] & right[1]

    def update(self, images):
        now = self.grayscale(images)
        coords = self.coords.copy()
        good = np.zeros_like(self.valid)
        if self.valid.any():
            coords[self.valid], good[self.valid] = self.follow(self.previous, now, coords[self.valid])
        _, _, valid = self.reconstruct(coords, good)
        lost = ~valid
        if lost.any():
            coords[lost], good[lost] = self.follow(self.reference, now, self.anchor[lost])
        self.xyz, self.disparity, self.valid = self.reconstruct(coords, good)
        self.coords, self.previous = coords, now

    def values(self):
        current = measurements(self.xyz, self.disparity, self.valid, self.names, self.up)
        for key in self.samples.keys() - current.keys():
            self.samples[key].clear()
        result = {}
        for key, value in current.items():
            series = self.samples.setdefault(key, deque(maxlen=7))
            series.append(value)
            result[key] = float(np.median(series))
        return result

    def boxes(self, view):
        body = None
        if self.valid[self.body_indices].all():
            points = self.coords[self.body_indices, view]
            span = np.linalg.norm(points[0] - points[1])
            body = bounds(points.mean(axis=0) + (span / self.body_span) * self.body_roi, self.size)

        visible = {name: i for i, name in enumerate(self.names) if self.valid[i] and name in BOX_POINTS}
        if "origin" not in visible or len(visible) < 2:
            return body, None
        pixels = self.coords[list(visible.values()), view]
        if len(visible) == 4:
            origin, *ends = self.xyz[[visible[name] for name in BOX_POINTS]]
            vertices_mm = (origin + BOX_VERTICES @ (np.array(ends) - origin)) * 10
            projected = np.column_stack([vertices_mm, np.ones(len(vertices_mm))]) @ self.projections[view].T
            if (projected[:, 2] > 0).all():
                pixels = projected[:, :2] / projected[:, 2, None]
        return body, bounds(pixels, self.size, margin=4)


def make_tracking(images, model, up):
    points = pick_landmarks(images)
    window = "Badan di kamera kiri - tarik kotak, lalu Enter (C = batal)"
    try:
        roi = cv.selectROI(window, images[0], showCrosshair=False, fromCenter=False)
    finally:
        try:
            cv.destroyWindow(window)
        except cv.error:
            pass  # Jendela dapat ditutup dari desktop.
    if roi[2] == 0 or roi[3] == 0:
        raise ValueError("Kotak badan dibatalkan.")
    return StereoTracking(images, points, roi, model, up)


def paint_box(image, box, text, color):
    if box is None or text is None:
        return
    x1, y1, x2, y2 = box
    cv.rectangle(image, (x1, y1), (x2, y2), color, 2, cv.LINE_AA)
    font, scale = cv.FONT_HERSHEY_SIMPLEX, .52
    width, _ = cv.getTextSize(text, font, scale, 1)[0]
    left = min(x1, max(0, image.shape[1] - width - 10))
    top = y1 - 23 if y1 >= 23 else y1 + 2
    cv.rectangle(image, (left, top), (left + width + 9, top + 21), color, cv.FILLED)
    cv.putText(image, text, (left + 4, top + 15), font, scale, (12, 22, 28), 1, cv.LINE_AA)


def draw_preview(images, indices, focus_status, tracker, status):
    panels = [image.copy() for image in images]
    values = tracker.values() if tracker else {}
    person, obj = labels(values)
    for view, image in enumerate(panels):
        title = "KIRI" if view == 0 else "KANAN"
        cv.rectangle(image, (0, 0), (image.shape[1], 30), (24, 25, 28), cv.FILLED)
        cv.putText(image, f"{title}  |  /dev/video{indices[view]}  |  {focus_status[view]}", (10, 21),
                   cv.FONT_HERSHEY_SIMPLEX, .57, (245, 245, 245), 1, cv.LINE_AA)
        if tracker:
            body_box, object_box = tracker.boxes(view)
            paint_box(image, body_box, person, PERSON_COLOR)
            paint_box(image, object_box, obj, OBJECT_COLOR)
    canvas = cv.hconcat(panels)
    canvas = cv.copyMakeBorder(canvas, 0, 64, 0, 0, cv.BORDER_CONSTANT, value=(24, 25, 28))
    height = panels[0].shape[0]
    if tracker:
        status = f"{person or 'Badan: lacak ulang'}    |    {obj or 'Objek: lacak ulang'}"
    cv.putText(canvas, status, (10, height + 25), cv.FONT_HERSHEY_SIMPLEX, .58, (245, 245, 245), 1, cv.LINE_AA)
    cv.putText(canvas, "F  Autofokus    |    L  Matikan AF    |    M  Tandai ulang    |    Q  Keluar",
               (10, height + 49), cv.FONT_HERSHEY_SIMPLEX, .48, (205, 205, 205), 1, cv.LINE_AA)
    return canvas


def run(args):
    model, baseline_mm = load_metric_calibration(args.calibration, args.baseline_mm)
    size = tuple(map(int, model["image_size"]))
    maps = rectification_maps(model, size)
    up = scene_vertical(args.vertical_lines, model["P_left"]) if args.vertical_lines else None
    indices = (args.left_id, args.right_id)
    cameras = []
    focus_status = []
    tracker = None
    status = "Atur pose di kedua panel lalu tekan M untuk menandai."
    opened_window = False
    try:
        for index, focus in zip(indices, (args.left_focus, args.right_focus)):
            camera = open_camera(index, size)
            cameras.append(camera)
            if not camera.isOpened():
                raise ValueError(f"Gagal membuka /dev/video{index}. Periksa ID atau aplikasi lain yang memakainya.")
            focus_status.append(configure_focus(camera, index, args.autofocus and focus is None, focus))
        if "AF ON" in focus_status:
            status = "Arahkan ke target di posisi rekam. Setelah tajam, tekan L lalu M."
        print(f"Baseline {baseline_mm:g} mm | {size[0]}x{size[1]} per kamera")
        cv.namedWindow(WINDOW, cv.WINDOW_NORMAL)
        cv.resizeWindow(WINDOW, 2 * size[0], size[1] + 64)
        opened_window = True
        failures = 0
        while True:
            images = capture_pair(cameras, maps, size)
            if images is None:
                failures += 1
                if failures >= 20:
                    raise ValueError("Kamera gagal mengirim pasangan frame. Periksa ID dan koneksi USB.")
                if cv.waitKey(50) & 0xFF in (ord("q"), 27) or cv.getWindowProperty(WINDOW, cv.WND_PROP_VISIBLE) < 1:
                    break
                continue
            failures = 0
            if tracker:
                tracker.update(images)
            cv.imshow(WINDOW, draw_preview(images, indices, focus_status, tracker, status))
            key = cv.waitKey(1) & 0xFF
            if key in (ord("q"), 27) or cv.getWindowProperty(WINDOW, cv.WND_PROP_VISIBLE) < 1:
                break
            if key in (ord("f"), ord("l")):
                enable = key == ord("f")
                focus_status = [
                    configure_focus(camera, index, enable)
                    for camera, index in zip(cameras, indices)
                ]
                tracker = None
                if "AF ON" in focus_status:
                    status = "Arahkan ke target di posisi rekam. Setelah tajam, tekan L lalu M."
                elif "AF ?" in focus_status and enable:
                    status = "Periksa dukungan autofocus di terminal. Tekan M setelah gambar tajam."
                else:
                    status = "Periksa gambar di kedua panel. Jika sudah tajam, tekan M."
            elif key == ord("m"):
                if "AF ON" in focus_status:
                    print("Autofocus masih aktif. Tekan L setelah gambar tajam agar fokus tidak terus berubah.")
                try:
                    tracker = make_tracking(images, model, up)
                except ValueError as exc:
                    tracker = None
                    status = "Penandaan belum siap. Periksa terminal lalu tekan M."
                    print(exc)
    finally:
        for camera in cameras:
            camera.release()
        if opened_window:
            cv.destroyAllWindows()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--left-id", type=int, default=6)
    parser.add_argument("--right-id", type=int, default=4)
    parser.add_argument("--calibration", type=Path, default=Path("hasil/kalibrasi/kalibrasi.npz"))
    parser.add_argument("--baseline-mm", type=float, help="jarak antarpusat lensa yang diukur terpisah")
    parser.add_argument("--vertical-lines", type=Path, help="garis tegak dari posisi rig yang sama")
    parser.add_argument("--autofocus", action="store_true", help="nyalakan autofocus saat membuka preview")
    parser.add_argument("--left-focus", type=int, help="nilai fokus manual kamera kiri")
    parser.add_argument("--right-focus", type=int, help="nilai fokus manual kamera kanan")
    args = parser.parse_args()
    if min(args.left_id, args.right_id) < 0 or args.left_id == args.right_id:
        parser.error("Gunakan dua ID kamera berbeda dan tidak negatif.")
    if args.baseline_mm is not None and not (np.isfinite(args.baseline_mm) and args.baseline_mm > 0):
        parser.error("--baseline-mm harus berupa angka positif.")
    if not (os.getenv("DISPLAY") or os.getenv("WAYLAND_DISPLAY")):
        parser.error("Buka mode ini dari terminal desktop Linux untuk memakai jendela OpenCV.")
    try:
        cv.setNumThreads(4)
        run(args)
    except (OSError, ValueError, KeyError, np.linalg.LinAlgError, cv.error) as exc:
        parser.exit(1, f"Gagal: {exc}\n")


if __name__ == "__main__":
    main()
