"""Rekam pasangan foto chessboard atau video dari kamera stereo lab (Linux)."""

import argparse
from pathlib import Path

import cv2 as cv


SIZE = (640, 480)
FPS = 25.0
CHESSBOARD = (8, 6)
WINDOW = "Stereo Capture (Kiri | Kanan)"


def open_camera(index, size=SIZE):
    camera = cv.VideoCapture(index, cv.CAP_V4L2)
    camera.set(cv.CAP_PROP_FOURCC, cv.VideoWriter_fourcc(*"YUYV"))
    camera.set(cv.CAP_PROP_FRAME_WIDTH, size[0])
    camera.set(cv.CAP_PROP_FRAME_HEIGHT, size[1])
    camera.set(cv.CAP_PROP_FPS, FPS)
    camera.set(cv.CAP_PROP_BUFFERSIZE, 1)
    return camera


def configure_focus(camera, index, autofocus, manual_focus=None):
    device = f"/dev/video{index}"
    changed = camera.set(cv.CAP_PROP_AUTOFOCUS, int(autofocus))
    state = camera.get(cv.CAP_PROP_AUTOFOCUS)
    status = {0.0: "AF OFF", 1.0: "AF ON"}.get(state, "AF ?")
    if not changed or state != int(autofocus):
        requested = "ON" if autofocus else "OFF"
        print(f"{device}: AF {requested} tidak terkonfirmasi. Status: {status}.")
    else:
        print(f"{device}: {status}.")
    if manual_focus is not None:
        if state == 1 or not camera.set(cv.CAP_PROP_FOCUS, manual_focus):
            print(f"{device}: gagal menyetel fokus manual {manual_focus}. Periksa kontrol kamera.")
        else:
            position = camera.get(cv.CAP_PROP_FOCUS)
            print(f"{device}: fokus manual diminta {manual_focus}, terbaca {position:g}.")
    return status


def next_paths(left_dir, right_dir, suffix):
    for directory in (left_dir, right_dir):
        directory.mkdir(parents=True, exist_ok=True)
    index = 1
    while True:
        left = left_dir / f"left_{index:02d}{suffix}"
        right = right_dir / f"right_{index:02d}{suffix}"
        if not left.exists() and not right.exists():
            return left, right
        index += 1


def save_photos(frames, directory):
    paths = next_paths(directory / "left", directory / "right", ".png")
    try:
        for path, frame in zip(paths, frames):
            if not cv.imwrite(str(path), frame):
                raise ValueError(f"Gagal menyimpan {path}")
    except (ValueError, cv.error):
        for path in paths:
            path.unlink(missing_ok=True)
        raise
    print("Foto tersimpan:", *paths)


def start_recording():
    directory = Path("data/video")
    paths = next_paths(directory, directory, ".mp4")
    codec = cv.VideoWriter_fourcc(*"mp4v")
    writers = [cv.VideoWriter(str(path), codec, FPS, SIZE) for path in paths]
    if not all(writer.isOpened() for writer in writers):
        stop_recording(writers)
        for path in paths:
            path.unlink(missing_ok=True)
        raise ValueError("Gagal membuat sepasang file MP4V.")
    print("Mulai rekam:", *paths)
    return writers


def stop_recording(writers):
    for writer in writers:
        writer.release()


def run(args):
    indices = [args.left_id, args.right_id]
    cameras = [open_camera(index) for index in indices]
    writers = []
    focus_status = []
    check_chessboard = False
    failures = 0
    window_open = False
    try:
        for index, camera, manual in zip(indices, cameras, (args.left_focus, args.right_focus)):
            if not camera.isOpened():
                raise ValueError(f"Gagal membuka /dev/video{index}. Periksa ID dan koneksi USB.")
            actual_size = tuple(int(camera.get(prop)) for prop in
                                (cv.CAP_PROP_FRAME_WIDTH, cv.CAP_PROP_FRAME_HEIGHT))
            if actual_size != SIZE:
                raise ValueError(f"/dev/video{index} terbuka pada {actual_size}. Diperlukan {SIZE}.")
            focus_status.append(configure_focus(camera, index, args.autofocus and manual is None, manual))
        print(f"Kiri /dev/video{args.left_id} | Kanan /dev/video{args.right_id} | 640x480 per kamera")
        print("F: nyalakan autofocus | L: matikan autofocus | R: mulai/hentikan video")
        print("S: simpan foto | C: cek chessboard | X: tukar kamera | Q: keluar")
        cv.namedWindow(WINDOW, cv.WINDOW_AUTOSIZE)
        window_open = True
        while True:
            grabbed = [camera.grab() for camera in cameras]
            if all(grabbed):
                decoded = [camera.retrieve() for camera in cameras]
                frames = [frame for ok, frame in decoded if ok and frame is not None]
            else:
                frames = []
            if len(frames) != 2:
                failures += 1
                if failures >= 20:
                    raise ValueError("Kamera gagal mengirim pasangan frame. Periksa USB dan ID kamera.")
                if cv.waitKey(100) & 0xFF == ord("q"):
                    break
                continue
            failures = 0
            if any(frame.shape[:2][::-1] != SIZE for frame in frames):
                raise ValueError("Resolusi frame berubah saat perekaman.")
            for writer, frame in zip(writers, frames):
                writer.write(frame)
            preview = [frame.copy() for frame in frames]
            if check_chessboard:
                for image in preview:
                    found, points = cv.findChessboardCorners(
                        cv.cvtColor(image, cv.COLOR_BGR2GRAY), CHESSBOARD,
                        cv.CALIB_CB_FAST_CHECK | cv.CALIB_CB_ADAPTIVE_THRESH | cv.CALIB_CB_NORMALIZE_IMAGE,
                    )
                    if found:
                        cv.drawChessboardCorners(image, CHESSBOARD, points, found)
            status = "REC" if writers else "SIAP"
            for label, image, focus in zip(("KIRI", "KANAN"), preview, focus_status):
                cv.putText(image, f"{label} | {status} | {focus}", (10, 25),
                           cv.FONT_HERSHEY_SIMPLEX, .65, (0, 220, 255), 2)
            cv.imshow(WINDOW, cv.hconcat(preview))
            key = cv.waitKey(1) & 0xFF
            if key in (ord("q"), 27) or cv.getWindowProperty(WINDOW, cv.WND_PROP_VISIBLE) < 1:
                break
            if key == ord("r"):
                if writers:
                    stop_recording(writers)
                    writers = []
                    print("Rekaman selesai.")
                else:
                    if "AF ON" in focus_status:
                        print("Autofocus aktif. Periksa apakah fokus berubah selama rekaman.")
                    writers = start_recording()
            elif key in (ord("f"), ord("l")) and not writers:
                focus_status = [
                    configure_focus(camera, index, key == ord("f"))
                    for camera, index in zip(cameras, indices)
                ]
            elif key == ord("s"):
                save_photos(frames, args.calib_dir)
            elif key == ord("c"):
                check_chessboard = not check_chessboard
            elif key == ord("x") and not writers:
                cameras.reverse()
                indices.reverse()
                focus_status.reverse()
                print("Kamera untuk panel kiri dan kanan ditukar.")
    finally:
        stop_recording(writers)
        for camera in cameras:
            camera.release()
        if window_open:
            cv.destroyAllWindows()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--left-id", type=int, default=6)
    parser.add_argument("--right-id", type=int, default=4)
    parser.add_argument("--autofocus", action="store_true", help="nyalakan autofocus saat mulai")
    parser.add_argument("--left-focus", type=int, help="nilai fokus manual kamera kiri dari perangkat")
    parser.add_argument("--right-focus", type=int, help="nilai fokus manual kamera kanan dari perangkat")
    parser.add_argument("--calib-dir", type=Path, default=Path("data/calib"),
                        help="folder untuk pasangan foto saat menekan S")
    args = parser.parse_args()
    if min(args.left_id, args.right_id) < 0 or args.left_id == args.right_id:
        parser.error("Gunakan dua ID kamera berbeda dan tidak negatif.")
    try:
        run(args)
    except (OSError, ValueError, cv.error) as exc:
        parser.exit(1, f"Gagal: {exc}\n")


if __name__ == "__main__":
    main()
