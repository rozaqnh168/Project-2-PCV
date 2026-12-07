"""Kendala geometri untuk rekonstruksi dari pasangan frame yang sudah diselaraskan."""

import json

import cv2 as cv
import numpy as np


BOX_POINTS = ("origin", "length", "width", "height")


def scene_vertical(path, projection):
    """Cari arah vertikal 3D dari garis benda tegak di gambar kiri."""
    with path.open(encoding="utf-8") as stream:
        lines = np.asarray(json.load(stream), dtype=np.float64)
    if lines.ndim != 2 or lines.shape[1] != 4 or len(lines) < 3 or not np.isfinite(lines).all():
        raise ValueError("Sediakan setidaknya tiga garis vertikal [x1, y1, x2, y2].")
    pixels = np.column_stack([lines.reshape(-1, 2), np.ones(2 * len(lines))])
    rays = pixels @ np.linalg.inv(projection[:, :3]).T
    planes = np.cross(rays[::2], rays[1::2])
    norms = np.linalg.norm(planes, axis=1)
    if np.any(norms < 1e-8):
        raise ValueError("Ujung garis vertikal harus berbeda.")
    _, singular, axes = np.linalg.svd(planes / norms[:, None], full_matrices=False)
    if singular[-2] < 1e-3 or singular[-1] > 0.2 * singular[-2]:
        raise ValueError("Garis vertikal tersebar kurang baik atau arahnya tidak konsisten.")
    up = axes[-1]
    return up if up[1] < 0 else -up


def box_residual(parameters, projections, pixels, handedness):
    # Satu ukuran fisik untuk semua acuan, dengan posisi dan orientasi masing-masing.
    local = np.vstack([np.zeros(3), np.diag(parameters[:3] * [1, 1, handedness])])
    poses = parameters[3:].reshape(-1, 6)
    model = []
    for pose, observed in zip(poses, pixels):
        rotation = cv.Rodrigues(pose[:3])[0]
        xyz = local @ rotation.T + pose[3:]
        homogeneous = np.column_stack([xyz, np.ones(4)])
        uvw = homogeneous @ projections.transpose(0, 2, 1)
        projected = uvw[:, :, :2] / uvw[:, :, 2, None]
        model.append((projected.transpose(1, 0, 2) - observed).ravel())
    return np.concatenate(model)


def fit_box(projections, pixels, xyz):
    """Fit tiga rusuk saling tegak lurus dengan galat reproyeksi stereo."""
    vectors = xyz[:, 1:] - xyz[:, :1]
    lengths = np.linalg.norm(vectors, axis=2)
    if np.any(lengths < 1e-6):
        raise ValueError("Ada dua titik sudut kardus yang berimpit.")
    poses = []
    hands = []
    for edges, dims, origin in zip(vectors, lengths, xyz[:, 0]):
        u, _, vt = np.linalg.svd((edges / dims[:, None]).T)
        rotation = u @ vt
        hand = np.sign(np.linalg.det(rotation))
        rotation[:, 2] *= hand
        poses.append(np.r_[cv.Rodrigues(rotation)[0].ravel(), origin])
        hands.append(hand)
    if len(set(hands)) != 1:
        raise ValueError("Urutan rusuk kardus tidak konsisten antarframe acuan.")
    parameters = np.r_[np.median(lengths, axis=0), np.ravel(poses)]
    step = 1e-5

    def residual(p):
        return box_residual(p, projections, pixels, hands[0])

    # Penalti Huber dengan ambang 1 px membatasi pengaruh titik yang meleset.
    def loss(e):
        a = np.abs(e)
        return np.sum(np.where(a <= 1, 0.5 * a**2, a - 0.5))

    for _ in range(30):
        errors = residual(parameters)
        jacobian = np.column_stack([
            (residual(parameters + delta) - errors) / step
            for delta in np.eye(len(parameters)) * step
        ])
        weights = 1 / np.sqrt(np.maximum(1, np.abs(errors)))
        delta = np.linalg.lstsq(jacobian * weights[:, None], -errors * weights, rcond=None)[0]
        for backtrack in range(9):
            trial = parameters + delta * 0.5**backtrack
            if np.all(trial[:3] > 0) and loss(residual(trial)) < loss(errors) - 1e-10:
                parameters = trial
                break
        else:
            break
    rms = float(np.sqrt(np.mean(residual(parameters)**2)))
    return parameters[:3], rms
