import numpy as np

from . import constants as C
from .geometry import CoilPair


def loop_segments(radius, centre_z=0.0, n_seg=400):
    phi = np.linspace(0.0, 2.0 * np.pi, n_seg + 1)
    x = radius * np.cos(phi)
    y = radius * np.sin(phi)
    z = np.full_like(phi, centre_z)
    nodes = np.stack([x, y, z], axis=1)
    seg_vec = nodes[1:] - nodes[:-1]
    seg_mid = 0.5 * (nodes[1:] + nodes[:-1])
    return seg_mid, seg_vec


def biot_savart(points, seg_mid, seg_vec, current):
    points = np.atleast_2d(np.asarray(points, dtype=float))
    R = points[:, None, :] - seg_mid[None, :, :]
    dist = np.linalg.norm(R, axis=2)
    dist = np.where(dist < 1e-12, np.inf, dist)
    cross = np.cross(seg_vec[None, :, :], R)
    return (C.MU0 * current / (4.0 * np.pi)) * np.sum(
        cross / dist[:, :, None] ** 3, axis=1)


def coil_pair_field(points, coil: CoilPair = None, n_seg=400):
    if coil is None:
        coil = CoilPair()
    total = np.zeros((np.atleast_2d(points).shape[0], 3))
    for zc in coil.centres:
        mid, vec = loop_segments(coil.radius, zc, n_seg)
        total += biot_savart(points, mid, vec, coil.ampere_turns)
    return total


def on_axis_loop_bz(z, radius, current, turns=1):
    z = np.asarray(z, dtype=float)
    return C.MU0 * turns * current * radius**2 / (2.0 * (radius**2 + z**2) ** 1.5)


def on_axis_pair_bz(z, coil: CoilPair = None):
    if coil is None:
        coil = CoilPair()
    za, zb = coil.centres
    z = np.asarray(z, dtype=float)
    return (on_axis_loop_bz(z - za, coil.radius, coil.current, coil.turns)
            + on_axis_loop_bz(z - zb, coil.radius, coil.current, coil.turns))


def uniformity(field_magnitudes, reference=None):
    b = np.asarray(field_magnitudes, dtype=float)
    if reference is None:
        reference = b.mean()
    return float((b.max() - b.min()) / reference)


def working_volume_points(half_width=0.050, n=7):
    s = np.linspace(-half_width, half_width, n)
    X, Y, Z = np.meshgrid(s, s, s, indexing="ij")
    return np.stack([X.ravel(), Y.ravel(), Z.ravel()], axis=1)
