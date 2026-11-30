import numpy as np

from . import constants as C
from .geometry import TipMagnet, Catheter
from .magnetostatics import loop_segments
from scipy.optimize import brentq


def _field_on(seg_mid, b_field):
    if callable(b_field):
        return np.asarray(b_field(seg_mid), dtype=float)
    return np.broadcast_to(np.asarray(b_field, dtype=float), seg_mid.shape)


def moment_vector(magnet: TipMagnet = None, direction=(0.0, 0.0, 1.0)):
    if magnet is None:
        magnet = TipMagnet()
    d = np.asarray(direction, dtype=float)
    d = d / np.linalg.norm(d)
    return magnet.moment_magnitude * d


def equivalent_loop(magnet: TipMagnet = None, tilt=0.0, n_seg=180):
    if magnet is None:
        magnet = TipMagnet()
    current = magnet.magnetisation * magnet.length
    mid, vec = loop_segments(magnet.radius, 0.0, n_seg)
    c, s = np.cos(tilt), np.sin(tilt)
    rot = np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])
    return mid @ rot.T, vec @ rot.T, current


def force_on_loop(seg_mid, seg_vec, current, b_field):
    B = _field_on(seg_mid, b_field)
    return current * np.sum(np.cross(seg_vec, B), axis=0)


def torque_on_loop(seg_mid, seg_vec, current, b_field, origin=(0.0, 0.0, 0.0)):
    B = _field_on(seg_mid, b_field)
    dF = current * np.cross(seg_vec, B)
    r = seg_mid - np.asarray(origin, dtype=float)
    return np.sum(np.cross(r, dF), axis=0)


def equilibrium_tilt(commanded, b_magnitude, catheter: Catheter = None):
    if catheter is None:
        catheter = Catheter()
    m = catheter.magnet.moment_magnitude
    k = catheter.shaft_stiffness

    def residual(theta):
        return k * theta - m * b_magnitude * np.sin(commanded - theta)

    if commanded <= 0:
        return 0.0
    return float(brentq(residual, 0.0, commanded, xtol=1e-12))


def angle_error(commanded, b_magnitude, catheter: Catheter = None):
    return commanded - equilibrium_tilt(commanded, b_magnitude, catheter)
