import numpy as np

from . import constants as C
from .geometry import CoilPair
from .magnetostatics import loop_segments, biot_savart


def wire_resistance(length, area, sigma=C.SIGMA_COPPER):
    return length / (sigma * area)


def coil_resistance(coil: CoilPair = None, sigma=C.SIGMA_COPPER):
    if coil is None:
        coil = CoilPair()
    return wire_resistance(coil.wire_length, coil.wire_area, sigma)


def coil_dissipation(coil: CoilPair = None, sigma=C.SIGMA_COPPER):
    if coil is None:
        coil = CoilPair()
    return coil.current ** 2 * coil_resistance(coil, sigma)


def current_density(coil: CoilPair = None):
    if coil is None:
        coil = CoilPair()
    return coil.current / coil.wire_area


def force_between_coils(coil: CoilPair = None, n_seg=720):
    if coil is None:
        coil = CoilPair()
    za, zb = coil.centres
    mid1, vec1 = loop_segments(coil.radius, za, n_seg)
    mid2, vec2 = loop_segments(coil.radius, zb, n_seg)
    B1 = biot_savart(mid2, mid1, vec1, coil.ampere_turns)
    F = coil.ampere_turns * np.sum(np.cross(vec2, B1), axis=0)
    return float(-F[2])


def force_per_length_parallel_wires(current_1, current_2, separation):
    return C.MU0 * current_1 * current_2 / (2.0 * np.pi * separation)


def convective_area(coil: CoilPair = None):
    if coil is None:
        coil = CoilPair()
    side = np.sqrt(coil.turns * coil.wire_area)
    return 2.0 * np.pi * coil.radius * 4.0 * side


def temperature_rise(coil: CoilPair = None, h=C.H_FREE_CONVECTION):
    if coil is None:
        coil = CoilPair()
    return coil_dissipation(coil) / (h * convective_area(coil))
