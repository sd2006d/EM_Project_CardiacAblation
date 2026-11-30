import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from . import constants as C
from .geometry import AblationSettings


FACE_RULE = "harmonic"


def FACE_MEAN(sa, sb):
    if FACE_RULE == "arithmetic":
        return 0.5 * (sa + sb)
    return 2.0 * sa * sb / (sa + sb)


EXACT_SURFACE_POWER = False


def _electrode_cells(v):
    vmax = np.max(v)
    if vmax <= 0:
        return np.zeros_like(v, dtype=bool)
    return v >= vmax * (1.0 - 1e-12)


def power_density_all(v, sigma, grid):
    p_r, p_z = face_powers(v, sigma, grid)
    cell = np.zeros_like(v)
    cell[:-1, :] += 0.5 * p_r
    cell[1:, :] += 0.5 * p_r
    cell[:, :-1] += 0.5 * p_z
    cell[:, 1:] += 0.5 * p_z
    return cell / grid["volume"]


def build_grid(settings: AblationSettings = None):
    s = settings or AblationSettings()
    h = s.cell_size
    nr = int(round(s.domain_radius / h))
    nz = int(round(2.0 * s.domain_half_height / h))
    r = (np.arange(nr) + 0.5) * h
    z = -s.domain_half_height + (np.arange(nz) + 0.5) * h
    R, Z = np.meshgrid(r, z, indexing="ij")
    return {"h": h, "nr": nr, "nz": nz, "r": r, "z": z, "R": R, "Z": Z,
            "volume": 2.0 * np.pi * R * h * h}


def assemble_and_solve(grid, g_r, g_z, fixed, fixed_values):
    nr, nz = grid["nr"], grid["nz"]
    idx = np.arange(nr * nz).reshape(nr, nz)
    rows, cols, vals = [], [], []
    diag = np.zeros(nr * nz)

    def add_face(ia, ja, ib, jb, g):
        a, b = idx[ia, ja].ravel(), idx[ib, jb].ravel()
        gg = g.ravel()
        rows.extend([a, b]); cols.extend([b, a]); vals.extend([-gg, -gg])
        np.add.at(diag, a, gg); np.add.at(diag, b, gg)

    ii, jj = np.meshgrid(np.arange(nr - 1), np.arange(nz), indexing="ij")
    add_face(ii, jj, ii + 1, jj, g_r)
    ii, jj = np.meshgrid(np.arange(nr), np.arange(nz - 1), indexing="ij")
    add_face(ii, jj, ii, jj + 1, g_z)

    A = sp.coo_matrix((np.concatenate(vals),
                       (np.concatenate(rows), np.concatenate(cols))),
                      shape=(nr * nz, nr * nz)).tocsr() + sp.diags(diag)
    f = fixed.ravel()
    b = -A[:, f] @ fixed_values.ravel()[f]
    v = np.zeros(nr * nz)
    v[f] = fixed_values.ravel()[f]
    v[~f] = spla.spsolve(A[~f][:, ~f].tocsc(), b[~f])
    return v.reshape(nr, nz)


def conductivity_map(grid, settings: AblationSettings = None):
    s = settings or AblationSettings()
    return np.where(grid["Z"] < 0.0, s.sigma_myocardium, s.sigma_blood)


def electrode_mask(grid, settings: AblationSettings = None):
    s = settings or AblationSettings()
    d = np.hypot(grid["R"], grid["Z"] - s.electrode_centre_z)
    return d <= s.electrode_radius


def far_boundary_mask(grid, settings: AblationSettings = None):
    s = settings or AblationSettings()
    return np.hypot(grid["R"], grid["Z"]) >= s.domain_radius


def harmonic_mean(sigma_a, sigma_b):
    return FACE_MEAN(sigma_a, sigma_b)


def face_conductances(sigma, grid):
    h = grid["h"]
    R = grid["R"]
    r_face = 0.5 * (R[:-1, :] + R[1:, :])
    g_r = harmonic_mean(sigma[:-1, :], sigma[1:, :]) * (2.0 * np.pi * r_face * h) / h
    g_z = harmonic_mean(sigma[:, :-1], sigma[:, 1:]) * (2.0 * np.pi * R[:, :-1] * h) / h
    return g_r, g_z


def solve_potential(grid, sigma, settings: AblationSettings = None):
    s = settings or AblationSettings()
    elec = electrode_mask(grid, s)
    far = far_boundary_mask(grid, s)
    fixed = elec | far
    fixed_values = np.where(elec, s.voltage, 0.0)
    g_r, g_z = face_conductances(sigma, grid)
    return assemble_and_solve(grid, g_r, g_z, fixed, fixed_values)


def face_powers(v, sigma, grid):
    g_r, g_z = face_conductances(sigma, grid)
    p_r = g_r * (v[:-1, :] - v[1:, :]) ** 2
    p_z = g_z * (v[:, :-1] - v[:, 1:]) ** 2
    return p_r, p_z


def power_density(v, sigma, grid, settings: AblationSettings = None):
    p_r, p_z = face_powers(v, sigma, grid)
    cell = np.zeros_like(v)
    cell[:-1, :] += 0.5 * p_r
    cell[1:, :] += 0.5 * p_r
    cell[:, :-1] += 0.5 * p_z
    cell[:, 1:] += 0.5 * p_z
    out = cell / grid["volume"]
    if settings is not None:
        elec = electrode_mask(grid, settings)
    else:
        elec = _electrode_cells(v)
    out[elec] = 0.0
    return out


def total_power(v, sigma, grid, region=None):
    if EXACT_SURFACE_POWER and region is None:
        p_r, p_z = face_powers(v, sigma, grid)
        return float(np.sum(p_r) + np.sum(p_z))
    p = power_density(v, sigma, grid)
    vol = grid["volume"]
    if region is None:
        return float(np.sum(p * vol))
    return float(np.sum(p[region] * vol[region]))


def electrode_current(v, sigma, grid, settings: AblationSettings = None):
    s = settings or AblationSettings()
    if s.voltage == 0:
        return 0.0
    return total_power(v, sigma, grid) / s.voltage


def impedance(v, sigma, grid, settings: AblationSettings = None):
    s = settings or AblationSettings()
    return s.voltage / electrode_current(v, sigma, grid, s)


def power_fraction_myocardium(v, sigma, grid):
    p = power_density(v, sigma, grid)
    vol = grid["volume"]
    myo = grid["Z"] < 0.0
    return float(np.sum(p[myo] * vol[myo]) / np.sum(p * vol))


def lesion_volume(v, sigma, grid, settings: AblationSettings = None):
    s = settings or AblationSettings()
    p = power_density(v, sigma, grid, s)
    hot = (p > s.lesion_threshold) & (grid["Z"] < 0.0) & (~electrode_mask(grid, s))
    return float(np.sum(grid["volume"][hot]))


def analytic_resistance(settings: AblationSettings = None, straddling=True):
    s = settings or AblationSettings()
    a, r_out = s.electrode_radius, s.domain_radius
    if straddling:
        return (1.0 / a - 1.0 / r_out) / (2.0 * np.pi * (s.sigma_myocardium + s.sigma_blood))
    return (1.0 / a - 1.0 / r_out) / (4.0 * np.pi * s.sigma_blood)


def solve(settings: AblationSettings = None):
    s = settings or AblationSettings()
    grid = build_grid(s)
    sigma = conductivity_map(grid, s)
    v = solve_potential(grid, sigma, s)
    current = electrode_current(v, sigma, grid, s)
    return {"grid": grid, "sigma": sigma, "v": v,
            "impedance": impedance(v, sigma, grid, s),
            "current": current,
            "power": total_power(v, sigma, grid),
            "fraction_myocardium": power_fraction_myocardium(v, sigma, grid),
            "lesion_volume": lesion_volume(v, sigma, grid, s)}
