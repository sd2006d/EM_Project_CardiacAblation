# Magnetically Steered Cardiac Ablation — ECGR 3120 Course Project

**Team:** Sajan Poudel, John Christie, Shashank Dodamani
**Course:** ECGR 3120 Electromagnetic Fields and Waves, Fall 2026, UNC Charlotte

A Python model of a remote magnetic-navigation ablation catheter, from the coil current to the lesion in the heart wall:

```
coil current → field in the chest → torque on the tip magnet → seating depth → current in tissue → lesion
```

## Run it

Python 3.9 or newer.

```bash
pip install -r requirements.txt

python check.py                          # 29 of 29 checks pass
pytest -q                                # same tests, pytest output

python scripts/m1_navigation_field.py    # Milestone 1 — coil field, uniformity
python scripts/m2_steering.py            # Milestone 2 — force, torque, tip angle
python scripts/m3_coil_budget.py         # Milestone 3 — heat and coil force
python scripts/m4_tissue.py              # Milestone 4 — tissue solve (~15 s)
python scripts/m5_system.py              # Milestone 5 — whole chain (~10 s)
python scripts/extra_studies.py          # report extras + design recommendation (~30 s)
```

Each script prints the numbers used in the report and saves a figure to `figures/`.

## What we wrote

| File | What's in it |
|---|---|
| `emlab/magnetostatics.py` | Vectorised Biot–Savart, Helmholtz pair field, closed-form checks, uniformity |
| `emlab/steering.py` | Tip magnet as an equivalent current loop, force/torque integrals, torque balance |
| `emlab/thermal.py` | Coil resistance, I²R heat (per-turn current), coil-to-coil force, temperature rise |
| `emlab/conduction.py` | Axisymmetric finite-volume solve of ∇·(σ∇V)=0, power density, impedance, lesion |
| `scripts/extra_studies.py` | σ vs ωε at 500 kHz, steering fix, wire-gauge study, refinement error bar, field sweep, coil inductance |

`emlab/constants.py`, `geometry.py`, `plotting.py`, `warmup.py`, `tests/`, `check.py` and the five milestone scripts are from the starter kit.

Two switches in `emlab/conduction.py` are used for the comparisons in the report:

- `FACE_RULE = "harmonic"` (default) or `"arithmetic"`: face-conductivity rule.
- `EXACT_SURFACE_POWER = False` (default, kit recipe) or `True`: count the full power in faces that touch the electrode. This halves the staircase error.

## Results

| Quantity | Value |
|---|---|
| Helmholtz centre field | 79.64 mT (0.001 % from closed form) |
| On-axis uniformity, ±50 mm | 0.047 % |
| Tip moment / m·B | 13.0 mA·m² / 1.03 mN·m |
| 60° command reaches | 29.9° at baseline field |
| Dissipation / attraction per coil | 1.45 kW / 690 N |
| Staircase error at 12 cells per tip radius | 7.66 % (first order, p = 1.06) |
| Power into myocardium at hemisphere contact | 43.5 % (= σ ratio) |
| Lesion at 40 mT, 15° → 75° | 369 → 257 mm³ |
| Recommended field (lesion ≥ 330 mm³ at 75°, with ±5.6 % error bar) | 186 mT → 7.9 kW/coil, 3.75 kN |
