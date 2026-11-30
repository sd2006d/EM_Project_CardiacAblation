import _bootstrap
from _bootstrap import FIGDIR

import numpy as np
import matplotlib.pyplot as plt

from emlab import constants as C
from emlab import conduction as cd
from emlab import magnetostatics as ms
from emlab import steering as st
from emlab import thermal as th
from emlab import plotting as P
from emlab.geometry import AblationSettings, Catheter, CoilPair, TipMagnet, seating_depth

B_BASE = 0.0796


def line(title):
    print("\n" + "=" * 74 + f"\n {title}\n" + "=" * 74)


line("A  Is a static (dc) conduction model OK at 500 kHz?")
GABRIEL = {
    "blood": dict(ef=4, d=[56, 5200, 0, 0], tau=[8.377e-12, 132.63e-9, 159.16e-6, 15.915e-3],
                  a=[0.1, 0.1, 0.2, 0.0], sig=0.7),
    "heart": dict(ef=4, d=[50, 1200, 4.5e5, 2.5e7], tau=[7.958e-12, 159.16e-9, 72.343e-6, 4.547e-3],
                  a=[0.1, 0.05, 0.22, 0.0], sig=0.05),
}


def cole_cole(tissue, f):
    p = GABRIEL[tissue]
    w = 2 * np.pi * f
    eps = p["ef"] + sum(d / (1 + (1j * w * t) ** (1 - a)) for d, t, a in zip(p["d"], p["tau"], p["a"]))
    eps = eps + p["sig"] / (1j * w * C.EPS0)
    eps_r = eps.real
    sigma = -eps.imag * w * C.EPS0
    return eps_r, sigma


f = 500e3
w = 2 * np.pi * f
print(f" f = {f/1e3:.0f} kHz,  omega*eps0 = {w*C.EPS0:.3e} S/m per unit eps_r")
for t in ("heart", "blood"):
    er, sg = cole_cole(t, f)
    print(f"  {t:6s}: eps_r = {er:7.0f}   sigma = {sg:.3f} S/m   omega*eps = {w*C.EPS0*er:.4f} S/m"
          f"   sigma/(omega eps) = {sg/(w*C.EPS0*er):5.1f}")
print("  The kit uses sigma_myo = 0.54, sigma_blood = 0.70 S/m (nominal values).")
lam = 3e8 / f / np.sqrt(cole_cole("heart", f)[0])
er_h, sg_h = cole_cole("heart", f)
delta = 1 / np.sqrt(np.pi * f * C.MU0 * sg_h)
print(f"  skin depth in heart at 500 kHz ~ {delta*100:.0f} cm  >> 4 cm domain -> no inductive effects")

line("B  M2: what it takes to fix the steering undershoot")
cat = Catheter()
m = cat.magnet.moment_magnitude
k = cat.shaft_stiffness
print(f"  baseline: m = {m*1e3:.2f} mA.m^2, k = {k*1e3:.2f} mN.m/rad, m|B| = {m*B_BASE*1e3:.2f} mN.m")
print("  target: at a 60 deg command, reach theta_target.  Required m|B| = k*theta / sin(cmd - theta)")
print("  theta_target  error   m|B| needed   -> B alone   -> magnet volume x   -> stiffness / ")
for tgt in (45.0, 50.0, 55.0):
    cmd, th_ = np.radians(60.0), np.radians(tgt)
    mB = k * th_ / np.sin(cmd - th_)
    print(f"     {tgt:4.0f} deg    {60-tgt:3.0f} deg   {mB*1e3:6.2f} mN.m    {mB/m*1e3:6.0f} mT"
          f"        {mB/(m*B_BASE):5.1f}x            {mB/(m*B_BASE):5.1f}x")
print("  only the ratio m|B|/k matters.  Any split giving 4x the baseline ratio,")
print("  e.g. magnet 8 mm long (2x m) with shaft k halved, at the baseline field:")
c2 = Catheter(magnet=TipMagnet(length=8e-3), shaft_stiffness=0.5e-3)
for cmd_deg in (30, 60, 75):
    r = np.degrees(st.equilibrium_tilt(np.radians(cmd_deg), B_BASE, c2))
    print(f"     {cmd_deg} deg command -> {r:.1f} deg  (baseline catheter: "
          f"{np.degrees(st.equilibrium_tilt(np.radians(cmd_deg), B_BASE, cat)):.1f})")

line("C  M3: wire-gauge trade study and cooling requirement")
coil = CoilPair()
print("  (same N = 155 turns, I = 200 A, field unchanged at 79.6 mT)")
print("  wire area   R/coil     P/coil    J (A/mm^2)   dT free conv.  h for dT=40 K")
for area_mm2 in (40, 80, 162, 250, 400):
    c = CoilPair(wire_area=area_mm2 * 1e-6)
    P_ = th.coil_dissipation(c)
    A = th.convective_area(c)
    print(f"   {area_mm2:4d} mm^2   {th.coil_resistance(c)*1e3:6.1f} mohm  {P_/1e3:6.2f} kW"
          f"    {th.current_density(c)/1e6:5.2f}       {th.temperature_rise(c):6.0f} K"
          f"        {P_/(40*A):6.0f} W/m^2K")
A0 = th.convective_area(coil)
print(f"  baseline convective area = {A0:.3f} m^2, P = {th.coil_dissipation(coil):.0f} W")
for h in (4, 10, 25, 100, 500):
    print(f"   h = {h:4d} W/m^2K  -> dT = {th.coil_dissipation(coil)/(h*A0):6.1f} K")
Ptot = 2 * th.coil_dissipation(coil)
flow = Ptot / (4186 * 10)
print(f"  water cooling: both coils {Ptot/1e3:.2f} kW, 10 K water rise -> {flow*60:.1f} L/min")
print(f"  mounting load: {th.force_between_coils(coil):.0f} N attraction (~{th.force_between_coils(coil)/9.81:.0f} kgf)")
F_541 = th.force_per_length_parallel_wires(coil.ampere_turns, coil.ampere_turns, coil.separation) \
    * 2 * np.pi * coil.radius
print(f"  Eq.(5.41) long-wire estimate of the coil force: {F_541:.0f} N "
      f"(overestimates: the loops are as far apart as their radius)")

line("D  M4: face mean, surface power, and the lesion error bar")
hemi = AblationSettings(depth=2e-3, cells_per_tip_radius=12)
closed = cd.analytic_resistance(hemi)


def interface_checks(s):
    g = cd.build_grid(s)
    sig = cd.conductivity_map(g, s)
    v = cd.solve_potential(g, sig, s)
    j = int(np.argmin(np.abs(g["z"])))
    far = g["r"] > 3 * s.electrode_radius
    Et_a = np.gradient(v[:, j], g["r"])[far]
    Et_b = np.gradient(v[:, j - 1], g["r"])[far]
    tang = np.max(np.abs(Et_a / Et_b - 1))
    out = cd.solve(s)
    return out, tang


print("  At hemisphere contact the field lines lie IN the interface plane, so no")
print("  current crosses it and the face rule cannot matter.  Off-centre it does:")
for depth, smyo in ((2e-3, 0.54), (1e-3, 0.54), (3e-3, 0.54), (1e-3, 0.054)):
    res = {}
    for rule in ("harmonic", "arithmetic"):
        cd.FACE_RULE = rule
        s_ = AblationSettings(depth=depth, cells_per_tip_radius=12, sigma_myocardium=smyo)
        o = cd.solve(s_)
        res[rule] = (o["impedance"], o["fraction_myocardium"] * 100, o["lesion_volume"] * 1e9)
    hz, hf, hl = res["harmonic"]; az, af, al = res["arithmetic"]
    print(f"   depth {depth*1e3:.0f} mm, sigma_myo {smyo:5.3f}: harmonic Z={hz:6.2f}  myo={hf:5.2f}%  lesion={hl:6.1f}"
          f"  | arithmetic Z={az:6.2f}  myo={af:5.2f}%  lesion={al:6.1f}"
          f"  | dZ={(az/hz-1)*100:+.2f}%  dLesion={(al/hl-1)*100:+.1f}%")
cd.FACE_RULE = "harmonic"

print("\n  Surface power: recipe (electrode cells blanked) vs exact face sum")
rows = []
for n in (6, 12, 24):
    s = AblationSettings(depth=2e-3, cells_per_tip_radius=n)
    cd.EXACT_SURFACE_POWER = False
    z_recipe = cd.solve(s)["impedance"]
    cd.EXACT_SURFACE_POWER = True
    z_exact = cd.solve(s)["impedance"]
    cd.EXACT_SURFACE_POWER = False
    rows.append((n, z_recipe, z_exact))
    print(f"   {n:2d} cells/radius: recipe Z = {z_recipe:6.2f} ({(z_recipe/closed-1)*100:5.2f} %)"
          f"   exact Z = {z_exact:6.2f} ({(z_exact/closed-1)*100:5.2f} %)")
e12, e24 = rows[1][1] / closed - 1, rows[2][1] / closed - 1
print(f"   first-order Richardson from 12 & 24: Z_inf = {2*rows[2][1]-rows[1][1]:.2f} ohm "
      f"vs closed {closed:.2f} ohm ({((2*rows[2][1]-rows[1][1])/closed-1)*100:+.2f} %)")
print(f"   order of convergence p = log2(e12/e24) = {np.log2(e12/e24):.2f}")

print("\n  Lesion-volume refinement (the number Milestone 5 depends on)")
les_tab = {}
for depth in (0.27e-3, 1.32e-3, 1.65e-3):
    vals = []
    for n in (6, 12, 24):
        vals.append(cd.solve(AblationSettings(depth=depth, cells_per_tip_radius=n))["lesion_volume"] * 1e9)
    extrap = 2 * vals[2] - vals[1]
    les_tab[depth] = vals
    print(f"   depth {depth*1e3:4.2f} mm: lesion 6/12/24 cells = {vals[0]:6.1f} / {vals[1]:6.1f} / {vals[2]:6.1f} mm^3"
          f"   extrapolated {extrap:6.1f}   12-cell error {(vals[1]/extrap-1)*100:+5.1f} %")

line("E  M5: how much field does the steepest command need?")
CMD = np.radians(75.0)
fields = np.array([0.040, 0.060, 0.080, 0.100, 0.120, 0.140, 0.160, 0.200, 0.240])
worst = []
for B in fields:
    reached = st.equilibrium_tilt(CMD, B, cat)
    depth = float(seating_depth(CMD - reached))
    out = cd.solve(AblationSettings(depth=depth, cells_per_tip_radius=12))
    worst.append((B, np.degrees(CMD - reached), depth, out["lesion_volume"] * 1e9, out["impedance"]))
best = cd.solve(AblationSettings(depth=float(seating_depth(0.0)), cells_per_tip_radius=12))["lesion_volume"] * 1e9
print(f"  perfect aim (error 0) seats at {seating_depth(0.0)*1e3:.2f} mm -> lesion {best:.1f} mm^3")
print("   B (mT)  err(deg)  depth(mm)  lesion(mm^3)   Z(ohm)    I (A)   P/coil (kW)   F (N)")
cost = []
for B, err, depth, les, Z in worst:
    c = CoilPair(current=CoilPair().current * B / B_BASE)
    Pc, Fc = th.coil_dissipation(c), th.force_between_coils(c, 240)
    cost.append((Pc, Fc))
    print(f"   {B*1e3:5.0f}    {err:5.1f}     {depth*1e3:5.2f}      {les:6.1f}       {Z:5.1f}   {c.current:6.1f}"
          f"     {Pc/1e3:6.2f}     {Fc:6.0f}")
worst = np.array(worst)
cost = np.array(cost)

rel = max(abs(v[1] / (2 * v[2] - v[1]) - 1) for v in les_tab.values())
print(f"\n  lesion error bar carried from D: +/- {rel*100:.1f} % (largest 12-cell vs extrapolated gap)")
TARGET = 330.0
need = TARGET / (1 - rel)
Bq = np.linspace(fields[0], fields[-1], 2001)
lq = np.interp(Bq, worst[:, 0], worst[:, 3])
B_need_nom = Bq[np.argmax(lq >= TARGET)]
B_need_safe = Bq[np.argmax(lq >= need)] if np.any(lq >= need) else np.nan
print(f"  chosen minimum lesion = {TARGET:.0f} mm^3 at a 75 deg command")
print(f"  field needed (nominal)                 : {B_need_nom*1e3:.0f} mT")
print(f"  field needed (lesion - error bar >= min): {B_need_safe*1e3:.0f} mT")
for label, B in (("nominal", B_need_nom), ("with margin", B_need_safe)):
    c = CoilPair(current=CoilPair().current * B / B_BASE)
    print(f"   {label:11s}: I = {c.current:.0f} A/turn, P = {th.coil_dissipation(c)/1e3:.2f} kW/coil"
          f" ({2*th.coil_dissipation(c)/1e3:.2f} kW total), F = {th.force_between_coils(c, 240):.0f} N,"
          f" J = {th.current_density(c)/1e6:.2f} A/mm^2, dT(free conv) = {th.temperature_rise(c):.0f} K")

fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
ax[0].fill_between(worst[:, 0] * 1e3, worst[:, 3] * (1 - rel), worst[:, 3] * (1 + rel),
                   color=P.BLUE, alpha=0.18, lw=0, label=f"$\\pm${rel*100:.1f} % grid error bar")
ax[0].plot(worst[:, 0] * 1e3, worst[:, 3], "o-", color=P.BLUE, lw=2.1, label="lesion at 75$^\\circ$ command")
ax[0].axhline(TARGET, color=P.ORANGE, ls="--", lw=1.4, label=f"chosen minimum {TARGET:.0f} mm$^3$")
ax[0].axvline(B_need_safe * 1e3, color=P.MUTED, ls=":", lw=1.4)
ax[0].text(B_need_safe * 1e3 + 3, worst[-1, 3] * (1 + rel) - 4, f"{B_need_safe*1e3:.0f} mT", color=P.MUTED, fontsize=9)
P.style(ax[0], "centre field  (mT)", "worst-case lesion  (mm$^3$)", "(a)  field needed at the steepest command")
ax[0].legend(frameon=False, fontsize=8.5, loc="lower right")
ax[1].plot(worst[:, 0] * 1e3, 2 * cost[:, 0] / 1e3, "o-", color=P.ORANGE, lw=2.1, label="dissipation, both coils (kW)")
ax2 = ax[1].twinx()
ax2.plot(worst[:, 0] * 1e3, cost[:, 1] / 1e3, "s-", color=P.GREEN, lw=2.1, label="coil attraction (kN)")
ax2.set_ylabel("coil attraction  (kN)")
ax2.set_ylim(0, cost[:, 1].max() / 1e3 * 1.9)
ax[1].set_ylim(0, 2 * cost[:, 0].max() / 1e3 * 1.05)
ax[1].axvline(B_need_safe * 1e3, color=P.MUTED, ls=":", lw=1.4)
P.style(ax[1], "centre field  (mT)", "dissipation, both coils  (kW)", "(b)  and what that field costs ($\\propto B^2$)")
h1, l1 = ax[1].get_legend_handles_labels(); h2, l2 = ax2.get_legend_handles_labels()
ax[1].legend(h1 + h2, l1 + l2, frameon=False, fontsize=8.5, loc="upper left")
P.save(fig, FIGDIR / "extra_recommendation.png")

c2 = Catheter(magnet=TipMagnet(length=8e-3), shaft_stiffness=0.5e-3)
r2 = st.equilibrium_tilt(CMD, B_BASE, c2)
d2 = float(seating_depth(CMD - r2))
l2 = cd.solve(AblationSettings(depth=d2, cells_per_tip_radius=12))["lesion_volume"] * 1e9
print(f"  alternative: baseline coils (79.6 mT) + 8 mm magnet + k/2 -> 75 deg error "
      f"{np.degrees(CMD-r2):.1f} deg, depth {d2*1e3:.2f} mm, lesion {l2:.1f} mm^3"
      f" (lower edge {l2*(1-rel):.1f})")

line("F  Bonus: coil inductance and slew voltage (Chapter 6)")
side = np.sqrt(coil.turns * coil.wire_area)
gmd = 0.447 * side
L_self = C.MU0 * coil.turns ** 2 * coil.radius * (np.log(8 * coil.radius / gmd) - 2.0)
n = 720
m1, v1 = ms.loop_segments(coil.radius, coil.centres[0], n)
m2, v2 = ms.loop_segments(coil.radius, coil.centres[1], n)
Rm = np.linalg.norm(m1[:, None, :] - m2[None, :, :], axis=2)
M_1turn = C.MU0 / (4 * np.pi) * np.sum((v1 @ v2.T) / Rm)
M = coil.turns ** 2 * M_1turn
L_series = 2 * L_self + 2 * M
t_slew = 0.100
V_L = L_series * coil.current / t_slew
V_R = 2 * th.coil_resistance(coil) * coil.current
print(f"  bundle side {side*1e3:.0f} mm; self inductance per coil L = {L_self*1e3:.1f} mH")
print(f"  mutual inductance (Neumann, {n} segments) M = {M*1e3:.1f} mH")
print(f"  both coils in series: L = 2L + 2M = {L_series*1e3:.1f} mH")
print(f"  ramp 0 -> {coil.current:.0f} A in {t_slew*1e3:.0f} ms: L dI/dt = {V_L:.0f} V, plus IR = {V_R:.1f} V"
      f"  -> supply ~ {V_L+V_R:.0f} V, peak power ~ {(V_L+V_R)*coil.current/1e3:.0f} kVA")
print(f"  stored energy at full field: {0.5*L_series*coil.current**2/1e3:.1f} kJ")
