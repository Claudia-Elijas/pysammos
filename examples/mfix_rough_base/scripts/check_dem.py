"""DEM-level checks on the MFiX output (independent of Pysammos).

Usage: python -I check_dem.py RUNDIR theta_deg
- the base never moves;
- the force chain output holds every contact once and, summed per particle, equals
  MFiX's own total collision force on each flowing particle (sign convention: FORCE_CHAIN_FC
  is the force on particle ID1);
- time series of the mean velocity and of the base force vs the weight of the flowing particles.
"""
import sys, glob, math, numpy as np, pyvista as pv
run, theta = sys.argv[1], float(sys.argv[2])
g = 9.81 * np.array([math.sin(math.radians(theta)), -math.cos(math.radians(theta)), 0.0])
files = sorted(glob.glob(f"{run}/DES_*.vtp"))
fcfiles = {f[-8:-4]: f for f in glob.glob(f"{run}/FC_*.vtp")}
p0 = pv.read(files[1]); o0 = np.argsort(p0["Particle_ID"]); X0 = p0.points[o0]
fixed0 = p0["User_Defined_Var_1"][o0] != 0
print(f"{run}: {fixed0.sum()} base, {(~fixed0).sum()} flowing particles, {len(files)} frames")
max_disp = 0; worst_fc = 0; dup = 0
for f in files[1:]:
    t = f[-8:-4]
    p = pv.read(f); o = np.argsort(p["Particle_ID"])
    ids = p["Particle_ID"][o].astype(np.int64); X = p.points[o]; V = p["Velocity"][o]
    fixed = p["User_Defined_Var_1"][o] != 0
    assert np.array_equal(fixed, fixed0)
    max_disp = max(max_disp, np.abs(X[fixed] - X0[fixed]).max(), np.abs(V[fixed]).max())
    c = pv.read(fcfiles[t])
    i1 = c["FORCE_CHAIN_GLOBAL_ID1"].astype(np.int64); i2 = c["FORCE_CHAIN_GLOBAL_ID2"].astype(np.int64)
    F = c["FORCE_CHAIN_FC"].astype(np.float64)
    key = np.minimum(i1, i2) * 10**7 + np.maximum(i1, i2); dup += len(key) - len(np.unique(key))
    a = np.searchsorted(ids, i1); b = np.searchsorted(ids, i2)
    Fsum = np.zeros((len(ids), 3)); np.add.at(Fsum, a, F); np.add.at(Fsum, b, -F)
    Fc = p["Collision_force"][o].astype(np.float64)
    m = p["Mass"][o].astype(np.float64)
    scale = np.abs(m[~fixed, None] * 9.81).max()
    worst_fc = max(worst_fc, np.abs(Fsum[~fixed] - Fc[~fixed]).max() / scale)
    # force of the flowing particles on the base = - sum of the forces of the base on them
    on_base = np.zeros(3)
    on_base -= F[fixed[a] & ~fixed[b]].sum(0) * 0  # placeholder kept explicit below
    fb = np.zeros(3)
    fb += (-F)[~fixed[a] & fixed[b]].sum(0)          # base (ID2) on flowing (ID1): F is on ID1 -> on base is -F
    fb += F[fixed[a] & ~fixed[b]].sum(0)             # base is ID1: force on ID1 (base) is F
    M = m[~fixed].sum()
    if int(t) % 10 == 0:
        print(f"  t={int(t)*0.02:4.2f}s  <u>={V[~fixed,0].mean():.4f} m/s  "
              f"base force / (M g) = ({fb[0]/(M*g[0]):.3f}, {fb[1]/(M*g[1]):.3f})")
print(f"max base displacement or velocity: {max_disp:.3e}")
print(f"duplicate contacts: {dup}")
print(f"max |sum of force chain forces - MFiX collision force| / max weight: {worst_fc:.3e}")
