"""Verify Pysammos coarse-graining up to a rough base on the MFiX chute cases.

Usage: python verify_cg.py config.ini dim theta_deg [h_over_c]

On a fine periodic grid (spacing c/h_over_c), for every time step of the config:
  exact identities (must hold to round-off / quadrature error):
    I1  int rho dV          = K * sum m           (flowing particles only; base carries no mass)
    I2  int rho u dV        = K * sum m v
    I3  int t dV            = K * (force of the flowing particles on the base), from the MFiX force chain file
    I4  b + t + div(sigma_c) = 0 pointwise (fourth-order finite differences), with b = sum_i F_i W(r - r_i)
        and F_i the total contact force on flowing particle i, summed from the force chain file
    I5  layer form of I4: <sigma_c,ay>(y) = int_y^top (<b_a> + <t_a>) dy'   (< > = average over x (and z))
  steady-flow physics (time average over the steps):
    P1  sigma_ay(y) + P_ay(y) = int_y^top (<t_a> - <rho> g_a) dy',  P_ab = sum m v_a v_b W (convective + kinetic)
    P2  int t dV = K * M g  (the base carries the weight of the flow)
    P3  shear to normal stress ratio in the bulk vs tan(theta)
K = 1 in 3D; in 2D (all particles in the plane z = 0, 3D Lucy kernel on the plane) K = int W dA = 1.3125 / c.
"""
import sys, math, numpy as np, pyvista as pv
from pysammos.utils.config_loader import load_config
from pysammos.coarse_graining import CoarseGraining
from pysammos.macroscopic_fields.gridded import dispatcher as fd

cfg_path, dim, theta = sys.argv[1], sys.argv[2], float(sys.argv[3])
hc = float(sys.argv[4]) if len(sys.argv) > 4 else 10.0
cfg = load_config(cfg_path)
g = 9.81 * np.array([math.sin(math.radians(theta)), -math.cos(math.radians(theta)), 0.0])

CG = CoarseGraining(**cfg)
_, d, rho, m, gid = CG.data_sampling()
CG.get_particle_size_statistics(d, m)
CG.get_particle_phases(d, rho, gid)
CG.set_resolution(average_diameter=CG.d32, w_mult=0.75)
CG.generate_grid()
c = CG.c
gi = cfg["grid_info"]
L = gi["x_max"] - gi["x_min"]
nx = int(round(hc * L / c)); hx = L / nx
xs = gi["x_min"] + hx * np.arange(nx)                     # periodic: no node at x_max
ny = int(round(hc * (gi["y_max"] - gi["y_min"]) / c)) + 1
ys = np.linspace(gi["y_min"], gi["y_max"], ny); hy = ys[1] - ys[0]
if dim == "2d":
    X, Y = np.meshgrid(xs, ys, indexing="ij"); Z = np.zeros_like(X); shape = (nx, ny)
    K = 1.3125 / c; dA = hx * hy
else:
    nz = nx; zs = xs.copy()
    X, Y, Z = np.meshgrid(xs, ys, zs, indexing="ij"); shape = (nx, ny, nz)
    K = 1.0; dA = hx * hy * hx
CG.GridPoints = np.column_stack([X.ravel(), Y.ravel(), Z.ravel()]).astype(CG.GridPoints.dtype)
CG.fields_to_compute = {"volume_fraction", "density_mixture", "momentum_density", "contact_tensor", "boundary_force_density"}
print(f"{dim}: c = {c*1e3:.3f} mm (w = {CG.w*1e3:.3f} mm, d32 = {CG.d32*1e3:.3f} mm), grid {shape}, h = c/{hc:g}, mode {CG.cg_calc_mode}")

run = cfg["particle_path"].rsplit("/", 1)[0]
def forces_from_force_chain(t):
    """Total contact force on each flowing particle (sorted by ID) and force of the flowing particles on the base."""
    p = pv.read(f"{run}/DES_{t:04d}.vtp"); f = pv.read(f"{run}/FC_{t:04d}.vtp")
    o = np.argsort(p["Particle_ID"]); ids = p["Particle_ID"][o].astype(np.int64)
    fixed = p["User_Defined_Var_1"][o] != 0
    a = np.searchsorted(ids, f["FORCE_CHAIN_GLOBAL_ID1"].astype(np.int64))
    b = np.searchsorted(ids, f["FORCE_CHAIN_GLOBAL_ID2"].astype(np.int64))
    F = f["FORCE_CHAIN_FC"].astype(np.float64)              # force on particle ID1
    Fp = np.zeros((len(ids), 3)); np.add.at(Fp, a, F); np.add.at(Fp, b, -F)
    on_base = F[fixed[a] & ~fixed[b]].sum(0) - F[~fixed[a] & fixed[b]].sum(0)
    return Fp[~fixed], on_base

def avg_xz(f):      # average over the periodic axes -> profile in y
    return f.mean(axis=0) if dim == "2d" else f.mean(axis=(0, 2))

def d4(f, h, axis, periodic):
    """Fourth-order central first derivative."""
    if periodic:
        r = lambda k: np.roll(f, -k, axis=axis)
        return (-r(2) + 8 * r(1) - 8 * r(-1) + r(-2)) / (12 * h)
    out = np.gradient(f, h, axis=axis, edge_order=2)
    s = [slice(None)] * f.ndim; s[axis] = slice(2, -2)
    sl = lambda a, b: f[tuple(slice(a, (b if b != 0 else None)) if i == axis else slice(None) for i in range(f.ndim))]
    out[tuple(s)] = (-sl(4, 0) + 8 * sl(3, -1) - 8 * sl(1, -3) + sl(0, -4)) / (12 * h)
    return out

worst = {k: 0.0 for k in ("I1", "I2", "I3", "I4", "I5")}
acc = {k: 0.0 for k in ("rho", "t", "sig", "P", "mom")}
nsteps = 0; M_tot = 0.0; base_force_dem = np.zeros(3)
for t in CG.time_steps:
    data = CG._load_data(t)
    gmap = CG._assign_particles_to_grid_nodes(data)
    W_p, Wint_c, W_b = CG._compute_weights(gmap, data)
    prim, _ = CG._compute_primary_fields(data, gmap, W_p, Wint_c, W_b)
    pick = lambda a: a[:, 0] if (a is not None and CG.cg_calc_mode != "Monodisperse" and a.ndim > 2) else a
    rho_ = pick(prim["density_mixture"]); mom = pick(prim["momentum_density"])
    sig = pick(prim["contact_tensor"]); tb = pick(prim["boundary_force_density"])
    Fp, on_base = forces_from_force_chain(t)
    ph = data["Phase_Array"]
    bvec = fd.vector(W_p, gmap["part_ind_p"], gmap["grid_ind_p"], Fp.astype(np.float32), None, ph, CG.cg_calc_mode)
    bvec = pick(bvec)
    vel = data["Velocity"].astype(np.float64); mass = data["Mass"].astype(np.float64)
    Pay = np.stack([pick(fd.vector(W_p, gmap["part_ind_p"], gmap["grid_ind_p"], (vel * vel[:, [a]]).astype(np.float32),
                                   data["Mass"], ph, CG.cg_calc_mode)) for a in range(3)], axis=-1)  # P[:, b, a] = sum m v_b v_a W
    M = mass.sum(); Mv = (mass[:, None] * vel).sum(0)
    # I1-I3
    e1 = abs(rho_.sum() * dA - K * M) / (K * M)
    e2 = np.abs(mom.sum(0) * dA - K * Mv).max() / (K * np.abs(mass[:, None] * vel).sum(0).max())
    e3 = np.abs(tb.sum(0) * dA - K * on_base).max() / (K * M * 9.81)
    # I4 pointwise, I5 layers
    S = sig.reshape(*shape, 3, 3); T = tb.reshape(*shape, 3); B = bvec.reshape(*shape, 3)
    div = d4(S[..., :, 0], hx, 0, True) + d4(S[..., :, 1], hy, 1, False)
    if dim == "3d":
        div = div + d4(S[..., :, 2], hx, 2, True)
    res = B + T + div
    e4 = np.abs(res).max() / np.abs(B).max()
    sy = avg_xz(S[..., :, 1]); By = avg_xz(B); Ty = avg_xz(T)
    rhs = np.zeros_like(By); f = By + Ty
    rhs[:-1] = np.cumsum(((f[1:] + f[:-1]) / 2 * hy)[::-1], axis=0)[::-1]
    e5 = np.abs(sy - rhs).max() / np.abs(sy).max()
    for k, e in zip(worst, (e1, e2, e3, e4, e5)):
        worst[k] = max(worst[k], e)
    acc["rho"] += avg_xz(rho_.reshape(shape)); acc["t"] += Ty; acc["sig"] += sy
    acc["P"] += avg_xz(Pay.reshape(*shape, 3, 3)[..., 1, :]); acc["mom"] += Mv
    base_force_dem += on_base; M_tot = M; nsteps += 1
    print(f"  step {t}: I1 {e1:.1e}  I2 {e2:.1e}  I3 {e3:.1e}  I4 {e4:.1e}  I5 {e5:.1e}")

print("Exact identities, worst over the steps (relative):")
for k, v in worst.items():
    print(f"  {k}: {v:.2e}")
for k in acc:
    acc[k] = acc[k] / nsteps
area = (L if dim == "2d" else L * L)
rho_y, t_y, sig_y, P_y = acc["rho"], acc["t"], acc["sig"], acc["P"]
tot = sig_y + P_y                                            # total momentum flux through a y-plane
pred = np.zeros_like(t_y); f = t_y - rho_y[:, None] * g[None, :]
pred[:-1] = np.cumsum(((f[1:] + f[:-1]) / 2 * hy)[::-1], axis=0)[::-1]
scale = np.abs(pred[:, 1]).max()
print("Steady flow, time-averaged:")
print(f"  P1 max |total flux - integral of (t - rho g)| / max normal stress: x {np.abs(tot[:,0]-pred[:,0]).max()/scale:.3f}  y {np.abs(tot[:,1]-pred[:,1]).max()/scale:.3f}")
base_cg = t_y.sum(0) * hy * area                                # = int t dV (x-averaged times area)
W = K * M_tot * g
print(f"  P2 base force / (K M g): CG ({base_cg[0]/W[0]:.3f}, {base_cg[1]/W[1]:.3f}); "
      f"force chain ({base_force_dem[0]/nsteps/(M_tot*g[0]):.3f}, {base_force_dem[1]/nsteps/(M_tot*g[1]):.3f})")
iy = np.argmax(rho_y); ytop = ys[np.where(rho_y > 0.5 * rho_y.max())[0].max()]
bulk = (ys > ys[iy]) & (ys < ys[iy] + 0.6 * (ytop - ys[iy]))
mu = -(tot[bulk, 0] / tot[bulk, 1])
print(f"  P3 -sigma_xy/sigma_yy in the bulk: {mu.mean():.3f} +- {mu.std():.3f}  (tan theta = {math.tan(math.radians(theta)):.3f})")
np.savez(f"{run}/verify_profiles.npz", y=ys, rho=rho_y, t=t_y, sigma_c_y=sig_y, P_y=P_y, pred=pred, K=K, g=g)
