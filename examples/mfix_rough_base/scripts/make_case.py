"""Write an MFiX-DEM inclined chute case over a rough base of fixed particles.

Usage: python make_case.py 2d|3d OUTDIR
Particles of the last DEM phase form the base; usr1_des.f keeps them fixed.
"""
import sys, os, math
import numpy as np

dim, out = sys.argv[1], sys.argv[2]
os.makedirs(out, exist_ok=True)
rng = np.random.default_rng(12345 if dim == "2d" else 54321)

rho = 2500.0
g = 9.81
theta = 21.0 if dim == "2d" else 24.0          # inclination (deg)
d_small = 1.0e-3
if dim == "2d":
    phases = [(1.0e-3, rho), (1.2e-3, rho)]      # flowing: bidisperse to avoid crystallisation
    d_base = 1.1e-3
    Lx, Lz = 40e-3, 1.2e-3
    Ly = 60e-3
else:
    phases = [(1.0e-3, rho)]                     # flowing: monodisperse
    d_base = 1.1e-3
    Lx, Lz = 10e-3, 10e-3
    Ly = 40e-3
phases.append((d_base, rho))                     # last phase: fixed base particles
nph = len(phases)

rows = []   # x y (z) r rho u v (w)
# --- rough base: one layer, regular spacing a little above d_base, random heights
if dim == "2d":
    nb = int(Lx // (1.01 * d_base))
    for i in range(nb):
        x = (i + 0.5) * Lx / nb
        y = 0.85e-3 + rng.uniform(-0.25, 0.25) * d_base
        rows.append([x, y, d_base / 2, rho, 0.0, 0.0])
else:
    nb = int(Lx // (1.01 * d_base))
    for i in range(nb):
        for k in range(nb):
            x = (i + 0.5) * Lx / nb
            z = (k + 0.5) * Lz / nb
            y = 0.85e-3 + rng.uniform(-0.25, 0.25) * d_base
            rows.append([x, y, z, d_base / 2, rho, 0.0, 0.0, 0.0])
n_base = len(rows)

# --- flowing particles on a loose lattice above the base
a = 1.35e-3
y0 = 3.0e-3
if dim == "2d":
    nx = int(Lx // a); ny = 27
    for j in range(ny):
        for i in range(nx):
            dp = phases[rng.integers(0, nph - 1)][0]
            x = (i + 0.5) * Lx / nx + rng.uniform(-0.05, 0.05) * a
            y = y0 + j * a
            rows.append([x, y, dp / 2, rho, rng.normal(0, 0.01), rng.normal(0, 0.01)])
else:
    nx = int(Lx // a); ny = 14
    for j in range(ny):
        for i in range(nx):
            for k in range(nx):
                x = (i + 0.5) * Lx / nx + rng.uniform(-0.05, 0.05) * a
                z = (k + 0.5) * Lz / nx + rng.uniform(-0.05, 0.05) * a
                y = y0 + j * a
                rows.append([x, y, z, d_small / 2, rho,
                             rng.normal(0, 0.01), rng.normal(0, 0.01), rng.normal(0, 0.01)])
n_flow = len(rows) - n_base

with open(os.path.join(out, "particle_input.dat"), "w") as f:
    for r in rows:
        f.write(" ".join(f"{v:.8e}" for v in r) + "\n")

# --- contact model: linear spring-dashpot, kn = 2e4 m g / d (small overlaps, ~0.1% d)
m_small = rho * math.pi / 6 * d_small**3
kn = round(2.0e4 * m_small * g / d_small, 1)
npair = nph * (nph + 1) // 2
gx, gy = g * math.sin(math.radians(theta)), -g * math.cos(math.radians(theta))
tstop = 3.0 if dim == "2d" else 2.0
vtk_dt = 0.02

solids = ""
for m, (dp, ro) in enumerate(phases, start=1):
    solids += f"""
  solids_model({m}) = 'DEM'
  d_p0({m})         = {dp}
  ro_s0({m})        = {ro}
  nmax_s({m})       = 0
  species_eq({m})   = .False.
"""
ic_solids = "".join(f"  ic_ep_s(1,{m}) = 0.0\n  ic_u_s(1,{m}) = 0.0\n  ic_v_s(1,{m}) = 0.0\n  ic_w_s(1,{m}) = 0.0\n" for m in range(1, nph + 1))

geom = f"""  coordinates = 'CARTESIAN'
  x_min = 0.0
  x_max = {Lx}
  y_min = 0.0
  y_max = {Ly}
  z_min = 0.0
  z_max = {Lz}
  imax = {max(3, int(Lx / 3e-3))}
  jmax = {int(Ly / 3e-3)}
  kmax = {1 if dim == '2d' else max(3, int(Lz / 3e-3))}
  no_k = {'.True.' if dim == '2d' else '.False.'}
  cyclic_x = .True.
  cyclic_z = {'.False.' if dim == '2d' else '.True.'}
"""

vtk_region = lambda n, base, kind: f"""
  vtk_filebase({n}) = '{base}'
  vtk_x_w({n}) = 0.0
  vtk_x_e({n}) = {Lx}
  vtk_y_s({n}) = 0.0
  vtk_y_n({n}) = {Ly}
  vtk_z_b({n}) = 0.0
  vtk_z_t({n}) = {Lz}
  vtk_data({n}) = '{kind}'
  vtk_dt({n}) = {vtk_dt}
"""

mfx = f"""#! MFiX-DEM {dim.upper()} inclined chute flow over a rough base of fixed particles
#! Test case for coarse-graining up to the boundary with Pysammos.
#! Base: last DEM phase ({nph}), kept fixed by usr1_des.f. {n_base} base, {n_flow} flowing particles.
  description = 'Pysammos boundary CG test: {dim.upper()} chute over rough base'
  run_name    = 'chute_{dim}'
  units       = 'SI'
  run_type    = 'new'
  tstop       = {tstop}
  dt          = 1.0e-3
  dt_max      = 1.0e-3
  res_dt      = 1.0
  chk_batchq_end = .False.
  enable_dmp_log = .False.
  call_usr    = .True.
  des_usr_var_size = 1
  energy_eq   = .False.
  species_eq(0) = .False.
  momentum_x_eq(0) = .False.
  momentum_y_eq(0) = .False.
  momentum_z_eq(0) = .False.
  gravity_x = {gx:.10f}
  gravity_y = {gy:.10f}
  gravity_z = 0.0

{geom}
  ro_g0 = 0.0
  mu_g0 = 1.8e-5

  mmax = {nph}
{solids}
  ic_x_w(1) = 0.0
  ic_x_e(1) = {Lx}
  ic_y_s(1) = 0.0
  ic_y_n(1) = {Ly}
  ic_z_b(1) = 0.0
  ic_z_t(1) = {Lz}
  ic_ep_g(1) = 1.0
  ic_p_g(1) = 0.0
  ic_u_g(1) = 0.0
  ic_v_g(1) = 0.0
  ic_w_g(1) = 0.0
{ic_solids}
  particles = {len(rows)}
  gener_part_config = .False.
  des_coll_model = 'LSD'
  des_intg_method = 'EULER'
  kn   = {kn}
  kn_w = {kn}
  kt_fac   = @(2.0/7.0)
  kt_w_fac = @(2.0/7.0)
  des_etat_fac   = 0.5
  des_etat_w_fac = 0.5
  des_en_input(1:{npair}) = {npair}*0.7
  des_en_wall_input(1:{nph}) = {nph}*0.7
  mew   = 0.5
  mew_w = 0.5
  des_neighbor_search = 4
  neighbor_search_n = 25
  nfactor = 0

  write_vtk_files = .True.
  time_dependent_filename = .True.
{vtk_region(1, 'DES', 'P')}  vtk_part_diameter(1) = .True.
  vtk_part_vel(1) = .True.
  vtk_part_density(1) = .True.
  vtk_part_mass(1) = .True.
  vtk_part_volume(1) = .True.
  vtk_part_id(1) = .True.
  vtk_part_phase_id(1) = .True.
  vtk_part_coll_force(1) = .True.
  vtk_part_usr_var(1,1) = .True.
{vtk_region(2, 'FC', 'F')}
  spx_dt(1:11) = 11*100.0
  nlog = 1000
  group_resid = .True.
"""
open(os.path.join(out, f"chute_{dim}.mfx"), "w").write(mfx)
print(f"{dim}: {n_base} base + {n_flow} flowing, kn={kn}, theta={theta}")
