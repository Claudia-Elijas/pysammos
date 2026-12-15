# Pysammos: coarse-graining up to a rough base, MFiX-DEM examples

Two small inclined chute flows over a rough base of fixed particles, made with MFiX 26.1.2 (DEM, no fluid), and coarse-grained up to the base with Pysammos (Weinhart et al. 2012, 2016: the base carries no mass, its contacts enter the contact stress and the boundary force density `t`).

| Case | Flowing | Base | Domain | Slope |
|---|---|---|---|---|
| `chute_2d` | 783 spheres, d = 1.0 and 1.2 mm (50/50) | 36 fixed, d = 1.1 mm | 40 mm periodic in x, NO_K | 21 deg |
| `chute_3d` | 686 spheres, d = 1.0 mm | 81 fixed (9 x 9), d = 1.1 mm | 10 x 10 mm periodic in x and z | 24 deg |

Linear spring-dashpot, kn = 2e4 mg/d, e = 0.7, mu = 0.5, rho = 2500 kg/m3. The base is one layer of particles at random heights (+-0.25 d).

## Pysammos side

`[key_mapping] Fixed_Particle` names a point data array that is non-zero for the fixed particles, for MFiX as for LAMMPS (this PR adds the MFiX reader). Wall contact files (`walls_path`) stay LAMMPS only.

## MFiX side

MFiX has no fixed particles. `udf/usr1_des.f` keeps the last DEM phase (the base) in place: every DEM step, after the contact forces and before the position update, it sets the force on those particles to -m g and their velocity, angular velocity and torque to zero. It also sets `DES_USR_VAR(1) = 1` on them, written to the particle VTK files as `User_Defined_Var_1` (`des_usr_var_size = 1`, `vtk_part_usr_var(1,1) = .True.`).

Each case writes particles (`DES_*.vtp`, region `vtk_data = 'P'`) and the force chain (`FC_*.vtp`, `vtk_data = 'F'`). Pysammos key mapping for MFiX 26:

```
Particle_i_ID = FORCE_CHAIN_GLOBAL_ID1
Particle_j_ID = FORCE_CHAIN_GLOBAL_ID2
Force_ij      = FORCE_CHAIN_FC          # force on particle ID1
Contact_ij    = FORCE_CHAIN_CONTACT_POINT
Fixed_Particle = User_Defined_Var_1
```

To rerun: copy `udf/usr1_des.f` next to the `.mfx`, build the solver (`build_mfixsolver`, or the GUI), run. `scripts/make_case.py 2d|3d DIR` regenerates the `.mfx` and `particle_input.dat`. Runtime about 3 min (2D, 3 s) and 6 min (3D, 2 s) on one core.

The configs coarse-grain the steady window (2D: steps 100-150 = 2 to 3 s; 3D: steps 50-100 = 1 to 2 s); run them in the case folder, next to the MFiX output (`DES_*.vtp`, `FC_*.vtp`):

```
cd chute_3d
python ../scripts/run_cg.py config.ini              # standard Pysammos run, time averaged
python ../scripts/verify_cg.py config.ini 3d 24 6   # checks below (2D: 2d 21 10)
python ../scripts/plot_profiles.py . "title" out.png
```

## Verification

`scripts/check_dem.py` (DEM data only): the base never moves (max displacement 0), each contact appears once, every pair overlapping more than 2 um is in the force chain, and the overlaps and contact points match the particle positions (periodic images included).

`scripts/verify_cg.py`, on a fine periodic grid, every time step:

| Check | What | 2D | 3D |
|---|---|---|---|
| I1 | int rho dV = sum m (flowing only) | 1.2e-3 | 1.8e-3 |
| I2 | int rho u dV = sum m v | 1.2e-3 | 1.8e-3 |
| I3 | int t dV = force on the base from the force chain file | 2.6e-3 | 2.2e-3 |
| I4 | b + t + div(sigma_c) = 0 at every node (b from the force chain file) | 1.6e-2 | 4.6e-2 |
| I5 | same, layer averaged | 2.4e-3 | 8.9e-3 |

These are identities: the residuals are discretisation errors and converge to zero. With `search_sampling_factor = 100000`, I1-I3 drop to 1e-5 (kernel table resolution). Halving the grid spacing reduces I4 by 6 and I5 by 4 (2D: 4.9e-3 to 7.8e-4 and 2.0e-3 to 5.0e-4; 3D: 2.2e-2 to 3.9e-3 and 9.1e-3 to 2.3e-3).

Steady flow (time averages, `results/profiles_*.png`):

| Check | 2D | 3D |
|---|---|---|
| Base force / weight of the flow (x, y) | 1.08, 1.04 | 1.00, 0.98 |
| -sigma_xy / sigma_yy in the bulk vs tan(theta) | 0.370 vs 0.384 | 0.449 vs 0.445 |
| Total stress vs int (t - rho g) dy, max error / max sigma_yy | 3.6% (x), 5.3% (y) | 2.4%, 3.9% |

The remaining few percent are sampling noise of a short average (51 snapshots of a collisional base force; in 2D the instantaneous base force swings between 0.05 and 1.5 times the weight).

## Notes

- 2D (NO_K): Pysammos uses the 3D Lucy kernel on the plane z = 0, so plane integrals carry K = int W dA = 1.3125 / c; the checks include it.
- MFiX writes `FORCE_CHAIN_CONTACT_POINT` at R1 + delta/2 from the centre of particle 1, not R1 - delta/2. The branch vectors are off by the overlap delta (0.1% of d typical, 3% at most here). The momentum identity is unaffected (both particles use the same point).
- MFiX's `Collision_force` particle output disagrees with the force chain sums for a few particles near the periodic boundaries; the force chain itself checks out geometrically, so use the force chain as reference.
- Flat MFiX walls are not covered: MFiX does not write particle-wall contacts. Use a rough base of fixed particles, as here.
