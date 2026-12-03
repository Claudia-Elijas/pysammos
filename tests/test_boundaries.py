"""
Tests for coarse graining up to the boundaries of the flow (pysammos.data_handle.contacts.boundaries):
flat walls (one row per wall contact) and fixed particles (a rough base), after Weinhart et al.
(2012, Granular Matter 14; 2016, Powder Technology 293).

A small bed of spheres is written as LAMMPS dumps, with arbitrary contact forces, and coarse grained
by CoarseGraining on a height profile: the Lucy kernel is replaced by its integral over a horizontal
plane, so the fields depend on the height y alone, and the momentum balance of the contacts,
-d/dy C_ay = b_a + t_a, holds to the accuracy of the quadratures (b: density of the contact forces
on the flowing particles; t: boundary force density).

Run from the repository root:   python -m pytest tests/test_boundaries.py -v
"""
import numpy as np
import pytest
from scipy.integrate import cumulative_simpson, simpson

from pysammos.coarse_graining import CoarseGraining
from pysammos.utils.config_loader import load_config
from pysammos.spatial_weights import kernels
from pysammos.data_handle.contacts.boundaries import (add_boundaries, wall_branch_vectors,
                                                      PARTICLE_KEYS, CONTACT_KEYS)

L = 3.0                    # periodic cell in x and z
AREA = L * L
STEP = 1000
DENSITY = 1.9098593


# ---------------------------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------------------------
def plane_lucy(c, h):
    """Lucy kernel integrated over a horizontal plane at distance h, per unit area."""
    u = np.minimum(np.abs(h) / c, 1.0)
    return 105.0 / (80.0 * c * AREA) * (1.0 - u) ** 4 * (1.0 + 4.0 * u + 5.0 * u * u)


def make_bed(base, seed=1):
    """Two layers of flowing spheres (diameters about 0.8, then 1.2), each sphere resting on the one
    below with a small overlap, on a base: a square layer of fixed spheres of diameter 1 at y = 0
    (base = "particles") or the flat wall y = 0 (base = "wall"). Contacts get random forces."""
    rng = np.random.default_rng(seed)
    site = np.array([[x, 0.0, z] for x in (0.5, 1.5, 2.5) for z in (0.5, 1.5, 2.5)])
    position, diameter, fixed = [], [], []
    below, r_below = site, np.zeros(len(site))
    if base == "particles":
        position.append(site); diameter.append(np.ones(len(site))); fixed.append(np.ones(len(site), dtype=bool))
        r_below = np.full(len(site), 0.5)
    for d_layer in (0.8, 1.2):
        d = d_layer + rng.uniform(-0.02, 0.02, len(site))
        tilt, azimuth = rng.uniform(0.0, 0.3, len(site)), rng.uniform(0.0, 2 * np.pi, len(site))
        n = np.column_stack([np.sin(tilt) * np.cos(azimuth), np.cos(tilt), np.sin(tilt) * np.sin(azimuth)])
        p = below + n * (r_below + d / 2 - 0.01)[:, None]
        p[:, [0, 2]] %= L
        position.append(p); diameter.append(d); fixed.append(np.zeros(len(site), dtype=bool))
        below, r_below = p, d / 2
    position, diameter, fixed = np.concatenate(position), np.concatenate(diameter), np.concatenate(fixed)
    ids = np.arange(1, len(position) + 1)
    # pair contacts: every overlap (nearest image in x and z), not between two fixed particles
    pairs = []
    for a in range(len(position)):
        for b in range(a + 1, len(position)):
            d_ab = position[a] - position[b]
            d_ab[[0, 2]] -= L * np.round(d_ab[[0, 2]] / L)
            if np.linalg.norm(d_ab) < (diameter[a] + diameter[b]) / 2 and not (fixed[a] and fixed[b]):
                pairs.append((a, b))
    pairs = np.array(pairs)
    force = rng.normal(0.0, 1.0, (len(pairs), 3))                       # force on the first particle
    walls = None
    if base == "wall":                                                   # the first layer touches the floor
        k = np.arange(len(site))
        contact = position[k] * np.array([1.0, 0.0, 1.0])                # foot of the centre on y = 0
        walls = (k, rng.normal(0.0, 1.0, (len(k), 3)), contact)          # force of the wall on the particle
    return ids, position, diameter, fixed, pairs, force, walls


def write_dumps(folder, bed):
    """LAMMPS dumps of the bed: particles, contacts and (for a wall) wall contacts."""
    ids, position, diameter, fixed, pairs, force, walls = bed
    box = f"ITEM: BOX BOUNDS pp ff pp\n0 {L}\n-1 10\n0 {L}\n"
    mass = DENSITY * np.pi * diameter ** 3 / 6
    z = np.bincount(pairs.ravel(), minlength=len(ids))
    with open(folder / f"particles.{STEP:06d}.dump", "w") as f:
        f.write(f"ITEM: TIMESTEP\n{STEP}\nITEM: NUMBER OF ATOMS\n{len(ids)}\n{box}"
                "ITEM: ATOMS id x y z vx vy vz diameter radius mass v_pvol v_pdens c_Z v_fixed\n")
        for k in range(len(ids)):
            x, y, zz = position[k]
            f.write(f"{ids[k]} {x:.17g} {y:.17g} {zz:.17g} 0 0 0 {diameter[k]:.17g} {diameter[k] / 2:.17g} "
                    f"{mass[k]:.17g} {mass[k] / DENSITY:.17g} {DENSITY} {z[k]} {int(fixed[k])}\n")
    with open(folder / f"contacts.{STEP:06d}.dump", "w") as f:
        f.write(f"ITEM: TIMESTEP\n{STEP}\nITEM: NUMBER OF ENTRIES\n{len(pairs)}\n{box}ITEM: ENTRIES id1 id2 fx fy fz\n")
        for (a, b), F in zip(pairs, force):
            f.write(f"{ids[a]} {ids[b]} {F[0]:.17g} {F[1]:.17g} {F[2]:.17g}\n")
    if walls is not None:
        k, F, contact = walls
        with open(folder / f"walls.{STEP:06d}.dump", "w") as f:
            f.write(f"ITEM: TIMESTEP\n{STEP}\nITEM: NUMBER OF ATOMS\n{len(k)}\n{box}ITEM: ATOMS id fx fy fz cx cy cz\n")
            for j in range(len(k)):
                f.write(f"{ids[k[j]]} " + " ".join(f"{v:.17g}" for v in (*F[j], *contact[j])) + "\n")


def write_config(folder, walls=True, fixed=True):
    text = f"""
[paths]
particles_path = {folder}/particles.
contacts_path = {folder}/contacts.
walls_path = {f"{folder}/walls." if walls else None}
output_path = {folder}/out/
[timesteps]
t0 = {STEP}
tf = {STEP}
dt = {STEP}
t_pad = 6
[smoothing_function]
type = Lucy
[flags]
partialignore = False
[key_mapping]
Global_ID = id
Particle_Position = [x, y, z]
Particle_Velocity = [vx, vy, vz]
Particle_Diameter = diameter
Particle_Density = v_pdens
Particle_Volume = v_pvol
Particle_Mass = mass
Particle_Radius = radius
Coordination_Number = c_Z
Particle_i_ID = id1
Particle_j_ID = id2
Force_ij = [fx, fy, fz]
Contact_ij = None
Fixed_Particle = {"v_fixed" if fixed else None}
Wall_Particle_ID = id
Wall_Force = [fx, fy, fz]
Wall_Contact = [cx, cy, cz]
[DEM_software]
name = lammps
[simulation_box]
x_range = 0, {L}
z_range = 0, {L}
[grid_info]
grid_dimension = 3
grid_axes = xyz
automatic_grid = False
x_min = 0
x_max = {L}
y_min = -1
y_max = 4
z_min = 0
z_max = {L}
x_axis_periodic = True
y_axis_periodic = False
z_axis_periodic = True
[fields_to_export]
contact_tensor = True
boundary_force_density = True
[output_options]
vkthdf_output = False
h5_output = False
time_average = False
[advanced]
search_sampling_factor = 1000000
branch_integration_points = 201
"""
    path = folder / "config.ini"
    path.write_text(text)
    return path


def coarse_grain_profile(config, monkeypatch, nodes_per_c=50):
    """Contact stress C (n, 3, 3) and boundary force density t (n, 3) on a height profile."""
    CG = CoarseGraining(**load_config(str(config)))
    _, d, rho, m, gid = CG.data_sampling()
    CG.get_particle_size_statistics(d, m)
    # two phases by size, as get_particle_phases would give (its clustering needs more particles than this bed)
    CG.phases = np.array([[0.8, DENSITY], [1.2, DENSITY]])
    CG.Phase_Array = (d > 1.0).astype(np.int32)[np.argsort(gid)]
    CG.cg_calc_mode = "Polydisperse"
    CG.set_resolution(average_diameter=CG.d32, w_mult=0.75)
    CG.generate_grid()
    data = CG._load_data(CG.time_steps[0])
    # profile: the plane-integrated kernel, and only the y components of the positions and branches
    monkeypatch.setattr(kernels, "lucy", plane_lucy)
    for key in ("Position", "Position_i", "BranchVector_i"):
        a = np.array(data[key], copy=True)
        a[:, [0, 2]] = 0.0
        data[key] = a
    CG.periodic = np.zeros(3, dtype=bool)
    CG.fields_to_compute = {"contact_tensor", "boundary_force_density"}
    h = CG.c / nodes_per_c
    y = -2.5 + h * np.arange(2 * int(4.0 / h) + 1)                         # -2.5 to 5.5, odd number of nodes
    CG.GridPoints = np.column_stack([np.zeros_like(y), y, np.zeros_like(y)]).astype(CG.GridPoints.dtype)
    g = CG._assign_particles_to_grid_nodes(data)
    W_p, Wint_c, W_b = CG._compute_weights(g, data)
    primary, _ = CG._compute_primary_fields(data, g, W_p, Wint_c, W_b)
    C, t = primary["contact_tensor"], primary["boundary_force_density"]
    if C.ndim == 4:                                                      # polydisperse: index 0 is the sum of the phases
        C, t = C[:, 0], t[:, 0]
    return CG, data, CG.GridPoints[:, 1].astype(np.float64), C, t


def contact_forces(bed):
    """Height (float32, as read) of the flowing particle of each contact force on it, the forces, and the
    sum of the forces of the boundaries (fixed particles and walls) on the flowing particles."""
    ids, position, diameter, fixed, pairs, force, walls = bed
    owner = [pairs[:, 0], pairs[:, 1]]
    F = [force, -force]
    boundary = [fixed[pairs[:, 1]], fixed[pairs[:, 0]]]
    if walls is not None:
        owner.append(walls[0]); F.append(walls[1]); boundary.append(np.ones(len(walls[0]), dtype=bool))
    owner, F, boundary = np.concatenate(owner), np.concatenate(F), np.concatenate(boundary)
    keep = ~fixed[owner]
    y = position[owner[keep], 1].astype(np.float32).astype(np.float64)
    return y, F[keep], F[keep][boundary[keep]].sum(axis=0)


# ---------------------------------------------------------------------------------------------
# tests
# ---------------------------------------------------------------------------------------------
@pytest.mark.parametrize("base", ["particles", "wall"])
def test_momentum_balance(base, tmp_path, monkeypatch):
    """-d/dy C_ay = b_a + t_a on the profile, and A int t dy = -(forces of the boundaries on the particles)."""
    bed = make_bed(base)
    write_dumps(tmp_path, bed)
    config = write_config(tmp_path, walls=(base == "wall"), fixed=(base == "particles"))
    CG, data, y, C, t = coarse_grain_profile(config, monkeypatch)
    assert CG.cg_calc_mode == "Polydisperse" and CG.contact_search == "branch"
    assert data["Boundary_i"].sum() == (9 if base == "wall" else np.count_nonzero(bed[3][bed[4]].any(axis=1)))

    y_rows, F_rows, F_boundary = contact_forces(bed)
    b = plane_lucy(CG.c, y[:, None] - y_rows[None, :]) @ F_rows
    balance = C[:, :, 1] + cumulative_simpson(b + t, x=y, axis=0, initial=0)
    scale = np.abs(F_rows).sum(axis=0).max() / AREA                    # bounds |int b dy|; the forces are random
    assert np.max(np.abs(balance)) < 1e-6 * scale
    assert np.allclose(AREA * simpson(t, x=y, axis=0), -F_boundary, rtol=0, atol=1e-5 * np.abs(F_boundary).max())


def test_without_boundaries(tmp_path, monkeypatch):
    """With no walls and no fixed particles: no boundary rows, the centre search, and t = 0."""
    write_dumps(tmp_path, make_bed("wall"))
    config = write_config(tmp_path, walls=False, fixed=False)
    CG, data, y, C, t = coarse_grain_profile(config, monkeypatch)
    assert not CG.boundaries and CG.contact_search == "centre" and CG.branch_integration_points == 201
    assert data["Boundary_i"] is None
    assert np.all(t == 0) and np.any(C != 0)


def test_add_boundaries_rows():
    """Rows of the flowing particles only, boundary flags, wall rows, flowing particles only."""
    Global_ID = np.array([1, 2, 3])
    Fixed = np.array([False, False, True])
    Particle_i, Particle_j = np.array([1, 2]), np.array([2, 3])        # contacts 1-2 and 2-3
    position = np.array([[0.0, 1.0, 0.0], [0.0, 2.0, 0.0], [0.0, 3.0, 0.0]], dtype=np.float32)
    data = {key: None for key in PARTICLE_KEYS + CONTACT_KEYS}
    data["Position"] = position
    data["Mass"] = np.array([1.0, 2.0, 3.0], dtype=np.float32)
    # rows as map_contact_data: (1, 2), (2, 3), then (2, 1), (3, 2)
    data["Position_i"] = position[[0, 1, 1, 2]]
    data["Force_i"] = np.array([[1, 0, 0], [0, 2, 0], [-1, 0, 0], [0, -2, 0]], dtype=np.float32)
    data["BranchVector_i"] = np.array([[0, -0.5, 0], [0, -0.5, 0], [0, 0.5, 0], [0, 0.5, 0]], dtype=np.float32)
    walls = (np.array([1]), np.array([[0.0, 5.0, 0.0]]), np.array([[0.0, 0.5, 0.0]]))
    out = add_boundaries(data, Global_ID, Particle_i, Particle_j, Fixed=Fixed, walls=walls,
                         ModelAxesRanges=np.ones(3), AxesPeriodicity=np.zeros(3, dtype=bool))
    assert out["Boundary_i"].tolist() == [False, True, False, True]
    assert out["Force_i"].tolist() == [[1, 0, 0], [0, 2, 0], [-1, 0, 0], [0, 5, 0]]
    assert out["Position_i"][:, 1].tolist() == [1.0, 2.0, 2.0, 1.0]
    assert out["BranchVector_i"][-1].tolist() == [0.0, 0.5, 0.0]
    assert out["Mass"].tolist() == [1.0, 2.0] and len(out["Position"]) == 2
    with pytest.raises(ValueError):
        add_boundaries(dict(data), Global_ID, np.array([1, 7]), Particle_j, Fixed=Fixed)


def test_wall_branch_vectors_periodic():
    """Branch vector from the contact point to the centre, nearest image on the periodic axes."""
    BV = wall_branch_vectors(np.array([[0.1, 0.4, 2.9]]), np.array([[2.9, 0.0, 2.9]]),
                             np.array([L, 10.0, L]), np.array([True, False, True]))
    assert np.allclose(BV, [[0.2, 0.4, 0.0]], atol=1e-6)
