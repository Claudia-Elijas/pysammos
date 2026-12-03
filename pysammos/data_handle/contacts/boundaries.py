r"""
This module handles the contacts of the particles with the boundaries of the flow: flat walls and
fixed particles (e.g. a rough base made of particles that do not move).

Following Weinhart et al. (2012, Granular Matter 14, 289-294) and Weinhart et al. (2016, Powder
Technology 293, 138-148), a boundary is not part of the coarse-grained material: it has no volume,
mass or momentum, and no contact row of its own. Each contact between a flowing particle :math:`i`
and a boundary :math:`w` (a wall, or a fixed particle) enters

- the contact stress, through the branch from the centre of :math:`i` to the contact point
  :math:`\mathbf{c}_{iw}`, with the force :math:`\mathbf{f}_{iw}` on :math:`i`. For a flat wall,
  :math:`\mathbf{c}_{iw}` is the foot of the centre of :math:`i` on the wall;
- the boundary force density, the force density that the particles exert on the boundaries,

  .. math::

     t_a(\mathbf{r}) = \sum_i \sum_w f_{wi,a} \, W(\mathbf{r} - \mathbf{c}_{iw}), \qquad
     \mathbf{f}_{wi} = -\mathbf{f}_{iw}.

With these two terms the momentum balance of the coarse-grained fields holds exactly:

.. math::

   b_a = -\partial_b \sigma^c_{ab} - t_a, \qquad
   b_a(\mathbf{r}) = \sum_i \Big( \sum_j f_{ij,a} + \sum_w f_{iw,a} \Big) W(\mathbf{r} - \mathbf{r}_i),

where :math:`\sigma^c_{ab} = \sum f_a \, l_b \int_0^1 W(\mathbf{r} - \mathbf{r}_i + s \, \mathbf{l}) \, ds`
is the contact stress (the divergence acts on the branch index :math:`b`, with the branch vector
:math:`\mathbf{l} = \mathbf{r}_i - \mathbf{c}`) and :math:`\mathbf{b}` the density of all the contact
forces on the flowing particles. The identity is exact for the kernel integrated along the whole
branch, so the contacts are searched by any point of their branch (``contact_search = branch``),
and its accuracy is then set by the number of integration points along the branch
(``branch_integration_points``) and by the resolution of the kernel table (``search_sampling_factor``).

The contact rows of :func:`pysammos.data_handle.contacts.particle_mapper.map_contact_data` hold every
contact twice, once for each particle. :func:`add_boundaries` keeps the rows of the flowing particles,
flags those whose partner is a fixed particle, adds one row for each wall contact, and removes the
fixed particles from the particle data.
"""

import numpy as np
from typing import Optional, Tuple

#: Particle arrays of the data dictionary of ``CoarseGraining._load_data`` (one entry per particle).
PARTICLE_KEYS = ("Position", "Velocity", "Diameter", "Density", "Volume", "Mass", "Coordination_Number")

#: Contact arrays of the data dictionary of ``CoarseGraining._load_data`` (one entry per contact row).
CONTACT_KEYS = ("Position_i", "Force_i", "BranchVector_i", "CenterToCenterVector_LL", "Volume_i", "PhaseArray_i")


def particle_index(Global_ID:np.ndarray, IDs:np.ndarray, what:str) -> np.ndarray:
    """
    Index of each ID in the sorted particle IDs.

    Inputs
    ------
    Global_ID : np.ndarray, shape (N,)
        The particle IDs, sorted.
    IDs : np.ndarray, shape (M,)
        The IDs to find.
    what : str
        What the IDs are, for the error message.

    Outputs
    -------
    np.ndarray, shape (M,)
        The index of each ID in ``Global_ID``. A ValueError is raised if an ID is not found.
    """
    ind = np.minimum(np.searchsorted(Global_ID, IDs), len(Global_ID) - 1)
    if not np.array_equal(Global_ID[ind], IDs):
        raise ValueError(f"Some {what} refer to particles that are not in the particle data.")
    return ind


def phases_of_all_particles(Phase_Array:Optional[np.ndarray], Fixed:np.ndarray) -> Optional[np.ndarray]:
    """
    Phase array of all particles (flowing and fixed), from the phase array of the flowing particles.
    The fixed particles get phase 0; their contact rows are removed by :func:`add_boundaries`.

    Inputs
    ------
    Phase_Array : np.ndarray or None, shape (N_flowing,)
        The phases of the flowing particles, sorted by ID. None in the monodisperse mode.
    Fixed : np.ndarray, shape (N,)
        True for the fixed particles, sorted by ID.

    Outputs
    -------
    np.ndarray or None, shape (N,)
        The phases of all particles, sorted by ID.
    """
    if Phase_Array is None:
        return None
    Phase_All = np.zeros(len(Fixed), dtype=Phase_Array.dtype)
    Phase_All[~Fixed] = Phase_Array
    return Phase_All


def wall_branch_vectors(Position_w:np.ndarray, Wall_Contact:np.ndarray,
                        L:np.ndarray, periodic:np.ndarray) -> np.ndarray:
    """
    Branch vectors of the wall contacts, from the contact point to the centre of the particle,
    with the nearest image on the periodic axes.

    Inputs
    ------
    Position_w : np.ndarray, shape (M, 3)
        The centres of the particles in contact with a wall.
    Wall_Contact : np.ndarray, shape (M, 3)
        The contact points on the walls.
    L : np.ndarray, shape (3,)
        The length of the periodic axes.
    periodic : np.ndarray, shape (3,)
        True for the periodic axes.

    Outputs
    -------
    np.ndarray, shape (M, 3), float32
        The branch vectors (particle centre minus contact point), as in
        :func:`pysammos.data_handle.contacts.complete.branch_vectors.from_contacts`.
    """
    BV = Position_w.astype(np.float64) - Wall_Contact.astype(np.float64)
    for i in range(len(L)):
        if periodic[i]:
            BV[:, i] = BV[:, i] - L[i] * np.round(BV[:, i] / L[i])  # Periodic correction
    return BV.astype(np.float32)


def add_boundaries(data:dict, Global_ID:np.ndarray, Particle_i:np.ndarray, Particle_j:np.ndarray,
                   Fixed:Optional[np.ndarray] = None,
                   walls:Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]] = None,
                   ModelAxesRanges:Optional[np.ndarray] = None, AxesPeriodicity:Optional[np.ndarray] = None,
                   Phase_Array_all:Optional[np.ndarray] = None) -> dict:
    """
    Turn the particle and contact data of all particles into the data of the flowing particles
    and of their contacts, boundary contacts included.

    Inputs
    ------
    data : dict
        The data dictionary of ``CoarseGraining._load_data``, for all particles (flowing and fixed),
        with the contact rows of :func:`map_contact_data` (contacts (i, j) followed by (j, i)).
    Global_ID : np.ndarray, shape (N,)
        The particle IDs, sorted.
    Particle_i, Particle_j : np.ndarray, shape (Nc,)
        The IDs of the two particles of each contact, as passed to :func:`map_contact_data`.
    Fixed : np.ndarray or None, shape (N,)
        True for the fixed particles, sorted by ID. None if there are no fixed particles.
    walls : tuple or None
        ``(Wall_Particle_ID, Wall_Force, Wall_Contact)``: for each wall contact, the ID of the particle,
        the force of the wall on the particle, shape (Nw, 3), and the contact point, shape (Nw, 3).
        None if there are no walls.
    ModelAxesRanges : np.ndarray, shape (3,)
        The length of the periodic axes.
    AxesPeriodicity : np.ndarray, shape (3,)
        True for the periodic axes.
    Phase_Array_all : np.ndarray or None, shape (N,)
        The phases of all particles, sorted by ID (see :func:`phases_of_all_particles`).

    Outputs
    -------
    data : dict
        The same dictionary, where

        - the particle arrays (:data:`PARTICLE_KEYS`) hold the flowing particles only;
        - the contact arrays (:data:`CONTACT_KEYS`) hold the contact rows of the flowing particles:
          their contacts with flowing particles, with fixed particles and with the walls.
          The centre-to-centre vector of a wall contact is twice its branch vector (the vector from
          the mirror image of the particle in the wall);
        - ``Boundary_i``, shape (M,), bool, is True for the rows of the contacts with a fixed particle or a wall.
    """
    N = len(Global_ID)
    Fixed = np.zeros(N, dtype=bool) if Fixed is None else np.asarray(Fixed, dtype=bool)

    # particle on which each contact row acts, and its partner
    ind_i = particle_index(Global_ID, Particle_i, "contacts")
    ind_j = particle_index(Global_ID, Particle_j, "contacts")
    owner = np.concatenate((ind_i, ind_j))
    partner = np.concatenate((ind_j, ind_i))
    Boundary_i = Fixed[partner]
    rows = {key: data[key] for key in CONTACT_KEYS}

    # one row per wall contact, acting on the particle
    if walls is not None:
        Wall_Particle_ID, Wall_Force, Wall_Contact = walls
        owner_w = particle_index(Global_ID, Wall_Particle_ID, "wall contacts")
        BranchVector_w = wall_branch_vectors(data["Position"][owner_w], Wall_Contact, ModelAxesRanges, AxesPeriodicity)
        wall_rows = {
            "Position_i": data["Position"][owner_w],
            "Force_i": Wall_Force,
            "BranchVector_i": BranchVector_w,
            "CenterToCenterVector_LL": 2 * BranchVector_w,
            "Volume_i": None if data["Volume"] is None else data["Volume"][owner_w],
            "PhaseArray_i": None if Phase_Array_all is None else Phase_Array_all[owner_w],
        }
        for key in CONTACT_KEYS:
            if rows[key] is not None:
                rows[key] = np.concatenate((rows[key], wall_rows[key].astype(rows[key].dtype)))
        owner = np.concatenate((owner, owner_w))
        Boundary_i = np.concatenate((Boundary_i, np.ones(len(owner_w), dtype=bool)))

    # keep the rows acting on flowing particles, and the flowing particles
    keep = ~Fixed[owner]
    for key in CONTACT_KEYS:
        data[key] = None if rows[key] is None else np.ascontiguousarray(rows[key][keep])
    data["Boundary_i"] = Boundary_i[keep]
    flowing = ~Fixed
    for key in PARTICLE_KEYS:
        if data[key] is not None:
            data[key] = np.ascontiguousarray(data[key][flowing])
    return data
