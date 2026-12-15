"""
This module provides functionality for coarse graining particle data from discrete element method (DEM) simulations.
It includes methods for loading particle data, calculating particle size statistics, generating coarse-grained grids, 
computing macroscopic fields, handling particle phases, and writing output data.
"""


# import standard libraries ----------------------------------------------
from matplotlib.pyplot import grid
from numba import get_num_threads
import numpy as np
import os
from vtk.util.numpy_support import vtk_to_numpy
import time
from typing import Tuple
# subpackage imports ----------------------------------------------
# specify what fields to compute
from .macroscopic_fields.field_dependencies import get_fields_to_compute
# data reading 

# import dispatcher
from .data_read.dispatcher import dispatch_read
from .data_read.dispatcher import dispatch_read_t0
from .data_read.dispatcher import dispatch_read_walls
# phase finding
from .particle_phase.clustering import find_phases, plot_phases
# weights
from .spatial_weights import kernels
from .spatial_weights.resolution import calc_half_width, calc_cutoff
from .spatial_weights.hashtable_search import make_hash_table, hash_table_search
from .spatial_weights.utils import integration_scalar, trapezoidal_integration, compute_dist_along_branch
# particle-node correspondence
from .neighbour_search.grid_particle_search import particle_node_match, calc_displacement
from .neighbour_search.periodic import resolve_simulation_box, check_particles_in_box, periodic_images
# grid generation
from .grid_generation import regular_cuboid 
# handle data
from .data_handle.contacts.particle_mapper import map_contact_data
from .data_handle.contacts.qualitycheck import duplicates
from .data_handle.contacts import boundaries
from .data_handle.particles.particle_stats import d50_calc 
# coordination number
from .data_handle.contacts.complete import coordination_number
# computing fields
from .macroscopic_fields.gridded import dispatcher 
from .macroscopic_fields.gridded import secondary
from .macroscopic_fields.gridded import scalars
from .macroscopic_fields.gridded import sff
from .macroscopic_fields.sliced import granular_temperature as sliced
from .macroscopic_fields.gridded import derived_fields
from .macroscopic_fields.gridded.derived_fields import PHASE_INDEPENDENT_FIELDS, PRIMARY_FIELDS, PRIMARY_EXPORT_FLAGS, H5_ONLY_FIELDS
# time averaging
from .time_average.accumulator import TimeAverageAccumulator
# data writing
from .data_write.h5.writer import H5XarrayManager
from .data_write.h5.attributes import output_attributes
from .data_write.vtkhdf.writer import VTKHDFWriter
 
 
# supress warnings 
np.seterr(invalid='ignore')

# Coarse Graining Class
class CoarseGraining: 

    """
    Encapsulates the coarse graining process, including initialization, 
    configuration, data sampling, phase identification, grid generation, 
    and field computation.
   

    Inputs
    ------
    particle_path : str
        Path to the particle data files.
    contacts_path : str
        Path to the contact data files.
    output_path : str
        Path where the output files will be saved.
    start_timestep : int
        The starting timestep for the simulation.
    end_timestep : int
        The ending timestep for the simulation.
    dt_time_step : int          
        The time step interval for the simulation.
    DEM_keymap : dict
        Mapping DEM data keys to their variable names.
    grid_info : dict
        Grid information such as dimensions, axes, and ranges.
    weight_function : str
        Type of weight function to use for coarse graining. It can be one of the following: 'Gaussian', 'Lucy', 'HeavySide'.
    fields_to_export : dict
        Fields to be exported.
    simulation_box : list of 3 entries, optional
        Limits of the DEM simulation box, [(xmin, xmax), (ymin, ymax), (zmin, zmax)], with None for an
        axis whose limits are not given. Required on every periodic axis (see ``grid_info``), where it
        sets the period of the domain; not used on the other axes. Default is None.
    time_average : bool
        Whether to perform time averaging of the computed fields.
    ignore_phases : bool
        Whether to ignore particle phases in the coarse graining process. If True, all particles are treated as a single phase.  
    vkthdf_output : bool, optional
        Whether to output VTKHDF files. Default is True.
    h5_output : bool, optional
        Whether to output H5 files. Default is True.
    search_sampling_factor : int, optional
        Factor to control the sampling rate for neighbor search. It is the factor that divides the first significant figure of the search space. Default is 1000.
        For a roubust benchmarking at different w/d ratios, use a higher value like 10'000. 
    velocity_gradient_method : str, optional
        Method to calculate velocity gradient. It can be either "finite_difference" or "least_squares". Default is "finite_difference". The "finite_difference" method calculates the velocity gradient using finite difference approximations, while the "least_squares" method uses a least squares approach to fit a velocity gradient tensor to the velocity field.
    walls_path : str or list of str, optional
        Path(s) to the files of the contacts between the particles and the walls (one row per contact, see
        :func:`pysammos.data_read.lammps.point_data.walls`), e.g. one file per LAMMPS fix wall/gran. Default is None (no walls).
        With the key ``Fixed_Particle`` of ``DEM_keymap``, which flags fixed particles (e.g. a rough base; LAMMPS and MFiX), it sets the
        boundaries of the flow (see :mod:`pysammos.data_handle.contacts.boundaries`): the boundaries carry no mass, their
        contacts with the particles enter the contact stress and the boundary force density ``boundary_force_density``.
    contact_search : str, optional
        How the contacts are matched to the grid points: "centre", by the centre of the particle (within the cutoff c),
        or "branch", by any point of the branch from the centre to the contact point (within c), so that the contact
        stress takes every contact whose branch crosses the kernel support. Default is None: "branch" with boundaries
        (needed for the momentum balance with the boundary force density to hold exactly), "centre" otherwise.
    branch_integration_points : int, optional
        Number of points of the trapezoidal integration of the kernel along the branch vectors (contact stress,
        fabric tensor and contact moments). Default is 10.


    """
    def __init__(self, 
                 particle_path:str, contacts_path:str, output_path:str,
                 start_timestep:int, end_timestep:int, dt_time_step:int, t_pad:int,
                 DEM_software:str,
                 DEM_keymap:dict,
                 grid_info:dict,
                 weight_function:str, 
                 fields_to_export:dict, 
                 simulation_box:list = None,
                 time_average:bool = False,
                 export_primary_fields:bool = True,
                 ignore_phases:bool = True,
                 vkthdf_output:bool = True,
                 h5_output:bool = True,
                 search_sampling_factor:int = 1000,
                 velocity_gradient_method:str = "finite_difference",
                 walls_path = None,
                 contact_search:str = None,
                 branch_integration_points:int = 10):
       
        # data info
        self.particle_path = particle_path
        self.contacts_path = contacts_path
        self.time_steps = np.arange(start_timestep, end_timestep+1, dt_time_step)#np.array([3, 10, 25, 50, 75, 100, 125, 150, 175])#np.arange(start_timestep, end_timestep+1, dt_time_step)
        self.t_pad = t_pad
        # DEM software
        self.DEM_software = DEM_software
        # DEM key mapping dictionary
        self.DEM_keymap = DEM_keymap
        # CG grid info dictionary
        self.grid_info = grid_info
        self.periodic = np.array([grid_info["x_axis_periodic"],
                                  grid_info["y_axis_periodic"],
                                  grid_info["z_axis_periodic"]], dtype=bool)
        # simulation box for periodic boundary conditions
        self.box_lo, self.box_hi = resolve_simulation_box(simulation_box, self.periodic)
        # CG smoothing function of choice
        self.weight_function = weight_function
        # custom outputs and their dependencies
        self.field_to_export = dict(fields_to_export)
        self.fields_to_compute = get_fields_to_compute(fields_to_export)
        # CG partial fields ignore
        self.ignore_phases = ignore_phases
        # time averaging
        self.time_average = time_average
        if self.time_average:
            # the accumulator needs the volume fraction (grain-size weights) and the mixture density
            self.fields_to_compute |= get_fields_to_compute({"volume_fraction": True, "density_mixture": True})
        # export primary fields (relevant for customisable post-hoc spatial averaging)
        self.export_primary_fields = export_primary_fields
        if self.export_primary_fields:
            self.fields_to_compute |= get_fields_to_compute({"volume_fraction": True, "density_mixture": True})
            for flag in PRIMARY_EXPORT_FLAGS:
                if flag in self.fields_to_compute:
                    self.field_to_export[flag] = True
        # create output path folder 
        self.output_path = output_path
        if not os.path.exists(self.output_path):
            os.makedirs(self.output_path)
            print(f"Output path created: {self.output_path}")
        else:
            print(f"Output path already exists: {self.output_path}")
        self.vkthdf_output = vkthdf_output
        self.h5_output = h5_output
        # particel search sampling factor for the weight function hash table search
        self.search_sampling_factor = search_sampling_factor
        # interpolation method to calculate the velocity fluctuation  
        self.velocity_gradient_method = velocity_gradient_method # "finite_difference" or "least_squares"
        # boundaries: walls and fixed particles
        self.walls_path = walls_path
        self.boundaries = walls_path is not None or DEM_keymap.get("Fixed_Particle") is not None
        if walls_path is not None and DEM_software != "lammps":
            raise ValueError("Wall contacts are only read from LAMMPS data for now (MFiX: use a rough base of fixed particles).")
        # contacts matched to the grid points by the particle centre or by any point of the branch
        if contact_search is None:
            contact_search = "branch" if self.boundaries else "centre"
        if contact_search not in ("centre", "branch"):
            raise ValueError("Invalid contact_search input in CoarseGraining class: choose from 'centre' or 'branch'.")
        self.contact_search = contact_search
        # number of integration points along the branch vectors
        self.branch_integration_points = int(branch_integration_points)
        if self.branch_integration_points < 2:
            raise ValueError("branch_integration_points must be at least 2.")

    def data_sampling(self)-> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """
            Load the particle data for the first time step to obtain particle data.

            Outputs
            -------
            BoundsData_t0 : np.ndarray, shape (3, 2)
                The bounds of the particle data for the first time step.
            Diameter_t0 : np.ndarray, shape (N,)
                The diameters of the particles for the first time step.
            Density_t0 : np.ndarray, shape (N,)
                The densities of the particles for the first time step.
            Mass_t0 : np.ndarray, shape (N,)
                The masses of the particles for the first time step.
            GlobalID_t0 : np.ndarray, shape (N,)
                The global IDs of the particles for the first time step.

            **It generates the following attributes:**
            
            BoundsData_t0 : np.ndarray, shape (3, 2)
                The bounds of the particle data for the first time step.
            file_type : str
                The file type of the particle data files.
        """
        print("Sampling data for the first time step to obtain particle properties and bounds ... ")


        self.BoundsData_t0, Diameter_t0, Density_t0, Mass_t0, GlobalID_t0 = dispatch_read_t0(self.DEM_software, self.DEM_keymap, self.particle_path, self.time_steps, self.t_pad)
        
        return self.BoundsData_t0, Diameter_t0, Density_t0, Mass_t0, GlobalID_t0
    
    def get_particle_size_statistics(self, diameter_t0:np.ndarray, mass_t0:np.ndarray) -> Tuple[float, float]:

        """
        Calculate particle size statistics based on particle diameter and mass.

        Inputs
        ------
        diameter_t0 : np.ndarray, shape (N,)
            The particle diameters.
        mass_t0 : np.ndarray, shape (N,)
            The particle masses.

        **It generates the following attributes:**

        d43 : float
            The volume-weighted mean diameter.
        d32 : float
            The surface-weighted mean diameter.
        dmax : float
            The maximum particle diameter.
        drms : float
            The root mean square diameter.
        d50 : float
            The median particle size.

        
        """
        
        # Sort the diameter and mass arrays based on the diameter
        sorted_indices = np.argsort(diameter_t0)
        diameter_t0_sort = diameter_t0[sorted_indices]
        mass_t0_sort = mass_t0[sorted_indices] 
        sizes , counts = np.unique(diameter_t0_sort, return_counts=True) # count unique particle sizes

        # Calculate the diameter statistics
        self.dmax = np.max(sizes) # calculate maximum particle size
        self.d43 = np.sum(counts*sizes**4)/np.sum(counts*sizes**3) # calculate volume-weighted mean diameter
        self.d32 = np.sum(counts*sizes**3)/np.sum(counts*sizes**2) # calculate surface-weighted mean diameter
        self.drms = np.sqrt(np.sum(counts*sizes**2)/np.sum(counts)) # calculate root mean square diameter        
        self.d50 = d50_calc(diameter_t0_sort, mass_t0_sort) # calculate median particle size

    def get_particle_phases(self, diameter_t0:np.ndarray, density_t0:np.ndarray, 
                            global_id:np.ndarray, n_max_phases = 6, plot=True):
        """
        Obtain particle phases based on diameter and density of a given time step (e.g., 0).

        Inputs
        ------
        diameter_t0 : np.ndarray, shape (N,)
            The particle diameters. Sorted by global ID.
        density_t0 : np.ndarray, shape (N,)
            The particle densities. Sorted.
        global_id : np.ndarray, shape (N,)
            The global IDs of the particles. Sorted by global ID.
        n_max_phases : int, optional
            The maximum number of phases to find. Default is 6.
        plot : bool, optional
            Whether to plot the phases. Default is True.

        **It generates the following attributes:**

        phases : np.ndarray, shape (M, 2)
            The identified phases, each represented by a tuple of (diameter, density).
        Phase_Array : np.ndarray, shape (N,)
            An array indicating the phase of each particle (e.g., [0, 1, 2, ...]).
        cg_calc_mode : str
            The coarse graining calculation mode, either "Monodisperse" or "Polydisperse".
        
        """
        # raise error if self.d32 is not defined because it depends on running get_particle_size_statistics first
        if not hasattr(self, 'd32'):
            raise ValueError("d32 is not defined. Please run get_particle_size_statistics first.") 

        # IGNORE phases
        if self.ignore_phases:
            self.phases = np.array([[self.d32,density_t0.mean()]]) # use mean density and d50 as phase
            print("Ignoring phases. Using mean density and d50 as phase.")
            self.Phase_Array = None
            self.cg_calc_mode = "Monodisperse"
        
        # find different phases via clustering
        else: 
            self.phases, phase_array = find_phases(diameter_t0, density_t0, n_max_phases) # find the phases and phase array
            if plot:
                plot_phases(diameter_t0, density_t0, self.phases, phase_array)
            # particle phase array 
            if len(self.phases) == 1: # if only one phase is found
                self.cg_calc_mode = "Monodisperse"
                self.Phase_Array = None
            elif len(self.phases) > 1: # if multiple phases are found
                self.cg_calc_mode = "Polydisperse"
                self.Phase_Array = phase_array[np.argsort(global_id)] # sort the phase array by global ID

    def set_resolution(self, average_diameter:float, w_mult = 0.75):
        """
        Set the resolution for coarse graining based on the average particle diameter.

        Inputs
        ------
        average_diameter : float
            The average particle diameter. Can be any representative diameter: d50, d32, d43, or drms.
        w_mult : float, optional
            The multiplier for the half-width of the smoothing kernel. Default is 0.75.

        **It generates the following attributes:**

        w : float
            The half-width of the smoothing kernel.
        c : float
            The cutoff distance for the smoothing kernel.

        """
        self.w = calc_half_width(average_diameter, w_mult) # calculate the half width
        self.c = calc_cutoff(self.w, self.weight_function) # calculate the cutoff distance

    def generate_grid(self):

        """
        Generate the CG grid based on the provided grid information. 
        It takes into account the smoothing length calculated in :func:`set_resolution`.

        **It generates the following attributes:**

        GridPoints : np.ndarray, shape (N, 3)
            The grid points coordinates for the coarse graining.
        Nodes : np.ndarray, shape (D1, D2, D3)
            The grid nodes, where D1, D2, and D3 are the number of nodes in each dimension of the grid.
        Spacing : np.ndarray, shape (3,)
            The spacing between grid points in each dimension.
        Ranges : np.ndarray, shape (3, 2)
            The ranges of the grid in each dimension, calculated from the bounds of the particle data.
    
        """
                 
        if not hasattr(self, 'BoundsData_t0'):
            raise ValueError("BoundsData_t0 is not defined. Please run data_sampling first.")
        if not hasattr(self, 'dmax'):
            raise ValueError("dmax is not defined. Please run get_particle_size_statistics first.")
        if not hasattr(self, 'c'):
            raise ValueError("c is not defined. Please run set_resolution first.")
    
        # generate the grid
        self.GridPoints, self.Nodes, self.Spacing, self.Ranges = regular_cuboid.Grid_Generation(
                                                                        smoothing_length=self.c, 
                                                                        particle_bounds=self.BoundsData_t0, 
                                                                        grid_dimensions=self.grid_info["grid_dimension"], 
                                                                        grid_axes=self.grid_info["grid_axes"],
                                                                        max_particle_diameter=self.dmax,
                                                                        automatic_range=self.grid_info["automatic_grid"],
                                                                        custom_grid_range=[self.grid_info["x_min"], self.grid_info["x_max"],
                                                                                        self.grid_info["y_min"], self.grid_info["y_max"],
                                                                                        self.grid_info["z_min"], self.grid_info["z_max"]],
                                                                        custom_grid_transects=[self.grid_info["x_transect"], 
                                                                                               self.grid_info["y_transect"], 
                                                                                               self.grid_info["z_transect"]]).Generate()
    
    def fields_in_time(self): 
        """

        Calculate coarse-grained fields over time steps. This method performs the following steps for each time step:

        1. Load particle and contact data for the current time step, using the :func:`_load_data` method.
        2. Compute coarse-grained fields based on the loaded data, using the :func:`_fields_single_time` method.
        3. Write the computed results to .h5 and .VTKHDF files, using the :func:`_write_results` method.

        4. If ``time_average`` is True, the primary fields of every time step are added to a
        :class:`TimeAverageAccumulator`, and the time averages are written at the end (:func:`_write_time_average`).
 
        
        """

        if not hasattr(self, 'GridPoints'):
            raise ValueError("GridPoints is not defined. Please run generate_grid first.")
        
        if not hasattr(self, 'Phase_Array'):
            raise ValueError("Phase_Array is not defined. Please run get_particle_phases first.")
                                                                 
        print(" "); print("-------------------- Calculating Coarse Grained Fields --------------------"); print(" ")

        acc = TimeAverageAccumulator() if self.time_average else None # fresh sum for every call  

        # time loop 
        for t in range(len(self.time_steps)):
            print(f"---> Time step {t}: time {self.time_steps[t]:04d} ................................................")
            time_of_timestep = self.time_steps[t]
            time_start = time.time()
            # ========================================================================
            
            # standard single time step CG calculation
            data = self._load_data(time_of_timestep); print("... data loaded") # Read the data for the current time step
            results, primary = self._fields_single_time(data) # Calculate the CG fields for that time step
            self._write_results(results, t, time_of_timestep); print("... results written") # Write the results to .h5 and .VTKHDF files

            # load to TimeAverageAccumulator if specified
            if acc is not None:
                acc.add(primary, time_of_timestep)
                print("... primary fields added to time average accumulator")

            # sliced granular temperature if specified
            if self.field_to_export.get("granular_temperature_slices", True):
                slices, slice_positions = self._export_granular_temperature_sliced(data, t, time_of_timestep)
                if acc is not None: # load sliced granular temperature to TimeAverageAccumulator if specified
                    acc.add_slices(slices, slice_positions)
                        
            # ========================================================================           
            time_end = time.time()
            print(f">> time step {t} took {time_end - time_start} to run."); print("  ")

        # export (calc mean and write) time average if specified
        if acc is not None:
            self._export_time_average(acc)
    
    def _load_data(self, time_of_timestep:int) -> dict:
        """
        Load particle and contact data for a given timestep.

        Inputs
        ------
        time_of_timestep : int
            The timestep for which to load the data.

        Outputs
        -------
        data : dict
            A dictionary containing the loaded particle and contact data containing the following fields:
        Position : np.ndarray (N, 3)
            The positions of the particles.
        Velocity : np.ndarray (N, 3)
            The velocities of the particles.
        Diameter : np.ndarray (N,)
            The diameters of the particles.
        Density : np.ndarray (N,)
            The densities of the particles.
        Volume : np.ndarray (N,)
            The volumes of the particles.
        Mass : np.ndarray (N,)
            The masses of the particles.
        Coordination_Number : np.ndarray (N,)
            The coordination numbers of the particles.
        Position_i : np.ndarray (M, 3)
            The positions of the particles involved in contacts.
        Force_i : np.ndarray (M, 3)
            The forces acting on the particles involved in contacts.
        BranchVector_i : np.ndarray (M, 3)
            The branch vectors of the contacts.
        CenterToCenterVector_LL : np.ndarray (M, 3)
            The center-to-center vectors of the contacts.
        Volume_i : np.ndarray (M,)
            The volumes of the particles involved in contacts.
        PhaseArray_i : np.ndarray (M,)
            The phase array of the particles involved in contacts.
        d_inContact_mean : float
            The mean distance of particles in contact.
        Boundary_i : np.ndarray (M,) or None
            True for the contacts with a wall or a fixed particle; None without boundaries.
            With boundaries, the particle data holds the flowing particles only, and the contact data
            their contacts, boundary contacts included (see :func:`boundaries.add_boundaries`).

        """
        print("Loading data ... ")
        # # Load particle data ==========================================================
        particle_data, contact_data = dispatch_read(self.DEM_software, self.DEM_keymap, self.particle_path, self.contacts_path, time_of_timestep, self.t_pad)
        Position, Global_ID, Velocity, Diameter, Density, Volume, Mass, Coordination_Number, bounds_t, Fixed = particle_data
        Particle_i_og, Particle_j_og, F_ij_og, Contact_ij_og = contact_data
        # phases of all particles: the phases are found for the flowing particles only
        Phase_Array_all = self.Phase_Array if Fixed is None else boundaries.phases_of_all_particles(self.Phase_Array, Fixed)
        
        # Handle contact data
        check_particles_in_box(bounds_t, self.box_lo, self.box_hi, self.periodic, tolerance=getattr(self, "dmax", 0.0))
        Ranges_t = np.where(self.periodic, self.box_hi - self.box_lo, np.inf)  # only used on periodic axes
        Particle_i, Particle_j, F_ij, Contact_ij = duplicates.delete(Particle_i_og, Particle_j_og, F_ij_og, Contact_ij_og) # remove duplicates 
        
        Position_i, Force_i, BranchVector_i, CenterToCenterVector_LL_dup, Volume_i, Phase_Array_i_t, d_inContact_mean = map_contact_data(
        Global_ID, Position, Diameter, Density, Volume, 
        Particle_i, Particle_j, F_ij, Contact_ij,
        ModelAxesRanges=Ranges_t, AxesPeriodicity=self.periodic, 
        Return_Volume=True, Particle_Phase_Array_t=Phase_Array_all)
        print("  Contact data loaded and mapped")
        # calculate coordination number
        if "coordination_number" in self.fields_to_compute:
            if Coordination_Number is None:
                print("  Coordination number not provided. Calculating it.")
                Coordination_Number, _ = coordination_number.count(np.concatenate((Particle_i.astype(np.int64), Particle_j.astype(np.int64))),Global_ID.astype(np.int64))
                Coordination_Number = Coordination_Number.astype(np.int32)
                
            else:
                Coordination_Number = Coordination_Number.astype(np.int32)
        else:
            print("  Coordination number not required. Skipping its calculation.")
            Coordination_Number = None
        # ================================================================================
        data = {
            # particle data
            "Position": Position,
            "Velocity": Velocity,
            "Diameter": Diameter,
            "Density": Density,
            "Volume": Volume,
            "Mass": Mass,
            "Phase_Array": self.Phase_Array,
            "Coordination_Number": Coordination_Number,
            # contact data
            "Position_i": Position_i,
            "Force_i": Force_i,
            "BranchVector_i": BranchVector_i,
            "CenterToCenterVector_LL": CenterToCenterVector_LL_dup,
            "Volume_i": Volume_i,
            "PhaseArray_i": Phase_Array_i_t,
            "d_inContact_mean": d_inContact_mean,
            "Boundary_i": None
            }
        # boundaries: keep the flowing particles and their contacts, add the wall contacts
        if self.boundaries:
            walls = None
            if self.walls_path is not None:
                walls = dispatch_read_walls(self.DEM_software, self.DEM_keymap, self.walls_path, time_of_timestep, self.t_pad)
            data = boundaries.add_boundaries(data, Global_ID, Particle_i, Particle_j, Fixed=Fixed, walls=walls,
                                             ModelAxesRanges=Ranges_t, AxesPeriodicity=self.periodic,
                                             Phase_Array_all=Phase_Array_all)
            print(f"  Boundary contacts: {np.count_nonzero(data['Boundary_i'])}")
        # Flush or delete the of contact data
        del Particle_i, Particle_j, F_ij, Contact_ij, Particle_i_og, Particle_j_og, F_ij_og, Contact_ij_og
        return data

    def _fields_single_time(self, data:dict) -> dict:
        """

        Calculate coarse-grained fields for a single time step. This method performs the following steps:

        1. Assign particles to grid nodes using the `_assign_particles_to_grid_nodes` method.
        2. Compute weights for particles and contacts using the `_compute_weights` method.
        3. Compute the primary coarse-grained fields based on the dependencies defined in `field_dependencies.py` 
           using the :func:`_compute_primary_fields` method.
        4. Compute secondary fields based on the primary fields using the :func:`_compute_derived_fields` method. 

        Inputs
        ------
        data : dict
            A dictionary containing the particle and contact data for the current 
            time step returned by :func:`_load_data`.
        Outputs
        -------
        cg_fields : dict
            A dictionary containing the coarse-grained fields, specified in :func:`fields_to_export`, 
            computed for the current time step
        primary : dict  
            A dictionary containing the primary coarse-grained fields computed for the current time step, 
            which are used to compute the secondary fields.
            
        """
        
        # 1. assign particles to grid nodes
        particle_to_grid_map = self._assign_particles_to_grid_nodes(data) ; print("... particles assigned to grid nodes")
        # 2. compute weights for particles and contacts
        weights_particle, weights_integral, weights_boundary = self._compute_weights(particle_to_grid_map, data); print("... weights computed")
        # 3. compute primary coarse-grained fields (+ velocity and its gradient, needed for the kinetic tensor)
        primary, velocity_fields = self._compute_primary_fields(data, particle_to_grid_map, weights_particle, weights_integral, weights_boundary)
        # 4. compute derived fields and select those to export
        cg_fields = self._compute_derived_fields(primary, velocity_fields); print("... fields computed")

        return cg_fields, primary
    
    def _write_results(self, results_timestep:dict, time_step:int, time_of_timestep:int,
                       label:str = None, attrs:dict = None):
        """
        Write the computed coarse-grained fields to .h5 and .VTKHDF files
        for a given time step  in the specified output path.
 
        Inputs
        ------
        results_timestep : dict
            A dictionary containing the coarse-grained fields computed for the current time step, returned by :func:`_fields_single_time`.
        time_step : int
            The index of the current time step in the simulation.
        time_of_timestep : int
            The actual time value corresponding to the current time step as given in :func:`time_steps`.
        label : str, optional
            If None (default), the time step is appended to the time series CG_{weight_function}_{cg_calc_mode}.h5
            and written to CG_{weight_function}_{cg_calc_mode}_{time:04d}.vtkhdf.
            If given (e.g. "time_averaged"), the results are written as a standalone snapshot to
            CG_{weight_function}_{cg_calc_mode}_{label}.h5 / .vtkhdf, replacing any existing .h5 file.
        attrs : dict, optional
            Attributes stored on the root of the .h5 file (e.g. the time steps averaged).
 
        Notes
        -----
            The output files are written in both .h5 and .VTKHDF formats,
            allowing for easy access and visualization of the coarse-grained data.
            The .h5 file contains the coarse-grained positions and phases (if applicable),
            while the .VTKHDF file contains the coarse-grained fields in a format suitable for visualization
            using VTK-compatible software. The output files are named according to the weight function and coarse-graining calculation mode.
            For example, if the weight function is "Gaussian" and the calculation mode is "Monodisperse",
            the output files will be named "CG_Gaussian_Monodisperse.h5" and "CG_Gaussian_Monodisperse_0001.vtkhdf".
            If the calculation mode is "Polydisperse", the output files will include phase information
            in their names, such as "CG_Gaussian_Polydisperse_Phase_1.vtkhdf".
 
        """
        base = f"{self.output_path}CG_{self.weight_function}_{self.cg_calc_mode}"
        if label is None:   # time series
            h5_name, vtk_path = f"{base}.h5", f"{base}_{time_of_timestep:04d}"
            new_file = (time_step == 0)
        else:               # standalone snapshot
            h5_name, vtk_path = f"{base}_{label}.h5", f"{base}_{label}"
            new_file = True
 
        print(f"Writing results for {label or f'timestep {time_of_timestep}'}...")
 
        # write .h5 files
        if self.h5_output:
            if label is not None and os.path.exists(h5_name):
                os.remove(h5_name)   # update_h5py_file appends, so stale data would otherwise persist
            manager = H5XarrayManager(h5_name)
            if new_file: # Only add positions and phases for a new file
                manager.add_positions(self.GridPoints)
                if self.cg_calc_mode == "Polydisperse":
                    phase_labels = ["Bulk"] + [f"Phase_{p}" for p in self.phases]
                    manager.add_phases(phase_labels)
            manager.update_h5py_file(results_timestep, dim_index=time_step, dim_value=time_of_timestep, dim_name="time")
            if new_file:
                manager.add_attrs(output_attributes(
                    results_timestep, primary_names=list(PRIMARY_FIELDS) + ["fluctuation_weight"],
                    export_primary_fields=self.export_primary_fields, cg_calc_mode=self.cg_calc_mode,
                    phases=self.phases, grid_dimension=self.grid_info["grid_dimension"],
                    nodes=self.Nodes, spacing=self.Spacing))
            if attrs:
                manager.add_attrs(attrs)
 
        # write .VTKHDF files
        if self.vkthdf_output:
            results_timestep = {k: v for k, v in results_timestep.items() if k not in H5_ONLY_FIELDS}
            writer = VTKHDFWriter(node_dimensions=self.Nodes,
                            node_spacing=self.Spacing,
                            origin=self.GridPoints[0,:],
                            path=vtk_path)
            if self.cg_calc_mode == "Monodisperse":
                writer.write(data_dict=results_timestep)
            elif self.cg_calc_mode == "Polydisperse":
                writer.write_polydisperse(data_dict=results_timestep,
                                          n_phases=len(self.phases)+1,
                                          phase_indepen_field_names=PHASE_INDEPENDENT_FIELDS)
                
    def _assign_particles_to_grid_nodes(self, data:dict) -> dict:
        """
        Assign particles to grid nodes and calculate displacements and distances.
        This method performs the following steps:

            1. Match particles to grid points using a kd-tree function.
            2. Calculate the displacement and distance between particles and grid points.

        Inputs
        ------
        data : dict
            A dictionary containing the particle and contact data for the current time step, 
            returned by `_load_data`.
        Outputs
        -------
        particle_map : dict
        A dictionary containing the following keys:

            - grid_ind_p: np.ndarray, shape (N,), Indices of the grid points corresponding to particles.
            - part_ind_p: np.ndarray, shape (N,), Indices of the particles corresponding to grid points.
            - r_ri: np.ndarray, shape (N, 3), Displacement vectors from grid points to particles.
            - r_ri_dist: np.ndarray, shape (N,), Distances from grid points to particles.
            - grid_ind_c: np.ndarray, shape (M,), Indices of the grid points corresponding to contacts.
            - part_ind_c: np.ndarray, shape (M,), Indices of the contacts corresponding to grid points.
            - r_ri_c: np.ndarray, shape (M, 3)
                Displacement vectors from grid points to contacts.

        Notes
        -----
            This method uses the `particle_node_match` function to find the nearest grid points for each particle and contact.
            It also calculates the displacement vectors and distances between the grid points and the particles or contacts.
            The results are stored in a dictionary for further processing.
            The grid points are generated based on the bounds of the particle data and the specified grid dimensions and axes.
            The grid points are used to assign particles and contacts to the grid nodes, allowing for coarse graining of the data.
            The method prints progress messages to indicate the status of the matching and calculation processes.
            The method assumes that the grid points have already been generated and stored in `self.GridPoints`.    
            The method is designed to handle both particle and contact data, allowing for a comprehensive coarse graining process.  


        """

        print(f"Matching particles to grid points ...")
        if self.periodic.any():
            print(f"  Periodic axes: {', '.join(a for a, p in zip('xyz', self.periodic) if p)}")
 
        def match(positions, cutoff):
            """Neighbours within cutoff of every grid node, with periodic images; indices of original rows."""
            positions_ext, original = periodic_images(positions, self.box_lo, self.box_hi,
                                                      self.periodic, cutoff)
            start_ind, ext_ind = particle_node_match(self.GridPoints, positions_ext, cutoff)  # kd-tree function
            r_ri, r_ri_dist = calc_displacement(self.GridPoints, positions_ext, start_ind, ext_ind)  # displacement to the (image) position
            return start_ind, original[ext_ind].astype(np.int32), r_ri, r_ri_dist

        # particle data .........................................
        grid_ind_p, part_ind_p, r_ri, r_ri_dist = match(data["Position"], self.c)
        # contact data ...........................................
        # by the particle centre (within c), or by any point of the branch (centre within c + the longest branch)
        cutoff_c = self.c
        if self.contact_search == "branch" and len(data["BranchVector_i"]) > 0:
            cutoff_c = self.c + float(np.max(np.linalg.norm(data["BranchVector_i"], axis=1)))
        grid_ind_c, part_ind_c, r_ri_c, _ = match(data["Position_i"], cutoff_c)
 
        return {
            "grid_ind_p": grid_ind_p,
            "part_ind_p": part_ind_p,
            "r_ri": r_ri,
            "r_ri_dist": r_ri_dist,
            "grid_ind_c": grid_ind_c,
            "part_ind_c": part_ind_c,
            "r_ri_c": r_ri_c
        }

    def _compute_weights(self, particle_map:dict, data:dict) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:

        """
        Compute the weights for particles and contacts based on the specified weight function.
        
        Inputs
        ------
        particle_map : dict
            A dictionary containing the particle and contact data for the current time step,
            returned by :func:`_assign_particles_to_grid_nodes`.
        data : dict
            A dictionary containing the particle and contact data for the current time step,
            returned by :func:`_load_data`.

        Outputs
        -------
        W_p : np.ndarray, shape (N,)
            The weights for particles, where N is the number of particles.
        Wint_c : np.ndarray, shape (M,)
            The integral of the weights for contacts, computed using trapezoidal integration,
            where M is the number of contacts.
        W_b : np.ndarray, shape (M,) or None
            The weights at the contact points of the contacts with the boundaries (walls and fixed particles),
            zero for the other contacts; None without boundaries.

        Notes
        -----
            This method uses the specified weight function (Gaussian, Lucy, or HeavySide) to compute
            the weights for particles and contacts. The weights are computed based on the distances
            between the grid points and the particles or contacts.
            The method first selects the appropriate weight function based on the `weight_function` attribute.
            It then creates a hash table for the weight function and uses it to compute the weights for
            particles and contacts. The weights for particles are computed using the distances from the grid points
            to the particles, while the weights for contacts are computed using the distances along the branch vectors
            of the contacts.
            The method also performs trapezoidal integration for the contact weights to obtain a single integral value
            for the contacts.   

        """

        print(f"Computing weights ...")
        # Select CG kernel
        if self.weight_function == "Gaussian":
            WeightFunc = kernels.gaussian
        elif self.weight_function == "Lucy":
            WeightFunc = kernels.lucy
        elif self.weight_function == "HeavySide":
            WeightFunc = kernels.heavySide
        else:
            raise ValueError("Invalid CG function: choose from 'Gaussian', 'Lucy', or 'HeavySide'.") 

        print(f"  Using {self.weight_function} kernel with cutoff {self.c} and search sampling factor {self.search_sampling_factor}")
        # Particle weights
        hash_table_p, stepsize_p = make_hash_table(WeightFunc, self.c, sensitivity=self.search_sampling_factor)
        W_p = hash_table_search(particle_map["r_ri_dist"], hash_table_p, stepsize_p)

        # Contact weights, along the branch from the particle centre (s = 0) to the contact point (s = 1)
        n_s = self.branch_integration_points
        s = integration_scalar(0, 1, n_s)
        dist_along_branch = compute_dist_along_branch(particle_map["r_ri_c"], s, data["BranchVector_i"], particle_map["part_ind_c"])
        hash_table_c, stepsize_c = make_hash_table(WeightFunc, self.c, sensitivity=self.search_sampling_factor)
        W_c = hash_table_search(dist_along_branch, hash_table_c, stepsize_c)
        if self.contact_search == "branch":
            W_c[dist_along_branch > self.c] = 0.0 # the hash table returns its last entry beyond the cutoff
        Wint_c = trapezoidal_integration(0, 1, n_s, W_c)

        # Boundary contact weights, at the contact point (s = 1) of the contacts with walls and fixed particles
        W_b = None
        if data.get("Boundary_i") is not None:
            W_b = W_c[-1] * data["Boundary_i"][particle_map["part_ind_c"]]

        return W_p, Wint_c, W_b

    def _compute_primary_fields(self, data:dict, g:dict, W_p:np.ndarray, Wint_c:np.ndarray, W_b:np.ndarray = None) -> Tuple[dict, dict]:
 
        """
        Compute the primary coarse-grained fields for a given time step that are specified in :func:`fields_to_compute`.
        Primary fields are kernel-weighted sums over particles or contacts; the fields derived from them
        are computed by :func:`_compute_derived_fields`.
 
        Inputs
        ------
        data : dict
            A dictionary containing the particle and contact data for the current time step,
            returned by :func:`_load_data`.
        g : dict
            A dictionary containing the particle mapping information, returned by :func:`_assign_particles_to_grid_nodes`.
        W_p : np.ndarray, shape (N,)
            The weights for particles, where N is the number of particles, computed in :func:`_compute_weights`.
        Wint_c : np.ndarray, shape (M,)
            The integral of the weights for contacts, where M is the number of contacts, computed in :func:`_compute_weights`.
        W_b : np.ndarray, shape (M,) or None
            The weights at the contact points of the boundary contacts, computed in :func:`_compute_weights`;
            None without boundaries (the boundary force density is then zero).

        Outputs
        -------
        primary_fields : dict
            The primary coarse-grained fields (keys ``derived_fields.PRIMARY_FIELDS``, None if not computed).
        velocity_fields : dict
            ``velocity`` and ``velocity_gradient`` (None if not computed). They are derived fields, but are
            needed here for the kinetic and fluctuation tensors, so they are passed on to :func:`_compute_derived_fields`
            instead of being computed twice.
 
        """
 
        print(f"Computing Coarse Graining fields...")
 
        # 1. Unpack data
        #Position = data["Position"] ; d_inContact_mean = data["d_inContact_mean"] ;  Position_i = data["Position_i"] 
        Velocity = data["Velocity"] ; Diameter = data["Diameter"] ; Density = data["Density"]; Mass = data["Mass"]; Volume = data["Volume"]
        Coordination_Number = data["Coordination_Number"] ; r_ri = g["r_ri"]
        Phase_Array_p = data["Phase_Array"] ; PhaseArray_i = data["PhaseArray_i"]
        Force_i = data["Force_i"];  BranchVector_i = data["BranchVector_i"]; 
        CenterToCenterVector_LL = data["CenterToCenterVector_LL"]; Volume_i = data["Volume_i"]; 
        grid_ind_p = g["grid_ind_p"] ; part_ind_p = g["part_ind_p"]
        grid_ind_c = g["grid_ind_c"] ; part_ind_c = g["part_ind_c"]
  
        # 2. Compute fields based on the fields to compute ..................................................................
        VolumeFraction_CG = DensityMixture_CG = MomentumDens_CG = Velocity_CG = VelocityBulk_CG = GradV_CG = None
        KineticTensor_CG = FluctuationTensor_CG = ContactTensor_CG = BoundaryForce_CG = None
        d43_CG = d32_CG = CoordinationNumber_rattlers = FabricTensor_Monodisperse_CG = SFFMoments_CG = None
 
        # volume fraction
        if "volume_fraction" in self.fields_to_compute:
            VolumeFraction_CG = dispatcher.scalar(W_p, part_ind_p, grid_ind_p, Volume, None, Phase_Array_p, self.cg_calc_mode)
            print('  volume fraction done')
 
        # density
        if "density_mixture" in self.fields_to_compute:
            DensityMixture_CG = dispatcher.scalar(W_p, part_ind_p, grid_ind_p, Mass, None, Phase_Array_p, self.cg_calc_mode)
            print('  mixture density done')
 
        # momentum density
        if "momentum_density" in self.fields_to_compute:
            MomentumDens_CG = dispatcher.vector(W_p, part_ind_p, grid_ind_p, Velocity, Mass,  Phase_Array_p, self.cg_calc_mode)
            print('  momentum density done')
 
        # velocity and its gradient (derived, but needed here for the kinetic tensor)
        if self.velocity_gradient_method not in ["finite_difference", "least_squares"]:
            raise ValueError("Invalid velocity_gradient_method input in CoarseGraining class: choose from 'finite_difference' or 'least_squares'.")
 
        if "velocity" in self.fields_to_compute:
            Velocity_CG = derived_fields.velocity_from_momentum(MomentumDens_CG, DensityMixture_CG)
            VelocityBulk_CG = derived_fields.bulk_velocity(Velocity_CG, self.cg_calc_mode)
            print('  velocity done')
 
        if "velocity_gradient" in self.fields_to_compute:
            if self.velocity_gradient_method == "least_squares":
                GradV_CG = secondary.compute_velgrad_leastsquares(W_p, part_ind_p, grid_ind_p, r_ri, Velocity, Mass, VelocityBulk_CG) # Velocity Gradient least squares
            elif self.velocity_gradient_method == "finite_difference":
                GradV_CG = derived_fields.velocity_gradient_fd(Velocity_CG, self.cg_calc_mode, self.Nodes, self.Spacing) # Velocity Gradient finite difference
            print('  velocity gradient done')
 
        # kinetic and fluctuation tensors (relative to the velocity field of this time step)
        if "kinetic_tensor" in self.fields_to_compute:
            KineticTensor_CG, FluctuationTensor_CG = dispatcher.kinetic_tensor(W_p, part_ind_p, grid_ind_p, r_ri, Velocity, Mass, VelocityBulk_CG, GradV_CG, Phase_Array_p, self.cg_calc_mode) # Kinetic tensor
            print('  kinetic tensor done')
 
        # contact tensor
        if "contact_tensor" in self.fields_to_compute:
            ContactTensor_CG = dispatcher.tensor(Wint_c, part_ind_c, grid_ind_c, Force_i, BranchVector_i, None, PhaseArray_i, self.cg_calc_mode)
            print('  contact tensor done')

        # boundary force density: force of the particles on the walls and fixed particles, at the contact points
        if "boundary_force_density" in self.fields_to_compute:
            if W_b is None: # no boundaries
                W_b = np.zeros_like(Wint_c)
            BoundaryForce_CG = dispatcher.vector(W_b, part_ind_c, grid_ind_c, -Force_i, None, PhaseArray_i, self.cg_calc_mode)
            print('  boundary force density done')
 
        # Volume-weighted mean diameter, d43, and Sauter mean diameter, d32
        if "d43" in self.fields_to_compute:
            d43_CG = scalars.mean_grainsize(W_p, part_ind_p, grid_ind_p, Diameter, n_flag=3)
            print('  d43 done')
        if "d32" in self.fields_to_compute:
            d32_CG = scalars.mean_grainsize(W_p, part_ind_p, grid_ind_p, Diameter, n_flag=2)
            print('  d32 done')
 
        # Coordination number
        if "coordination_number" in self.fields_to_compute:
            CoordinationNumber_rattlers = scalars.scalar_x_volume(W_p, part_ind_p, grid_ind_p, Coordination_Number)
            print('  Z done')
 
        # fabric tensor
        if "fabric_tensor" in self.fields_to_compute:
            l_i_mag = np.linalg.norm(CenterToCenterVector_LL, axis=-1) # calculate the magnitude of the branch vector
            l_i_normalised = CenterToCenterVector_LL / l_i_mag[:, np.newaxis]
            FabricTensor_Monodisperse_CG = dispatcher.tensor(Wint_c, part_ind_c, grid_ind_c, l_i_normalised, l_i_normalised, Volume_i, None, "Monodisperse")
            print('  frabric tensor done')
 
        # contact moments (normal, normal force and tangential force) for the stress-force-fabric friction
        if "sff_moments" in self.fields_to_compute:
            SFFMoments_CG = sff.coarse_grain_moments(Wint_c, part_ind_c, grid_ind_c, CenterToCenterVector_LL, Force_i, BranchVector_i)
            print('  SFF contact moments done')

        # 3. Return primary fields and the velocity fields already computed ................................................
        primary_fields = {
            "volume_fraction": VolumeFraction_CG,
            "density_mixture": DensityMixture_CG,
            "momentum_density": MomentumDens_CG,
            "kinetic_tensor": KineticTensor_CG,
            "fluctuation_tensor": FluctuationTensor_CG,
            "contact_tensor": ContactTensor_CG,
            "d43": d43_CG,
            "d32": d32_CG,
            "coordination_number": CoordinationNumber_rattlers,
            "fabric_tensor": FabricTensor_Monodisperse_CG,
            "sff_moments": SFFMoments_CG,
            "boundary_force_density": BoundaryForce_CG,
        }
        velocity_fields = {"velocity": Velocity_CG, "velocity_gradient": GradV_CG}
        return primary_fields, velocity_fields
    
    def _compute_derived_fields(self,  primary:dict, velocity_fields:dict = None) -> dict:
        """
        Compute the derived coarse-grained fields from the primary ones and select those to export.
        Used for every time step by :func:`_fields_single_time`, and for the time averages by
        :func:`_write_time_average`.
 
        Inputs
        ------
        primary : dict
            Primary coarse-grained fields, from :func:`_compute_primary_fields` or :meth:`TimeAverageAccumulator.mean`.
        velocity_fields : dict, optional
            ``velocity`` and ``velocity_gradient`` already computed for this time step by :func:`_compute_primary_fields`.
            If None (time averages), they are computed from ``primary``, the gradient by finite differences.
 
        Outputs
        -------
        cg_fields : dict
            A dictionary containing the coarse-grained fields specified in :func:`fields_to_export`.
        """
        fields = {**primary, **(velocity_fields or {})}
        fields = derived_fields.add_velocity_fields(fields, fields_to_compute=self.fields_to_compute,
                                                    cg_calc_mode=self.cg_calc_mode,
                                                    nodes=self.Nodes, spacing=self.Spacing)
        fields = derived_fields.compute_derived_fields(fields, fields_to_compute=self.fields_to_compute,
                                                       phases=self.phases, grid_info=self.grid_info)
        return derived_fields.select_exports(fields, self.field_to_export)
     
    def _export_time_average(self, acc:TimeAverageAccumulator):
        """
        Write the time averages of the coarse-grained fields to
        CG_{weight_function}_{cg_calc_mode}_time_averaged.h5 / .vtkhdf, and the time average of the sliced
        granular temperature, if computed, to CG_GranularTemperature_slices_time_averaged.h5. The time steps
        averaged are stored in the attribute ``time_steps_averaged`` of the .h5 files.
 
        Inputs
        ------
        acc : TimeAverageAccumulator
            The running sums of the primary fields over the time steps processed.
        """
        steps = acc.time_steps
        print(f"Writing time averages over {len(steps)} time steps ({steps[0]} to {steps[-1]}) ...")
        attrs = {"time_steps_averaged": steps}
 
        results = self._compute_derived_fields(acc.mean())  # derived fields from the averaged primary fields
        self._write_results(results, 0, int(steps[0]), label="time_averaged", attrs=attrs)
 
        if acc.has_slices:
            name = f"{self.output_path}CG_GranularTemperature_slices_time_averaged.h5"
            if os.path.exists(name):
                os.remove(name)
            manager = H5XarrayManager(name)
            manager.add_positions(acc.slice_positions)
            manager.update_h5py_file(acc.mean_slices(), dim_index=0, dim_value=int(steps[0]), dim_name="time")
            manager.add_attrs(attrs)
    
    def _export_granular_temperature_sliced(self, data:dict, time_step:int, time_of_timestep:int):
    
        """
        Write the sliced granular temperature results to .h5 files for a given time step.

        Inputs
        ------
        time_step : int
            The index of the current time step in the simulation.
        time_of_timestep : int
            The actual time value corresponding to the current time step as given in :func:`time_steps`.
        data : dict
            A dictionary containing the particle and contact data for the current time step,
            returned by :func:`_load_data`.

        Outputs
        -------
        slice_fields : dict
            The sliced granular temperatures of the time step (granular_temperature_Kamrin, granular_temperature_LAMMPS).
        positions : np.ndarray, shape (Nslices, 3)
            Positions of the slices.

        Notes
        -----
            The output files are written in .h5 format, allowing for easy access and visualization of the granular temperature data.
            The .h5 file contains the granular temperature values computed using both methods, named according to the weight function and coarse-graining calculation mode.
            For example, if the weight function is "Gaussian" and the calculation mode is "Monodisperse", 
            the output file will be named "CG_GranularTemperature_{weight_function}_{cg_calc_mode}.h5".
            The method prints progress messages to indicate the status of the writing process.

        """ 
        # get mass
        Mass = data["Mass"]
        Diameter = data["Diameter"]
        Density = data["Density"]
        Position = data["Position"]
        Velocity = data["Velocity"]
        # calculate slices only once and store as attributes
        if time_step == 0:
            self.Z_k, self.Z_k_m, self.m = sliced.calc_slices(
            y0=self.GridPoints[:,1].min(), 
            y1=self.GridPoints[:,1].max(), 
            dy=self.Spacing[1], 
            n=5
            )
        # use precalculated slices for subsequent timesteps
        GranularTemperature_KimKamrin20, GranularTemperature_LAMMPS, slices_y = sliced.granular_temperature(
            Z_k=self.Z_k, 
            Z_k_m=self.Z_k_m,
            W=self.Spacing[1], 
            n=5, 
            m=self.m,
            velocity_all=Velocity, 
            diam_all=Diameter, 
            density_all=Density, 
            mass_all=Mass, 
            particle_positions_all=Position
        )
       
        # positions of the slices: x and z in the middle of the grid range
        x_middle = np.full(len(slices_y), (self.GridPoints[:,0].min() + self.GridPoints[:,0].max()) / 2)
        z_middle = np.full(len(slices_y), (self.GridPoints[:,2].min() + self.GridPoints[:,2].max()) / 2)
        positions = np.column_stack((x_middle, slices_y, z_middle))
        slice_fields = {"granular_temperature_Kamrin": GranularTemperature_KimKamrin20,
                        "granular_temperature_LAMMPS": GranularTemperature_LAMMPS}
        # write .h5 files
        manager = H5XarrayManager(f"{self.output_path}CG_GranularTemperature_slices.h5")
        if time_step == 0: # Only add positions for the first time step
            manager.add_positions(positions)
        manager.update_h5py_file(slice_fields, dim_index=time_step, dim_value=time_of_timestep, dim_name="time")
        print(f"  File successfully written to {manager.filename}")
        
        return slice_fields, positions      

    def run(self, w_d_user=0.75):
        """
        Execute the full coarse-graining workflow.

        This method performs the following steps:
        
        1. Samples initial particle data and computes particle size statistics (:func:`data_sampling` and :func:`get_particle_size_statistics`).
        2. Identifies particle phases (:func:`get_particle_phases`).
        3. Sets the coarse-graining resolution (:func:`set_resolution`).
        4. Generates the grid (:func:`generate_grid`).
        5. Iterates over each time step to compute and write coarse-grained fields (:func:`_fields_single_time` and :func:`_write_results`).

        Inputs
        ------
        w_d_user : float
            The user-defined coarse-graining resolution specified as a multiple of the characteristic particle diameter (e.g., d50). This value is used to set the coarse-graining half-width (w)
        
        """
        print("Starting coarse-graining process...")
        # time the entire process
        time_start = time.time()

        # 1. Sample initial particle data
        bounds, diameter, density, mass, global_id = self.data_sampling()
        print("... initial particle data sampled")

        # 2. Compute particle size statistics
        self.get_particle_size_statistics(diameter, mass)
        print("... particle size statistics computed")

        # 3. Identify particle phases
        self.get_particle_phases(diameter, density, global_id)
        print("... particle phases identified")

        # 4. Set coarse-graining resolution
        self.set_resolution(average_diameter=self.d32, w_mult=w_d_user)
        print("... coarse-graining resolution set: w/d = ", self.w / self.d32)

        # 5. Generate grid
        self.generate_grid()
        print("... grid generated")

        # 6. Iterate over each time step    
        self.fields_in_time()

        time_end = time.time()
            
        print("Coarse-graining process completed, summary:")
        print(f">>> Number of grid points: {self.GridPoints.shape[0]}")
        print(f">>> Total run time: {time_end - time_start:.2f} seconds")
        cores = get_num_threads()
        print(f">>> Number of cores used:  {cores}")

    def sweep_CG_widths(self, w_d:np.ndarray, center:np.ndarray):

        """  
        Perform a sweep over different coarse-graining resolutions (w values) for a specified time step.
        This method iterates over a range of w values, computes the coarse-grained fields for each w, and writes the results to output files. The input w values are provided as an array of multiples of the characteristic particle diameter (here d43).
        It does not consider different particle phases; all particles are treated as belonging to a single phase.

        Inputs:
        -------
        w_d : np.ndarray
            An array of w/d values to sweep over, where w is the coarse-graining half-width and d is the characteristic particle diameter measure of choice
        center : np.ndarray
            A 3-element array specifying the center point around which to generate the grid of points.
    
               
        """      
        print("Starting coarse-graining resolution sweep...")
        
        # 1. Sample initial particle data
        bounds, diameter, density, mass, global_id = self.data_sampling()

        # 2. Compute particle size statistics
        self.get_particle_size_statistics(diameter, mass); print(f" >>> Particle size used: d32 = {self.d32}")

        # 3. Set to monodisperse mode for the sweep
        self.cg_calc_mode = "Monodisperse"
        self.phases = np.array([[self.d32, np.mean(density)]])  # single phase with d50 and mean density
        self.Phase_Array = None
    
        # 4. Set appropriate resolution
        self.set_resolution(self.d32) ; print("CG range: c = ", self.c)

        # 5. Generate (3D) grid
        n = 3 # Number of points per direction
        half = n // 2  
        offsets = (np.arange(n) - half) * self.c   # [-7c, ..., 0, ..., +7c]
        grid = np.meshgrid(offsets, offsets, offsets, indexing="ij")
        self.GridPoints =  np.stack(grid, axis=-1).reshape(-1, 3) + center 
        self.Nodes = (n,n,n) ; self.Spacing = (self.c, self.c, self.c)
        print(f" >>> Grid generated with {self.GridPoints.shape[0]} points.")
        idx = np.where(np.all(np.isclose(self.GridPoints, center, atol=1e-8), axis=1))[0]
        print(f" >>> Benchmark point index in grid: {idx[0]} at position {self.GridPoints[idx[0]]}")

        # 6. Load data of the specified time step
        t = self.time_steps[0]  
        data_t = self._load_data(t)

        # 7. Get values of w and c
        w_values = w_d * self.d32
        c_values = np.zeros_like(w_values)
        for i in range(len(w_values)): 
            c_values[i] = calc_cutoff(w_values[i], self.weight_function)
        c_d = c_values / self.d32 # added to match JP's benchmark models convention

        # 8. Iterate over c values
        for i in range(len(c_values)):
            self.c = c_values[i]
            print(f"       -> Processing c/d = {c_d[i]:.4f})") #print(f"       -> Processing w/d = {w_d[i]:.2f}")
            cg_fields_t, _ = self._fields_single_time(data_t)
                
            # write .h5 files 
            manager = H5XarrayManager(f"{self.output_path}w_sweep_{self.weight_function}.h5") 
            if i == 0: # Only add positions and phases for the first time step
                manager.add_positions(self.GridPoints)
            manager.update_h5py_file(cg_fields_t, dim_index=i, dim_value=c_values[i], dim_name="w") # added to match JP's convention #manager.update_h5py_file(cg_fields_t, dim_index=i, dim_value=w_values[i], dim_name="w")

        
            print("Coarse-graining resolution sweep completed.")