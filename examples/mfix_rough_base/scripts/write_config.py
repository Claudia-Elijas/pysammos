"""Write the Pysammos config.ini of a chute case. Usage: python write_config.py 2d|3d RUNDIR t0 tf"""
import sys
dim, run, t0, tf = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
L = 0.04 if dim == "2d" else 0.01
ymax = 0.030 if dim == "2d" else 0.016
grid = f"""grid_dimension = 2
grid_axes = xy
automatic_grid = False
x_min = 0.0
x_max = {L}
y_min = -0.002
y_max = {ymax}
z_min = None
z_max = None
x_transect = None
y_transect = None
z_transect = 0.0
x_axis_periodic = True
y_axis_periodic = False
z_axis_periodic = False""" if dim == "2d" else f"""grid_dimension = 3
grid_axes = xyz
automatic_grid = False
x_min = 0.0
x_max = {L}
y_min = -0.002
y_max = {ymax}
z_min = 0.0
z_max = {L}
x_transect = None
y_transect = None
z_transect = None
x_axis_periodic = True
y_axis_periodic = False
z_axis_periodic = True"""
text = f"""# Pysammos: coarse-graining up to a rough base of fixed particles (MFiX-DEM, {dim.upper()} chute)
[paths]
particles_path = {run}/DES_
contacts_path = {run}/FC_
output_path = {run}/PysammosCG/

[timesteps]
t0 = {t0}
tf = {tf}
dt = 1
t_pad = 4

[smoothing_function]
type = Lucy

[flags]
partialignore = True

[key_mapping]
Global_ID = Particle_ID
Particle_Velocity = Velocity
Particle_Diameter = Diameter
Particle_Density = Density
Particle_Volume = Volume
Particle_Mass = Mass
Particle_Radius = None
Coordination_Number = None
Particle_i_ID = FORCE_CHAIN_GLOBAL_ID1
Particle_j_ID = FORCE_CHAIN_GLOBAL_ID2
Force_ij = FORCE_CHAIN_FC
Contact_ij = FORCE_CHAIN_CONTACT_POINT
# the base: particles kept fixed by usr1_des.f, flagged by DES_USR_VAR(1) = 1
Fixed_Particle = User_Defined_Var_1

[DEM_software]
name = mfix

[grid_info]
{grid}

[simulation_box]
x_range = 0, {L}
y_range = None
z_range = {'None' if dim == '2d' else f'0, {L}'}

[fields_to_export]
volume_fraction = True
density_mixture = True
momentum_density = True
velocity = True
kinetic_tensor = True
contact_tensor = True
total_stress_tensor = True
pressure = True
boundary_force_density = True
granular_temperature = False
granular_temperature_slices = False

[output_options]
vkthdf_output = True
h5_output = True
time_average = True
"""
open(f"{run}/config.ini", "w").write(text)
