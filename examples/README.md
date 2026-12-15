# Example Data

The example dataset (~1.3GB) is not bundled with the package.
You can either:

1. Download the folder `data_examples.zip` manually from [Zenodo](https://zenodo.org/records/19351802) and place the `data_examples/` folder inside `examples/`

2. Let pysammos fetch it automatically by running the ``data_fetch.py`` script in this folder, or: 

    ```
    from pysammos.data import fetch_example_data
    fetch_example_data()

    ```

## Example Simulations

In this folder you will find the following example simulations

> **Note:** These examples are written for the latest version of Pysammos. If you're using an older version, please update first (`git pull` then `pip install -e .`).

1. Bedload transport:
    - 2D
    - non-spherical particles
    - polydisperse
    - DEM-CFD coupling
    - data analysis in Python

2. Erodible bed
    - 3D
    - spherical particles
    - polydisperse
    - no fluid
    - data analysis in Python

3. Impact cratering
    - 3D 
    - spherical particles
    - polydisperse
    - no fluid

4. Jannsen pile
    - 2D
    - spherical particles
    - polydisperse
    - no fluid
    - data analysis in Python

5. Magma conduit
    - 2D
    - non-spherical particles
    - monodisperse
    - viscous fluid
    
6. Lammps reading (aimed only for data load example)
    - 3D
    - granular assembly 
    - no fluid
7. MFiX rough base (`mfix_rough_base/`, coarse-graining up to the boundary)
    - 2D and 3D
    - spherical particles
    - chute flow over a rough base of fixed particles
    - no fluid
    - verification scripts (mass, momentum, base force, momentum balance)
