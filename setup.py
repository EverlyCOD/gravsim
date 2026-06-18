# gravsim
import numpy
import scipy

setup(
    name="gravsim",
    version="0.1.0",
    description="N-body gravitational simulation with Barnes-Hut on GPU",
    packages=find_packages(),
    python_requires=">=3.8",
    install_requires=[
        "numpy>=1.20",
        "scipy>=1.7",
        "matplotlib>=3.5",
    ],
    extras_require={
        "gpu": ["cupy-cuda12x>=12.0"],
        "hdf5": ["h5py>=3.0"],
    },
)
