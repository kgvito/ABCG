from setuptools import setup

setup(
    name="pyists",
    version="1.0",
    packages=["pyists"],
    entry_points={
        "console_scripts": ["pyists = pyists.cli.pyists_cli:main"],
    },
    install_requires=[
        "torch",
        "torchcde>=0.2.5",
        "numpy",
        "scipy",
        "scikit-learn",
        "pandas",
        "h5py",
        "tqdm",
    ],
    description="A simple Python CLI tool for time series analysis",
    author="vito",
    python_requires=">=3.6",
)