"""
FOGS-FRONTLINE — legacy setuptools shim.

The canonical project metadata lives in pyproject.toml (PEP 621). This file
exists so that tooling which still invokes ``python setup.py`` (CI runners,
some research clusters) continues to work without surprise. All configuration
below is a thin adapter on top of ``pyproject.toml``; do not add duplicate
metadata here.
"""

from __future__ import annotations

import sys
from pathlib import Path

from setuptools import find_packages, setup

# ---------------------------------------------------------------------------
# Python version gate — fail fast with a helpful message
# ---------------------------------------------------------------------------
_MIN_PYTHON = (3, 10)
if sys.version_info < _MIN_PYTHON:
    sys.exit(
        f"FOGS-FRONTLINE requires Python >= {'.'.join(map(str, _MIN_PYTHON))}. "
        f"You are running {sys.version.split()[0]}. "
        "Please create a Python 3.10+ virtual environment and retry."
    )

# ---------------------------------------------------------------------------
# Read the canonical README for the long description
# ---------------------------------------------------------------------------
_HERE = Path(__file__).parent.resolve()
README_PATH = _HERE / "README.md"

long_description = (
    README_PATH.read_text(encoding="utf-8")
    if README_PATH.exists()
    else "Federated IDS for industrial networks — see project README."
)

# ---------------------------------------------------------------------------
# Runtime requirements fallback (authoritative list is in pyproject.toml)
# ---------------------------------------------------------------------------
_REQUIRED = [
    "numpy==1.26.4",
    "pandas==2.2.2",
    "scipy==1.14.0",
    "scikit-learn==1.5.1",
    "joblib==1.4.2",
    "torch==2.3.1",
    "flwr==1.9.0",
    "opacus==1.4.0",
    "phe==1.5.0",
    "shap==0.46.0",
    "matplotlib==3.9.1",
    "seaborn==0.13.2",
    "pyyaml==6.0.1",
    "omegaconf==2.3.0",
    "tqdm==4.66.4",
    "rich==13.7.1",
]

_EXTRAS = {
    "dev": [
        "pytest==8.3.2",
        "pytest-cov==5.0.0",
        "pytest-xdist==3.6.1",
        "hypothesis==6.108.4",
        "black==24.4.2",
        "isort==5.13.2",
        "ruff==0.5.5",
        "mypy==1.10.1",
    ],
    "notebooks": [
        "jupyterlab==4.2.3",
        "ipykernel==6.29.5",
    ],
}

# ---------------------------------------------------------------------------
# setup()
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    setup(
        name="fogs-frontline",
        version="1.0.0",
        description=(
            "Federated machine learning IDS for industrial network threat "
            "detection and intrusion prevention"
        ),
        long_description=long_description,
        long_description_content_type="text/markdown",
        author="Basharat Ali",
        author_email="basharatali@smail.nju.edu.cn",
        url="https://github.com/dezignator/fogs-frontline",
        license="MIT",
        python_requires=">=3.10",
        packages=find_packages(
            where=".",
            include=["src*", "scripts*"],
            exclude=["tests*", "docs*", "notebooks*"],
        ),
        include_package_data=True,
        package_data={"src": ["py.typed"]},
        install_requires=_REQUIRED,
        extras_require=_EXTRAS,
        entry_points={
            "console_scripts": [
                "fogs-full-pipeline=scripts.run_full_pipeline:main",
                "fogs-federated-train=scripts.run_federated_training:main",
                "fogs-evaluate=scripts.run_evaluation:main",
                "fogs-attack-sim=scripts.run_attack_simulation:main",
            ]
        },
        classifiers=[
            "Development Status :: 5 - Production/Stable",
            "Intended Audience :: Science/Research",
            "Topic :: Security",
            "License :: OSI Approved :: MIT License",
            "Programming Language :: Python :: 3.10",
            "Programming Language :: Python :: 3.11",
            "Programming Language :: Python :: 3.12",
        ],
        zip_safe=False,
    )
