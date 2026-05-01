#!/bin/bash
# Setup script for the flood inundation environment using conda.

set -e

ENV_NAME="flood_inundation"
PYTHON_VERSION="3.12.3"
SCRIPT_DIR="$(dirname "$(readlink -f "$0")")"
CONDA_REQUIREMENTS="${SCRIPT_DIR}/1a_conda_requirements.txt"
PIP_REQUIREMENTS="${SCRIPT_DIR}/1b_pip_requirements.txt"

if ! command -v conda &> /dev/null; then
    echo "Error: conda not found. Please install conda first."
    exit 1
fi

env_exists() { conda env list | awk '$1!="" && $1!~/^#/ {print $1}' | grep -qx "${ENV_NAME}"; }

if env_exists; then
    echo "Environment '${ENV_NAME}' already exists. Installing/upgrading packages..."
else
    echo "Creating conda environment '${ENV_NAME}' with Python ${PYTHON_VERSION}..."
    conda create -n ${ENV_NAME} python=${PYTHON_VERSION} -y
fi

echo "Activating conda environment..."
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate ${ENV_NAME}

echo "Installing conda-forge packages from ${CONDA_REQUIREMENTS}..."
conda install -n ${ENV_NAME} -c conda-forge -y --file "${CONDA_REQUIREMENTS}"

echo "Upgrading pip..."
pip install --upgrade --quiet pip

echo "Installing pip packages from ${PIP_REQUIREMENTS}..."
pip install --quiet -r "${PIP_REQUIREMENTS}" --upgrade

echo ""
echo "Setup complete! To activate the environment, run:"
echo "  conda activate ${ENV_NAME}"
