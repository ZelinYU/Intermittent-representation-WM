# Working memory is intermittently represented in human neurons across tasks and brain regions

This repository provides the Python code and Jupyter notebooks accompanying our [bioRxiv preprint](https://www.biorxiv.org/content/10.64898/2026.12.23.776450v1).

The notebooks reproduce the working memory analyses of human medial temporal lobe neuronal recordings in the verbal (Dataset 1) and visual (Dataset 2) tasks.

The following sections describe the software requirements and instructions for reproducing the analyses.

## 1. Environment setup

The original analysis notebooks record **Python 3.9.23** in their metadata. A dedicated Python 3.9 environment is recommended to match the original workflow.

Using Conda:

```bash
conda create -n wm_analysis python=3.9 -y
conda activate wm_analysis
python -m pip install numpy scipy pandas matplotlib scikit-learn statsmodels scikit-posthocs h5py nixio dPCA hmmlearn torch jupyterlab ipykernel
```

If a suitable Python environment already exists, only the last command is needed.

Start JupyterLab from the repository directory:

```bash
jupyter lab
```

Alternatively, open the notebooks in VS Code or Jupyter Notebook and select the `wm_analysis` Python environment.

## 2. Required Python packages

| Package (pip name) | Purpose |
| --- | --- |
| `numpy` | Numerical operations and NPZ data loading |
| `scipy` | Filtering, statistical tests and numerical analysis |
| `pandas` | Tabular results and CSV files |
| `matplotlib` | Visualization and figure generation (includes `mpl_toolkits`) |
| `scikit-learn` | SVM decoding, cross-validation and standardization |
| `statsmodels` | Statistical analysis and multiple-comparison correction |
| `scikit-posthocs` | Post-hoc statistical tests (e.g., Dunn's test) |
| `dPCA` | Demixed principal component analysis |
| `hmmlearn` | Gaussian hidden Markov models |
| `h5py` | HDF5 data access |
| `nixio` | NIX-format electrophysiology data access |
| `torch` | PyTorch; imported by the Figure 5C–H notebook |
| `jupyterlab`, `ipykernel` | Running the Jupyter notebooks |

The package names `scikit-learn` and `scikit-posthocs` are installed using their pip names but imported as `sklearn` and `scikit_posthocs`, respectively. Standard Python modules (e.g., `os`, `pathlib`, `pickle`, `json`, `glob`, `re`, `itertools`, `collections`, `io`, and `gzip`) do not require separate installation.

## 3. Notebook-specific dependencies

The following table lists the third-party packages imported by the available notebooks, including dependencies of their local helper modules where these could be inspected.

| Notebook or analysis | Packages |
| --- | --- |
| Figure 1 (PSTH and load tuning; compact `fig1.py`) | numpy, scipy, pandas, matplotlib, h5py |
| Figure 1 (original tuning notebook) | numpy, scipy, pandas, matplotlib, h5py, scikit-learn, statsmodels |
| Figure 2A–B and Figure 5A–B (population and cross-temporal decoding) | numpy, scipy, pandas, matplotlib, scikit-learn; h5py in Figure 2A–B |
| Figure 2C–D (dPCA and load separation) | numpy, scipy, pandas, matplotlib, h5py, dPCA, scikit-posthocs |
| Figure 2F–I (HMM) | numpy, matplotlib, hmmlearn |
| Figure 3A (trial-wise temporal decoding) | numpy, scipy, matplotlib, h5py, scikit-learn |
| Figure 3C–D / DS1 and DS2 fluctuation analyses | numpy, scipy, matplotlib, scikit-learn |
| Figure 4G–I (single-neuron load tuning) | numpy, scipy, pandas, matplotlib, statsmodels, nixio |
| Figure 5C–H (dPCA and HMM) | numpy, scipy, pandas, matplotlib, scikit-learn, dPCA, hmmlearn, scikit-posthocs, torch |
| Figure 6A–B | numpy, scipy, pandas, matplotlib, scikit-learn, nixio |
| CCG helper library (`ccg_lib.py`) | numpy, scipy |
| Final WM control analyses (`WM_final_analyses`, `wm_lib.py`) | numpy, scipy, matplotlib, scikit-learn, hmmlearn |
| DS2-only graded load and shuffle controls (`WM_controls_ds2.ipynb`) | numpy, scipy, matplotlib, scikit-learn |

The full installation command covers all packages listed above. A CPU environment is sufficient for the inspected SVM, dPCA, HMM and CPU CCG analyses. If running a separate CUDA-based CCG implementation, install a PyTorch build compatible with the system's GPU and driver.

## 4. Check the installation

Run the following in a notebook cell:

```python
import numpy, scipy, pandas, matplotlib, sklearn
import statsmodels, scikit_posthocs, h5py, nixio
import hmmlearn, torch
from dPCA import dPCA

print("All listed analysis packages imported successfully.")
```
