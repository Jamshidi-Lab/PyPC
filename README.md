# PyPC

PyPC (Python Plasmonic Cavity tools) constructs linear vibronic coupling (LVC) Hamiltonians for plasmonic nanoclusters and related photoexcited systems. It automates the extraction of zero- and first-order LVC terms from first-principles data, including frequency calculations, excited-state energies, energy gradients, and nonadiabatic couplings. A central feature of PyPC is its machine-learning models for generating LVC parameters, specifically the kappa and lambda terms. PyPC can export data in the VCHam operator format used by the quantum-dynamics engine in the Heidelberg ML-MCTDH framework, and it includes built-in tools for analysis and visualization.

## Highlights
- Central `LVC` container (`PyPC.core.LVC`) for metadata, Hamiltonian matrices, and dataframe views (`df_basic`, `df_electronic`, `df_vibrational`, `df_kappa`, `df_lambda`, …) with consistent mass-weighting and unit handling.
- Unified ingestion from ORCA, AMS, and Q-Chem through package-specific loaders (`PyPC.io.{orca|ams|qchem}_LVC_analysis`) into the same `LVC` core (`PyPC/core/PyPC.py`).
- Data-driven augmentation for missing couplings (`PyPC.generator.{kappa_gen, lambda_gen}`) powered by curated CSV databases and pretrained TB→DFT regression models.
- Flexible operator export (`PyPC.io.Operator`) supporting class-based configuration, unit conversions, thresholding, and block-matrix tables compatible with ML-MCTDH/VCHam.
- Integrated analysis and visualization stack (`PyPC.analysis`, `PyPC.utils.visualization`) for spectra, couplings, and diagnostic plots.

## Concepts & Notation
- Zero-order: ground-state reference plus vertical electronic energies defining the diabatic baseline.
- First-order intrastate (kappa): linear couplings between electronic states and vibrational normal modes (on-diagonal “state–mode” terms).
- First-order interstate (lambda): linear couplings between pairs of electronic states mediated by vibrational modes (off-diagonal “state–state–mode” terms).
- Mapping: Cartesian quantities are transformed to mass-weighted normal coordinates using the Hessian eigenproblem with consistent unit handling (e.g. kappa in a.u./Bohr, energies frequently in eV).

## Pipelines
- **Pipeline I — Full first-principles:** TD-DFT excited states + gradients + NACs → direct kappa and lambda via the `orca_LVC_analysis`, `ams_LVC_analysis`, or `qchem_LVC_analysis` loaders.
- **Pipeline II — Hybrid FP/GRCDE:** derive kappa from gradients; infer lambda statistically using PyPC’s conditional density estimation over curated databases.
- **Pipeline III — Full GRCDE:** synthesise both kappa and lambda for large systems conditioned on electronic and vibrational descriptors.

```mermaid
flowchart LR
  subgraph Inputs
    G[Gradients]
    NAC[Non-adiabatic Couplings]
    H[Hessian]
    Freq[Frequencies]
    ES[Excited States Energies]
    DB[Databases and Models]
  end
  H --> FP[First-Principles Transformation]
  Freq --> FP
  ES --> FP
  ES --> GEN
  G --> FP
  NAC --> FP
  DB --> GEN[Generative Regression by Conditional Density Estimation]
  Freq --> GEN
  FP --> Build1[Pipeline I: kappa and lambda]
  FP --> Build2[Pipeline II: kappa from FP]
  GEN --> Build2
  GEN --> Build3[Pipeline III: kappa and lambda]
  Build1 --> LVC[LVC Hamiltonian + DataFrames]
  Build2 --> LVC
  Build3 --> LVC
  subgraph Output
    OP[Operator Export]
    Viz[Plots and Spectra]
  end
  LVC --> OP
  LVC --> Viz
```

## Architecture Overview

A modular package organized around a central `LVC` data model and a set of supporting subsystems:

### Core Model

- `PyPC.core.LVC`: container for metadata, Hamiltonian matrices, and dataframe builders.
- Common dataframe views: `df_basic`, `df_electronic`, `df_vibrational`, `df_kappa`, `df_lambda`, ...
- Built-in mass-weighting, unit handling, persistence hooks, and TB→DFT transforms.

### I/O and Interfacing

- Parsers for ORCA, AMS, and Q-Chem: `PyPC.io.{orca|ams|qchem}_LVC_analysis`.
- Unified ingestion pipeline through `LVC` (`PyPC/core/PyPC.py`).
- Operator export system: `PyPC.io.Operator` with unit conversion, thresholding, and block-matrix table output.
- Persistence and legacy remapping: `PyPC.io.persistence`.

### Analysis & Visualization

- Spectral/diagnostic tools: `PyPC.analysis.{heatmap, scan_J}`.
- Visualization helpers: `PyPC.utils.visualization.{plot_hist_dlc, plot_hist_KDE, plot_bar_xy}`.
- Generic utilities: constants, unit conversion, logging, plotting.

### Data-Driven Augmentation

- Statistical generators for missing couplings: `PyPC.generator.{kappa_gen, lambda_gen}`.
- Conditional density estimation powered by curated CSV databases (`PyPC/data_base`).
- Pretrained regressors for TB→DFT mapping (`PyPC/models`).

### Assets & Examples

- `es_data/`, `operator_files/`, `pkl_files/`, `benchmark_files/`: reference inputs, serialized objects, exported operators.
- `notebooks/`: complete workflows for parsing, augmentation, operator assembly, and plotting.

## Installation
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install .
```

## Repository Layout
- `core/` – `PyPC/core/PyPC.py` (defines `LVC` base class, dataframe builders, persistence hooks, and model transforms).
- `io/` – electronic-structure loaders (`es_LVC_analysis.py` and `{orca|ams|qchem}_LVC_analysis` family), operator export (`operator.py` / `Operator`), pickle persistence and legacy remapping (`persistence.py`).
- `analysis/` – diagnostics and spectral tools (`heatmap.py`, `scan_J.py`).
- `generator/` – statistical generators for missing couplings (`kappa_gen.py`, `lambda_gen.py`).
- `utils/` – constants, unit conversion, logging helpers, plotting and visualization utilities (including visualization helpers).
- `data_base/` – curated CSV databases backing conditional density estimation workflows.
- `models/` – pretrained regressors for TB→DFT transformations.
- `es_data/`, `operator_files/`, `pkl_files/`, `benchmark_files/` – example inputs, exported operators, and serialized objects.
- `notebooks/` – end-to-end demonstrations of the three pipelines, operator assembly, and plotting workflows.

## Quick Start
- **Pipeline I (full FP; ORCA example):**
```python
from PyPC.io import orca_LVC_analysis

ag10 = orca_LVC_analysis(
    freq_hess="es_data/ag10_orca/Ag10.hess",
    es_out="es_data/ag10_orca/Ag10_td_sym.out",
    grad_out="es_data/ag10_orca/Ag10_engrad.out",  # optional
    nac_out=None,  # supply when NACs are available
    print_level=1,
)

ag10.df_electronic.head()
ag10.df_vibrational.head()
```

- **Pipeline II (hybrid; kappa from FP, lambda via database sampling):**
```python
from PyPC.io import load_PyPC
from PyPC.generator.lambda_gen import lambda_generator_beta

ag20 = load_PyPC("pkl_files/PyPC_Ag20_Td_LVC_obj_ORCA.pkl")

lambda_generator_beta(
    PyPC_obj=ag20,
    idx_es="58 59 60 61 62 63 64 65 66 67 68",
    idx_vs="9 10 11 12 13 14 15 16 17 18 21 22 23 24 25 26 27 28 32 33 34 35 36 37 43 44 48 49 50 51 52 53 54 55 56 57 58",
    data_path="PyPC/data_base/lambda_database_Ag10_Ag10_Ag20_Ag20_Ag56_Ag56.csv",
    sym_filter=True,
    bw=5e-6,
    n_sample=3,
)
```

- **Pipeline III (GRCDE for both couplings):**
```python
from PyPC.generator.kappa_gen import GRCDE
from PyPC.generator.lambda_gen import lambda_generator_beta

GRCDE(PyPC_obj=ag20, data_path="PyPC/data_base/kappa_database_*.csv", n_sample=3)
lambda_generator_beta(PyPC_obj=ag20, data_path="PyPC/data_base/lambda_database_*.csv", n_sample=3)
```

- **Operator export and inspection:**
```python
from PyPC.io import Operator  # alias `operator` is also kept for legacy code

idx_es = list(range(10, 21))
idx_vs = [9, 10, 11, 12, 13, 14, 15, 16, 17, 18]

Operator(
    PyPC_obj=ag10,
    idx_es_kappa=idx_es,
    idx_vs_kappa=" ".join(map(str, idx_vs)),
    unit_freq="eV",
    unit_energy="eV",
    unit_kappa="eV",
    tdm_dir="Y",
)
```

## Persistence and Compatibility
- `PyPC.io.save_PyPC` serialises an `LVC` object to disk with informative filenames.
- `PyPC.io.load_PyPC` transparently restores objects created with current PyPC or historical `pyVCHAM` pickles via the compatibility unpickler.
- The top-level package keeps legacy import paths (`PyPC.PyPC`, `PyPC.operator`) functional to ease migration.

## Key APIs
- `PyPC.core.LVC` – core container for metadata, matrices, and dataframe builders.
- `PyPC.io.{orca|ams|qchem}_LVC_analysis` – package-specific parsers and orchestration.
- `PyPC.core.{gen_kappa_dict, gen_lambda_dict}` – reshape matrices into dictionary lookups.
- `PyPC.core.transform_kappa_pTB2DFT` – TB→DFT regression transform applied to `LVC` objects.
- `PyPC.io.Operator` – operator export with unit conversions, thresholding, and state/mode filtering.
- `PyPC.generator.{kappa_gen, lambda_gen}` – datasets, samplers, and statistical diagnostics for coupling augmentation.
- `PyPC.analysis.{heatmap.generate_hm, scan_J.scan_J}`, `PyPC.utils.visualization.{plot_hist_dlc, plot_hist_KDE, plot_bar_xy}` – plotting and spectral analysis helpers.

## Outputs
- DataFrames: electronic, vibrational, kappa (`df_kappa`, `df_kappa_ow`), lambda (`df_lambda`), stored on each `LVC` object for downstream analysis.
- Operator files: block matrices ready for ML-MCTDH/VCHam consumption (examples in `operator_files/`).
- Plots and diagnostics: histograms/KDEs, heatmaps, spectral densities; useful for bright/dark state analysis and vibrational mode selection.

## Data Assets & Models
- Curated CSV databases in `PyPC/data_base/` back the conditional density estimation workflows.
- Pretrained regressors in `PyPC/models/` support optional TB→DFT quality improvements for kappa.
- Example pickles in `pkl_files/` enable reproducible demos without re-running costly quantum-chemistry steps.

## Notebook Tour
- `ss_normal_lvc_job.ipynb` – full LVC construction from ORCA/AMS/Q-Chem inputs.
- `ss_operator_job.ipynb` – interactive state/mode selection, thresholds, and operator export.
- `ss_gen_kappa_job.ipynb`, `ss_gen_kappa_betta_job.ipynb` – kappa database creation and statistical synthesis.
- `ss_gen_lambda_job.ipynb`, `ss_gen_lambda_beta_job.ipynb` – lambda database preparation and sampling.
- `ss_plot_job.ipynb` – histograms/KDEs/bars for frequencies, kappa, lambda, plus cross-system comparisons.
- `ss_benchmark_job.ipynb` – benchmarking on pyrazine using pre-generated pickles.

## Citing
If you use PyPC in your research, please cite the software using [CITATION.cff](CITATION.cff).

## Credits
PyPC was developed by Mohammad Shams under the supervision of Zahra Jamshidi.

## License
The PyPC source code is licensed under the GNU General Public License, version 3 or any later version (`GPL-3.0-or-later`). See [LICENSE](LICENSE) for the full text.

License terms for the datasets in `data_base/` and the pretrained models in `models/` are pending.

## Contributing
Issues and pull requests are welcome. Please share a minimal example if you encounter parsing or unit-handling edge cases.
