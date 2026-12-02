# PyPC

PyPC (Python Plasmonic Cavity tools) constructs Hermitian linear vibronic coupling (LVC) Hamiltonians from electronic-structure data at the Franck–Condon geometry. It combines vertical electronic energies, vibrational normal modes, and linear coupling coefficients, and exports VCHam operator files for propagation with the external Heidelberg MCTDH package, including ML-MCTDH.

The intrastate coefficients **κ** describe how diagonal electronic energies change with normal coordinates. The interstate coefficients **λ** couple pairs of electronic states through those coordinates. First-principles generation projects Cartesian energy gradients and interstate coupling vectors onto mass- and frequency-weighted normal modes.

## Contents

- [Installation](#installation)
- [Three LVC pipelines](#three-lvc-pipelines)
- [How GRCDE works](#how-grcde-works)
- [Electronic-structure adaptors](#electronic-structure-adaptors): [ORCA](#orca), [Q-Chem](#q-chem), [AMS](#ams)
- [Generate κ and λ](#generate-κ-and-λ)
- [Create coupling databases](#create-coupling-databases)
- [Export a VCHam operator](#export-a-vcham-operator)
- [Save an object](#save-an-object) and [load an object](#load-an-object)
- [Draw a coupling heatmap](#draw-a-coupling-heatmap)
- [Scan spectral densities, J](#scan-spectral-densities-j)
- [Bundled databases and pretrained models](#bundled-databases-and-pretrained-models)
- [Related Study](#related-study-plasmonic-cavity-quantum-dynamics-under-linear-vibronic-coupling)
- [Citation](#citing), [credits](#credits), and [license](#license)

## Installation

From the repository root, using Python 3.8 or newer as declared in `pyproject.toml`:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install .
```

## Three LVC pipelines

| Pipeline | κ (intrastate) | λ (interstate) |
| --- | --- | --- |
| I — First principles | From electronic-state energy gradients | From nonadiabatic coupling data |
| II — Hybrid FP/GRCDE | From electronic-state energy gradients | Inferred using GRCDE and a λ reference database |
| III — GRCDE | Inferred using GRCDE and a κ reference database | Inferred using GRCDE and a λ reference database |

All three require electronic and vibrational data for the target system. Pipelines II and III use those data as descriptors for reference selection; they do not generate target electronic energies or vibrational modes.

```mermaid
flowchart LR
    T["Target electronic<br/>and vibrational data"]
    G["State gradients"]
    N["NAC data"]
    K["κ reference CSV"]
    D["λ reference CSV"]
    T --> I["I · First principles<br/>κ and λ"]
    G --> I
    N --> I
    T --> II["II · Hybrid<br/>FP κ · GRCDE λ"]
    G --> II
    D --> II
    T --> III["III · GRCDE<br/>κ and λ"]
    K --> III
    D --> III
    I --> L["LVC parameters"]
    II --> L
    III --> L
    L --> A["Inspect couplings<br/>Select states and modes"]
    A --> O["VCHam operator"]
    O --> M["External MCTDH<br/>propagation"]
    classDef input fill:#eef4fb,stroke:#6084aa,color:#172b40
    classDef route fill:#eef7f2,stroke:#5c8c74,color:#17392a
    classDef output fill:#faf4e8,stroke:#a28a55,color:#40351d
    class T,G,N,K,D input
    class I,II,III route
    class L,A,O,M output
```

## How GRCDE works

Generative Regression by Conditional Density Estimation (GRCDE) assigns each requested coupling using nearby reference records. Electronic and vibrational descriptors select the records, an equally weighted one-dimensional Gaussian kernel density estimate (KDE) describes their coupling values, and the arithmetic mean of `n_sample` draws becomes the coefficient.

```mermaid
flowchart LR
    T["Target descriptors"] --> S["Select reference records"]
    D["Coupling CSV"] --> S
    S --> K["Fit 1D Gaussian KDE<br/>Bandwidth: bw"]
    S -.->|Too few records| F["Relax filters<br/>Use available subset"]
    F --> K
    K --> V["Draw n_sample values<br/>Assign their mean"]
    V --> H["Hamiltonian<br/>realization"]
    H -.->|Fresh draws for another realization| V
    classDef input fill:#eef4fb,stroke:#6084aa,color:#172b40
    classDef process fill:#eef7f2,stroke:#5c8c74,color:#17392a
    classDef output fill:#faf4e8,stroke:#a28a55,color:#40351d
    class T,D input
    class S,F,K,V process
    class H output
```

Selection can use vibrational frequency, electronic energy for κ, transition-dipole-based bright/dark classifications, and optional symmetry labels. Each generator has its own filtering controls. `min_samples` and `fallback_ladder` control how it searches for a usable subset; the minimum count is a target, not a guarantee. `bw` controls KDE smoothing and `n_sample` controls the number of draws averaged per coefficient.

Fresh sampling at fixed settings produces alternative Hamiltonian realizations. The inferred couplings depend on reference coverage, descriptor selection, fallback rules, bandwidth, and draw count. Their spread describes variability under the adopted statistical model, not calibrated physical uncertainty.

## Electronic-structure adaptors

Choose **one** adaptor below to create `base`. All `user_inputs/` paths refer to **your own electronic-structure outputs**, which are not bundled. Use files for the same Franck–Condon geometry, atom ordering, and compatible state/mode conventions. The parsers expect package-specific output sections; arbitrary output files are not interchangeable.

These shared imports and paths are used throughout the guide:

```python
from pathlib import Path
import PyPC
from PyPC.io import (
    orca_LVC_analysis, qchem_LVC_analysis, ams_LVC_analysis,
    Operator, save_PyPC, load_PyPC,
)
from PyPC.generator import kappa_gen, lambda_gen

inputs = Path("user_inputs")
assets = Path(PyPC.__file__).resolve().parent
results = Path("results")
results.mkdir(parents=True, exist_ok=True)
```

The examples load the target's electronic/vibrational data first, leaving gradient and NAC parsing to the explicit first-principles generation calls. Loading alone does not construct κ and λ. `auto_save=False` leaves saving to the dedicated section below.

### ORCA

```python
gradient_input = str(inputs / "orca" / "state_gradients.out")
nac_input = str(inputs / "orca" / "nonadiabatic_couplings.out")

base = orca_LVC_analysis(
    freq_hess=str(inputs / "orca" / "system.hess"),
    es_out=str(inputs / "orca" / "excited_states.out"),
    auto_save=False,
    print_level=1,
)
```

The gradient parser expects state identifiers such as `Irootlist` or `%rr states` and the corresponding gradient sections. Supply gradients for every state needed by Pipeline I or II, and NAC data for the state pairs needed by Pipeline I.

<details>
<summary>Parameters and defaults — <code>orca_LVC_analysis</code></summary>

| Parameter | Default | Meaning |
| --- | --- | --- |
| `freq_hess` | `None` | ORCA frequency-job `.hess` filename. If omitted, prompts for a path. |
| `es_out` | `None` | ORCA excited-state output filename containing energies and transition dipoles. If omitted, prompts for a path. |
| `grad_out` | `None` | Optional ORCA output filename with state identifiers and Cartesian gradients. Parses gradients without generating κ. |
| `nac_out` | `None` | Optional ORCA output filename with NAC sections. Parses the coupling data without generating λ. |
| `auto_save` | `True` | Save the loaded object with an automatically generated pickle filename in the current directory. The tutorials disable this. |
| `print_level` | `1` | Verbosity: `0` suppresses optional parser summaries; `1` prints progress; values above `1` add detailed dataframe summaries. Some status messages are unconditional. |

Returns a newly loaded LVC object. Coupling generation is a separate step.

</details>

### Q-Chem

```python
gradient_input = str(inputs / "qchem" / "gradients")
nac_input = str(inputs / "qchem" / "nac")

base = qchem_LVC_analysis(
    freq_dir=str(inputs / "qchem" / "frequencies"),
    es_dir=str(inputs / "qchem" / "excited_states"),
    auto_save=False,
    print_level=1,
)
```

All four path arguments are **directories**, despite some referring to a single job's output. Keep one relevant `.out` in each frequency, excited-state, and NAC directory: those parsers read the first matching file. The gradient parser reads the sorted `.out` files in its directory. The common first-principles generator calls below use the keyword names `grad_out` and `nac_out` even when their values are Q-Chem directories.

<details>
<summary>Parameters and defaults — <code>qchem_LVC_analysis</code></summary>

| Parameter | Default | Meaning |
| --- | --- | --- |
| `freq_dir` | `None` | Directory containing a frequency-job `.out` file. If omitted, prompts for a directory; reads the first matching file. |
| `es_dir` | `None` | Directory containing an excited-state `.out` file. If omitted, prompts for a directory; reads the first matching file. |
| `grad_dir` | `None` | Optional directory of state-gradient `.out` files, read in sorted filename order. |
| `nac_dir` | `None` | Optional directory containing NAC `.out` data; reads the first matching file. |
| `auto_save` | `True` | Save the loaded object with an automatically generated pickle filename in the current directory. The tutorials disable this. |
| `print_level` | `1` | Verbosity: `0` suppresses optional parser summaries; `1` prints progress; values above `1` add detailed dataframe summaries. Some status messages are unconditional. |

Returns a newly loaded LVC object. Coupling generation is a separate step.

</details>

### AMS

```python
gradient_input = str(inputs / "ams" / "state_gradients.out")
nac_input = None

base = ams_LVC_analysis(
    freq_rkf=str(inputs / "ams" / "frequency.rkf"),
    es_out=str(inputs / "ams" / "excited_states.out"),
    auto_save=False,
    print_level=1,
)
```

AMS parsing uses `scm.plams.KFReader`. This adaptor has **no NAC input argument**: use Pipeline II when retaining gradient-derived κ and generating λ, or Pipeline III when generating both. AMS state labels can include symmetry suffixes; inspect the object's dataframe labels before selecting states or combining coupling tables for diagnostics.

<details>
<summary>Parameters and defaults — <code>ams_LVC_analysis</code></summary>

| Parameter | Default | Meaning |
| --- | --- | --- |
| `freq_rkf` | `None` | AMS frequency-job RKF filename. If omitted, prompts for a path. |
| `es_out` | `None` | AMS electronic-state output filename. If omitted, prompts for a path. |
| `grad_out` | `None` | Optional AMS output filename with state-gradient sections. No NAC input is accepted by this adaptor. |
| `auto_save` | `True` | Save the loaded object with an automatically generated pickle filename in the current directory. The tutorials disable this. |
| `print_level` | `1` | Verbosity: `0` suppresses optional parser summaries; `1` prints progress; values above `1` add detailed dataframe summaries. Some status messages are unconditional. |

Returns a newly loaded LVC object. Coupling generation is a separate step.

</details>

## Generate κ and λ

Choose one pipeline from the subsections below. Each starts from `base.copy()`, so the loaded object remains available for another pipeline. The examples require states `1 2` and modes `7 8` to exist with the required data; replace those labels for your target.

```python
print(base.df_electronic)
print(base.df_vibrational)

states = "1 2"
modes = "7 8"
pairs = "1&2"

kappa_database = assets / "data_base" / "orca_qchem_kappa_database_Ag10_Ag20Td_Ag20C3_Ag20Cs_Ag20C2v.csv"
lambda_database = assets / "data_base" / "qchem_lambda_database_Ag10_Ag20Td_Ag20C3.csv"
```

Indices are space-separated strings using the object's one-based labels. Mode numbering includes trivial translations/rotations; inspect `base.num_trivial_modes` and `base.df_vibrational` rather than renumbering internal modes from one. Do not select zero-frequency trivial modes for coupling generation.

### Pipeline I — First principles

Requires user-supplied gradients and NAC data through ORCA or Q-Chem:

```python
model = base.copy()
kappa_gen.FP(model, grad_out=gradient_input, auto_save=False)
lambda_gen.FP(model, nac_out=nac_input, auto_save=False)
```

These calls parse the supplied coupling inputs and construct κ and λ. They generate the available first-principles coupling tables; state/mode selection for export happens later.

<details>
<summary>Parameters and defaults — <code>kappa_gen.FP</code></summary>

| Parameter | Default | Meaning |
| --- | --- | --- |
| `PyPC_obj` | Required | The loaded LVC object to update in place; keep its original atomic-unit coupling data for generation and export. |
| `grad_out` | Required | Required argument: ORCA/AMS gradient output filename or Q-Chem gradient directory. May be `None` if the object already has parsed gradients and state identifiers; existing parsed data are reused. |
| `cart_grad` | `None` | Optional numeric-text gradient filename. **Current limitation:** the file is loaded, but the κ multiplication still uses `PyPC_obj.energy_cartesian_grads`; this is not a working override of that matrix. Use `grad_out` in the tutorial. |
| `gen_report` | `False` | Write the object's text report after generation using its default report location. |
| `auto_save` | `True` | Save the updated object after generation. Set `False` when saving explicitly later. |
| `save_path` | `None` | Optional filename or directory passed to `save_PyPC`; used only when `auto_save=True`. Parent directories must already exist. |

</details>

<details>
<summary>Parameters and defaults — <code>lambda_gen.FP</code></summary>

| Parameter | Default | Meaning |
| --- | --- | --- |
| `PyPC_obj` | Required | The loaded LVC object to update in place; keep its original atomic-unit coupling data for generation and export. |
| `nac_out` | Required | Required argument: ORCA NAC output filename or Q-Chem NAC directory. May be `None` when NAC data and pair identifiers are already present. The AMS adaptor has no NAC parser. |
| `nac` | `None` | Optional numeric-text filename of Cartesian interstate coupling vectors, with rows in Cartesian coordinate order and columns matching the object's NAC pair metadata. If omitted, uses the object's parsed vectors; missing vectors can trigger a path prompt. |
| `gen_report` | `False` | Write the object's text report after generation using its default report location. |
| `auto_save` | `True` | Save the updated object after generation. Set `False` when saving explicitly later. |
| `save_path` | `None` | Optional filename or directory passed to `save_PyPC`; used only when `auto_save=True`. Parent directories must already exist. |

Both FP functions return `None` and update the object. State/pair metadata must already be available or parsed from the package output.

</details>

### Pipeline II — Hybrid FP/GRCDE

Requires user-supplied state gradients; a bundled reference database supplies λ records:

```python
model = base.copy()
kappa_gen.FP(model, grad_out=gradient_input, auto_save=False)
lambda_gen.GRCDE(
    PyPC_obj=model,
    idx_es=states,
    idx_vs=modes,
    data_path=str(lambda_database),
    bw=1e-4,
    n_sample=1,
    auto_save=False,
)
```

<details>
<summary>Parameters and defaults — <code>lambda_gen.GRCDE</code></summary>

| Parameter | Default | Meaning |
| --- | --- | --- |
| `PyPC_obj` | Required | The loaded LVC object to update in place; keep its original atomic-unit coupling data for generation and export. |
| `idx_es` | Required | Space-separated one-based electronic-state numbers, e.g. `"1 2 3"`. The λ generator forms unique pairs from this list. |
| `idx_vs` | Required | Space-separated one-based mode labels, e.g. `"7 8"`; include the object's trivial-mode offset and select internal modes only. |
| `data_path` | Required | One CSV filename, read with its first column as the dataframe index. Use a κ database for κ generation and a λ database for λ generation. |
| `sym_filter` | `False` | Enable vibrational-symmetry conditioning; requires a `sym` column in the database. |
| `sym_vs` | `None` | Optional space-separated mode symmetry labels matching `idx_vs`. With `sym_filter=True` and no override, reads them from the object's vibrational table. |
| `thr_tdm` | `1` | Squared transition-dipole threshold in the object's atomic-unit convention: values at or above it are bright; lower values are dark. |
| `thr_lambda` | `None` | Optional prefilter retaining rows with absolute raw `lambda` at least this value (a.u.), even when `lambda_ow=True`. |
| `lambda_ow` | `False` | Sample `lambda_ow` and rescale with each target frequency in a.u.; `False` samples raw `lambda`. |
| `bw` | `5e-06` | Positive Gaussian KDE bandwidth in the sampled coefficient's units: a.u. for raw couplings, dimensionless for frequency-scaled couplings. |
| `n_sample` | `4` | Positive integer number of KDE draws averaged for each coefficient. |
| `analyse_mode` | `False` | Print selected reference records, statistics, and filtering information, and draw KDE diagnostic plots for each coefficient. |
| `baysian_fit` | `False` | Experimental opt-in descriptor-based KDE weighting when `True`; leave `False` for equal reference weights. |
| `filter_features` | `None` | Descriptor names used to restrict the automatically constructed fallback ladder. Allowed names and defaults differ between κ and λ; see below. |
| `min_samples` | `50` | Desired minimum reference count. Uses the first fallback subset reaching this count; otherwise retains the largest nonempty subset, or falls back to the database. This is not a guaranteed minimum. |
| `fallback_ladder` | `None` | Ordered list of descriptor lists to try, e.g. `[["vib_frequency"], []]`. An explicit ladder overrides automatic construction from `filter_features`; `[]` means no descriptor filtering. |
| `use_normalization` | `True` | Use global database means and standard deviations for numeric descriptor filtering; `False` uses raw values with corresponding raw tolerances. Does not normalize the sampled couplings. |
| `gen_report` | `False` | Write the object's text report after generation using its default report location. |
| `auto_save` | `True` | Save the updated object after generation. Set `False` when saving explicitly later. |
| `save_path` | `None` | Optional filename or directory passed to `save_PyPC`; used only when `auto_save=True`. Parent directories must already exist. |

Allowed filter features: `state_type`, `vib_frequency`, and (only with symmetry enabled) `vib_symmetry`. Without symmetry, defaults begin with state type plus frequency, then relax to state type, frequency, and no filtering. The sampled mean is rounded to six decimal places before optional frequency rescaling (a.u. for raw λ, dimensionless for `lambda_ow`). Returns `None`; updates the object.

</details>

### Pipeline III — GRCDE

Requires target electronic/vibrational descriptors and reference databases, without target gradients or NAC data:

```python
model = base.copy()
kappa_gen.GRCDE(
    PyPC_obj=model,
    idx_es=states,
    idx_vs=modes,
    data_path=str(kappa_database),
    bw=1e-6,
    n_sample=1,
    auto_save=False,
)
lambda_gen.GRCDE(
    PyPC_obj=model,
    idx_es=states,
    idx_vs=modes,
    data_path=str(lambda_database),
    bw=1e-4,
    n_sample=1,
    auto_save=False,
)
```

Both `GRCDE` functions require `PyPC_obj`, `idx_es`, `idx_vs`, and `data_path`. The λ generator takes **individual states**, such as `"1 2 3"`, and forms unique pairs internally. Each generator updates the object in place and replaces its relevant coupling table with the selected block. Choose bandwidth and draw count for your reference data; the values above illustrate API usage. These examples do not reproduce the paper's experiments.

<details>
<summary>Parameters and defaults — <code>kappa_gen.GRCDE</code></summary>

| Parameter | Default | Meaning |
| --- | --- | --- |
| `PyPC_obj` | Required | The loaded LVC object to update in place; keep its original atomic-unit coupling data for generation and export. |
| `idx_es` | Required | Space-separated one-based electronic-state numbers, e.g. `"1 2 3"`. The λ generator forms unique pairs from this list. |
| `idx_vs` | Required | Space-separated one-based mode labels, e.g. `"7 8"`; include the object's trivial-mode offset and select internal modes only. |
| `data_path` | Required | One CSV filename, read with its first column as the dataframe index. Use a κ database for κ generation and a λ database for λ generation. |
| `sym_vs` | `None` | Space-separated symmetry labels in the same order as `idx_vs`. Supplying labels enables symmetry filtering and requires a `sym` column in the CSV. |
| `thr` | `None` | Optional prefilter retaining database rows with absolute raw `kappa` at least this value (a.u.), even when `kappa_ow=True`. |
| `thr_tdm` | `1.0` | Squared transition-dipole threshold in the object's atomic-unit convention: values at or above it are bright; lower values are dark. |
| `kappa_ow` | `False` | Sample the CSV's `kappa_ow` values, then multiply by each target frequency in a.u. to obtain κ. `False` samples raw `kappa`. |
| `bw` | `1e-06` | Positive Gaussian KDE bandwidth in the sampled coefficient's units: a.u. for raw couplings, dimensionless for frequency-scaled couplings. |
| `n_sample` | `100` | Positive integer number of KDE draws averaged for each coefficient. |
| `auto_find_degenerate_es` | `False` | Reuse the previous requested state's κ vector when the two consecutive state energies, in a.u., are equal after rounding to two decimal places. This is the implemented comparison, not a general degeneracy treatment. |
| `analyse_mode` | `False` | Print selected reference records, statistics, and filtering information, and draw KDE diagnostic plots for each coefficient. |
| `min_samples` | `50` | Desired minimum reference count. Uses the first fallback subset reaching this count; otherwise retains the largest nonempty subset, or falls back to the database. This is not a guaranteed minimum. |
| `fallback_ladder` | `None` | Ordered list of descriptor lists to try, e.g. `[["vib_frequency"], []]`. An explicit ladder overrides automatic construction from `filter_features`; `[]` means no descriptor filtering. |
| `filter_features` | `None` | Descriptor names used to restrict the automatically constructed fallback ladder. Allowed names and defaults differ between κ and λ; see below. |
| `use_state_type_filter` | `False` | Enable bright/dark state-type conditioning. Requires a `state_type` column in the κ CSV; ordinary bundled κ CSVs may lack it. |
| `use_normalization` | `True` | Use global database means and standard deviations for numeric descriptor filtering; `False` uses raw values with corresponding raw tolerances. Does not normalize the sampled couplings. |
| `baysian_fit` | `False` | Experimental opt-in descriptor-based KDE weighting when `True`; leave `False` for equal reference weights. |
| `gen_report` | `False` | Write the object's text report after generation using its default report location. |
| `auto_save` | `True` | Save the updated object after generation. Set `False` when saving explicitly later. |
| `save_path` | `None` | Optional filename or directory passed to `save_PyPC`; used only when `auto_save=True`. Parent directories must already exist. |

Allowed filter features: `vib_frequency`, `el_energy`, optional `vib_symmetry`, and optional `state_type`. By default the ladder begins with the available conditioning features and relaxes them. State-type conditioning requires `use_state_type_filter=True`; symmetry requires `sym_vs`. For the λ parameter table, see Pipeline II above. Returns `None`; updates the object.

</details>

## Create coupling databases

Create databases from reference systems whose first-principles couplings you have already generated. This follows the same simple pattern as the lab notebooks: **load reference objects → build the database → inspect the rows**.

The pickle paths below are user-created files, not bundled examples. Prepare and save complete reference objects for Ag₁₀ and Ag₂₀ using the first-principles workflow above. Use consistent units and electronic-state/normal-mode sign conventions. Keep the full mode layout, including trivial-mode rows: the processors remove those rows themselves. Do not pass the selected-mode outputs of GRCDE as reference objects.

```python
ag10 = load_PyPC("user_inputs/ag10_reference.pkl")
ag20 = load_PyPC("user_inputs/ag20_reference.pkl")
```

### Create a κ database

Both reference objects must contain full κ matrices and their gradient-state metadata:

```python
kappa_data = kappa_gen.GRCDE_data_processor(
    PyPC_obj_list=[ag10, ag20],
)
print(kappa_data.head())
```

The function returns a dataframe and automatically writes `kappa_database_Ag10_Ag20.csv` in the current working directory. The filename uses the reference objects' chemical formulas in list order.

Each row records one reference state–mode coupling: `kappa` (a.u.), `kappa_ow` (κ divided by the mode frequency in a.u.), `freq` (cm⁻¹), and `energy` (a.u.). Set `use_sym=True` to include the mode's `sym` label.

<details>
<summary>Parameters and defaults — <code>kappa_gen.GRCDE_data_processor</code></summary>

| Parameter | Default | Meaning |
| --- | --- | --- |
| `PyPC_obj_list` | Required | Nonempty list of reference objects with full first-principles κ matrices, state-gradient metadata, and electronic/vibrational data. Do not use selected-mode GRCDE blocks. |
| `shuffle_data` | `True` | Shuffle all output rows and reset their dataframe index before saving. Does not change the records or signs. |
| `use_sym` | `False` | Include mode symmetry in a `sym` column. Requires valid vibrational symmetry labels on every reference object. |

</details>

### Create a λ database

For the standard NAC-derived database, both objects must contain full λ tables, NAC state-pair metadata, and transition-dipole information:

```python
lambda_data = lambda_gen.GRCDE_data_processor(
    PyPC_obj_list=[ag10, ag20],
    shuffle_data=True,
)
print(lambda_data.head())
```

This returns a dataframe and writes `lambda_database_Ag10_Ag20.csv` in the current working directory. Rows contain `freq` (cm⁻¹), `state_type` (`BB`, `BD`, or `DD`), `lambda` (a.u.), and `lambda_ow` (λ divided by the mode frequency in a.u.). Set `use_vib_sym=True` to include `sym`.

<details>
<summary>Parameters and defaults — <code>lambda_gen.GRCDE_data_processor</code></summary>

| Parameter | Default | Meaning |
| --- | --- | --- |
| `PyPC_obj_list` | Required | Nonempty list of complete reference objects. The standard route requires full λ tables, NAC pair metadata, frequencies, and transition-dipole data. |
| `thr_tdm` | `1` | Squared transition-dipole threshold in the object's a.u. convention for classifying states as bright or dark. |
| `shuffle_data` | `True` | Shuffle all rows and reset the dataframe index before writing the CSV. |
| `use_vib_sym` | `False` | Include vibrational symmetry in a `sym` column; requires populated symmetry labels. |
| `use_ecg` | `False` | Alternative κ-derived construction using gradient-state pairs and full κ tables instead of NAC-derived λ. Like-type pairs contribute both states' κ vectors; mixed bright/dark pairs contribute the dark state's vector. This is a different reference construction, not an NAC calculation. |

</details>

### Use your new databases

For these two reference formulas, replace the database paths in the Pipeline II/III examples with:

```python
kappa_database = Path("kappa_database_Ag10_Ag20.csv")
lambda_database = Path("lambda_database_Ag10_Ag20.csv")
```

The CSVs include their dataframe index, as expected by the GRCDE readers. Neither processor takes an output-path argument. If you want a different filename, save the returned dataframe with `kappa_data.to_csv("my_kappa_database.csv")` or `lambda_data.to_csv("my_lambda_database.csv")`, retaining the index. Repeating a processor call for the same formula list overwrites its automatically named CSV.


## Export a VCHam operator

Continue with `model` from the chosen pipeline. Ensure its κ and λ dictionaries contain every requested state/mode combination.

```python
operator_dir = results / "operators"
operator_dir.mkdir(parents=True, exist_ok=True)

Operator(
    PyPC_obj=model,
    path=str(operator_dir) + "/",
    idx_es_kappa=states,
    idx_vs_kappa=modes,
    idx_es_lambda=pairs,
    idx_vs_lambda=modes,
    unit_freq="eV",
    unit_energy="eV",
    unit_kappa="eV",
    unit_lambda="eV",
    tdm_dir="Y",
)
```

`Operator` writes during construction. `path` is a directory prefix with a trailing separator; the generated filename is `PyPC_<formula>_LVC_opr_<package>.op`. Use different directories for different Hamiltonians to avoid overwriting them.

All index arguments are **space-separated strings**. κ electronic indices are individual states (`"1 2 3"`); λ export indices are pair tokens (`"1&2 1&3 2&3"`). This differs from the λ generator's state-list input. `tdm_dir` chooses the transition-dipole component (`X`, `Y`, or `Z`). Propagation requires a separately prepared Heidelberg MCTDH input and runtime.

<details>
<summary>Parameters and defaults — <code>Operator</code></summary>

| Parameter | Default | Meaning |
| --- | --- | --- |
| `PyPC_obj` | Required | LVC object with energies, dipoles, frequencies, and coupling dictionaries for the requested entries. |
| `path` | `''` | Output directory prefix as a string. Include a trailing separator for a directory; empty means the current directory. The filename is generated automatically. |
| `title` | `''` | Text appended to the generated operator title. |
| `idx_es_kappa` | `None` | Space-separated κ state numbers, e.g. `"1 2"`; `None` derives available states from the κ dictionary. |
| `idx_vs_kappa` | `None` | Space-separated κ mode labels; `None` derives modes using the dictionary and trivial-mode offset. Explicit selection is safest for generated blocks. |
| `idx_es_lambda` | `None` | Space-separated pair tokens, e.g. `"1&2 1&3"`; `None` uses available canonical pairs. Relevant when λ is present. |
| `idx_vs_lambda` | `None` | Space-separated λ mode labels; `None` derives them from available entries and the trivial-mode offset. Use explicit selection for generated blocks. |
| `thr_kappa` | `None` | Keep κ entries with absolute value at least this threshold, after conversion to `unit_kappa`. `None` or zero disables filtering; removing all entries raises an error. |
| `thr_lambda` | `None` | Keep λ entries with absolute value at least this threshold, after conversion to `unit_lambda`. `None` or zero disables filtering; removing all entries raises an error. |
| `unit_freq` | `'eV'` | Frequency output unit: `"eV"` or `"au"`; internal frequencies are in cm⁻¹ and are converted on export. |
| `unit_energy` | `'eV'` | Electronic-energy output unit: `"eV"` or `"au"`; energies are stored internally in a.u. |
| `unit_tdm` | `'au'` | Keep `"au"` for transition dipoles. The implementation also has an `"eV"` branch that applies an energy factor, which is not a physical dipole-unit conversion. |
| `unit_kappa` | `'eV'` | κ output unit: `"eV"` or `"au"`. |
| `unit_lambda` | `'eV'` | λ output unit: `"eV"` or `"au"`. |
| `tdm_dir` | `'Y'` | Transition-dipole component: `"X"`, `"Y"`, or `"Z"` (case-insensitive). |

Construction writes the operator and returns the `Operator` instance. Use supported unit labels only; arbitrary unit strings are not validated or converted.

</details>

## Save an object

Save the completed model to an explicit filename. Create its parent directory first:

```python
object_file = results / "model.pkl"
save_PyPC(model, path=object_file)
```

`save_PyPC` writes a pickle and returns no object or path. It also accepts a directory, in which case it generates `PyPC_<formula>_LVC_obj_<package>.pkl`. The example above uses an explicit filename for a predictable load path.

<details>
<summary>Parameters and defaults — <code>save_PyPC</code></summary>

| Parameter | Default | Meaning |
| --- | --- | --- |
| `PyPC_obj` | Required | Object to serialize, including its ASE structure, package metadata, and any generated coupling tables. |
| `path` | `None` | String or `Path`. A path with a suffix is treated as an explicit filename; otherwise as a directory for the generated filename. `None` writes the generated name in the current directory. Parent directories must already exist; an existing file is overwritten. |

Returns `None`.

</details>

## Load an object

Restore the file created in the previous section:

```python
model = load_PyPC(results / "model.pkl")
```

The returned object includes its saved coupling tables and metadata. This file is produced by your workflow; example object pickles are not bundled in the checkout.

<details>
<summary>Parameters and defaults — <code>load_PyPC</code></summary>

| Parameter | Default | Meaning |
| --- | --- | --- |
| `path` | Required | String or `Path` naming an existing pickle. Returns the restored object; legacy `pyVCHAM` module references have compatibility remapping. Unlike `save_PyPC`, this path is not expanded with `expanduser()`. |

</details>

## Draw a coupling heatmap

<img src="docs/images/ag10-coupling-heatmap.png" alt="Ag10 first-principles coupling heatmap: diagonal kappa norms and off-diagonal lambda norms for electronic states 22–30." width="420">

*Reference plot: Ag₁₀ first-principles coupling map from Figure 5(a) of “Plasmonic Cavity Quantum Dynamics under Linear Vibronic Coupling.” Diagonal entries are κ-vector norms; off-diagonal entries are λ-vector norms, in eV. This is a study figure, not the output of the small example below.*

Requires `model.df_kappa` and `model.df_lambda`, with compatible electronic-state labels. The diagonal contains the norms of each state's κ vector; off-diagonal entries contain the norms of each pair's λ vector. These are coupling magnitudes aggregated over modes, not signed individual coefficients or populations.

```python
from PyPC.analysis import heatmap
import matplotlib.pyplot as plt
import re

heatmap_plot = model.copy()
# Match numeric state prefixes, including AMS labels such as "1A1".
heatmap_plot.df_kappa.columns = [
    int(re.match(r"\d+", str(label)).group())
    for label in heatmap_plot.df_kappa.columns
]

heatmap_matrix = heatmap.generate_hm(
    PyPC_obj=heatmap_plot,
    unit="eV",
    plot=True,
    fig_path=str(results / "coupling_heatmap.png"),
    title="LVC coupling norms",
)
plt.show()
```

The function saves the figure to `fig_path` and returns the norm matrix. It uses the states common to the κ columns and λ pair labels. The plotting copy normalizes numeric state prefixes for symmetry-suffixed κ labels. Only combine labels that identify the same states, and ensure the normalized labels are unique.

<details>
<summary>Parameters and defaults — <code>heatmap.generate_hm</code></summary>

| Parameter | Default | Meaning |
| --- | --- | --- |
| `PyPC_obj` | Required | Object with κ and λ dataframes and an ASE structure; state labels must identify matching electronic states. |
| `plot` | `True` | Draw and save the heatmap when `True`; `False` computes and returns only the norm matrix. |
| `unit` | `'au'` | Output norm unit: `"au"` or `"eV"` (case-insensitive); assumes input coupling tables are in a.u. |
| `symmetry_tags` | `None` | Optional list/tuple of symmetry labels, one per displayed state in final y-axis order. |
| `title` | `None` | Optional plot title. |
| `fig_size` | `None` | Matplotlib figure size `(width, height)` in inches. `None` chooses `(12, 10)` for at most 30 states, otherwise `(14, 12)`. |
| `cmap` | `'GnBu'` | Matplotlib/seaborn colormap name or object. |
| `sort_order` | `'ascending'` | Default axis ordering: `"ascending"`/`"asc"` or `"descending"`/`"desc"`. Changes display order, not the returned matrix ordering. |
| `x_sort_order` | `None` | Optional x-axis override of `sort_order`. |
| `y_sort_order` | `None` | Optional y-axis override of `sort_order`. |
| `xticks_top` | `False` | Place x-axis ticks and their label at the top. |
| `fontsize_x_label` | `None` | X-axis label font size in points; `None` uses Matplotlib defaults. |
| `fontsize_y_label` | `None` | Y-axis and colorbar label font size in points; `None` uses defaults. |
| `fontsize_x_tick` | `None` | X-axis tick font size; also used for optional symmetry annotations. |
| `fontsize_y_tick` | `None` | Y-axis tick font size in points. |
| `fig_path` | `None` | Output image filename. `None` generates `PyPC_<formula>_Kn_Lnm_heatmap.png` in the current directory; create parent directories yourself. |
| `do_annot` | `False` | Show numeric cell labels when `True`, only for matrices with at most 20 states. |

Returns a square NumPy array in the common electronic-state order. Plotting and saving occur only when `plot=True`.

</details>

## Scan spectral densities, J

<img src="docs/images/ag10-kappa-spectral-density.png" alt="Ag10 kappa spectral-density scan across electronic states 22–30 and vibrational frequencies." width="420">

*Reference plot: Ag₁₀ intrastate spectral densities from Figure 4(a) of “Plasmonic Cavity Quantum Dynamics under Linear Vibronic Coupling.” The original manuscript axis labels are retained; see the unit convention below when using the public scanner. This figure illustrates κ spectral densities, not a propagated absorption spectrum.*

`scan_J.scan_J` plots mode-broadened spectral densities for κ or for λ pairs involving one electronic state. Frequencies and the scan range are in cm⁻¹. The examples retain the implemented default broadening, `delta=4.8` cm⁻¹.

Use plotting copies: the function expects vibrational frequencies in the **same row order** as the coupling table and does not align them by mode labels. The current plot labels its vertical axis in eV but does not convert stored atomic-unit couplings; convert only the plotting copy's coupling values to eV below. With the cm⁻¹ frequency convention, the computed quantity is a coupling-squared Lorentzian sum; its numerical units are eV²/(cm⁻¹), rather than the hard-coded eV axis label. Relabel that axis explicitly.

### κ spectral densities

```python
from PyPC.analysis import scan_J
from PyPC.utils import unitconvertor
import matplotlib.pyplot as plt

plt.ion()  # allow relabeling and saving after scan_J calls plt.show()
kappa_plot = model.copy()
kappa_plot.df_vibrational = model.df_vibrational.loc[model.df_kappa.index].copy()
kappa_plot.df_kappa = model.df_kappa.copy() * unitconvertor.au2ev

scan_J.scan_J(
    PyPC_obj=kappa_plot,
    omega_start=0,
    omega_end=250,
    mode="kappa",
)
plt.gcf().axes[0].set_zlabel("J / [eV² / (cm⁻¹)]")
plt.gcf().savefig(results / "kappa_spectral_density.png")
plt.show(block=True)
```

### λ spectral densities

Select pairs by exact state membership before calling the current scanner, which otherwise searches column labels by substring:

```python
plt.ion()
lambda_state = 1  # replace with an available electronic-state number
lambda_columns = [
    column for column in model.df_lambda.columns
    if str(lambda_state) in column.split("&")
]

lambda_plot = model.copy()
lambda_plot.df_lambda = model.df_lambda.loc[:, lambda_columns].copy() * unitconvertor.au2ev
lambda_plot.df_vibrational = model.df_vibrational.loc[lambda_plot.df_lambda.index].copy()

scan_J.scan_J(
    PyPC_obj=lambda_plot,
    omega_start=0,
    omega_end=250,
    mode="lambda",
    idx_el_lambda=lambda_state,
)
plt.gcf().axes[0].set_zlabel("J / [eV² / (cm⁻¹)]")
plt.gcf().savefig(results / "lambda_spectral_density.png")
plt.show(block=True)
```

Choose a state with at least one available pair. Each scan creates a Matplotlib figure and calls `plt.show()`; it does not return the scan matrix or accept an output-file argument. The examples enable interactive mode to relabel and save each figure before the final blocking display. Coupling heatmaps and J scans are diagnostics of the supplied Hamiltonian, not propagated absorption spectra.

<details>
<summary>Parameters and defaults — <code>scan_J.scan_J</code></summary>

| Parameter | Default | Meaning |
| --- | --- | --- |
| `PyPC_obj` | Required | Plotting object with a coupling table and vibrational frequencies aligned to its rows. Prepare copies and units as in the examples. |
| `omega_start` | Required | Lower scan bound in cm⁻¹; samples start at `omega_start + 1` in steps of 1. |
| `omega_end` | Required | Upper scan bound in cm⁻¹; integer bounds include this value. Choose a nonempty interval. |
| `mode` | `'kappa'` | `"kappa"` plots one curve per κ state; `"lambda"` plots selected λ pairs. |
| `idx_el_lambda` | `None` | Required for λ mode: electronic-state number used to select pair columns. The current implementation uses substring matching; preselect exact pairs as shown above. |
| `delta` | `4.8` | Lorentzian half-width in cm⁻¹. **Current limitation:** forwarded in λ mode, but κ mode always uses `generate_J`'s default `4.8`. |
| `fig_size` | `(10, 10)` | Matplotlib figure size `(width, height)` in inches. |
| `fontsize_x_label` | `10` | Frequency-axis label font size in points. |
| `fontsize_y_label` | `10` | Electronic-state/pair-axis label font size in points. |
| `fontsize_z_label` | `10` | Spectral-density-axis label font size in points. |

Returns `None`; creates a 3D figure and calls `plt.show()`. κ mode currently ignores the supplied `delta`; the examples use the implemented default. The plotting unit/alignment notes above also apply to the lower-level evaluator.

</details>

### Evaluate J at one frequency

For numerical values without drawing a figure, reuse the aligned plotting object from the κ example:

```python
j_values = scan_J.generate_J(
    PyPC_obj=kappa_plot,
    omega=100,
    mode="kappa",
)
print(j_values)
```

The result is one value per selected coupling-table column, in that column order.

<details>
<summary>Parameters and defaults — <code>scan_J.generate_J</code></summary>

| Parameter | Default | Meaning |
| --- | --- | --- |
| `PyPC_obj` | Required | Object with the relevant coupling dataframe and aligned `df_vibrational["omega"]` rows. No automatic unit conversion or row alignment is performed. |
| `omega` | Required | Single frequency in cm⁻¹ at which to evaluate the spectral density. |
| `mode` | `'kappa'` | `"kappa"` uses all κ columns; `"lambda"` uses pair columns selected by `idx_el_lambda`. |
| `idx_el_lambda` | `None` | Required for λ mode; selects pair labels by substring. Use a prefiltered plotting copy for exact membership. |
| `delta` | `4.8` | Positive Lorentzian half-width in cm⁻¹, used in both modes by this lower-level function. |

Returns a one-dimensional NumPy array; does not plot or save. With couplings in eV and frequencies in cm⁻¹, the numerical units are eV²/(cm⁻¹).

</details>

## Bundled databases and pretrained models

The public package contains `core/` (the `LVC` container), `io/` (adaptors, export, persistence), `generator/` (first-principles and GRCDE coupling generation), `analysis/` (heatmaps, spectral densities, scale factors), and `utils/` (conversions and plotting helpers). The 18 tracked reference CSVs and two pretrained models are listed below; installed-package paths can be resolved through `assets` as in the examples.

Bundled κ databases (paths relative to the repository root):

- `data_base/DFT_kappa_database_Ag10_Ag20_SYM.csv`
- `data_base/ams_kappa_database_Ag10_Ag20Td_Ag20C3_Ag20Cs_Ag20C2v_Ag20C2v_Ag56.csv`
- `data_base/ams_kappa_database_Ag10_Ag20Td_Ag56.csv`
- `data_base/orca_kappa_database_Ag10_Ag20Td_Ag20C3_Ag20Cs_Ag20C2v.csv`
- `data_base/orca_qchem_kappa_database_Ag10_Ag20Td_Ag20C3_Ag20Cs_Ag20C2v.csv`
- `data_base/plusTB_kappa_database_Ag10_Ag20_Ag56_SYM.csv`
- `data_base/plusTB_kappa_database_Ag10_Ag20_Ag56_SYM_ModE.csv`
- `data_base/plusTB_kappa_database_Ag10_Ag20_SYM.csv`
- `data_base/qchem_kappa_database_Ag10Td_SYM.csv`
- `data_base/qchem_kappa_database_Ag10_Ag20Td_Ag20C3.csv`

Bundled λ databases:

- `data_base/lambda_database_Ag10_Ag10_Ag20_Ag20_Ag56_Ag56.csv`
- `data_base/lambda_td_database_from_kappa_c3v_Ag10.csv`
- `data_base/qchem_lambda_Ag10Td_Ag20Td_Ag20C3v.csv`
- `data_base/qchem_lambda_database_Ag10.csv`
- `data_base/qchem_lambda_database_Ag10_Ag20.csv`
- `data_base/qchem_lambda_database_Ag10_Ag20Td_Ag20C3.csv`
- `data_base/qchem_lambda_database_Ag10_Ag20Td_Ag20C3_plus_Ag20C3vK_Ag20C3vK.csv`
- `data_base/qchem_lambda_database_Ag20Td_Ag20C3.csv`

Bundled pretrained models:

- `models/polynomial_reg_abs_plusTB2DFT.pkl`
- `models/randomforest_reg_plusTB2DFT.pkl`

### Optional TB→DFT κ transform

This pretrained regression step is separate from GRCDE: it transforms existing κ values without reference selection or KDE sampling. It requires a populated κ model with the full mode layout expected by the transform (which slices from mode label 7); do not apply it directly to the selected-block Pipeline III example.

```python
from PyPC.core import transform_kappa_pTB2DFT

# Start from the full first-principles κ object built from your TB outputs.
transformed = model.copy()
transform_kappa_pTB2DFT(
    PyPC_obj=transformed,
    model=str(assets / "models" / "randomforest_reg_plusTB2DFT.pkl"),
)
```

The transform updates the object in place. Its applicability depends on the pretrained model's training domain; it does not establish DFT accuracy for arbitrary targets.

<details>
<summary>Parameters and defaults — <code>transform_kappa_pTB2DFT</code></summary>

| Parameter | Default | Meaning |
| --- | --- | --- |
| `PyPC_obj` | Required | Full-mode object with existing TB κ, gradient-state metadata, and compatible dataframe labels. Updated in place; returns `None`. |
| `model` | `'PyPC/models/randomforest_reg_plusTB2DFT.pkl'` | Serialized regression model filename. The default is relative to the current working directory; use the explicit installed-package path shown in the example. Requires a compatible model exposing `predict`. |

</details>

## Related Study: Plasmonic Cavity Quantum Dynamics under Linear Vibronic Coupling

The study compares Ag₁₀ absorption spectra and electronic-state population dynamics from first-principles LVC Hamiltonians with those from hybrid FP/GRCDE models. The comparisons support qualitative agreement in the tested absorption features and early bright-to-dark population redistribution, with differences in detailed dynamics. Supporting Information §S1 compares direct conditional-mean assignment with KDE settings; §S1.1 compares five sampled Hamiltonian realizations and reports variation in population traces and spectral line shapes. These comparisons do not establish realization-independent predictions or statistical convergence.

For Ag₂₀, the calculated absorption spectra are compared with experiment while examining cluster symmetry, electronic-structure treatment, and vibronic couplings. For Ag₅₅ and Ag₁₂₀, Pipeline III absorption spectra are compared with experimental absorption profiles, including their main peaks and broadening. These are comparisons of the reported observables, not experimental validation of individual inferred κ or λ coefficients or of population dynamics for those larger clusters.

The public checkout supplies the library, reference CSVs, and pretrained models. It does not include the study's experiment scripts, raw electronic-structure outputs, prepared Hamiltonians, or propagation inputs. It also lacks the `ignore_kde` option used for direct conditional-mean generation in the study's development workflow. The manuscript's software availability statement says that scripts and code used to generate and analyze its results are available in this repository; the experiment files needed to support that broader statement are absent from public `main`.

## Citing

If you use PyPC in your research, please cite the software using [CITATION.cff](CITATION.cff).

## Credits

PyPC was developed by Mohammad Shams under the supervision of Zahra Jamshidi.

## License

The PyPC source code is licensed under the GNU General Public License, version 3 or any later version (`GPL-3.0-or-later`). See [LICENSE](LICENSE) for the full text.

License terms for the datasets in `data_base/` and the pretrained models in `models/` are pending.

## Contributing

Issues and pull requests are welcome. Please share a minimal example if you encounter parsing or unit-handling edge cases.
