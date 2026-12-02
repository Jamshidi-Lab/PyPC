import re
import numpy as np
import pandas as pd
from sklearn.neighbors import KernelDensity


from PyPC.io import save_PyPC
from PyPC.utils import (
    tprint,
    get_dict_values_pair_states,
    plot_hist_KDE,
    gen_lambda_dict,
    unitconvertor
)


from typing import Optional, Sequence, Dict, Tuple, Any
import itertools
import warnings
import traceback
warnings.filterwarnings("ignore")
# np.random.seed(2024)



def FP(PyPC_obj, nac_out, nac=None, gen_report=False, auto_save=True, save_path=None):
    """
    Calculate the lambda matrix for non-adiabatic couplings.

    This method computes the lambda matrix which is essential for non-adiabatic coupling calculations.
    The lambda matrix is calculated using the mass-weighted eigenvectors of the Hessian and the non-adiabatic
    coupling vectors provided or loaded from a file. The calculation involves converting frequencies to atomic units,
    adjusting for mass-weighting, and performing matrix multiplication to obtain the final lambda matrix.

    The lambda matrix is adjusted to set very small values (below 1e-8) to zero for numerical stability.

    Parameters:
    nac (str or None): Path to the file containing non-adiabatic couplings or None. If None, the method will prompt
                        the user to input the path.

    Raises:
    Exception: If there is an error in loading the non-adiabatic couplings or during the calculation of the lambda matrix.

    Outputs:
    Updates the `lambda_mat` attribute of the class with the calculated lambda matrix, including trivial modes as zero rows.
    """
    
    try:
        if PyPC_obj.package_name.lower() in ['orca']:
            if (PyPC_obj.idx_nac_states is None) & (nac_out is not None):
                PyPC_obj.__nac_out__ = nac_out
                PyPC_obj.__etl_nac_out__()
        elif PyPC_obj.package_name.lower() in ['qchem']:
            if (PyPC_obj.idx_nac_states is None) & (nac_out is not None):
                PyPC_obj.__nac_dir__ = nac_out
                PyPC_obj.__etl_nac_out__()
        
        if nac == None:
            nac = PyPC_obj.non_adiabatic_couplings
            if nac is None or (isinstance(nac, np.ndarray) and nac.size == 0):
                nac = np.loadtxt(input("--> Enter the directory for non adiabtic couplings: \n"))
            
        else:
            nac = np.loadtxt(nac)
            
            tprint('--> Non adiabatic couplings loaded successfully')
        
    except Exception:
        
        tprint("!!! Something is wrong with loading non adiabtic couplings")
        traceback.print_exc()
        
        
    try:
        
        tm = PyPC_obj.num_trivial_modes
        ns = PyPC_obj.num_nac_states
        
        freq_au = np.array(PyPC_obj.freqs_vec) * unitconvertor.cmInv2au
        
        vec_fw = np.array([1/np.sqrt(np.abs(w)) for w in freq_au[tm:]]).astype(float).reshape(1,-1)
        vec_mw = np.array([1/np.sqrt(i*unitconvertor.amu2au) for i in PyPC_obj.atomic_masses for _ in range(3)]).reshape(-1,1)
        
        nmodes = PyPC_obj.evecs_mw_hess[:,tm:]
        fw_nmodes = nmodes * vec_fw
        fmw_nmodes = fw_nmodes * vec_mw
        
        PyPC_obj.lambda_mat = fmw_nmodes.T @ nac
        PyPC_obj.lambda_mat[np.abs(PyPC_obj.lambda_mat) < 1e-8] = 0
        
        trivil_mat = np.zeros([tm, ns])
        PyPC_obj.lambda_mat = np.vstack([trivil_mat, PyPC_obj.lambda_mat])
        PyPC_obj.lambda_dict = gen_lambda_dict(state_idx=PyPC_obj.idx_nac_states,
                                                freq_idx=np.arange(1,PyPC_obj.dof+1),
                                                lambda_mat=PyPC_obj.lambda_mat)
        PyPC_obj.gen_df()
        PyPC_obj.gen_df_lambda()
        
        tprint("--> Lambda in a.u. calculated successfully")

    except Exception:
        
        tprint("!!! Something goes wrong with lambda calculations")
        traceback.print_exc()   

    if gen_report: PyPC_obj.gen_report()

    if auto_save:
        if save_path:
            save_PyPC(PyPC_obj, path=save_path)
        else:
            save_PyPC(PyPC_obj)

def GRCDE_data_processor(
        PyPC_obj_list: list,
        thr_tdm: float = 1,
        shuffle_data: bool = True,
        use_vib_sym: bool = False,
        use_ecg: bool = False,
):
    """
    Build a unified lambda database for a list of PyPC objects.

    The function supports two configurable features:
    - Pairing scheme control via `use_ecg`
    - Optional vibrational symmetry annotation via `use_vib_sym`

    Parameters
    ----------
    PyPC_obj_list : list
        List of PyPC objects.
    thr_tdm : float, optional
        TDM threshold passed to `get_dict_values_pair_states`.
    shuffle_data : bool, optional
        If True, shuffle rows of the final dataframe before writing/returning.
    use_vib_sym : bool, optional
        If True, include vibrational symmetry labels from
        `PyPC_obj.df_vibrational` (column `'sym'`) in the output.
    use_ecg : bool, optional
        If False, use NAC-based state pairing and lambda from `df_lambda`.
        If True, use ECG-based state pairing and lambda from `df_kappa`.

    Pairing scheme
    --------------
    When use_ecg=False:
        * Uses NAC-style state pairing (`idx_nac_states`)
        * Reads lambda values from `PyPC_obj.df_lambda`.

    When use_ecg=True:
        * Uses ECG-style state pairing (`idx_ecg_states` combinations)
        * Constructs lambda values from `PyPC_obj.df_kappa`
          together with vibrational information.

    Output schema
    -------------
    When use_vib_sym=True:
        The returned dataframe has columns:
            ['freq', 'sym', 'state_type', 'lambda', 'lambda_ow']

    When use_vib_sym=False:
        The returned dataframe has columns:
            ['freq', 'state_type', 'lambda', 'lambda_ow']

    Side effects
    ------------
    Writes a CSV file named:
        'lambda_database_<chem_formulas>.csv'
    where <chem_formulas> is the '_'-joined list of chemical formulas
    for all objects in `PyPC_obj_list`.

    Returns
    -------
    pandas.DataFrame
        The assembled lambda database, with columns ordered as described
        in the Output schema section.
    """

    def _build_csv_name(objs):
        chem = '_'.join(obj.ase_obj.get_chemical_formula() for obj in objs)
        return f'lambda_database_{chem}.csv'

    def _finalize_df(df: pd.DataFrame) -> pd.DataFrame:
        # Enforce uniform column ordering based on the selected features
        if use_vib_sym:
            desired_cols = ['freq', 'sym', 'state_type', 'lambda', 'lambda_ow']
        else:
            desired_cols = ['freq', 'state_type', 'lambda', 'lambda_ow']

        # Only keep / reorder the columns that actually exist
        existing_cols = [c for c in desired_cols if c in df.columns]
        df = df[existing_cols]

        if shuffle_data:
            df = df.sample(frac=1).reset_index(drop=True)

        csv_name = _build_csv_name(PyPC_obj_list)
        df.to_csv(csv_name, index=True)
        return df

    def _compute_lambda_nac() -> pd.DataFrame:
        """Compute lambda table using NAC-style pairing and df_lambda."""
        objs_num = len(PyPC_obj_list)
        obj_dicts = [
            get_dict_values_pair_states(
                obj,
                thr_tdm=thr_tdm,
                use_ecg_pairs=False,
                keep_DB=False,
            )
            for obj in PyPC_obj_list
        ]

        df_lambda_obj_list = []

        for i in range(objs_num):
            obj = PyPC_obj_list[i]
            state_dict = obj_dicts[i]
            obj_states = list(state_dict.keys())

            tr_dof = obj.num_trivial_modes
            v_dof = obj.num_internal_coords

            # Lambda values per internal mode
            df_lambda = obj.df_lambda[tr_dof:]

            # Optional symmetry from vibrational dataframe
            if use_vib_sym:
                sym_series = obj.df_vibrational.loc[tr_dof + 1:, 'sym']
                sym_vec = sym_series.values
            else:
                sym_vec = None

            df_states_list = []

            for state_type in obj_states:
                states = state_dict[state_type]
                if not states:
                    continue

                states_num = len(states)

                freq_vec = np.concatenate(
                    [np.abs(obj.freqs_vec[tr_dof:]) for _ in range(states_num)]
                ).flatten()

                data = {
                    'lambda': df_lambda.loc[:, states].values.T.flatten(),
                    'freq': freq_vec,
                    'state_type': [state_type for _ in range(v_dof * states_num)],
                }

                if use_vib_sym:
                    sym_rep = np.concatenate(
                        [sym_vec for _ in range(states_num)]
                    ).flatten()
                    data['sym'] = sym_rep

                df_states_list.append(pd.DataFrame(data))

            if df_states_list:
                df_states = pd.concat(df_states_list, ignore_index=True)
                df_lambda_obj_list.append(df_states)

        df_final = pd.concat(df_lambda_obj_list, ignore_index=True)

        # lambda_ow = lambda / (omega * conversion)
        df_final['lambda_ow'] = df_final['lambda'] / (
            df_final['freq'] * unitconvertor.cmInv2au
        )

        return df_final

    def _compute_lambda_ecg() -> pd.DataFrame:
        """Compute lambda table using ECG-style pairing and df_kappa."""
        all_data = []

        def _resolve_kappa_column(obj, label: str):
            """
            Map a pair label component (e.g. '25', '25A') to an actual
            df_kappa column. Strategy:
              1) Exact column match
              2) Match by leading integer (same electronic state index)
            Returns the column label to use, or None if no match.
            """
            cols = list(obj.df_kappa.columns)

            # 1) Direct match
            if label in cols:
                return label

            # 2) Leading-integer match
            s = str(label)
            m = re.match(r"(\d+)", s)
            if not m:
                return None
            target = int(m.group(1))

            # First, integer columns
            for c in cols:
                if isinstance(c, int) and c == target:
                    return c

            # Then, any column whose leading integer matches
            for c in cols:
                m2 = re.match(r"(\d+)", str(c))
                if m2 and int(m2.group(1)) == target:
                    return c

            return None

        for PyPC_obj in PyPC_obj_list:
            dict_states = get_dict_values_pair_states(
                PyPC_obj,
                thr_tdm=thr_tdm,
                use_ecg_pairs=True,
                keep_DB=True,
            )

            tr_dof = PyPC_obj.num_trivial_modes
            ic_dof = PyPC_obj.num_internal_coords

            freq = PyPC_obj.df_vibrational.loc[tr_dof + 1:, 'omega']
            if use_vib_sym:
                sym = PyPC_obj.df_vibrational.loc[tr_dof + 1:, 'sym']
            else:
                sym = None

            for state_type, state_pairs in dict_states.items():
                for pair in state_pairs:
                    state_label = [''.join(sorted(state_type))] * ic_dof

                    left_label, right_label = pair.split('&')

                    if state_type in {'DD', 'BB'}:
                        col_left = _resolve_kappa_column(PyPC_obj, left_label)
                        col_right = _resolve_kappa_column(PyPC_obj, right_label)
                        if col_left is None or col_right is None:
                            continue

                        lambda_1 = PyPC_obj.df_kappa.loc[tr_dof + 1:, col_left]
                        lambda_2 = PyPC_obj.df_kappa.loc[tr_dof + 1:, col_right]

                        if use_vib_sym:
                            all_data.extend(zip(freq, sym, state_label, lambda_1))
                            all_data.extend(zip(freq, sym, state_label, lambda_2))
                        else:
                            all_data.extend(zip(freq, state_label, lambda_1))
                            all_data.extend(zip(freq, state_label, lambda_2))

                    elif state_type in {'BD', 'DB'}:
                        use_label = right_label if state_type == 'BD' else left_label
                        col = _resolve_kappa_column(PyPC_obj, use_label)
                        if col is None:
                            continue

                        lambda_ = PyPC_obj.df_kappa.loc[tr_dof + 1:, col]

                        if use_vib_sym:
                            all_data.extend(zip(freq, sym, state_label, lambda_))
                        else:
                            all_data.extend(zip(freq, state_label, lambda_))

        if use_vib_sym:
            df = pd.DataFrame(all_data, columns=['freq', 'sym', 'state_type', 'lambda'])
        else:
            df = pd.DataFrame(all_data, columns=['freq', 'state_type', 'lambda'])

        df['lambda_ow'] = df['lambda'] / (
            df['freq'] * unitconvertor.cmInv2au
        )

        return df

    # Feature-controlled computation path
    if use_ecg:
        df = _compute_lambda_ecg()
    else:
        df = _compute_lambda_nac()

    return _finalize_df(df)

    # NOTE: legacy _process_ecg / _process_nac implementation removed in favor
    # of the unified, feature-controlled path above.


def GRCDE(
        PyPC_obj,
        idx_es: str,
        idx_vs: str,
        data_path: str,
        sym_filter: bool = False,
        sym_vs: str = None,
        thr_tdm: float = 1,
        thr_lambda: float = None,
        lambda_ow: bool = False,
        bw: float = 5e-6,
        n_sample: int = 4,
        analyse_mode: bool = False,
        baysian_fit: bool = False,
        filter_features: Optional[Sequence[str]] = None,
        min_samples: int = 50,
        fallback_ladder: Optional[Sequence[Sequence[str]]] = None,
        use_normalization: bool = True,
        gen_report: bool = False,
        auto_save: bool = True,
        save_path: str = None, 
):
    """
    GRCDE uses equally weighted KDE by default.

    baysian_fit : bool, default False
        Set True to opt into experimental descriptor-based KDE weighting.

    Features:

      - Minimum sample size criterion (min_samples)
      - Explicit fallback ladder over feature combinations (fallback_ladder)
      - Window-based numeric filters for vib_frequency using global std / range
      - Optional experimental weighting in KDE (frequency + discrete penalties)
      - Optional Z-score normalization of frequencies (use_normalization)
      - Metadata persistence in PyPC_obj.GRCDE_lambda_metadata

    Features available for filtering / fallback ladder:
        - "state_type"    : BB, BD, DD from TDM thresholding
        - "vib_frequency" : vibrational frequency
        - "vib_symmetry"  : vibrational symmetry (only if sym_filter=True)

    If all feature combinations fail for a given (ES-pair, VS), the whole
    dataset (post thr_lambda) is used, with a loud warning.
    """

    # one-time helper used only here
    def tdm2st(tdm_2: float, thr=1.0) -> str:
        return 'B' if tdm_2 >= thr else 'D'

    # --------------------------------------------------
    # Load & prefilter raw DB
    # --------------------------------------------------
    df = pd.read_csv(data_path, index_col=0)

    if thr_lambda is not None:
        df = df[np.abs(df['lambda']) >= thr_lambda]

    if df.empty:
        raise ValueError(
            f"Dataset is empty after applying threshold thr_lambda={thr_lambda} on |lambda|."
        )

    # --------------------------------------------------
    # Electronic state pair construction
    # --------------------------------------------------
    # idx_es: "1 2 3" -> pairs "1&2", "1&3", "2&3"
    idx_es_tokens = idx_es.strip().split()
    idx_es_pairs = ['&'.join(comb) for comb in itertools.combinations(idx_es_tokens, 2)]
    # 0-based indices for state list access
    idx_es_list = [(int(i.split('&')[0]) - 1, int(i.split('&')[1]) - 1) for i in idx_es_pairs]

    # State types from TDM, supporting both tdm_2 and df_electronic
    if hasattr(PyPC_obj, "tdm_2"):
        state_types = [
            tdm2st(PyPC_obj.df_electronic.tdm_2.loc[pair[0]], thr_tdm) +
            tdm2st(PyPC_obj.df_electronic.tdm_2.loc[pair[1]], thr_tdm)
            for pair in idx_es_list
        ]
    else:
        # fallback to df_electronic, column 3 as in original lambda GRCDE
        state_types = [
            tdm2st(PyPC_obj.df_electronic.iloc[pair[0], 3], thr_tdm) +
            tdm2st(PyPC_obj.df_electronic.iloc[pair[1], 3], thr_tdm)
            for pair in idx_es_list
        ]

    # Normalize DB/BD weirdness
    state_types = ['BD' if s == 'DB' else s for s in state_types]

    # --------------------------------------------------
    # Vibrational indices & frequencies
    # --------------------------------------------------
    idx_vs_int = [int(i) for i in idx_vs.strip().split()]   # 1-based labels
    idx_vs_list = [i - 1 for i in idx_vs_int]               # 0-based for access
    freqs = np.array([np.abs(float(PyPC_obj.freqs_vec[i])) for i in idx_vs_list])

    # --------------------------------------------------
    # Symmetry handling
    # --------------------------------------------------
    if sym_filter:
        if sym_vs is None:
            # use full vibrational sym list, then map to selected idx_vs
            sym_all = np.array(PyPC_obj.df_vibrational['sym'].values)
            sym_vs_list = [sym_all[k] for k in idx_vs_list]
        else:
            sym_vs_list = sym_vs.strip().split()
            if len(sym_vs_list) != len(idx_vs_list):
                raise ValueError(
                    f"Length mismatch: len(sym_vs)={len(sym_vs_list)} "
                    f"vs len(idx_vs)={len(idx_vs_list)}"
                )
    else:
        sym_vs_list = None

    # --------------------------------------------------
    # Filtering feature configuration
    # --------------------------------------------------
    valid_features = {"state_type", "vib_frequency", "vib_symmetry"}

    def _clean_feature_list(features: Sequence[str]) -> Sequence[str]:
        seen = set()
        cleaned = []
        for f in features:
            if f not in valid_features:
                raise ValueError(
                    f"Invalid filter feature '{f}'. "
                    f"Allowed values are: {sorted(valid_features)}."
                )
            if f == "vib_symmetry" and not sym_filter:
                raise ValueError(
                    "filter_features/fallback_ladder contains 'vib_symmetry' "
                    "but sym_filter=False / no symmetry in use."
                )
            if f not in seen:
                cleaned.append(f)
                seen.add(f)
        return cleaned

    # Base feature set from filter_features or defaults
    if filter_features is None:
        if sym_filter:
            base_features = ["state_type", "vib_frequency", "vib_symmetry"]
        else:
            base_features = ["state_type", "vib_frequency"]
    else:
        base_features = _clean_feature_list(list(filter_features))

    # Build fallback ladder:
    #   - if user provided fallback_ladder, validate and use it;
    #   - else, derive from defaults intersected with base_features.
    if fallback_ladder is not None:
        ladder_tmp: Sequence[Sequence[str]] = []
        for combo in fallback_ladder:
            combo_clean = _clean_feature_list(list(combo))
            ladder_tmp.append(combo_clean)
        fallback_ladder = ladder_tmp
    else:
        if sym_filter:
            default_ladder = [
                ["state_type", "vib_frequency", "vib_symmetry"],
                ["state_type", "vib_frequency"],
                ["state_type", "vib_symmetry"],
                ["vib_frequency", "vib_symmetry"],
                ["state_type"],
                ["vib_frequency"],
                []
            ]
        else:
            default_ladder = [
                ["state_type", "vib_frequency"],
                ["state_type"],
                ["vib_frequency"],
                []
            ]

        base_set = set(base_features)
        ladder_tmp = []
        for combo in default_ladder:
            combo_filtered = [f for f in combo if f in base_set]
            combo_clean = _clean_feature_list(combo_filtered)
            ladder_tmp.append(combo_clean)
        fallback_ladder = ladder_tmp

    if not fallback_ladder:
        fallback_ladder = [[]]

    any_nonempty_feature_set = any(len(fs) > 0 for fs in fallback_ladder)

    # --------------------------------------------------
    # Global numeric statistics & tolerances for frequency
    # --------------------------------------------------
    freq_vals_all = df['freq'].values.astype(float)
    freq_mean = float(np.nanmean(freq_vals_all))
    freq_std = float(np.nanstd(freq_vals_all))
    freq_std_nonzero = freq_std if freq_std > 0.0 else 1.0

    def _compute_tol(vals: np.ndarray, std_val: float) -> float:
        if np.isnan(std_val) or std_val <= 0.0:
            vmin = float(np.nanmin(vals))
            vmax = float(np.nanmax(vals))
            vrange = vmax - vmin
            if vrange > 0:
                return 0.01 * vrange
            return 1e-8
        # 1σ window
        return std_val

    freq_tol_real = _compute_tol(freq_vals_all, freq_std)

    # Normalization switch
    if use_normalization:
        df['freq_norm'] = (df['freq'].astype(float) - freq_mean) / freq_std_nonzero
        freq_tol_norm = freq_tol_real / freq_std_nonzero
    else:
        df['freq_norm'] = df['freq'].astype(float)
        freq_tol_norm = freq_tol_real

    # --------------------------------------------------
    # Helper: apply explicit fallback ladder
    # --------------------------------------------------
    def _select_subset(
            df_all: pd.DataFrame,
            st_type: str,
            target_freq_norm: float,
            sym_val: Optional[str],
            ladder: Sequence[Sequence[str]],
            min_samples: int,
    ) -> Tuple[pd.DataFrame, Sequence[str], bool, bool]:
        """
        Try each feature-combination in the ladder in order.
        For each combination:
          - Apply all its features as AND-filters using windowed freq_norm and exact symmetry/state_type.
          - If result has >= min_samples rows, accept it.
          - Otherwise, keep the largest non-empty subset below min_samples.

        If no combination yields >= min_samples but some give non-empty subsets,
        return the largest of those and mark below_min_samples=True.

        If everything is empty, fall back to df_all and mark used_unfiltered=True.
        """
        best_df = None
        best_features = None
        best_n = 0
        best_is_unfiltered = False

        for combo in ladder:
            df_current = df_all

            for feature in combo:
                if feature == "state_type":
                    mask = df_current['state_type'].values == st_type
                elif feature == "vib_frequency":
                    mask = (
                        np.abs(df_current['freq_norm'].values.astype(float) - target_freq_norm)
                        <= freq_tol_norm
                    )
                elif feature == "vib_symmetry":
                    if sym_val is None:
                        raise ValueError(
                            "Feature 'vib_symmetry' requested in ladder but no symmetry value is given."
                        )
                    mask = df_current['sym'].values == sym_val
                else:
                    raise RuntimeError(f"Unexpected feature '{feature}' in fallback ladder.")

                df_current = df_current[mask]
                if df_current.empty:
                    break

            n = len(df_current)
            if n == 0:
                continue

            cleaned_features: Sequence[str] = []
            seen_local = set()
            for f in combo:
                if f not in seen_local:
                    cleaned_features.append(f)
                    seen_local.add(f)

            if n >= min_samples:
                used_unfiltered = (len(cleaned_features) == 0 and any_nonempty_feature_set)
                return df_current, cleaned_features, used_unfiltered, False

            if n > best_n:
                best_df = df_current
                best_features = cleaned_features
                best_n = n
                best_is_unfiltered = (len(cleaned_features) == 0 and any_nonempty_feature_set)

        if best_df is not None:
            return best_df, best_features or [], best_is_unfiltered, True

        used_unfiltered = True
        below_min_samples = len(df_all) < min_samples
        return df_all, [], used_unfiltered, below_min_samples

    # --------------------------------------------------
    # Main loop over state types & vibrational modes
    # --------------------------------------------------
    lambda_mat = []
    metadata_pairs: Dict[Tuple[str, int], Dict[str, Any]] = {}

    # sanity: DB/BD etc needs state_type column in df
    if 'state_type' not in df.columns:
        raise ValueError(
            "Input lambda dataset must contain a 'state_type' column for filtering."
        )

    for i, st_type in enumerate(state_types):
        pair_label = idx_es_pairs[i]   # e.g. "1&2"
        sample_vec = []

        for j, freq_val in enumerate(freqs):
            vs_label = idx_vs_int[j]
            sym_j = sym_vs_list[j] if sym_filter else None

            # Target in chosen space
            if use_normalization:
                target_freq_norm = (freq_val - freq_mean) / freq_std_nonzero
            else:
                target_freq_norm = float(freq_val)

            # FILTERING via explicit fallback ladder
            df_filtered, used_features, used_unfiltered, below_min_samples = _select_subset(
                df_all=df,
                st_type=st_type,
                target_freq_norm=target_freq_norm,
                sym_val=sym_j,
                ladder=fallback_ladder,
                min_samples=min_samples,
            )

            n_points = len(df_filtered)

            if used_unfiltered and any_nonempty_feature_set:
                print(
                    f"[WARNING] All filter combinations {fallback_ladder} produced empty subsets "
                    f"for ES-pair={pair_label}, VS={vs_label}"
                    + (f", sym={sym_j}" if sym_j is not None else "")
                    + ". Lambda (LVC) parameters are being generated using the whole dataset. "
                      "User is advised to change the filtering combination or its order."
                )

            if below_min_samples:
                print(
                    f"[WARNING] Only {n_points} samples for ES-pair={pair_label}, VS={vs_label}"
                    + (f", sym={sym_j}" if sym_j is not None else "")
                    + f". This is below min_samples={min_samples}. KDE statistics may be noisy."
                )

            if df_filtered.empty:
                raise RuntimeError(
                    f"Filtering logic produced an empty dataset for ES-pair={pair_label}, "
                    f"VS={vs_label} even after fallback."
                )

            df_local = df_filtered.copy()

            # choose lambda vs lambda_ow
            if lambda_ow:
                data = df_local['lambda_ow'].values.astype(float)
            else:
                data = df_local['lambda'].values.astype(float)

            data = data.reshape(-1, 1)

            # --------------------------------------------------
            # Soft "Bayesian" weights:
            #   - Gaussian in frequency space
            #   - penalties if state_type / symmetry mismatch (when those
            #     features were NOT enforced in filtering for this pair)
            # --------------------------------------------------
            freq_vals_local_norm = df_local['freq_norm'].values.astype(float)
            if baysian_fit:
                d_freq = freq_vals_local_norm - target_freq_norm
                sq_dist_freq = d_freq ** 2

                # discrete penalties
                alpha_state = 4.0
                alpha_sym = 4.0

                penalty = np.zeros_like(sq_dist_freq)

                # if state_type not enforced in used_features, penalize mismatches
                if "state_type" not in used_features:
                    st_col = df_local['state_type'].values
                    mismatch_st = (st_col != st_type).astype(float)
                    penalty += alpha_state * mismatch_st

                # if symmetry not enforced, penalize mismatches (if sym_filter in use)
                if sym_filter and sym_j is not None and "vib_symmetry" not in used_features:
                    sym_col = df_local['sym'].values
                    mismatch_sym = (sym_col != sym_j).astype(float)
                    penalty += alpha_sym * mismatch_sym

                exponent = -0.5 * (sq_dist_freq + penalty)
                weights_raw = np.exp(exponent)

                if np.all(weights_raw == 0):
                    weights = np.ones_like(weights_raw)
                else:
                    weights = weights_raw
            else:
                # Uniform weights (no Bayesian-like weighting)
                weights = np.ones_like(freq_vals_local_norm)

            # KDE with sample weights
            kde = KernelDensity(kernel='gaussian', bandwidth=bw)
            try:
                kde.fit(data, sample_weight=weights)
            except TypeError:
                kde.fit(data)

            x = np.linspace(data.min(), data.max(), 1000).reshape(-1, 1)
            log_dens = kde.score_samples(x)
            y = np.exp(log_dens).reshape(-1, 1)

            sample = kde.sample(n_sample)
            sample_mean = float(np.round(np.mean(sample), 6))

            kde_data = {
                'model': kde,
                'values': data,
                'x': x,
                'y': y,
                'sample': sample,
                'weights': weights,
            }

            if analyse_mode:
                print(f'Electronic State Pair: {pair_label} ({st_type})')
                print(f'Vibrational State: {vs_label}')
                if sym_filter:
                    print(f'Symmetry State: {sym_j}')
                print(f"Fallback ladder: {fallback_ladder}")
                print(f"Used filtering features: {used_features or 'none (unfiltered)'}")
                print(f"n_samples: {n_points}  (min_samples={min_samples})")
                print(
                    f"use_normalization: {use_normalization}, "
                    f"freq_tol_real: {freq_tol_real:.4g}, freq_tol_norm: {freq_tol_norm:.4g}"
                )
                print()
                print('Filtered data base:')
                print(df_local, '\n')
                print('Statistical descriptions:')
                print(df_local.describe().loc[['count', 'mean', 'std', 'min', 'max'], :], '\n')
                print('Fit Information:')
                print(f'Number of generated samples = {n_sample}')
                print(f'Stat-Lambda Value = {sample_mean} a.u./Bohr')
                plot_hist_KDE(kde_data, fig_size=(6, 4))

            sample_vec.append(sample_mean)

            # Per-pair metadata
            key = (pair_label, vs_label)
            metadata_pairs[key] = {
                "used_features": used_features,
                "used_unfiltered": used_unfiltered,
                "below_min_samples": below_min_samples,
                "n_samples": int(n_points),
                "state_type": st_type,
                "freq_target": float(freq_val),
                "freq_target_norm": float(target_freq_norm),
                "sym_target": sym_j,
                "freq_tol_real": float(freq_tol_real),
                "freq_tol_norm": float(freq_tol_norm),
            }

        sample_vec = np.array(sample_vec)

        if lambda_ow:
            sample_vec = np.array([
                l_ow * (w * unitconvertor.cmInv2au)
                for l_ow, w in zip(sample_vec, freqs)
            ])

        lambda_mat.append(sample_vec)

    # --------------------------------------------------
    # Post-processing & assignment to PyPC_obj
    # --------------------------------------------------
    lambda_mat = np.vstack(lambda_mat).T

    PyPC_obj.lambda_mat = lambda_mat
    PyPC_obj.gen_df()

    PyPC_obj.lambda_dict = gen_lambda_dict(
        state_idx=idx_es_pairs,
        freq_idx=idx_vs_int,
        lambda_mat=lambda_mat
    )

    PyPC_obj.df_lambda = pd.DataFrame(
        lambda_mat,
        columns=idx_es_pairs,
        index=idx_vs_int
    )

    print(f'Lambda Matrix:\n{PyPC_obj.df_lambda}\n')

    PyPC_obj.idx_nac_states = idx_es_pairs
    PyPC_obj.num_nac_states = len(idx_es_pairs)

    # Attach metadata (separate from kappa so you don't nuke it by accident)
    PyPC_obj.GRCDE_lambda_metadata = {
        "global": {
            "min_samples": int(min_samples),
            "use_normalization": bool(use_normalization),
            "freq_mean_global": float(freq_mean),
            "freq_std_global": float(freq_std),
            "freq_tol_real": float(freq_tol_real),
            "freq_tol_norm": float(freq_tol_norm),
            "fallback_ladder": [list(fs) for fs in fallback_ladder],
            "thr_lambda": thr_lambda,
            "thr_tdm": float(thr_tdm),
            "sym_filter": bool(sym_filter),
        },
        "pairs": metadata_pairs,
    }

    if gen_report:
        PyPC_obj.gen_report()

    if auto_save:
        if save_path:
            save_PyPC(PyPC_obj, path=save_path)
        else:
            save_PyPC(PyPC_obj)

    if analyse_mode:
        print('Statistical descriptions:')
        print(PyPC_obj.df_lambda.describe().loc[['count', 'mean', 'std', 'min', 'max'], :])

if __name__ == "__main__":

    from PyPC.io import load_PyPC
    from PyPC.generator import lambda_gen

    ag10_td_qchem = load_PyPC('pkl_files/PyPC_Ag10_Td_LVC_obj_QChem_ek.pkl')

    lambda_gen.GRCDE(
        PyPC_obj=ag10_td_qchem,                              # PyPC-like object with energies, freqs, TDMs, etc.

        idx_es="22 23 24 25 26 27 28 29 30",        # electronic states (1-based labels in your convention)
                                                    # internal pairs: (22,23), (22,24), ..., (29,30)

        idx_vs="7 8 9 10 11 15 16 17 18 19 24 25 26 27 28 29",         # vibrational states (1-based indices)

        data_path="PyPC/data_base/lambda_td_database_from_kappa_c3v_Ag10.csv", # CSV with columns: freq, lambda, [lambda_ow], state_type, sym, ...

        # ---------- Symmetry handling ----------
        sym_filter=True,                            # use vibrational symmetry in filtering / weights
        sym_vs="E E T2 T2 T2 E E T2 T2 T2 T2 T2 T2 T2 T2 T2", # symmetry of modes 4,7,9,12 (same length/order as idx_vs)

        # ---------- State-type & lambda thresholds ----------
        thr_tdm=1.0,                                # TDM^2 threshold:
                                                    #   >= thr_tdm → 'B' (bright), < thr_tdm → 'D' (dark)
                                                    # state_type for a pair is e.g. 'BB', 'BD', 'DD'
        # thr_lambda=1e-6,                            # prefilter database: keep only |lambda| >= thr_lambda

        # ---------- Which lambda to use ----------
        lambda_ow=False,                            # if True: use 'lambda_ow' column from DB
                                                    # if False: use 'lambda'

        # ---------- KDE settings ----------
        bw=1e-5,                                    # Gaussian KDE bandwidth on lambda(/lambda_ow)
        n_sample=16,                                # number of samples drawn from KDE per (ES-pair, VS)

        # ---------- Bayesian weighting ----------
        baysian_fit=False,                          # default: equal weights; True enables experimental weighting
                                                    # if False: use uniform weights (no Bayesian weighting)

        # ---------- Analysis / debugging ----------
        analyse_mode=False,                          # print stats and show KDE plots for each pair/mode

        # ---------- Feature-based filtering configuration ----------
        filter_features=["vib_symmetry", "state_type", "vib_frequency"],
        # This is the *base* list of features you care about;
        # used only to constrain what can appear in the fallback ladder.
        # Valid: "state_type", "vib_frequency", "vib_symmetry"

        # Explicit fallback ladder over feature combinations
        fallback_ladder=[
            ["vib_symmetry", "state_type", "vib_frequency"],  # strongest filter
            ["state_type", "vib_frequency"],
            ["vib_symmetry", "vib_frequency"],
            ["state_type"],
            ["vib_frequency"],
            []                                                # fully unfiltered fallback
        ],

        # ---------- Data sufficiency ----------
        min_samples=64,                           # try to ensure at least this many DB rows per (pair, mode)
                                                # ladder combos that give < min_samples are "second class":
                                                # used only if no combo reaches this threshold

        # ---------- Normalization ----------
        use_normalization=True,                   # if True:
                                                #   - Z-score normalize freq using global mean/std
                                                #   - windows and weights work in normalized space
                                                # if False:
                                                #   - everything operates in raw freq units
    )
