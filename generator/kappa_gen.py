import numpy as np
import pandas as pd
from sklearn.neighbors import KernelDensity

from PyPC.io import save_PyPC
from PyPC.utils import tprint, plot_hist_KDE, find_nearest_numbers, gen_kappa_dict
from PyPC.utils import unitconvertor

import warnings
import traceback
from typing import Optional, Sequence, Dict, Tuple, Any

warnings.filterwarnings("ignore")
np.random.seed(2024)


def FP(PyPC_obj, grad_out, cart_grad=None, gen_report=False, auto_save=True, save_path=None):
    """
    Calculates the kappa matrix which is used to transform Cartesian gradients to mass-weighted normal mode gradients.

    The kappa matrix is computed by first converting the frequency vector from cm^-1 to atomic units, then calculating
    the transformation vectors for frequency and mass-weighting. The method then computes the kappa matrix by matrix
    multiplication of the transformed normal modes with the Cartesian gradients. The trivial modes are handled by
    appending zeros for these modes.

    Parameters:
    cart_grad (str or None): The path to the file containing the Cartesian gradients. If None, the user is prompted
                                to input the path during runtime.

    Raises:
    Exception: If there is an error in loading the Cartesian gradients or in the calculation process, it catches
                the exception and prints the traceback.        

    Outputs:
    Updates the `kappa_mat` attribute of the class with the calculated kappa matrix, including trivial modes as zero rows.
    """



    try:
        if PyPC_obj.package_name.lower() in ['orca','ams']:
            if (PyPC_obj.idx_ecg_states is None) & (grad_out is not None):
                PyPC_obj.__grad_out__ = grad_out
                PyPC_obj.__etl_grad_out__()
        elif PyPC_obj.package_name.lower() in ['qchem']:
            if (PyPC_obj.idx_ecg_states is None) & (grad_out is not None):
                PyPC_obj.__grad_dir__ = grad_out
                PyPC_obj.__etl_grad_out__()
        
        if cart_grad == None:
            cart_grad = PyPC_obj.energy_cartesian_grads
            if cart_grad.all() == None:
                cart_grad = np.loadtxt(input("--> Enter the directory for energy cartesian gradient: \n"))
            
        else:
            cart_grad = np.loadtxt(cart_grad)
            
            tprint('--> Energy Cartesian gradients loaded successfully')
        
    except Exception:
        
        tprint("!!! Something is wrong with loading energy cartesian gradient")
        traceback.print_exc()
        
        
    try:
        
        tm = PyPC_obj.num_trivial_modes
        
        ns = PyPC_obj.num_ecg_states
        
        freq_au = PyPC_obj.freqs_vec * unitconvertor.cmInv2au
        
        vec_fw = np.array([1/np.sqrt(np.abs(w)) for w in freq_au[tm:]]).astype(float).reshape(1,-1)
        vec_mw = np.array([1/np.sqrt(i*unitconvertor.amu2au) for i in PyPC_obj.atomic_masses for _ in range(3)]).reshape(-1,1)
        
        nmodes = PyPC_obj.evecs_mw_hess[:,tm:]
        fw_nmodes = nmodes * vec_fw
        fmw_nmodes = fw_nmodes * vec_mw
        
        PyPC_obj.kappa_mat = fmw_nmodes.T @ PyPC_obj.energy_cartesian_grads
        PyPC_obj.kappa_mat[np.abs(PyPC_obj.kappa_mat) < 1e-8] = 0
        
        trivil_mat = np.zeros([tm, ns])
        PyPC_obj.kappa_mat = np.vstack([trivil_mat, PyPC_obj.kappa_mat])
        PyPC_obj.kappa_dict = gen_kappa_dict(state_idx=PyPC_obj.idx_ecg_states,
                                             freq_idx=np.arange(1,PyPC_obj.dof+1),
                                             kappa_mat=PyPC_obj.kappa_mat)
        PyPC_obj.gen_df()
        PyPC_obj.gen_df_kappa()
        PyPC_obj.gen_df_kappa_ow()
        
        tprint("--> Kappa in a.u. calculated successfully")
        

    except Exception:
        
        tprint("!!! Something goes wrong with kappa calculations")
        
        traceback.print_exc()

    if gen_report: PyPC_obj.gen_report()

    if auto_save:
        if save_path:
            save_PyPC(PyPC_obj, path=save_path)
        else:
            save_PyPC(PyPC_obj)


def GRCDE_data_processor(
        PyPC_obj_list: list,
        shuffle_data: bool = True,
        use_sym: bool = False,
):
    """
    Build a kappa database for a list of PyPC objects.

    Parameters
    ----------
    PyPC_obj_list : list
        List of PyPC objects.
    shuffle_data : bool, optional
        If True, shuffle rows of the final dataframe before writing/returning.
    use_sym : bool, optional
        If True, include vibrational symmetry labels from
        `obj.df_vibrational` (column 'sym') in the output.

    Behavior
    --------
    When use_sym=False:
        * The output dataframe has columns:
              ['kappa', 'kappa_ow', 'freq', 'energy']

    When use_sym=True:
        * The output dataframe has columns:
              ['kappa', 'kappa_ow', 'freq', 'energy', 'sym']

    Side effects
    ------------
    Writes a CSV file named:
        'kappa_database_<chem_formulas>.csv'
    where <chem_formulas> is the '_'-joined list of chemical formulas
    for all objects in `PyPC_obj_list`.

    Returns
    -------
    pandas.DataFrame
        The assembled kappa database.
    """

    objs_num = len(PyPC_obj_list)
    df_kappa_obj_list = []

    for i in range(objs_num):
        obj = PyPC_obj_list[i]

        tr_dof = obj.num_trivial_modes
        n_int = obj.num_internal_coords
        n_states = obj.num_ecg_states

        # Base data
        data = {
            'kappa': obj.kappa_mat[tr_dof:].T.flatten(),
            'freq': np.concatenate(
                [np.abs(obj.freqs_vec[tr_dof:]) for _ in range(n_states)]
            ).flatten(),
            'energy': obj.df_electronic[obj.df_electronic['kappa'].notnull()]['energy']
            .values.repeat(n_int),
        }

        # Optional symmetry from vibrational dataframe
        if use_sym:
            # Symmetry per vibrational mode (non-trivial)
            sym_series = obj.df_vibrational.loc[tr_dof + 1:, 'sym']
            sym_vec = np.concatenate(
                [sym_series.values for _ in range(n_states)]
            ).flatten()
            data['sym'] = sym_vec

        df = pd.DataFrame(data)
        df_kappa_obj_list.append(df)

    df_final = pd.concat(df_kappa_obj_list, ignore_index=True)

    # kappa_ow = kappa / (omega * conversion)
    k_ow = df_final['kappa'] / (df_final['freq'] * unitconvertor.cmInv2au)
    df_final.insert(1, 'kappa_ow', k_ow)

    if shuffle_data:
        df_final = df_final.sample(frac=1).reset_index(drop=True)

    csv_name = '_'.join([i.ase_obj.get_chemical_formula() for i in PyPC_obj_list])
    csv_name = f'kappa_database_{csv_name}.csv'

    # Keep same behavior as original (index written)
    df_final.to_csv(csv_name)

    return df_final


from typing import Optional, Sequence, Dict, Tuple, Any

import numpy as np
import pandas as pd
from sklearn.neighbors import KernelDensity


def GRCDE(
        PyPC_obj,
        idx_es: str,
        idx_vs: str,
        data_path: str,
        sym_vs: str = None,
        thr: float = None,
        thr_tdm: float = 1.0,
        kappa_ow: bool = False,
        bw: float = 1e-6,
        n_sample: int = 100,
        auto_find_degenerate_es: bool = False,
        analyse_mode: bool = False,
        min_samples: int = 50,
        fallback_ladder: Optional[Sequence[Sequence[str]]] = None,
        filter_features: Optional[Sequence[str]] = None,
        use_state_type_filter: bool = False,
        use_normalization: bool = True,
        baysian_fit: bool = False,
        gen_report: bool = False,
        auto_save: bool = True,
        save_path: str = None
):
    """
    GRCDE uses equally weighted KDE by default.

    baysian_fit : bool, default False
        Set True to opt into experimental descriptor-based KDE weighting.

    Features:
      - explicit fallback ladder over feature combinations,
      - minimum sample size criterion,
      - optional Z-score normalization of freq/energy (use_normalization),
      - window-based numeric filters (freq/energy) in either raw or normalized space,
      - optional soft feature-based (\"Bayesian-like\") weighting in KDE,
      - optional state-type (bright/dark) filtering via 'state_type' column,
      - metadata persistence in PyPC_obj.GRCDE_metadata.
    """

    def tdm2st(tdm_2: float, thr: float = 1.0) -> str:
        """Map TDM^2 to a bright/dark state label."""
        return 'B' if tdm_2 >= thr else 'D'

    df = pd.read_csv(data_path, index_col=0)

    # Optional threshold on |kappa|
    if thr is not None:
        df = df[np.abs(df['kappa']) >= thr]

    if df.empty:
        raise ValueError(
            f"Dataset is empty after applying threshold thr={thr} on |kappa|."
        )

    idx_es = idx_es.strip().split()
    idx_vs = idx_vs.strip().split()

    idx_es_list = [int(i) - 1 for i in idx_es]
    idx_vs_list = [int(i) - 1 for i in idx_vs]

    # Symmetry handling
    use_symmetry = sym_vs is not None and sym_vs.strip() != ""
    if use_symmetry:
        sym_vs_list = sym_vs.strip().split()
        if len(sym_vs_list) != len(idx_vs_list):
            raise ValueError(
                f"Length mismatch: len(sym_vs)={len(sym_vs_list)} vs len(idx_vs)={len(idx_vs_list)}"
            )
    else:
        sym_vs_list = None

    # State-type (bright/dark) handling for each electronic state
    if use_state_type_filter:
        if 'state_type' not in df.columns:
            raise ValueError(
                "use_state_type_filter=True but input kappa dataset has no 'state_type' column."
            )

        if hasattr(PyPC_obj, "tdm_2"):
            es_state_types = [
                tdm2st(PyPC_obj.tdm_2[i], thr_tdm) for i in idx_es_list
            ]
        else:
            # Fallback to df_electronic column (as in lambda_gen)
            es_state_types = [
                tdm2st(PyPC_obj.df_electronic.iloc[i, 3], thr_tdm) for i in idx_es_list
            ]
    else:
        es_state_types = [None for _ in idx_es_list]

    # ----------------------------
    # Filtering feature configuration
    # ----------------------------
    valid_features = {"vib_frequency", "vib_symmetry", "el_energy"}
    if use_state_type_filter:
        valid_features.add("state_type")

    def _clean_feature_list(features: Sequence[str]) -> Sequence[str]:
        seen = set()
        cleaned = []
        for f in features:
            if f not in valid_features:
                raise ValueError(
                    f"Invalid filter feature '{f}'. "
                    f"Allowed values are: {sorted(valid_features)}."
                )
            if f == "vib_symmetry" and not use_symmetry:
                raise ValueError(
                    "filter_features/fallback_ladder contains 'vib_symmetry' but sym_vs was not provided."
                )
            if f == "state_type" and not use_state_type_filter:
                raise ValueError(
                    "filter_features/fallback_ladder contains 'state_type' but "
                    "use_state_type_filter=False."
                )
            if f not in seen:
                cleaned.append(f)
                seen.add(f)
        return cleaned

    if fallback_ladder is not None:
        # Validate user-provided ladder
        ladder: Sequence[Sequence[str]] = []
        for combo in fallback_ladder:
            combo = list(combo)
            combo_clean = _clean_feature_list(combo)
            ladder.append(combo_clean)
        fallback_ladder = ladder
    else:
        # No explicit ladder: derive from filter_features or defaults
        if filter_features is not None:
            base = _clean_feature_list(list(filter_features))
        else:
            if use_symmetry and use_state_type_filter:
                base = ["vib_frequency", "vib_symmetry", "el_energy", "state_type"]
            elif use_symmetry:
                base = ["vib_frequency", "vib_symmetry", "el_energy"]
            elif use_state_type_filter:
                base = ["vib_frequency", "el_energy", "state_type"]
            else:
                base = ["vib_frequency", "el_energy"]

        # Default ladder: strongest to weakest + no-filter at the end.
        if use_symmetry and use_state_type_filter:
            default_ladder = [
                ["state_type", "vib_frequency", "vib_symmetry", "el_energy"],
                ["state_type", "vib_frequency", "vib_symmetry"],
                ["state_type", "vib_frequency"],
                ["vib_frequency", "vib_symmetry", "el_energy"],
                ["vib_frequency", "vib_symmetry"],
                ["vib_frequency"],
                ["el_energy"],
                []
            ]
        elif use_symmetry:
            default_ladder = [
                ["vib_frequency", "vib_symmetry", "el_energy"],
                ["vib_frequency", "vib_symmetry"],
                ["vib_frequency"],
                []
            ]
        elif use_state_type_filter:
            default_ladder = [
                ["state_type", "vib_frequency", "el_energy"],
                ["state_type", "vib_frequency"],
                ["vib_frequency", "el_energy"],
                ["state_type"],
                ["vib_frequency"],
                ["el_energy"],
                []
            ]
        else:
            default_ladder = [
                ["vib_frequency", "el_energy"],
                ["vib_frequency"],
                ["el_energy"],
                []
            ]

        # Intersect defaults with base set to avoid using features the user removed.
        base_set = set(base)
        ladder = []
        for combo in default_ladder:
            combo_filtered = [f for f in combo if f in base_set]
            combo_clean = _clean_feature_list(combo_filtered)
            ladder.append(combo_clean)
        fallback_ladder = ladder

    # Ensure ladder is non-empty
    if not fallback_ladder:
        fallback_ladder = [[]]

    any_nonempty_feature_set = any(len(fs) > 0 for fs in fallback_ladder)

    # ----------------------------
    # Global numeric statistics & tolerances
    # ----------------------------
    freq_vals_all = df['freq'].values.astype(float)
    energy_vals_all = df['energy'].values.astype(float)

    freq_mean = float(np.nanmean(freq_vals_all))
    energy_mean = float(np.nanmean(energy_vals_all))

    freq_std = float(np.nanstd(freq_vals_all))
    energy_std = float(np.nanstd(energy_vals_all))

    # Avoid zero std in normalization
    freq_std_nonzero = freq_std if freq_std > 0.0 else 1.0
    energy_std_nonzero = energy_std if energy_std > 0.0 else 1.0

    # Tolerance in real units based on std, with range fallback
    def _compute_tol(vals: np.ndarray, std_val: float) -> float:
        if np.isnan(std_val) or std_val <= 0.0:
            vmin = float(np.nanmin(vals))
            vmax = float(np.nanmax(vals))
            vrange = vmax - vmin
            if vrange > 0:
                # 1% of the full range as a last-resort window
                tol = 0.01 * vrange
            else:
                tol = 1e-8
        else:
            # 1 standard deviation
            tol = std_val
        return tol

    freq_tol_real = _compute_tol(freq_vals_all, freq_std)
    energy_tol_real = _compute_tol(energy_vals_all, energy_std)

    # ----------------------------
    # Normalization switch
    # ----------------------------
    if use_normalization:
        # Z-score normalized columns
        df['freq_norm'] = (df['freq'].astype(float) - freq_mean) / freq_std_nonzero
        df['energy_norm'] = (df['energy'].astype(float) - energy_mean) / energy_std_nonzero

        # Tolerances in normalized space (1σ window)
        freq_tol_norm = freq_tol_real / freq_std_nonzero
        energy_tol_norm = energy_tol_real / energy_std_nonzero
    else:
        # "Normalized" columns are just raw values, and tolerances are in raw units
        df['freq_norm'] = df['freq'].astype(float)
        df['energy_norm'] = df['energy'].astype(float)

        freq_tol_norm = freq_tol_real
        energy_tol_norm = energy_tol_real

    # ----------------------------
    # Helper: apply explicit fallback ladder (in _whatever_ "norm" space is)
    # ----------------------------
    def _select_subset(
            df_all: pd.DataFrame,
            st_type: Optional[str],
            target_freq_norm: float,
            target_energy_norm: float,
            sym_val: Optional[str],
            ladder: Sequence[Sequence[str]],
            min_samples: int,
    ):
        """
        Try each feature-combination in the ladder in order.
        For each combination:
          - Apply all its features as AND-filters using windowed freq_norm/energy_norm
            and exact symmetry.
          - If result has >= min_samples rows, accept it immediately.
          - Otherwise, keep track of the "best" (largest) non-empty subset below min_samples.

        If no combination yields >= min_samples but some give non-empty subsets,
        return the largest of those and mark `below_min_samples=True`.

        If *all* combinations are empty, fall back to the full dataset and mark
        `used_unfiltered=True`. In that last-resort case, `below_min_samples` is
        flagged if even the full dataset has fewer than min_samples points.
        """
        best_df = None
        best_features = None
        best_n = 0
        best_is_unfiltered = False

        for combo in ladder:
            df_current = df_all

            # Apply all features in this combo
            for feature in combo:
                if feature == "state_type":
                    if st_type is None:
                        raise ValueError(
                            "Feature 'state_type' requested in ladder but no state type "
                            "is defined for this electronic state."
                        )
                    mask = (df_current['state_type'].values == st_type)
                elif feature == "vib_frequency":
                    mask = (
                        np.abs(df_current['freq_norm'].values.astype(float) - target_freq_norm)
                        <= freq_tol_norm
                    )
                elif feature == "el_energy":
                    mask = (
                        np.abs(df_current['energy_norm'].values.astype(float) - target_energy_norm)
                        <= energy_tol_norm
                    )
                elif feature == "vib_symmetry":
                    if sym_val is None:
                        raise ValueError(
                            "Feature 'vib_symmetry' requested in ladder but no symmetry value is given."
                        )
                    mask = (df_current['sym'].values == sym_val)
                else:
                    raise RuntimeError(f"Unexpected feature '{feature}' in fallback ladder.")

                df_current = df_current[mask]
                if df_current.empty:
                    break

            n = len(df_current)
            if n == 0:
                continue

            # Clean feature list (deduplicate in order)
            cleaned_features = []
            seen_local = set()
            for f in combo:
                if f not in seen_local:
                    cleaned_features.append(f)
                    seen_local.add(f)

            # If we have enough samples, accept immediately
            if n >= min_samples:
                used_unfiltered = (len(cleaned_features) == 0 and any_nonempty_feature_set)
                return df_current, cleaned_features, used_unfiltered, False

            # Else, candidate below min_samples: keep best (largest n)
            if n > best_n:
                best_df = df_current
                best_features = cleaned_features
                best_n = n
                best_is_unfiltered = (len(cleaned_features) == 0 and any_nonempty_feature_set)

        # No combination reached min_samples
        if best_df is not None:
            # Use best available subset, but mark below_min_samples
            return best_df, best_features or [], best_is_unfiltered, True

        # All combinations empty: fall back to full dataset
        used_unfiltered = True
        below_min_samples = len(df_all) < min_samples
        return df_all, [], used_unfiltered, below_min_samples

    # ----------------------------
    # Main body
    # ----------------------------
    energies = [float(PyPC_obj.energy_es_states[i]) for i in idx_es_list]
    energies_rounded = np.round(energies, 2)

    freqs = [np.abs(float(PyPC_obj.freqs_vec[i])) for i in idx_vs_list]

    kappa_mat = []
    previous_energy = None
    previous_vec = None

    # Metadata per (ES, VS) pair
    metadata_pairs: Dict[Tuple[int, int], Dict[str, Any]] = {}

    for i in range(len(energies)):
        energy = energies[i]
        energy_r = energies_rounded[i]
        st_type = es_state_types[i]

        es_label = int(idx_es[i])

        # reuse for degenerate ES
        if auto_find_degenerate_es and previous_energy is not None and energy_r == previous_energy:
            kappa_mat.append(previous_vec)
            print("Degenerate electronic states have been found! Reusing previous ES results.\n")

            # Copy metadata from the previous ES for all VS
            prev_es_label = int(idx_es[i - 1])
            for vs_str in idx_vs:
                vs_label = int(vs_str)
                prev_key = (prev_es_label, vs_label)
                curr_key = (es_label, vs_label)
                if prev_key in metadata_pairs:
                    metadata_pairs[curr_key] = dict(metadata_pairs[prev_key])
                    metadata_pairs[curr_key]["degenerate_reused_from"] = prev_es_label
            continue

        previous_energy = energy_r
        sample_vec = []

        for j in range(len(freqs)):
            freq = freqs[j]
            vs_label = int(idx_vs[j])
            sym_val = sym_vs_list[j] if use_symmetry else None

            # Targets in either normalized or raw space, depending on flag
            if use_normalization:
                target_freq_norm = (freq - freq_mean) / freq_std_nonzero
                target_energy_norm = (energy - energy_mean) / energy_std_nonzero
            else:
                target_freq_norm = float(freq)
                target_energy_norm = float(energy)

            # --------------------------
            # FILTERING via explicit ladder
            # --------------------------
            df_filtered, used_features, used_unfiltered, below_min_samples = _select_subset(
                df_all=df,
                st_type=st_type,
                target_freq_norm=target_freq_norm,
                target_energy_norm=target_energy_norm,
                sym_val=sym_val,
                ladder=fallback_ladder,
                min_samples=min_samples,
            )

            n_points = len(df_filtered)

            # Warnings related to filtering & sample size
            if used_unfiltered and any_nonempty_feature_set:
                print(
                    f"[WARNING] All filter combinations {fallback_ladder} produced empty subsets "
                    f"for ES={es_label}, VS={vs_label}"
                    + (f", sym={sym_val}" if sym_val is not None else "")
                    + ". LVC parameters are being generated using the whole dataset. "
                      "User is advised to change the filtering combination or its order."
                )

            if below_min_samples:
                print(
                    f"[WARNING] Only {n_points} samples for ES={es_label}, VS={vs_label}"
                    + (f", sym={sym_val}" if sym_val is not None else "")
                    + f". This is below min_samples={min_samples}. "
                      "KDE statistics may be noisy."
                )

            if df_filtered.empty:
                raise RuntimeError(
                    f"Filtering logic produced an empty dataset for ES={es_label}, VS={vs_label} "
                    "even after fallback."
                )

            # --------------------------
            # DATA & WEIGHTS for KDE
            # --------------------------
            if kappa_ow:
                data = df_filtered['kappa_ow'].values.astype(float)
            else:
                data = df_filtered['kappa'].values.astype(float)

            data = data.reshape(-1, 1)

            # Optional soft feature-based ("Bayesian-like") weighting:
            #   weights ~ exp( -0.5 * [ (Δfreq_norm)^2 + (ΔE_norm)^2 ] )
            freq_vals_local_norm = df_filtered['freq_norm'].values.astype(float)
            energy_vals_local_norm = df_filtered['energy_norm'].values.astype(float)

            if baysian_fit:
                d_freq = freq_vals_local_norm - target_freq_norm
                d_energy = energy_vals_local_norm - target_energy_norm

                sq_dist = d_freq ** 2 + d_energy ** 2

                weights_raw = np.exp(-0.5 * sq_dist)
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

            model_data = {
                'model': kde,
                'values': data,
                'x': x,
                'y': y,
                'sample': sample,
                'weights': weights,
            }

            if analyse_mode:
                print(f"Electronic State: {es_label}")
                print(f"Vibrational State: {vs_label}")
                if use_symmetry:
                    print(f"Symmetry State: {sym_val}")
                print(f"Fallback ladder: {fallback_ladder}")
                print(f"Used filtering features: {used_features or 'none (unfiltered)'}")
                print(f"n_samples: {n_points}  (min_samples={min_samples})")
                print(
                    f"use_normalization: {use_normalization}, "
                    f"freq_tol_real: {freq_tol_real:.4g}, energy_tol_real: {energy_tol_real:.4g}, "
                    f"freq_tol_norm: {freq_tol_norm:.4g}, energy_tol_norm: {energy_tol_norm:.4g}"
                )
                print()
                print(df_filtered)
                print("\nStatistics:")
                print(
                    df_filtered.describe().loc[['count', 'mean', 'std', 'min', 'max'], :],
                    "\n"
                )
                plot_hist_KDE(model_data, fig_size=(6, 4))

            sample_vec.append(float(np.mean(sample)))

            # Store per-pair metadata
            key = (es_label, vs_label)
            metadata_pairs[key] = {
                "used_features": used_features,
                "used_unfiltered": used_unfiltered,
                "below_min_samples": below_min_samples,
                "n_samples": int(n_points),
                "freq_target": float(freq),
                "energy_target": float(energy),
                "freq_target_norm": float(target_freq_norm),
                "energy_target_norm": float(target_energy_norm),
                "sym_target": sym_val,
                "state_type_target": st_type,
                "freq_tol_real": float(freq_tol_real),
                "energy_tol_real": float(energy_tol_real),
                "freq_tol_norm": float(freq_tol_norm),
                "energy_tol_norm": float(energy_tol_norm),
            }

        sample_vec = np.array(sample_vec)

        if kappa_ow:
            sample_vec = np.array([
                k_ow * (w * unitconvertor.cmInv2au)
                for k_ow, w in zip(sample_vec, freqs)
            ])

        previous_vec = sample_vec
        kappa_mat.append(sample_vec)

    kappa_mat = np.vstack(kappa_mat).T
    PyPC_obj.kappa_mat = kappa_mat

    PyPC_obj.gen_df()

    PyPC_obj.kappa_dict = gen_kappa_dict(
        state_idx=idx_es,
        freq_idx=idx_vs,
        kappa_mat=kappa_mat
    )

    PyPC_obj.df_kappa = pd.DataFrame(
        kappa_mat,
        columns=[int(i) for i in idx_es],
        index=[int(i) for i in idx_vs]
    )

    freqs_temp = PyPC_obj.df_vibrational['omega'].loc[[int(i) for i in idx_vs]].values

    kappa_ow_temp = np.array([
        k_ow / (w * unitconvertor.cmInv2au)
        for k_ow, w in zip(PyPC_obj.kappa_mat, freqs_temp)
    ])

    PyPC_obj.df_kappa_ow = pd.DataFrame(
        kappa_ow_temp,
        columns=[int(i) for i in idx_es],
        index=[int(i) for i in idx_vs]
    )

    # Attach global metadata
    PyPC_obj.GRCDE_metadata = {
        "global": {
            "min_samples": int(min_samples),
            "use_normalization": bool(use_normalization),
            "freq_mean_global": float(freq_mean),
            "energy_mean_global": float(energy_mean),
            "freq_std_global": float(freq_std),
            "energy_std_global": float(energy_std),
            "freq_tol_real": float(freq_tol_real),
            "energy_tol_real": float(energy_tol_real),
            "freq_tol_norm": float(freq_tol_norm),
            "energy_tol_norm": float(energy_tol_norm),
            "fallback_ladder": [list(fs) for fs in fallback_ladder],
            "thr": thr,
            "use_symmetry": use_symmetry,
            "thr_tdm": float(thr_tdm),
            "use_state_type_filter": bool(use_state_type_filter),
        },
        "pairs": metadata_pairs,
    }

    print(f"Kappa Matrix:\n{PyPC_obj.df_kappa}\n")

    if gen_report:
        PyPC_obj.gen_report()

    if auto_save:
        if save_path:
            save_PyPC(PyPC_obj, path=save_path)
        else:
            save_PyPC(PyPC_obj)

    if analyse_mode:
        print("Statistical descriptions:")
        print(PyPC_obj.df_kappa.describe().loc[['count', 'mean', 'std', 'min', 'max'], :])

if __name__ == "__main__":

    from PyPC.io import load_PyPC
    from PyPC.generator import kappa_gen

    ag10_td_qchem = load_PyPC('pkl_files/PyPC_Ag10_Td_LVC_obj_QChem.pkl')

    kappa_gen.GRCDE(
        PyPC_obj=ag10_td_qchem,                              # your PyPC-like object

        idx_es="22 23 24 25 26 27 28 29 30",        # electronic states (1-based indices)
                                                    # used *individually* (not pairs) to build rows/cols of kappa_mat

        idx_vs="4 7 9 12",                          # vibrational states (1-based indices; become index of df_kappa)

        data_path="data/kappa_database.csv",        # path to your CSV DB
                                                    # needs at least: freq, energy, kappa [, kappa_ow, sym]

        # ---------- Symmetry handling ----------
        sym_vs="A1 B2 B2 A1",                       # symmetry labels for vibrational modes 4,7,9,12
                                                    # if empty / None → symmetry not used at all

        # ---------- Threshold on |kappa| ----------
        thr=1e-6,                                   # pre-filter DB: keep only rows with |kappa| >= thr
                                                    # (applied before everything else)

        # ---------- Which kappa column to use ----------
        kappa_ow=True,                              # if True: use 'kappa_ow' column then convert to kappa via ω
                                                    # if False: use 'kappa' column directly

        # ---------- KDE settings ----------
        bw=1e-6,                                    # Gaussian KDE bandwidth on kappa(/kappa_ow)
        n_sample=128,                               # number of KDE samples per (ES, VS)

        # ---------- ES degeneracy reuse ----------
        auto_find_degenerate_es=True,               # if two ES have same rounded energy (2 decimals),
                                                    # reuse kappa vector from previous ES instead of recomputing

        # ---------- Analysis / debugging ----------
        analyse_mode=True,                          # print stats, filtering info, KDE diagnostics, plots via plot_hist_KDE

        # ---------- Feature-based filtering configuration ----------
        filter_features=["vib_frequency", "vib_symmetry", "el_energy"],
        # This is the *allowed* feature set for filtering.
        # Valid here:
        #   "vib_frequency" : vibrational frequency
        #   "vib_symmetry"  : vibrational symmetry  (requires sym_vs or symmetry in DB)
        #   "el_energy"     : electronic state energy

        fallback_ladder=[
            ["vib_frequency", "vib_symmetry", "el_energy"],   # strongest filter
            ["vib_frequency", "vib_symmetry"],                # drop energy constraint
            ["vib_frequency"],                                # only frequency window
            ["el_energy"],                                    # only electronic energy window
            []                                                # fully unfiltered DB (last-resort, big warning)
        ],
        # For each (ES, VS), ladder is tried in order:
        #   1) apply all features in combo via AND:
        #        - |freq_norm - target_freq_norm|   <= freq_tol_norm  (if vib_frequency)
        #        - |energy_norm - target_energy_norm| <= energy_tol_norm (if el_energy)
        #        - sym == sym_vs[j]                 (if vib_symmetry)
        #   2) if result has >= min_samples → accept immediately
        #   3) else, keep the largest non-empty subset across combos
        #   4) if everything empty → use full DB, warn loudly

        # ---------- Data sufficiency ----------
        min_samples=50,                             # target minimum DB size per (ES, VS) after filtering
                                                    # if no combo reaches this, largest non-empty subset is used,
                                                    # with a warning flag (below_min_samples)

        # ---------- Normalization ----------
        use_normalization=True,                     # if True:
                                                    #   - freq, energy are Z-score normalized using global mean/std
                                                    #   - windows & KDE weights work in normalized space
                                                    # if False:
                                                    #   - filtering/weights use raw freq/energy values
    )
