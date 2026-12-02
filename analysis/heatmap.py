#%% Libraries
import numpy as np
from itertools import combinations
import matplotlib.pyplot as plt
import seaborn as sns
from PyPC.io import load_PyPC
from PyPC.utils import unitconvertor

#%%
def generate_hm(
        PyPC_obj,
        plot=True,
        unit='au',
        symmetry_tags=None,
        title=None,
        fig_size=None,
        cmap='GnBu',
        sort_order='ascending',
        x_sort_order=None,
        y_sort_order=None,
        xticks_top=False,
        fontsize_x_label=None,
        fontsize_y_label=None,
        fontsize_x_tick = None,
        fontsize_y_tick = None,
        fig_path=None,
        do_annot=False,
):
    """
    Build and optionally plot a heatmap of kappa (diagonal) and lambda (off-diagonal)
    norms between electronic states in a PyPC object.

    The function:
    - Extracts electronic state indices common to both `df_kappa` and `df_lambda`.
    - Computes norms of kappa vectors for each state (diagonal elements).
    - Computes norms of lambda vectors for each state pair (off-diagonal elements).
    - Assembles a square matrix of these norms and, if requested, plots it as a heatmap.

    Parameters
    ----------
    PyPC_obj : PyPC.core.PyPC
        A PyPC object with `df_kappa`, `df_lambda`, and `ase_obj` attributes.
    plot : bool, optional
        If True, generate and save a heatmap figure. If False, only return the matrix.
    unit : {'au', 'eV'}, optional
        Energy unit for the output matrix and colorbar. Internal values are converted
        to eV if 'eV' is requested.
    symmetry_tags : list of str, optional
        Optional list of symmetry labels for each state in the final sorted order.
        Used to annotate the y-axis with symmetry information.
    title : str, optional
        Title for the heatmap figure.
    fig_size : tuple of (float, float), optional
        Size of the matplotlib figure. If None, a default is chosen based on the
        number of states.
    cmap : str or matplotlib colormap, optional
        Colormap passed to seaborn's heatmap function (default 'GnBu').
    do_annot : bool, optional
        Show cell values for matrices with at most 20 states. Defaults to False;
        previously these small matrices were annotated automatically. Appended
        to the signature to preserve existing positional calls.
    sort_order : {'ascending', 'asc', 'descending', 'desc'}, optional
        Default ordering for both x and y axes if axis-specific options are not given.
        - 'ascending'/'asc': states sorted from smallest to largest index.
        - 'descending'/'desc': states sorted from largest to smallest index.
        This affects only the visual ordering; the returned matrix is unchanged.
    x_sort_order : {'ascending', 'asc', 'descending', 'desc'}, optional
        Ordering for the x-axis (columns). If None, falls back to `sort_order`.
    y_sort_order : {'ascending', 'asc', 'descending', 'desc'}, optional
        Ordering for the y-axis (rows). If None, falls back to `sort_order`.
    xticks_top : bool, optional
        If True, draw x-axis tick marks and labels at the top of the
        heatmap instead of the bottom. Defaults to False.
    fontsize_x_label : int or float, optional
        Font size for the x-axis label. If None, matplotlib's default is used.
    fontsize_y_label : int or float, optional
        Font size for the y-axis label. If None, matplotlib's default is used.

    Returns
    -------
    numpy.ndarray
        A square matrix of shape (N, N), where N is the number of intersecting
        electronic states. Diagonal elements contain kappa norms, off-diagonal
        elements contain lambda norms, in the chosen unit.
    """
    # ---- unit validation ----
    unit = unit.lower()
    if unit not in ['au', 'ev']:
        raise ValueError("Unit must be 'au' or 'eV' (case-insensitive, 'ev' allowed).")

    df_kappa = PyPC_obj.df_kappa
    df_lambda = PyPC_obj.df_lambda

    print("Original kappa columns:", df_kappa.columns.tolist())
    print("Original lambda columns:", df_lambda.columns.tolist())

    # Extract kappa and lambda state indices
    idx_el_kappa = set(df_kappa.columns)
    idx_el_lambda = set(int(i) for col in df_lambda.columns for i in col.split('&'))

    # Determine intersecting states
    intersection_idx_el_kl = sorted(idx_el_kappa & idx_el_lambda, key=int)
    print("Intersection of electronic states:", intersection_idx_el_kl)

    num_states = len(intersection_idx_el_kl)
    hm_mat = np.zeros((num_states, num_states))

    # Precompute kappa norms
    df_kappa_sub = df_kappa[intersection_idx_el_kl]
    norm_kappa_dict = dict(zip(intersection_idx_el_kl, np.linalg.norm(df_kappa_sub, axis=0)))
    
    print("\nNorms of kappa states:")
    for k, v in norm_kappa_dict.items():
        print(f"  State {k}: {v:.4e}")

    # Precompute lambda norms for all relevant pairs
    lambda_norm_dict = {}
    for a, b in combinations(intersection_idx_el_kl, 2):
        key = f"{a}&{b}"
        rev_key = f"{b}&{a}"
        if key in df_lambda.columns:
            lambda_norm_dict[key] = np.linalg.norm(df_lambda[key])
        elif rev_key in df_lambda.columns:
            lambda_norm_dict[key] = np.linalg.norm(df_lambda[rev_key])
        else:
            print(f"  Warning: No data for pair ({a}, {b})")

    print("\nNorms of lambda pairs:")
    for k, v in lambda_norm_dict.items():
        print(f"  Pair {k}: {v:.4e}")

    # Fill matrix
    for i_idx, i in enumerate(intersection_idx_el_kl):
        for j_idx, j in enumerate(intersection_idx_el_kl):
            if i == j:
                hm_mat[i_idx, j_idx] = norm_kappa_dict[i]
                print(f"\nhm[{i},{j}] (diagonal): {hm_mat[i_idx, j_idx]:.4e}")
            else:
                key = f"{i}&{j}" if f"{i}&{j}" in lambda_norm_dict else f"{j}&{i}"
                if key in lambda_norm_dict:
                    value = lambda_norm_dict[key]
                    hm_mat[i_idx, j_idx] = value
                    print(f"\nhm[{i},{j}] using key '{key}': {value:.4e}")
                else:
                    print(f"\nNo norm found for pair ({i}, {j})")

    print("\nFinal HM Matrix:")
    print(hm_mat)

    # unit conversion: internal matrix stays in chosen unit
    if unit == 'ev':
        hm_mat = hm_mat * unitconvertor.au2ev

    if plot:
        # Sort states for axes (x and y can be ordered independently)
        base_order = (sort_order or 'ascending').lower()

        def _sorted_states(order_str):
            order = (order_str or base_order).lower()
            if order in ('ascending', 'asc'):
                return sorted(intersection_idx_el_kl, key=int)
            if order in ('descending', 'desc'):
                return sorted(intersection_idx_el_kl, key=int, reverse=True)
            raise ValueError(
                "sort_order/x_sort_order/y_sort_order must be "
                "'ascending'/'asc' or 'descending'/'desc'."
            )

        sorted_indices_x = _sorted_states(x_sort_order)
        sorted_indices_y = _sorted_states(y_sort_order)

        idx_map_x = [intersection_idx_el_kl.index(i) for i in sorted_indices_x]
        idx_map_y = [intersection_idx_el_kl.index(i) for i in sorted_indices_y]
        sorted_hm = hm_mat[np.ix_(idx_map_y, idx_map_x)]

        num_states = len(sorted_indices_x)

        # ---- decide how much text is allowed before our eyes bleed ----
        max_annot_states = 20          # full annotations only if <= 20 states
        if do_annot:
            do_annot = num_states <= max_annot_states

        # make figure larger for big matrices
        if not fig_size:
            fig_size = (12, 10) if num_states <= 30 else (14, 12)

        plt.figure(figsize=fig_size)
        ax = sns.heatmap(
            sorted_hm,
            xticklabels=False if num_states > 60 else sorted_indices_x,
            yticklabels=False if num_states > 60 else sorted_indices_y,
            cmap=cmap,
            annot=do_annot,
            fmt=".2e" if do_annot else "",
            square=True,
            cbar_kws={"label": ""},
        )

        # Flip y-axis to make origin bottom-left
        ax.invert_yaxis()

        # Thin out tick labels if there are many states
        if num_states > 30 and num_states <= 60:
            step = max(1, num_states // 20)   # ~20 ticks max
            ax.set_xticks(np.arange(0, num_states, step))
            ax.set_xticklabels(sorted_indices_x[::step], rotation=90, fontsize=fontsize_x_tick)
            ax.set_yticks(np.arange(0, num_states, step))
            ax.set_yticklabels(sorted_indices_y[::step], fontsize=fontsize_y_tick)

        else:
            ax.set_xticklabels(sorted_indices_x, fontsize=fontsize_x_tick)
            ax.set_yticklabels(sorted_indices_y, fontsize=fontsize_y_tick)


        # Optionally move x-axis ticks to the top
        if xticks_top:
            ax.xaxis.tick_top()
            ax.xaxis.set_label_position('top')

        ax.set_xlabel(r"$|n\rangle$", fontsize=fontsize_x_label)
        ax.set_ylabel(r"$|m\rangle$", fontsize=fontsize_y_label)

        # colorbar label with unit
        cbar = ax.collections[0].colorbar
        display_unit = "au" if unit == "au" else "eV"
        cbar.set_label(r"$K_n$ and $\Lambda_{nm}$" + f" ({display_unit})", fontsize=fontsize_y_label)

        # symmetry tags (still optional)
        if symmetry_tags is not None:
            if not isinstance(symmetry_tags, (list, tuple)):
                raise TypeError("symmetry_tags must be a list of strings in the order of the states.")
            if len(symmetry_tags) != len(sorted_indices_y):
                raise ValueError(
                    f"symmetry_tags length ({len(symmetry_tags)}) does not match "
                    f"number of states ({len(sorted_indices_y)})."
                )

            tags_sorted = list(symmetry_tags)
            if ax.yaxis_inverted():
                tags_sorted = tags_sorted[::-1]

            y_positions = ax.get_yticks()
            for y, tag in zip(y_positions, tags_sorted):
                ax.text(
                    1.02, y, tag,
                    transform=ax.get_yaxis_transform(),
                    va='center',
                    ha='left',
                    fontsize=fontsize_x_tick
                )

        if title:
            plt.title(title)
        plt.tight_layout()
        if fig_path == None:
            plt.savefig(f'PyPC_{PyPC_obj.ase_obj.get_chemical_formula()}_Kn_Lnm_heatmap.png')
        else:
            plt.savefig(fig_path)

    return hm_mat


#%%
if __name__ == "__main__":

    ag10 = load_PyPC('pkl_files/PyPC_Ag10_LVC_obj_QChem.pkl')
    
    hm = generate_hm(
        PyPC_obj=ag10,
        unit='eV',
        plot=True,
        symmetry_tags=["T2","T2","T2","T1","T1","T1","T2","T2","T2"],
        title=r"$Ag_{10}$ - K: FP, $\Lambda$: FP",
        cmap='GnBu'
    )
