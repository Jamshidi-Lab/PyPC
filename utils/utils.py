#%% Libraries
import time, sys
import numpy as np
import pandas as pd
import itertools
import re

#%% Functions

def tprint(text):
      for character in text:
          sys.stdout.write(character)
          sys.stdout.flush()
          time.sleep(0.005)
      print('\n')
  
def tinput(text):
    
    for character in text:
        sys.stdout.write(character)
        sys.stdout.flush()
        time.sleep(0.005)
    value = input()  
    return value

def gen_kappa_dict(state_idx, freq_idx, kappa_mat):
        
    try:
        idx_list = [(int(s), int(f)) for s in state_idx for f in freq_idx]
    except:
        idx_list = [(int(s.split('A')[0]), int(f)) for s in state_idx for f in freq_idx]
    
    kappa_list = kappa_mat.T.flatten()
    
    kappa_dict = {i:j for i,j in zip(idx_list, kappa_list)}

    return kappa_dict

def gen_lambda_dict(state_idx, freq_idx, lambda_mat):

    idx_list = [(int(s.split('&')[0]), int(s.split('&')[1]), int(f)) for s in state_idx for f in freq_idx]
    
    lambda_list = lambda_mat.T.flatten()
    
    lambda_dict = {i:j for i,j in zip(idx_list, lambda_list)}

    return lambda_dict

def get_row_idx_thr(df,thr):
     
    return df.index[(abs(df) > thr).any(axis=1)].tolist()
    #  return ' '.join([str(i) for i in df[df.gt(thr).any(axis=1)].index.values])

def weighted_average(arr):
    # Convert the input array to a NumPy array
    arr = np.array(arr)
    
    # Sort the array based on the absolute values in descending order
    sorted_arr = arr[np.argsort(-np.abs(arr))]
    
    # Number of elements in the array
    n = len(arr)
    
    # Generate weights
    # weights = np.arange(n, 0, -1)
    # weights = np.array([w // 2 if w > 1 else 1 for w in weights])

    weights = [np.round(1-1.075**i+1,2) for i in range(n)]
    
    # Compute the weighted sum
    weighted_sum = np.sum(sorted_arr * weights)
    
    # Compute the weighted average
    weighted_avg = weighted_sum / np.sum(weights)
    
    return weighted_avg

def find_nearest_numbers(target, numbers):
    numbers = np.array(numbers, dtype=float)
    sorted_numbers = numbers[np.argsort(np.abs(numbers - target))]
    closest = sorted_numbers[0]
    second_closest = sorted_numbers[1]

    if closest < target < second_closest or second_closest < target < closest:
        return closest, second_closest
    else:
        return (closest, second_closest) if closest < target else (second_closest, closest)
    

def get_tdm_df(PyPC_obj, thr_dark_or_bright: float = 1):
    """
    Build a small dataframe with |tdm|^2 and classify states as:
    'D' (dark) if tdm_2 < thr_dark_or_bright
    'B' (bright) otherwise.
    """
    tdm_df = pd.DataFrame(PyPC_obj.df_electronic['tdm_2'])
    tdm_df['st'] = tdm_df['tdm_2'].apply(
        lambda x: 'D' if x < thr_dark_or_bright else 'B'
    )
    return tdm_df


def get_pair_st(
        PyPC_obj,
        thr_tdm: float = 1,
        use_ecg_pairs: bool = False,
        keep_DB: bool = False,
        return_pairs: bool = False,
):
    """
    Unified pair-state-type generator.

    - Original behavior (default):
        use_ecg_pairs=False, keep_DB=False
        * Uses PyPC_obj.idx_nac_states
        * Returns state types with 'BD' and 'DB' merged via sorting: 'BD' only

    - Beta behavior (ECG-based):
        use_ecg_pairs=True, keep_DB=True
        * Uses PyPC_obj.idx_ecg_states (stripped of 'A'), all combinations i&j
        * Keeps 'BD' and 'DB' distinct

    Parameters
    ----------
    use_ecg_pairs : bool
        If True, emulate get_pair_st_beta behavior.
    keep_DB : bool
        If True, do NOT sort the two-character state label ('BD' vs 'DB').
    return_pairs : bool
        If True, also return the underlying pair labels (e.g. '1&2').

    Returns
    -------
    pair_state_types : list[str]
    (optionally) pair_labels : list[str]
    """
    tdm_df = get_tdm_df(PyPC_obj, thr_tdm)

    # Helper: map a state label (int or string like "2", "2A")
    # to the index used in tdm_df.
    def _resolve_tdm_index(label):
        s = str(label)

        # Direct label match
        if s in tdm_df.index:
            return s

        # Numeric match via leading integer
        m = re.match(r"(\d+)", s)
        if m:
            num = int(m.group(1))
            if num in tdm_df.index:
                return num
            for idx in tdm_df.index:
                m_idx = re.match(r"(\d+)", str(idx))
                if m_idx and int(m_idx.group(1)) == num:
                    return idx

        return None

    # Build raw pair labels depending on the pairing mode
    if use_ecg_pairs:
        base_labels = list(PyPC_obj.idx_ecg_states)
        # Ensure pair labels are strings like "1A&2A" even if
        # idx_ecg_states contains integers.
        raw_pair_labels = [
            f"{a}&{b}"
            for a, b in itertools.combinations(base_labels, 2)
        ]
    else:
        raw_pair_labels = list(PyPC_obj.idx_nac_states)

    pair_state_types = []
    pair_labels = []

    for pair in raw_pair_labels:
        i_label, j_label = pair.split('&')
        idx_i = _resolve_tdm_index(i_label)
        idx_j = _resolve_tdm_index(j_label)
        if idx_i is None or idx_j is None:
            # Skip pairs we cannot classify
            continue

        st_i = tdm_df.loc[idx_i, 'st']
        st_j = tdm_df.loc[idx_j, 'st']
        st_pair = st_i + st_j
        if not keep_DB:
            st_pair = ''.join(sorted(st_pair))

        pair_state_types.append(st_pair)
        pair_labels.append(pair)

    if return_pairs:
        return pair_state_types, pair_labels
    return pair_state_types


def get_dict_values_pair_states(
        PyPC_obj,
        thr_tdm: float = 1,
        use_ecg_pairs: bool = False,
        keep_DB: bool = False,
):
    """
    Parameters
    ----------
    use_ecg_pairs : bool
        If False: original NAC-based dictionary.
        If True : ECG-based pair dictionary (former beta behavior).
    keep_DB : bool
        If True, keep 'BD' and 'DB' as separate keys.
        If False, merge via sorted label, so only 'BD' appears.

    Returns
    -------
    dict_ : dict[str, list[str]]
        Mapping from pair type ('DD', 'BD', 'DB', 'BB') to list of pair labels,
        where pair labels are strings like '1&2'.
    """
    pair_state_types, pair_labels = get_pair_st(
        PyPC_obj,
        thr_tdm=thr_tdm,
        use_ecg_pairs=use_ecg_pairs,
        keep_DB=keep_DB,
        return_pairs=True,
    )

    if keep_DB:
        keys = ['DD', 'BD', 'DB', 'BB']
    else:
        keys = ['DD', 'BD', 'BB']

    dict_ = {k: [] for k in keys}

    for st_type, pair in zip(pair_state_types, pair_labels):
        if st_type in dict_:
            dict_[st_type].append(pair)

    return dict_
