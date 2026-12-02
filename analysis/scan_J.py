#%% Libraries
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from PyPC.io import load_PyPC

# %matplotlib

#%%
def generate_J(
        PyPC_obj,
        omega, 
        mode='kappa', 
        idx_el_lambda=None, 
        delta=4.8,
        ):

    if mode == 'kappa':
        matrix = PyPC_obj.df_kappa.values  # shape: v x n

    elif mode == 'lambda':
        if idx_el_lambda is None:
            raise ValueError("idx_el_lambda must be provided when mode='lambda'.")

        selected_cols = [col for col in PyPC_obj.df_lambda.columns if str(idx_el_lambda) in col]
        matrix = PyPC_obj.df_lambda.loc[:, selected_cols].values  # shape: v x n

    else:
        raise ValueError("mode must be either 'kappa' or 'lambda'.")

    omega_i = PyPC_obj.df_vibrational['omega'].values  # shape: (v,)
    D_mat = np.diag(delta / ((omega - omega_i)**2 + delta**2))  # shape: v x v

    J = 0.5 * np.diag(matrix.T @ D_mat @ matrix)

    return J

def scan_J(
        PyPC_obj,
        omega_start,
        omega_end,
        mode='kappa',
        idx_el_lambda=None,
        delta=4.8,
        fig_size=(10, 10),
        fontsize_x_label=10,
        fontsize_y_label=10,
        fontsize_z_label=10,
        ):
    # Generate the frequency range (omega)
    idx_omega = np.arange(omega_start + 1, omega_end + 1)  # Frequency range

    # Mode-specific logic
    if mode == 'kappa':
        try:
            # Attempt to parse electronic state indices as integers
            idx_es = [int(i) for i in PyPC_obj.df_kappa.columns]  # Electronic states
        except:
            # If the 'A' is present in the column names, remove it to extract the index
            idx_es = [int(i.replace('A', '')) for i in PyPC_obj.df_kappa.columns]  # Electronic states

        # Generate J_matrix by scanning over omega values
        J_matrix = np.array([generate_J(PyPC_obj, omega, mode='kappa') for omega in idx_omega])
        
    elif mode == 'lambda':
        # Ensure idx_el_lambda is provided when mode is 'lambda'
        if idx_el_lambda is None:
            raise ValueError("idx_el_lambda must be provided when mode='lambda'.")

        # Extract columns related to the selected idx_el_lambda
        idx_es = [col for col in PyPC_obj.df_lambda.columns if str(idx_el_lambda) in col]
        J_matrix = np.array([generate_J(PyPC_obj, omega, mode='lambda', idx_el_lambda=idx_el_lambda, delta=delta) for omega in idx_omega])

    else:
        raise ValueError("Invalid mode. Use either 'kappa' or 'lambda'.")

    # Ensure correct shape of the J_matrix
    if J_matrix.shape[1] != len(idx_es):
        print(f"Warning: J_matrix columns ({J_matrix.shape[1]}) ≠ Number of electronic states ({len(idx_es)})")
        return

    # 3D Plotting
    fig = plt.figure(figsize=fig_size)
    ax = fig.add_subplot(111, projection='3d')

    # Loop through the columns of J_matrix to plot each electronic state
    for i in range(J_matrix.shape[1]):  # Use actual number of columns
        ax.plot(idx_omega, [i] * len(idx_omega), J_matrix[:, i], color='black')

    ax.set_yticks([i for i in range(J_matrix.shape[1])])
    ax.set_yticklabels(idx_es)
    ax.set_xticks(np.arange(omega_start, omega_end + 1, 25))  # Customize x-ticks

    # Labels for axes
    ax.set_xlabel(r'$\omega$ / cm$^{-1}$', fontsize=fontsize_x_label)
    ax.set_ylabel(r'$|n\rangle$', fontsize=fontsize_y_label)
    ax.set_zlabel(r'$J_n(\omega)$ / eV', fontsize=fontsize_z_label)

    plt.show()

# %%
if __name__ == "__main__":
    ag10 = load_PyPC('pkl_files/PyPC_Ag10_LVC_obj_AMS.pkl')
    scan_J(PyPC_obj=ag10, omega_start=1, omega_end=250, mode='kappa', delta=4.8)

    # ag20 = load_PyPC('pkl_files/PyPC_Ag20_Td_LVC_obj_AMS.pkl')
    # scan_J(PyPC_obj=ag20, omega_start=1, omega_end=250, mode='kappa', delta=4.8)

    # ag56 = load_PyPC('pkl_files/PyPC_Ag56_LVC_obj_AMS.pkl')
    # scan_J(PyPC_obj=ag56, omega_start=1, omega_end=250, mode='kappa', delta=4.8)

    # ag10 = load_PyPC('pkl_files/PyPC_Ag10_LVC_obj_QChem.pkl')
    # idx_el_lambda = set(int(i) for col in ag10.columns for i in col.split('&'))
    # scan_J(PyPC_obj=ag10, omega_start=1, omega_end=250, mode='lambda', idx_el_lambda=22,  delta=4.8)
# %%
