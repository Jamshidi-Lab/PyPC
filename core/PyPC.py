#%% Libraries
from PyPC.utils import constants, tprint, unitconvertor
import numpy as np
import pandas as pd
import re
from sympy import Matrix
import traceback
from tabulate import tabulate
import pickle
import copy

import warnings
warnings.filterwarnings("ignore")

#%% Classes

class LVC():
    """
    A class representing the Linear Vibronic Coupling Hamiltonian (LVC) model.

    This class encapsulates the properties and methods necessary to handle the analysis of 
    molecular systems within the LVC framework. It includes attributes to store molecular 
    information such as atomic symbols, coordinates, masses, and various matrices related
    to vibrational modes and electronic states.

    Attributes:
        package_name (str): Name of the computational chemistry package used.
        print_level (int): Level of verbosity in output.
        num_atoms (int): Number of atoms in the molecule.
        dof (int): Degrees of freedom in the molecule.
        atomic_syms (list): List of atomic symbols.
        cartesian_coords (np.ndarray): Cartesian coordinates of the atoms.
        atomic_masses (np.ndarray): Masses of the atoms.
        ase_obj (object): ASE object representing the molecule.
        is_linear (bool): Boolean indicating if the molecule is linear.
        num_trivial_modes (int): Number of trivial modes in the vibrational analysis.
        num_internal_coords (int): Number of internal coordinates.
        hessian_mat (np.ndarray): Hessian matrix.
        mw_hessian_mat (np.ndarray): Mass-weighted Hessian matrix.
        freqs_vec (np.ndarray): Frequencies vector of the vibrational modes.
        num_vib_states (int): Number of vibrational states.
        idx_vib_states (list): Indices of the vibrational states.
        symmetry_vib_states (list): Symmetry labels for the vibrational states.
        normal_modes_mat (np.ndarray): Normal modes matrix.
        zpe (float): Zero-point energy.
        idx_es_states (list): Indices of electronic states.
        energy_es_states (np.ndarray): Energies of the electronic states.
        num_es_states (int): Number of electronic states.
        f_osc (np.ndarray): Oscillator strengths.
        tdm_2 (np.ndarray): Transition dipole moments squared.
        tdm_x (np.ndarray): X-component of transition dipole moments.
        tdm_y (np.ndarray): Y-component of transition dipole moments.
        tdm_z (np.ndarray): Z-component of transition dipole moments.
        symmetry_es_states (list): Symmetry labels for the electronic states.
        energy_cartesian_grads (np.ndarray): Energy gradients in Cartesian coordinates.
        num_ecg_states (int): Number of energy Cartesian gradient states.
        kappa_mat (np.ndarray): Kappa matrix for non-adiabatic couplings.
        kappa_dict (dict): Dictionary of kappa values.
        non_adiabatic_couplings (np.ndarray): Non-adiabatic coupling values.
        num_nac_states (int): Number of non-adiabatic coupling states.
        lambda_mat (np.ndarray): Lambda matrix for additional couplings.
        lambda_dict (dict): Dictionary of lambda values.
    """
    
    def __init__(self):
    
        self.package_name = None
        self.print_level = None
        self.num_atoms = None
        self.dof = None
        self.atomic_syms = None
        self.cartesian_coords = None
        self.atomic_masses = None
        self.ase_obj = None
        self.is_linear = None
        self.num_trivial_modes =  None
        self.num_internal_coords = None
        self.hessian_mat = None
        self.mw_hessian_mat = None
        self.freqs_vec = None
        self.num_vib_states = None
        self.idx_vib_states = None
        self.symmetry_vib_states = None
        self.normal_modes_mat = None
        self.zpe = None
        self.idx_es_states = None
        self.energy_es_states = None
        self.num_es_states = None
        self.f_osc = None
        self.tdm_2 = None
        self.tdm_x = None
        self.tdm_y = None
        self.tdm_z = None
        self.symmetry_es_states = None
        self.energy_cartesian_grads = None
        self.idx_ecg_states = None
        self.idx_nac_states = None
        self.num_ecg_states = None
        self.num_nac_states = None
        self.kappa_mat = None
        self.kappa_dict = None
        self.df_kappa = None
        self.df_kappa_ow = None
        self.non_adiabatic_couplings = None
        self.lambda_mat = None
        self.lambda_dict = None
        self.df_lambda = None
        self.df_lambda_ow = None

    def copy(self):
        """
        Create and return a deep copy of the current LVC/PyPC object.

        Returns:
            LVC: A deep-copied instance with duplicated attributes.
        """
        return copy.deepcopy(self)


    def linear_check(self, thr = 1.0):
        """
        Checks if the molecular structure is linear by calculating the angles between sets of three atoms.
        The structure is considered linear if all calculated angles are within a specified threshold of 0 or 180 degrees.

        Parameters:
            thr (float): The threshold value in degrees to determine linearity. Default is 1.0 degree.

        Outputs:
            self.is_linear (bool): True if the molecule is linear, False otherwise.
        """

        ase_obj = self.ase_obj

        num_atoms = len(ase_obj)

        # Monatomic and diatomic systems are linear by definition.
        if num_atoms < 3:
            self.is_linear = True
            return

        target_angle = 180.0
        threshold = thr

        for j in range(num_atoms):
            for i in range(num_atoms):
                if i == j:
                    continue
                for k in range(i + 1, num_atoms):
                    if k == j:
                        continue

                    angle = ase_obj.get_angle(i, j, k)

                    if abs(angle - target_angle) > threshold and abs(angle) > threshold:
                        self.is_linear = False
                        return

        self.is_linear = True


    def analyse_hess(self):
        """
        Analyzes the Hessian matrix by mass-weighting it, diagonalizing, and sorting the eigenvalues and eigenvectors.

        This method first multiplies the Hessian matrix by the mass weighting matrix to obtain the mass-weighted Hessian.
        It then diagonalizes this matrix to obtain the eigenvalues and eigenvectors. The eigenvalues and eigenvectors are
        sorted in ascending order based on the eigenvalues. Trivial modes (as defined by `num_trivial_modes`) are set to zero
        in both eigenvalues and eigenvectors to focus on the significant modes. Small values (below a threshold of 1e-8) are
        also set to zero to avoid numerical issues.

        Raises:
        RuntimeError: If the diagonalization process encounters difficulties, a different approach is attempted.

        Outputs:
        The sorted and processed eigenvalues and eigenvectors are stored in `self.evals_mw_hess` and `self.evecs_mw_hess`,
        respectively.
        """
        
        if self.print_level > 0: 
            tprint("--> PyPC is diagonalizing the mass weighted hessian...")  
            
        try:
            
            tm = self.num_trivial_modes
            
            self.mw_hessian_mat = self.hessian_mat * self.mass_weighting_mat
            
            hess_mw_sym = Matrix(self.mw_hessian_mat)
            
            P, D = hess_mw_sym.diagonalize()
            
            p_v = np.abs(np.array(P).astype(np.complex128)).astype(float)
            p_s = np.real(np.sign(np.array(P).astype(np.complex128)))
            p = p_v * p_s
            
            d_v = np.abs(np.diag(np.array(D).astype(np.complex128))).astype(float)
            d_s = np.real(np.sign(np.diag(np.array(D).astype(np.complex128))))
            d = d_v * d_s
               
            eigen_dict = {i:(d[i], p[:,i].reshape(-1,1)) for i in range(len(p))}
            sorted_eigen_dict = sorted(eigen_dict.items(), key=lambda x: x[1][0])

            evals_sort = np.array([i[1][0] for i in sorted_eigen_dict]).astype(float).reshape(-1,1)
            evals_sort[:tm,0] = 0
            evals_sort[np.abs(evals_sort) < 1e-8] = 0
            
            evecs_sort = np.hstack([i[1][1] for i in sorted_eigen_dict])
            evecs_sort[:,:tm] = 0
            evecs_sort[np.abs(evecs_sort) < 1e-8] = 0
            
            self.evecs_mw_hess, self.evals_mw_hess = evecs_sort, evals_sort
            
            if self.print_level > 0: 
                tprint("--> Mass weighted hessian diagonilized successfully")
        
        except RuntimeError:
            
            tprint("!!! Diagonalization faced difficulties, trying different approach, please be patient")
            
            tm = self.num_trivial_modes
            
            self.mw_hessian_mat = np.round(self.hessian_mat * self.mass_weighting_mat, 10)
            
            hess_mw_sym = Matrix(self.mw_hessian_mat)
            
            P, D = hess_mw_sym.diagonalize()            
            
            p_v = np.abs(np.array(P).astype(np.complex128)).astype(float)
            p_s = np.real(np.sign(np.array(P).astype(np.complex128)))
            p = p_v * p_s
            
            d_v = np.abs(np.diag(np.array(D).astype(np.complex128))).astype(float)
            d_s = np.real(np.sign(np.diag(np.array(D).astype(np.complex128))))
            d = d_v * d_s
               
            eigen_dict = {i:(d[i], p[:,i].reshape(-1,1)) for i in range(len(p))}
            sorted_eigen_dict = sorted(eigen_dict.items(), key=lambda x: x[1][0])

            evals_sort = np.array([i[1][0] for i in sorted_eigen_dict]).astype(float).reshape(-1,1)
            evals_sort[:tm,0] = 0
            evals_sort[np.abs(evals_sort) < 1e-8] = 0
            
            evecs_sort = np.hstack([i[1][1] for i in sorted_eigen_dict])
            evecs_sort[:,:tm] = 0
            evecs_sort[np.abs(evecs_sort) < 1e-8] = 0
            
            self.evecs_mw_hess, self.evals_mw_hess = evecs_sort, evals_sort
            
            if self.print_level > 0: 
                tprint("--> Mass weighted hessian diagonilized successfully")
            
        except Exception:
            
            tprint("!!! Somthing is wrong with hessian analysis")
            traceback.print_exc()    


    def gen_df(self):
        """
        Generates a DataFrame containing electronic and vibrational state data.

        This method compiles various properties of electronic states into a DataFrame if the package used is 'ORCA'.
        It includes symmetry, energy, oscillator strength, transition dipole moments, energy gradients, and kappa matrix values.
        Additionally, if gradient outputs are available, it appends energy Cartesian gradients and kappa values to the DataFrame.
        Vibrational state data is not included in this DataFrame.

        Parameters:
        None - Uses class attributes to generate the DataFrame.

        Outputs:
        Updates the `df_electronic` attribute with the electronic state data.

        Raises:
        Exception: If there is an issue in accessing or processing the data, it will catch and print the traceback.
        """
        
        if self.package_name == 'ORCA':
        
            data_electronic = {
                'sym' : self.symmetry_es_states,
                'energy' : self.energy_es_states,
                'f_osc' : self.f_osc,
                'tdm_2' : self.tdm_2,
                'tdm_x' : self.tdm_x,
                'tdm_y' : self.tdm_y,
                'tdm_z' : self.tdm_z,       
                }
            
            self.df_electronic = pd.DataFrame(data = data_electronic,
                                              index = self.idx_es_states)
            
            if self.idx_ecg_states is not None:

                ecg = []
                for i in range(self.num_es_states):
                    if self.idx_es_states[i] in self.idx_ecg_states: 
                        idx = self.idx_ecg_states.index(self.idx_es_states[i])
                        ecg.append(self.energy_cartesian_grads[:,idx])
                    else:
                        ecg.append(None)
                self.df_electronic['energy_cartesian_grads'] = ecg
                        
                if self.kappa_mat is not None:

                    kappa = []
                    for i in range(self.num_es_states):
                        if self.idx_es_states[i] in self.idx_ecg_states: 
                            idx = self.idx_ecg_states.index(self.idx_es_states[i])
                            kappa.append(self.kappa_mat[:,idx])
                        else:
                            kappa.append(None)

                    self.df_electronic['kappa'] = kappa
            
            if self.print_level > 1:
            
                tprint('--> Excited Electronic States Statistical Summary')
                tprint(f'{self.df_electronic.describe()}')
            
            data_vibrational = {
                'sym' : self.symmetry_vib_states,
                'omega' : self.freqs_vec.flatten(),
                'evals_mw_hessian' : self.evals_mw_hess.flatten(),
                'normal_modes' : [i for i in self.normal_modes_mat.T],
                'evecs_mw_hessian' : [i for i in self.evecs_mw_hess.T],
                'hessian' : [i for i in self.hessian_mat.T],
                'mw_hessian' : [i for i in self.mw_hessian_mat]
                }
            
            self.df_vibrational = pd.DataFrame(data = data_vibrational,
                                               index = self.idx_vib_states)
            
            if self.print_level > 1:
                
                tprint('--> Vibrational States Statistical Summary')
                tprint(f'{self.df_vibrational.describe()}')
                
        if self.package_name == 'AMS':
        
            data_electronic = {
                'sym' : self.symmetry_es_states,
                'energy' : self.energy_es_states,  
                'f_osc' : self.f_osc
                }
            
            self.df_electronic = pd.DataFrame(data = data_electronic,
                                              index = [int(re.match(r'\d+', item).group()) for item in self.idx_es_states])
                    
            tdm_2 = []
            tdm_x = []
            tdm_y = []
            tdm_z = []
            
            for i in range(self.num_es_states):
                if self.idx_es_states[i] in self.idx_tdm_states:
                    idx = self.idx_tdm_states.index(self.idx_es_states[i])
                    tdm_2.append(self.tdm_2[idx])
                    tdm_x.append(self.tdm_x[idx])
                    tdm_y.append(self.tdm_y[idx])
                    tdm_z.append(self.tdm_z[idx])
                else:
                    tdm_2.append(0.0)
                    tdm_x.append(0.0)
                    tdm_y.append(0.0)
                    tdm_z.append(0.0)
                    
            self.df_electronic['tdm_2'] = tdm_2
            self.df_electronic['tdm_x'] = tdm_x
            self.df_electronic['tdm_y'] = tdm_y
            self.df_electronic['tdm_z'] = tdm_z    

            if self.idx_ecg_states is not None:

                ecg = []
                for i in range(self.num_es_states):
                    if self.idx_es_states[i] in self.idx_ecg_states: 
                        idx = self.idx_ecg_states.index(self.idx_es_states[i])
                        ecg.append(self.energy_cartesian_grads[:,idx])
                    else:
                        ecg.append(None)
                self.df_electronic['energy_cartesian_grads'] = ecg
                        
                if self.kappa_mat is not None:

                    kappa = []
                    for i in range(self.num_es_states):
                        if self.idx_es_states[i] in self.idx_ecg_states: 
                            idx = self.idx_ecg_states.index(self.idx_es_states[i])
                            kappa.append(self.kappa_mat[:,idx])
                        else:
                            kappa.append(None)

                    self.df_electronic['kappa'] = kappa 

            
            if self.print_level > 1:
            
                tprint('--> Excited Electronic States Statistical Summary')
                tprint(f'{self.df_electronic.describe()}')
            
            data_vibrational = {
                'sym' : self.symmetry_vib_states,
                'omega' : self.freqs_vec.flatten(),
                'evals_mw_hessian' : self.evals_mw_hess.flatten(),
                'normal_modes' : [i for i in self.normal_modes_mat.T],
                'evecs_mw_hessian' : [i for i in self.evecs_mw_hess.T],
                'hessian' : [i for i in self.hessian_mat.T],
                'mw_hessian' : [i for i in self.mw_hessian_mat]
                }
            
            self.df_vibrational = pd.DataFrame(data = data_vibrational,
                                               index = self.idx_vib_states)
            
            if self.print_level > 1:
                
                tprint('--> Vibrational States Statistical Summary')
                tprint(f'{self.df_vibrational.describe()}')

        if self.package_name == 'QChem':
        
            data_electronic = {
                'sym' : self.symmetry_es_states,
                'energy' : self.energy_es_states,
                'f_osc' : self.f_osc,
                'tdm_2' : self.tdm_2,
                'tdm_x' : self.tdm_x,
                'tdm_y' : self.tdm_y,
                'tdm_z' : self.tdm_z,       
                }
            
            self.df_electronic = pd.DataFrame(data = data_electronic,
                                              index = self.idx_es_states)
            if self.idx_ecg_states is not None:

                ecg = []
                for i in range(self.num_es_states):
                    if self.idx_es_states[i] in self.idx_ecg_states: 
                        idx = self.idx_ecg_states.index(self.idx_es_states[i])
                        ecg.append(self.energy_cartesian_grads[:,idx])
                    else:
                        ecg.append(None)
                self.df_electronic['energy_cartesian_grads'] = ecg
                        
                if self.kappa_mat is not None:

                    kappa = []
                    for i in range(self.num_es_states):
                        if self.idx_es_states[i] in self.idx_ecg_states: 
                            idx = self.idx_ecg_states.index(self.idx_es_states[i])
                            kappa.append(self.kappa_mat[:,idx])
                        else:
                            kappa.append(None)

                    self.df_electronic['kappa'] = kappa
                    
            if self.idx_nac_states is not None:
            
                unique_idx_nac = sorted(
                    set(
                        item for sublist in self.idx_nac_states for item in sublist.split('&')
                        )
                    )

                nac_ = []
                for i in range(self.num_es_states):
                    if str(self.idx_es_states[i]) in unique_idx_nac: 
                        nac__ = {}
                        idx_i = unique_idx_nac.index(str(self.idx_es_states[i]))
                        for i in range(self.num_nac_states):
                            if self.idx_nac_states[i].startswith(f'{unique_idx_nac[idx_i]}'):
                                idx_ii = int(self.idx_nac_states[i].split('&')[1])
                                nac__.update({f'{idx_ii}':self.non_adiabatic_couplings[:,i]})
                            if self.idx_nac_states[i].endswith(f'{unique_idx_nac[idx_i]}'):
                                idx_ii = int(self.idx_nac_states[i].split('&')[0])
                                nac__.update({f'{idx_ii}':self.non_adiabatic_couplings[:,i]})
                        nac_.append(nac__)
                    else:
                        nac_.append(None)
                self.df_electronic['non_adiabatic_couplings'] = nac_
                
                if self.lambda_mat is not None:

                    lambda_ = []
                    
                    for i in range(self.num_es_states):
                        if str(self.idx_es_states[i]) in unique_idx_nac:
                            lambda__ = {}
                            idx_i = unique_idx_nac.index(str(self.idx_es_states[i]))
                            for i in range(self.num_nac_states):
                                if self.idx_nac_states[i].startswith(f'{unique_idx_nac[idx_i]}'):
                                    idx_ii = int(self.idx_nac_states[i].split('&')[1])
                                    lambda__.update({f'{idx_ii}':self.lambda_mat[:,i]})
                                if self.idx_nac_states[i].endswith(f'{unique_idx_nac[idx_i]}'):
                                    idx_ii = int(self.idx_nac_states[i].split('&')[0])
                                    lambda__.update({f'{idx_ii}':self.lambda_mat[:,i]})
                            lambda_.append(lambda__)
                        else:
                            lambda_.append(None)
                    self.df_electronic['lambda'] = lambda_ 

            if self.print_level > 1:
            
                tprint('--> Excited Electronic States Statistical Summary')
                tprint(f'{self.df_electronic.describe()}')
            
            data_vibrational = {
                'sym' : self.symmetry_vib_states,
                'omega' : self.freqs_vec.flatten(),
                'evals_mw_hessian' : self.evals_mw_hess.flatten(),
                'normal_modes' : [i for i in self.normal_modes_mat.T],
                'evecs_mw_hessian' : [i for i in self.evecs_mw_hess.T],
                'hessian' : [i for i in self.hessian_mat.T],
                'mw_hessian' : [i for i in self.mw_hessian_mat]
                }
            
            self.df_vibrational = pd.DataFrame(data = data_vibrational,
                                               index = self.idx_vib_states)
            
            if self.print_level > 1:
                
                tprint('--> Vibrational States Statistical Summary')
                tprint(f'{self.df_vibrational.describe()}')


    def gen_report(self, report_dir = None):
        
        formula = self.ase_obj.get_chemical_formula()

        if report_dir == None:
            report_dir = f'PyPC_{formula}_LVC_report_{self.package_name}.txt'
        
        geometry_data = self.df_basic[['Symbol','X','Y','Z']]
        geometry_headers = geometry_data.columns.to_list()
        
        mass_data = self.df_basic[['Symbol', 'Mass']]
        mass_headers = mass_data.columns.to_list()
        
        mw_evals_data = pd.DataFrame(self.evals_mw_hess)
        mw_evals_headers = mw_evals_data.columns.to_list()
        
        freq_data = pd.DataFrame([[i, 'A'] for i in self.freqs_vec])
        rowID = [i for i in range(1, self.dof+1)]
        
        if self.dof > 5:
            
            modulo = self.dof % 5
            first_tables_idx = self.dof - modulo
            hsplit1 = int((self.dof - modulo)/5)
            
            hess_df = pd.DataFrame(self.hessian_mat)
            hess_data_list = np.hsplit(hess_df.iloc[:,:first_tables_idx], hsplit1)
            if hess_df.iloc[:,first_tables_idx:].empty == False:
                hess_data_list.append(hess_df.iloc[:,first_tables_idx:])
            
            mw_evecs_df = pd.DataFrame(self.evecs_mw_hess)
            mw_evecs_data_list = np.hsplit(mw_evecs_df.iloc[:,:first_tables_idx], hsplit1)
            if mw_evecs_df.iloc[:,first_tables_idx:].empty == False:
                mw_evecs_data_list.append(mw_evecs_df.iloc[:,first_tables_idx:])
            
            nmodes_df = pd.DataFrame(self.normal_modes_mat)
            nmodes_data_list = np.hsplit(nmodes_df.iloc[:,:first_tables_idx], hsplit1)
            if nmodes_df.iloc[:,first_tables_idx:].empty == False:
                nmodes_data_list.append(nmodes_df.iloc[:,first_tables_idx:])
            
        else:
            hsplit1 = 1
            
            hess_df = pd.DataFrame(self.hessian_mat)
            hess_data_list = [hess_df]
            
            mw_evecs_df = pd.DataFrame(self.evecs_mw_hess)
            mw_evecs_data_list = [mw_evecs_df]
            
            nmodes_df = pd.DataFrame(self.normal_modes_mat)
            nmodes_data_list = [nmodes_df]
            
        if self.package_name in ['ORCA', 'AMS']:
                        
            es_data = self.df_electronic.iloc[:,:7]
            es_labels = ['Sym', 'Energy (a.u.)', 'f', 'TDM^2 (a.u.)', 'TDM X (a.u.)', 'TDM Y (a.u.)', 'TDM Z (a.u.)']

            if type(self.kappa_mat) == np.ndarray:

                if self.num_ecg_states > 5:
                    
                    modulo = self.num_ecg_states % 5
                    first_tables_idx = self.num_ecg_states - modulo
                    hsplit2 = int((self.num_ecg_states - modulo)/5)
                    
                    try:
                        cart_grad_df = pd.DataFrame(data=self.energy_cartesian_grads,columns=self.idx_ecg_states)
                        cart_grad_data = np.hsplit(cart_grad_df.iloc[:,:first_tables_idx], hsplit2)
                        if cart_grad_df.iloc[:,first_tables_idx:].empty == False:
                            cart_grad_data.append(cart_grad_df.iloc[:,first_tables_idx:])
                    except:
                        pass

                    kappa_df = pd.DataFrame(data=self.kappa_mat, columns=self.idx_ecg_states)
                    kappa_data = np.hsplit(kappa_df.iloc[:,:first_tables_idx], hsplit2)
                    if kappa_df.iloc[:,first_tables_idx:].empty == False:
                        kappa_data.append(kappa_df.iloc[:,first_tables_idx:])
                
                else:
                    
                    hsplit2 = 1

                    try:
                        cart_grad_df = pd.DataFrame(data=self.energy_cartesian_grads,columns=self.idx_ecg_states)
                        cart_grad_data = [cart_grad_df]
                    except:
                        pass

                    kappa_df = pd.DataFrame(data=self.kappa_mat,columns=self.idx_ecg_states)
                    kappa_data = [kappa_df]
            
            if type(self.lambda_mat) == np.ndarray:

                if self.num_nac_states > 5:
                    
                    modulo = self.num_nac_states % 5
                    first_tables_idx = self.num_nac_states - modulo
                    hsplit3 = int((self.num_nac_states - modulo)/5)

                    lambda_df = pd.DataFrame(data=self.lambda_mat, columns=self.idx_nac_states)
                    lambda_data = np.hsplit(lambda_df.iloc[:,:first_tables_idx], hsplit3)
                    if lambda_df.iloc[:,first_tables_idx:].empty == False:
                        lambda_data.append(lambda_df.iloc[:,first_tables_idx:])
                
                else:
                    
                    hsplit3 = 1
                    
                    lambda_df = pd.DataFrame(data=self.lambda_mat, columns=self.idx_nac_states)
                    lambda_data = np.hsplit(lambda_df, hsplit3)
                
        if self.package_name == 'QChem':
            
            es_data = self.df_electronic.iloc[:,:7]
            es_labels = ['Sym', 'Energy (a.u.)', 'f', 'TDM^2 (a.u.)', 'TDM X (a.u.)', 'TDM Y (a.u.)', 'TDM Z (a.u.)']

            if type(self.kappa_mat) == np.ndarray:

                if self.num_ecg_states > 5:
                    
                    modulo = self.num_ecg_states % 5
                    first_tables_idx = self.num_ecg_states - modulo
                    hsplit2 = int((self.num_ecg_states - modulo)/5)
                    
                    try:
                        cart_grad_df = pd.DataFrame(data=self.energy_cartesian_grads, columns=self.idx_ecg_states)
                        cart_grad_data = np.hsplit(cart_grad_df.iloc[:,:first_tables_idx], hsplit2)
                        if cart_grad_df.iloc[:,first_tables_idx:].empty == False:
                            cart_grad_data.append(cart_grad_df.iloc[:,first_tables_idx:])
                    except:
                        pass

                    kappa_df = pd.DataFrame(data=self.kappa_mat, columns=self.idx_ecg_states)
                    kappa_data = np.hsplit(kappa_df.iloc[:,:first_tables_idx], hsplit2)
                    if kappa_df.iloc[:,first_tables_idx:].empty == False:
                        kappa_data.append(kappa_df.iloc[:,first_tables_idx:])
                
                else:
                    
                    hsplit2 = 1

                    try:        
                        cart_grad_df = pd.DataFrame(data=self.energy_cartesian_grads, columns=self.idx_ecg_states)
                        cart_grad_data = [cart_grad_df]
                    except:
                        pass

                    kappa_df = pd.DataFrame(data=self.kappa_mat, columns=self.idx_ecg_states)
                    kappa_data = [kappa_df]
            
            if type(self.lambda_mat) == np.ndarray:

                if self.num_nac_states > 5:
                    
                    modulo = self.num_nac_states % 5
                    first_tables_idx = self.num_nac_states - modulo
                    hsplit3 = int((self.num_nac_states - modulo)/5)
                    
                    try:
                        nac_df = pd.DataFrame(data=self.non_adiabatic_couplings, columns=self.idx_nac_states)
                        nac_data = np.hsplit(nac_df.iloc[:,:first_tables_idx], hsplit3)
                        if nac_df.iloc[:,first_tables_idx:].empty == False:
                            nac_data.append(nac_df.iloc[:,first_tables_idx:])
                    except:
                        pass

                    lambda_df = pd.DataFrame(data=self.lambda_mat, columns=self.idx_nac_states)
                    lambda_data = np.hsplit(lambda_df.iloc[:,:first_tables_idx], hsplit3)
                    if lambda_df.iloc[:,first_tables_idx:].empty == False:
                        lambda_data.append(lambda_df.iloc[:,first_tables_idx:])
                
                else:
                    
                    hsplit3 = 1

                    try:
                        nac_df = pd.DataFrame(data=self.non_adiabatic_couplings, columns=self.idx_nac_states)
                        nac_data = np.hsplit(nac_df, hsplit3)
                    except:
                        pass
                    
                    lambda_df = pd.DataFrame(data=self.lambda_mat, columns=self.idx_nac_states)
                    lambda_data = np.hsplit(lambda_df, hsplit3)
                
        with open(report_dir, 'w') as f:
            
            f.write(f'~~~* PyPC report for {self.package_name} linear vibronic coupling analysis *~~~\n\n\n')
            f.write(f'--> Chemical formula: {formula}\n\n')
            f.write(f'--> Number of atoms: {self.num_atoms}\n\n')
            f.write(f'--> Number of degrees of freedom: {self.dof}\n\n')
            f.write(f'--> Linear structure: {self.is_linear}\n\n')
            f.write(f'--> Number of trivial modes: {self.num_trivial_modes}\n\n')
            f.write(f'--> Number of internal coordinates: {self.num_internal_coords}\n\n')
            f.write(f'--> Number of electronic states: {self.num_es_states}\n\n')
            f.write(f'--> Zero point energy: {self.zpe} a.u.\n\n')
            
            f.write('--> Equilibrium geometry (Angstrom):\n\n')
            f.write(tabulate(geometry_data.values, 
                              headers=geometry_headers,
                              showindex=[int(i) for i in geometry_data.index.values],
                              floatfmt=".10f",
                              tablefmt="simple",
                              numalign='right',
                              stralign='right'))
            f.write('\n\n\n')
            
            f.write('--> Atomic mass (AMU):\n\n')
            f.write(tabulate(mass_data.values, 
                              headers=mass_headers,
                              showindex=[int(i) for i in geometry_data.index.values],
                              floatfmt=".10f",
                              tablefmt="simple",
                              numalign='right',
                              stralign='right'))
            f.write('\n\n\n')
            
            f.write('--> Excited states information:\n\n')
            f.write(tabulate(es_data, 
                              headers=es_labels,
                              floatfmt=".10f",
                              tablefmt="simple",
                              numalign='right',
                              stralign='right'))
            f.write('\n\n\n')
            
            f.write('--> Hessian:\n\n')
            for i in hess_data_list:
                f.write(tabulate(i,
                                 headers=i.columns.to_list(),
                                 showindex=rowID,
                                 floatfmt=".10f",
                                 tablefmt="simple",
                                 numalign='right',
                                 stralign='right'))
                f.write('\n')
            f.write('\n\n')
            
            f.write('--> Mass-weighted hessian eigenvalues:\n\n')
            f.write(tabulate(mw_evals_data, 
                              headers=mw_evals_headers,
                              showindex=rowID,
                              floatfmt=".10f",
                              tablefmt="simple",
                              numalign='right',
                              stralign='right'))
            f.write('\n\n\n')
            
            f.write('--> Mass-weighted hessian eigenvectors:\n\n')
            for i in mw_evecs_data_list:
                f.write(tabulate(i,
                                 headers=i.columns.to_list(),
                                 showindex=rowID,
                                 floatfmt=".10f",
                                 tablefmt="simple",
                                 numalign='right',
                                 stralign='right'))
                f.write('\n')
            f.write('\n\n')
            
            f.write('--> Frequencies (cm**-1):\n\n')
            f.write(tabulate(freq_data, 
                              # headers=freq_headers,
                              showindex=rowID,
                              floatfmt=".10f",
                              tablefmt="simple",
                              numalign='right',
                              stralign='right'))
            f.write('\n\n\n')
            
            f.write('--> No-weighted normal modes:\n\n')
            for i in nmodes_data_list:
                f.write(tabulate(i, 
                                 headers=i.columns.to_list(),
                                 showindex=rowID,
                                 floatfmt=".10f",
                                 tablefmt="simple",
                                 numalign='right',
                                 stralign='right'))
                f.write('\n')
            f.write('\n\n')
            
            f.write('--> Energy cartesian gradients (a.u./Bohr):\n\n')

            if type(self.kappa_mat) == np.ndarray:

                for i in cart_grad_data:
                    f.write(tabulate(i, 
                                    headers=i.columns.to_list(),
                                    showindex=rowID,
                                    floatfmt=".10f",
                                    tablefmt="simple",
                                    numalign='right',
                                    stralign='right'))
                    f.write('\n')
                f.write('\n\n')
                    
                f.write('--> On-diagonal linear coupling constants or kappa (a.u./Bohr):\n\n')
                for i in kappa_data:
                    f.write(tabulate(i, 
                                    headers=i.columns.to_list(),
                                    showindex=rowID,
                                    floatfmt=".10f",
                                    tablefmt="simple",
                                    numalign='right',
                                    stralign='right'))
                    f.write('\n')
                f.write('\n\n')
            
            if type(self.lambda_mat) == np.ndarray:

                try:
                    f.write('--> Non adiabstic couplings (a.u./Bohr):\n\n')
                    for i in nac_data:
                        f.write(tabulate(i, 
                                        headers=i.columns.to_list(),
                                        showindex=rowID,
                                        floatfmt=".10f",
                                        tablefmt="simple",
                                        numalign='right',
                                        stralign='right'))
                        f.write('\n')
                    f.write('\n\n')
                except:
                    pass

                f.write('--> Off-diagonal linear coupling constants or lambda (a.u./Bohr):\n\n')
                rowID_lambda = [i for i in range(1, lambda_data[0].shape[0]+1)]
                for i in lambda_data:
                    f.write(tabulate(i, 
                                     headers=i.columns.to_list(),
                                     showindex=rowID_lambda,
                                     floatfmt=".10f",
                                     tablefmt="simple",
                                     numalign='right',
                                     stralign='right'))
                    f.write('\n')
                f.write('\n\n')
    
        tprint(f'--> {self.package_name} vibrational analysis report created successfully')


    def gen_df_kappa(self):

        self.df_kappa = pd.DataFrame(data=self.kappa_mat, columns=self.idx_ecg_states, index=self.idx_vib_states)


    def gen_df_kappa_ow(self):
        
        kappa_ow = np.array([k_ow/(w* unitconvertor.cmInv2au) for k_ow,w in zip(self.kappa_mat[self.num_trivial_modes:], self.freqs_vec[self.num_trivial_modes:])])

        self.df_kappa_ow = pd.DataFrame(data=kappa_ow, columns=self.idx_ecg_states, index=self.idx_vib_states[self.num_trivial_modes:])


    def gen_df_lambda(self):

        self.df_lambda = pd.DataFrame(data=self.lambda_mat, columns=self.idx_nac_states, index=self.idx_vib_states)


def transform_kappa_pTB2DFT(PyPC_obj, model='PyPC/models/randomforest_reg_plusTB2DFT.pkl'):

    with open(model, 'rb') as file:
        pnr_model = pickle.load(file)
    
    predictions = PyPC_obj.df_kappa.loc[7:].apply(lambda col: pnr_model.predict(col.values.reshape(-1, 1)), axis=0).values
    trivial_kappa = np.zeros([PyPC_obj.num_trivial_modes,len(PyPC_obj.df_kappa.columns)])

    PyPC_obj.kappa_mat = np.vstack([trivial_kappa, predictions])

    PyPC_obj.gen_df

    PyPC_obj.gen_df_kappa()

    PyPC_obj.gen_df_kappa_ow()

    PyPC_obj.kappa_dict = gen_kappa_dict(state_idx=PyPC_obj.idx_ecg_states,
                                            freq_idx=np.arange(1,PyPC_obj.dof+1),
                                            kappa_mat=PyPC_obj.kappa_mat)
