#%% Libraries

import numpy as np
import pandas as pd

import re
import os, traceback
from io import StringIO

from ase.io import read
from scm.plams import KFReader

import warnings
warnings.filterwarnings("ignore")

from PyPC.core import LVC
from PyPC.io.persistence import save_PyPC
from PyPC.utils import tinput, tprint, unitconvertor

#%% Classes

class orca_LVC_analysis(LVC):
    
    def __init__(self,
                 freq_hess = None,
                 es_out = None,
                 grad_out = None,
                 nac_out=None,
                 auto_save = True,
                 print_level = 1):
        
        super().__init__()
        
        tprint('--> Initialized PyPC interface for ORCA')
        
        # Setting the package name and print level
        
        self.package_name = 'ORCA'
        
        self.print_level = print_level
        
        # Loading the electronic structure files
        self.__freq_hess__ = freq_hess
        if not self.__freq_hess__:
            self.__freq_hess__ = input('--> Enter the directory for ORCA hessian file from frequency job: \n')
            
        self.__es_out__ = es_out
        if not self.__es_out__:
            self.__es_out__ = input('--> Enter the directory for ORCA output file from excited state job: \n')
            
        self.__grad_out__ = grad_out
        self.__nac_out__ = nac_out
        
        # ETL the basic information from freq.hess file
        
        self.__etl_basic_hess__()
                
        # Creating the mass weighting and unmass weighting vecotrs and matrices 
        
        self.mass_weighting_vec = np.array([1/(np.sqrt(m)) for m in self.atomic_masses for _ in range(3)]).astype(float).reshape(-1,1)
        self.mass_weighting_vec_ = np.array([(np.sqrt(m)) for m in self.atomic_masses for _ in range(3)]).astype(float).reshape(-1,1)
        
        self.mass_weighting_mat = self.mass_weighting_vec @ self.mass_weighting_vec.T
        self.mass_weighting_mat_ = self.mass_weighting_vec_ @ self.mass_weighting_vec_.T
        
        #  ETL vibration information
        
        self.__etl_vibration_hess__()
        
        # ETL excited states energies and TDMs
        
        self.__etl_es_out__()
        
        # ETL energy cartesian gradients for excited states
        
        if self.__grad_out__:
            self.__etl_grad_out__()

        if self.__nac_out__:
            self.__etl_nac_out__()
        
        # Analysing the hessian matrix
        
        self.analyse_hess()
                
        # Generating electronic and vibrational dataframe
            
        self.gen_df()
        
        if auto_save: save_PyPC(self)
        
        tprint('--> PyPC loaded ORCA data successfully')

            
    def __etl_basic_hess__(self):
        
        with open(self.__freq_hess__, 'r') as f:
            hess = f.read()

        regex = r'\$atoms\s+\d+\s+((?:\s+[a-zA-Z]+\s+\d+.\d+\s+-?\d+\.\d+\s+-?\d+\.\d+\s+-?\d+\.\d+.+)+)'

        matches = re.findall(regex, hess)

        df = pd.read_csv(StringIO(matches[0]), delim_whitespace=True, header=None)
        df.columns = ['Symbol', 'Mass', 'X', 'Y', 'Z']
        
        df[['X', 'Y', 'Z']] = df[['X', 'Y', 'Z']] * unitconvertor.bohr2ang
        
        
        self.num_atoms = int(len(df))
        
        self.dof = int(3 * self.num_atoms)
        
        self.atomic_syms = df['Symbol'].values
        
        self.cartesian_coords = df[['X', 'Y', 'Z']].values.astype(float) 
        
        self.atomic_masses = df['Mass'].values.astype(float)
        
        df['Index'] = [i+1 for i in np.arange(self.num_atoms)]
        df = df[['Index', 'Symbol', 'Mass', 'X', 'Y', 'Z']]
        df.set_index('Index',inplace=True)
        
        self.df_basic = df

        with open('structure.xyz', 'w') as f:
            f.write(f'{self.num_atoms}\n')
            f.write('\n')
            for i in range(1, self.num_atoms+1):
                f.write(f"{df['Symbol'][i]}  {df['X'][i]:10.6f}  {df['Y'][i]:10.6f}  {df['Z'][i]:10.6f}\n")
                
        self.ase_obj = read('structure.xyz')

        os.remove('structure.xyz')
        
        self.linear_check()
        
        if self.is_linear:
            self.num_trivial_modes = int(5)
        else:
            self.num_trivial_modes = int(6)
        
        self.num_internal_coords = int(self.dof - self.num_trivial_modes)
        
        if self.print_level > 0:
            tprint('--> Basic information loaded successfully')
        
        if self.print_level > 1:
            
            tprint(f'Chemical formula: {self.ase_obj.get_chemical_formula()}')
            tprint(f'Number of Atoms: {self.num_atoms}')
            tprint(f'{self.df_basic.iloc[:,1:]}')
            

    def __etl_vibration_hess__(self):
        
        # Finding the hessian matrix
        
        try:
            
            with open(self.__freq_hess__, 'r') as f:
                hess = f.read()
            
            regex = r'(?ms)\$hessian\s\d+(.*)\$vibrational_frequencies'
            
            hess_lines = re.search(regex, hess).group().split('\n')[2:]
    
            hess_lines_2 = list(zip(*(iter(hess_lines),) * (self.dof+1)))
    
            hess_data = {str(i):[] for i in range(self.dof)}
    
            for i in hess_lines_2:
                col_nums = i[0].strip().split()
                
                for j in range(1,self.dof+1):        
                    for k in range(len(col_nums)):
                        hess_data[col_nums[k]].append(float(i[j].strip().split()[k+1]))
                    
            self.hessian_mat = pd.DataFrame(hess_data).to_numpy()
            
            if self.print_level > 0:  
                
                tprint("--> Hessian matrix loaded successfully")
            
        except Exception:
            
            tprint("!!! Hessian matrix did not load successfully")
            traceback.print_exc()
        
        # Finding frequencies
        
        try:
            regex = r'\$vibrational_frequencies\s\d+\s(\s+\d+\s+-?\d+\.\d+\s)+'
                    
            freq_lines = re.search(regex, hess).group().split('\n')[2:-1]
                
            self.freqs_vec = np.array([float(i.strip().split()[1]) for i in freq_lines]).reshape(-1,1)
            
            self.num_vib_states = len(self.freqs_vec)
            
            self.idx_vib_states = [i+1 for i in range(self.num_vib_states)]
            
            self.symmetry_vib_states = ['A' for i in range(self.num_vib_states)]
            
            if self.print_level > 0: 
                tprint("--> Frequencies loaded successfully")
            
        except Exception:
            
            tprint("!!! Frequencies did not load successfully")
            traceback.print_exc()
           
        # Finding the normal modes
           
        try:
            
            regex = r'(?ms)\$normal_modes\s\d+(.*?)#'

            nmodes_lines = re.search(regex, hess).group().split('\n')[2:-2]

            nmodes_lines_2 = list(zip(*(iter(nmodes_lines),) * (self.dof+1)))

            nmodes_data = {str(i):[] for i in range(self.dof)}
            
            for i in nmodes_lines_2:
                col_nums = i[0].strip().split()
                
                for j in range(1,self.dof+1):        
                    for k in range(len(col_nums)):
                        nmodes_data[col_nums[k]].append(float(i[j].strip().split()[k+1]))
                    
            self.normal_modes_mat = pd.DataFrame(nmodes_data).to_numpy()
            
            if self.print_level > 0: 
                tprint("--> Normal mode matrix loaded successfully")
            
        except Exception:
            
            tprint("!!! Normal mode matrix did not load successfully")
            traceback.print_exc()
        

    def __etl_es_out__(self):
        
        try:
            
            with open(self.__es_out__, 'r') as f:
                    out = f.read()
                        
        except Exception:
            tprint('!!! Something went wrong with loading the excited states output file from ORCA job\n')
            
            traceback.print_exc()
            return
        
        try:
            
            regex_zpe_energy = r'Total Energy\s+\:\s+-?\d+\.\d+\s+Eh\s+-?\d+\.\d+\s+eV\s'
            matches_zpe = re.findall(regex_zpe_energy, out)
            zpe = np.round(float(matches_zpe[0].split()[3]), 6)

            self.zpe = zpe
            
            if self.print_level > 0:
                tprint('--> ZPE loaded successfully')
            
        except Exception:
            
            tprint('!!! Something went wrong with loading zero point energy\n')
            
            traceback.print_exc()
            
        try:
            
            header_re = r'ABSORPTION SPECTRUM VIA TRANSITION ELECTRIC DIPOLE MOMENTS'
            header_match = re.search(header_re, out)
            if not header_match:
                raise ValueError('ABSORPTION SPECTRUM table not found')

            lines = out[header_match.end():].splitlines()

            num_re = r'[-+]?\d*\.?\d+(?:[Ee][-+]?\d+)?'
            old_row_re = re.compile(
                rf'^\s*(\d+)\s+({num_re})\s+({num_re})\s+({num_re})'
                rf'\s+({num_re})\s+({num_re})\s+({num_re})\s+({num_re})\s*$'
            )
            new_row_re = re.compile(
                rf'^\s*\S.*?->.*?\s+({num_re})\s+({num_re})\s+({num_re})'
                rf'\s+({num_re})\s+({num_re})\s+({num_re})\s+({num_re})\s+({num_re})\s*$'
            )

            old_matches = []
            new_matches = []
            started = False
            for line in lines:
                if re.match(r'^\s*-{5,}\s*$', line):
                    if started:
                        continue
                    else:
                        continue

                if not started:
                    if re.search(r'\bState\b|\bTransition\b|\(cm-1\)|\(eV\)|Wavelength|fosc|D2|T2', line):
                        continue

                old_match = old_row_re.match(line)
                if old_match:
                    old_matches.append(old_match.groups())
                    started = True
                    continue

                new_match = new_row_re.match(line)
                if new_match:
                    new_matches.append(new_match.groups())
                    started = True
                    continue

                if started:
                    break

            if new_matches:
                es_info_mat = np.array(new_matches, dtype=float)
                self.idx_es_states = [i + 1 for i in range(es_info_mat.shape[0])]
                self.energy_es_states = np.round(es_info_mat[:, 1] * unitconvertor.cmInv2au, 6)
                self.num_es_states = len(self.energy_es_states)
                self.f_osc = np.round(es_info_mat[:, 3], 9)
                self.tdm_2 = np.array(es_info_mat[:, 4])
                self.tdm_x = np.array(es_info_mat[:, 5])
                self.tdm_y = np.array(es_info_mat[:, 6])
                self.tdm_z = np.array(es_info_mat[:, 7])
            elif old_matches:
                es_info_mat = np.array(old_matches, dtype=float)
                self.idx_es_states = [int(i) for i in es_info_mat[:, 0]]
                self.energy_es_states = np.round(es_info_mat[:, 1] * unitconvertor.cmInv2au, 6)
                self.num_es_states = len(self.energy_es_states)
                self.f_osc = np.round(es_info_mat[:, 3], 9)
                self.tdm_2 = np.array(es_info_mat[:, 4])
                self.tdm_x = np.array(es_info_mat[:, 5])
                self.tdm_y = np.array(es_info_mat[:, 6])
                self.tdm_z = np.array(es_info_mat[:, 7])
            else:
                raise ValueError('ABSORPTION SPECTRUM table rows not found')
            
            
            if self.print_level > 0: 
                tprint('--> Excited state energies loaded successfully')
                
        except Exception:
            
            tprint('!!! Something went wrong with loading excited state information\n')
            
            traceback.print_exc()
            
        try:
            
            regex_sym = r'(?ms)STATE\s+\d+:.*?Symmetry:( .{1,4})'            
            symmetry_es_states = [i.strip() for i in re.findall(regex_sym, out)]
            
            if len(symmetry_es_states) == self.num_es_states:
                self.symmetry_es_states = symmetry_es_states
            else:
                self.symmetry_es_states = ['A' for i in range(self.num_es_states)]

            if self.print_level > 0:
                tprint('--> Excited states symmetries loaded successfully')
            
            
        except Exception:
            
            tprint('!!! Something went wrong with loading excited states symmetries')
            
            traceback.print_exc()


    def __etl_grad_out__(self):
        
        try:
                      
            with open(self.__grad_out__, 'r') as f:
                    out = f.read()
                        
        except Exception:
            tprint('!!! Something went wrong with loading the greadient output file from ORCA job\n')
            
            traceback.print_exc()
        
        try:
            
            regex_idx = r'irootlist\s+(.*)'
            matches_idx = re.findall(regex_idx, out, re.IGNORECASE)
            if not matches_idx:
                regex_idx = r'(?ms)%rr\s+states\s+?([0-9,\s]+)'
                matches_idx = re.findall(regex_idx, out, re.IGNORECASE)

            if not matches_idx:
                raise ValueError("Could not find Irootlist or %rr states in gradient output.")

            raw_idx = matches_idx[0]
            tokens = [i.strip() for i in re.split(r'[,\s]+', raw_idx) if i.strip()]
            self.idx_ecg_states = [int(i) for i in tokens]
            self.num_ecg_states = len(self.idx_ecg_states)
            
            if self.print_level > 1: 
                tprint('--> Energy cartesian gradients idxs loaded successfully')
                
            
        except Exception:
            
            tprint('!!! Something went wrong with loading energy cartesian gradients\n')
            
            traceback.print_exc()
            
        try:
            
            regex_grads = r'CARTESIAN GRADIENT\s-{18}\s+(?:\d+\s+[A-Z][a-z]?\s+:\s+-?\d+\.\d+\s+-?\d+\.\d+\s+-?\d+\.\d+\s+)+'
            
            matches_grads = re.findall(regex_grads, out)
            grads = [i.split('\n')[3:-2] for i in matches_grads]
            
            grad_mat = []
            for i in grads:
                rows = []
                for j in i:
                    row = [float(k) for k in j.split()[3:]]
                    rows.append(row)
                rows = np.array(rows).reshape(-1,1)
                grad_mat.append(rows)
            grad_mat = np.hstack(grad_mat)
            
            self.energy_cartesian_grads = grad_mat

            # Align ECG state indices with gradient blocks when counts mismatch.
            grad_count = self.energy_cartesian_grads.shape[1]
            if self.num_ecg_states != grad_count:
                iroot_labels = re.findall(r'\s+IROOT\s+(\d+)', out, re.IGNORECASE)
                if len(iroot_labels) == grad_count:
                    self.idx_ecg_states = [int(i) for i in iroot_labels]
                    self.num_ecg_states = len(self.idx_ecg_states)
                    if self.print_level > 0:
                        tprint('--> Energy cartesian gradients idxs adjusted to IROOT labels')
                else:
                    if self.print_level > 0:
                        tprint('!!! Mismatch between ECG idxs and gradient blocks; using sequential indices')
                    self.idx_ecg_states = list(range(1, grad_count + 1))
                    self.num_ecg_states = grad_count

            if self.print_level > 0:
                tprint('--> Energy gradients in Cartesian coordinates loaded successfully')
            
            
        except Exception:
            
            tprint('!!! Something went wrong with loading energy gradients in Cartesian coordinates')
            
            traceback.print_exc()


    def __etl_nac_out__(self):

        try:
            with open(self.__nac_out__, 'r') as f:
                nac_out = f.read()

            lines = nac_out.splitlines()
            nac_blocks = []
            nac_state_ids = []

            i = 0
            while i < len(lines):
                if "CARTESIAN NON-ADIABATIC COUPLINGS" in lines[i]:
                    i += 1
                    while i < len(lines) and not re.match(r'\s*\d+\s+[A-Z][a-z]?\s+:', lines[i]):
                        i += 1

                    data_lines = []
                    while i < len(lines) and re.match(r'\s*\d+\s+[A-Z][a-z]?\s+:', lines[i]):
                        data_lines.append(lines[i])
                        i += 1

                    if data_lines:
                        nac_blocks.append(data_lines)

                        # Try to find an IROOT label following this NAC block.
                        j = i
                        state_id = None
                        while j < len(lines):
                            if "CARTESIAN NON-ADIABATIC COUPLINGS" in lines[j]:
                                break
                            m = re.search(r'\bIROOT\s+(\d+)', lines[j])
                            if m:
                                state_id = m.group(1)
                                break
                            j += 1
                        nac_state_ids.append(state_id)
                else:
                    i += 1

            if not nac_blocks:
                raise ValueError("No NAC blocks found in nac output.")

            nac_cols = []
            for data_lines in nac_blocks:
                rows = []
                for line in data_lines:
                    vals = line.split(":")[1].split()
                    rows.append([float(v) for v in vals[:3]])
                nac = np.array(rows).reshape(-1, 1)
                nac_cols.append(nac)

            self.non_adiabatic_couplings = np.hstack(nac_cols)
            if any(nac_state_ids):
                self.idx_nac_states = [f"0&{i}" if i is not None else None for i in nac_state_ids]
            else:
                self.idx_nac_states = [f"0&{i+1}" for i in range(len(nac_blocks))]
            self.num_nac_states = len(self.idx_nac_states)

            if self.print_level > 0:  
                tprint("--> Non adiabatic couplings loaded successfully")

        except:
            tprint("!!! Non adiabatic couplings did not load successfully")
            traceback.print_exc()

class ams_LVC_analysis(LVC):
    
    def __init__(self,
                 freq_rkf=None,
                 es_out = None,
                 grad_out=None,
                 auto_save = True,
                 print_level = 1):
        
        super().__init__()
        
        tprint('--> Initialized PyPC interface for AMS')
            
        # Setting the package name and print level
        
        self.package_name = 'AMS'
        
        self.print_level = print_level
        
        # Loading the electronic structure files
        self.__freq_rkf__ = freq_rkf
        if not self.__freq_rkf__:
            self.__freq_rkf__ = input('--> Enter the directory for AMS frequency job  rkf file: \n')            

        self.__es_out__ = es_out    
        if not self.__es_out__:
            self.__es_out__ = input('--> Enter the directory for AMS frequency job  output file: \n')
           
        self.__grad_out__ = grad_out
       
       # ETL the basic information from freq.hess file 
       
        self.__etl_es_out__()

        self.mass_weighting_vec = np.array([1/(np.sqrt(m)) for m in self.atomic_masses for _ in range(3)]).astype(float).reshape(-1,1)
        self.mass_weighting_vec_ = np.array([(np.sqrt(m)) for m in self.atomic_masses for _ in range(3)]).astype(float).reshape(-1,1)
        
        self.mass_weighting_mat = self.mass_weighting_vec @ self.mass_weighting_vec.T
        self.mass_weighting_mat_ = self.mass_weighting_vec_ @ self.mass_weighting_vec_.T
        
        self.__etl_freq_rkf__()

        self.analyse_hess()

        if self.__grad_out__:
            self.__etl_grad_out__()
        
        # Generating electronic and vibrational dataframe
            
        self.gen_df()

        if auto_save: save_PyPC(self)

        tprint('--> PyPC loaded AMS data successfully')


    def __etl_freq_rkf__(self):
        
        tm = self.num_trivial_modes
        
        kf_freq = KFReader(self.__freq_rkf__)
                
        self.hessian_mat = np.array(kf_freq.read('AMSResults', 'Hessian')).astype(float).reshape(self.dof,-1)

        if self.print_level > 0:
            tprint("--> Hessian matrix loaded successfully from AMS rkf file")
        
        
        self.freqs_vec = np.array(kf_freq.read('Vibrations', 'Frequencies[cm-1]')).astype(float).reshape(-1,1)
        
        if self.print_level > 0:
            tprint("--> Frequencies loaded successfully from AMS rkf file")
        
        self.freqs_vec = np.vstack([np.zeros([tm,1]), self.freqs_vec])
        
        self.num_vib_states = len(self.freqs_vec)
        
        self.idx_vib_states = [i+1 for i in range(self.num_vib_states)]
        
        try:
            self.symmetry_vib_states = ['A' for i in range(tm)] + kf_freq.read('Vibrations', 'IrReps').split()
        except Exception:
            self.symmetry_vib_states = ['A' for i in range(self.num_vib_states)]
        
        # self.symmetry_vib_states = ['A' for i in range(self.num_vib_states)]
        
        self.normal_modes_mat = [np.array(kf_freq.read('Vibrations', f'NoWeightNormalMode({i+1})')).astype(float).reshape(-1,1) for i in range(self.num_internal_coords)]
        self.normal_modes_mat = np.hstack(self.normal_modes_mat)
        self.normal_modes_mat = np.hstack([np.zeros([self.dof,tm]), self.normal_modes_mat])

        if self.print_level > 0:
            tprint("--> Normal mode matrix loaded successfully from AMS rkf file")


    def __etl_es_out__(self):
        
        try:
            
            with open(self.__es_out__, 'r') as f:
                out = f.read()
                
                if self.print_level > 0 :
                    tprint("--> Excited state output file from AMS job loaded successfully")
                    
                    
        except Exception:
            tprint("!!! Excited state output file from AMS job did not load successfully")
            
            traceback.print_exc()
            
        try:
            regex_info = r'\s{23}-{26}\s{4}-{16}\s{7}-{7}\s(?:\s{0,4}\d+\s+[a-zA-Z]+\s+-?\d+\.\d+\s+-?\d+\.\d+\s+-?\d+\.\d+\s+\d+\.\d+\s+\d+\.\d+\s+\d+\.\d+\s)+'
            
            matches_info = re.findall(regex_info, out)
            info = matches_info[0].split('\n')[1:-1]
            
            cols = ['Index', 'Symbol', 'X', 'Y', 'Z', 'Charge Nucl', 'Charge Core', 'Mass']
            
            info_str = '\n'.join(info)    
            df = pd.read_csv(StringIO(info_str), delim_whitespace=True, header=None)
            df.columns = cols
            df.set_index('Index',inplace=True)
            
            self.df_basic = df
            
            self.num_atoms = len(df)
            
            self.dof = 3 * self.num_atoms
            
            self.atomic_syms = df['Symbol'].values
            
            self.cartesian_coords = df[['X', 'Y', 'Z']].values.astype(float)
            
            self.atomic_masses = df['Mass'].values.astype(float)
            
            with open('structure.xyz', 'w') as f:
                f.write(f'{self.num_atoms}\n')
                f.write('\n')
                for i in range(1, self.num_atoms+1):
                    f.write(f"{df['Symbol'][i]}  {df['X'][i]:10.6f}  {df['Y'][i]:10.6f}  {df['Z'][i]:10.6f}\n")
                    
            self.ase_obj = read('structure.xyz')
            
            os.remove('structure.xyz')
            
            self.linear_check()
            
            if self.is_linear:
                self.num_trivial_modes = int(5)
            else:
                self.num_trivial_modes = int(6)
            
            self.num_internal_coords = int(self.dof - self.num_trivial_modes)
            
            if self.print_level > 0:
                tprint('--> Basic information loaded successfully')
                
            
            if self.print_level > 1:
                tprint(f'Chemical formula: {self.ase_obj.get_chemical_formula()}')
                tprint(f'Number of Atoms: {self.num_atoms}')
                tprint(f'System information:\n{self.df_basic.iloc[:,1:]}')
                
        except Exception:
            pass

        try:
            
            regex_zpe = r'Energy\s\(hartree\)\s+(?:-?\d+\.\d+)'
            
            matches_zpe = re.findall(regex_zpe, out)
            
            self.zpe  = float(matches_zpe[0].split()[-1])
            
            if self.print_level > 0 :
                tprint("--> ZPE loaded successfully")
                
            
        except Exception:
            
            tprint('!!! Could not find the ZPE')
            
            traceback.print_exc()
            
        try:
            
            regex_es_energies = r'All SINGLET-SINGLET excitation energies\s+.*\n.*(\s+\d+\:\s.*)+'            
            
            matches_es_energies = re.search(regex_es_energies, out).group().split('\n')[4:]
            self.idx_es_states =  [int(i.split()[0].split(':')[0]) for i in matches_es_energies]
            self.num_es_states = len(self.idx_es_states)
            self.energy_es_states = np.array([float(i.split()[1]) for i in matches_es_energies])
            self.f_osc = np.array([float(i.split()[3]) for i in matches_es_energies])
            self.symmetry_es_states = [i.split()[-1] for i in matches_es_energies]
            self.idx_es_states = [f'{i}{j}' for i,j in zip(self.idx_es_states, self.symmetry_es_states)]
            
            if self.print_level > 0 :
                tprint("--> Excited states infromation loaded successfully")
            
        except Exception:
            
            tprint('!!! Could not find the excites states information')
            
            traceback.print_exc()
            
        try:
            
            regex_tdm_1 = r'(?ms)Transition dipole moments mu .*?-{66}.*? Major MO -> MO transitions for the above excitations'
            regex_tdm_2 = r'(\s+\d+.*)'

            matches = re.findall(regex_tdm_1, out)
                        
            matches = matches[0].split('\n')[5:-3]
            
            idx_tdm_states = [i.strip().split()[0] for i in matches]
            self.idx_tdm_states = [f'{i}{self.symmetry_es_states[int(i)-1]}' for i in idx_tdm_states]
            self.tdm_x = np.array([float(i.strip().split()[3]) for i in matches])
            self.tdm_y = np.array([float(i.strip().split()[4]) for i in matches])
            self.tdm_z = np.array([float(i.strip().split()[5]) for i in matches])
            self.tdm_2 = np.array([i**2+j**2+k**2 for i,j,k in zip(self.tdm_x, self.tdm_y, self.tdm_z)])
            
        except Exception:
            
            tprint('!!! Could not find transition dipole moments')
            
            traceback.print_exc()


    def __etl_grad_out__(self):
        
        try:
            
            with open(self.__grad_out__, 'r') as f:
                out = f.read()
            
            uniq_sym = list(dict.fromkeys(self.symmetry_es_states))
            
            idx_symmetry_es_state = []
            for i in uniq_sym:
                n = 0
                for j in range(len(self.symmetry_es_states)):
                    n += 1
                    if i == self.symmetry_es_states[j]:
                        idx_symmetry_es_state.append(f'{n}{self.symmetry_es_states[j]}')
                        
            regex_ecg = '(?ms)Excited state gradient for:.*?-{40}(?:\s+\d+\s+[A-Z][a-z]?\s+-?\d+\.\d+\s+-?\d+\.\d+\s+-?\d+\.\d+\s)+'
            matches_ecg = re.findall(regex_ecg, out)
            
            idx_symmetry_ecg_state = [i.split('\n')[0].split()[-1] for i in matches_ecg]
            self.idx_ecg_states = [i for i in idx_symmetry_ecg_state]
            
            regex_ecg_xyz = r'(?:\s+\d+\s+[A-Z][a-z]?\s+-?\d+\.\d+\s+-?\d+\.\d+\s+-?\d+\.\d+\s)+' 
             
            ecg_data = [re.search(regex_ecg_xyz, i).group()[1:-1] for i in matches_ecg]
            ecg_xyz = []
            for i in ecg_data:
                ecg_lines = i.split('\n')
                ecg_xyz_temp = ["    ".join(i.split()[2:]) for i in ecg_lines]
                ecg_xyz_str = '\n'.join(ecg_xyz_temp)
                ecg_xyz.append(np.loadtxt(StringIO(ecg_xyz_str)).reshape(-1,1))
                
            self.energy_cartesian_grads = np.hstack(ecg_xyz)
            
            self.num_ecg_states = self.energy_cartesian_grads.shape[1]
    
        except Exception:
            
            tprint('!!! Cartesian gradient matrix could not load ')
            traceback.print_exc()

class qchem_LVC_analysis(LVC):
    
    def __init__(self,
                 freq_dir=None,
                 es_dir=None,
                 grad_dir=None,
                 nac_dir=None,
                 auto_save = True,
                 print_level = 1):
        
        super().__init__()
        
        tprint('--> Initialized PyPC interface for QChem')
        
        # Setting the package name and print level
        
        self.package_name = 'QChem'
        
        self.print_level = print_level

        self.__freq_dir__ = freq_dir    
        if not self.__freq_dir__:
            self.__freq_dir__ = input('--> Enter the directory for QChem frequency job output file: \n')
        
        self.__es_dir__ = es_dir
        if not self.__es_dir__:
            self.__es_dir__ = input('--> Enter the directory for QChem frequency job output file: \n')
            
        self.__grad_dir__ = grad_dir
        
        self.__nac_dir__ = nac_dir
       
        self.__etl_es_out__()
        self.__etl_freq_out__()
        # self.__etl_grad_out__()
        # self.__etl_nac_out__()

        # self.analyse_hess()
        
        # if type(self.energy_cartesian_grads) != None:
        #     self.calc_kappa()
            
        # if type(self.non_adiabatic_couplings) != None:
        #     self.calc_lambda()

        self.analyse_hess()

        if self.__grad_dir__:
            self.__etl_grad_out__()

        if self.__nac_dir__:
            self.__etl_nac_out__()

            
        self.gen_df()

        if auto_save: save_PyPC(self)

        tprint('--> PyPC loaded QChem data successfully')


    def __etl_es_out__(self):

        try:

            es_out = [os.path.join(self.__es_dir__,i) for i in os.listdir(self.__es_dir__) if i.endswith('.out')]
            
            with open(es_out[0], 'r') as f:
                out = f.read()

        except Exception:
            traceback.print_exc()   

        try:             
            regex_geom = r'\s-{64}\s(?:\s{0,4}\d+\s+[A-Z][a-z]?\s+-?\d+\.\d+\s+-?\d+\.\d+\s+-?\d+\.\d+\s)+'
            matches_geom = re.findall(regex_geom, out)
            matches_geom = matches_geom[0].split('\n')[1:-1]
            xyz = ['    '.join(i.split()[1:]) for i in matches_geom]
            
            self.num_atoms = len(xyz)
            self.dof = 3 * self.num_atoms
            
            with open('structure.xyz', 'w') as f:
                f.write(f'{self.num_atoms}\n\n')
                for i in xyz:
                    f.write(f'{i}\n')
            
            self.ase_obj = read('structure.xyz')
            
            os.remove('structure.xyz')
            
            self.atomic_syms = self.ase_obj.get_chemical_symbols()
            self.cartesian_coords = self.ase_obj.get_positions()
            self.atomic_masses = self.ase_obj.get_masses()
            
            df_data = {'Index' : range(1,self.num_atoms +1),
                    'Symbol' : self.atomic_syms,
                    'X': [i[0] for i in self.cartesian_coords],
                    'Y': [i[1] for i in self.cartesian_coords],
                    'Z': [i[2] for i in self.cartesian_coords],
                    'Mass' : self.atomic_masses}
            
            self.df_basic = pd.DataFrame(df_data)
            self.df_basic.set_index('Index',inplace=True)
                        
            self.mass_weighting_vec = np.array([1/(np.sqrt(m)) for m in self.atomic_masses for _ in range(3)]).astype(float).reshape(-1,1)
            self.mass_weighting_vec_ = np.array([(np.sqrt(m)) for m in self.atomic_masses for _ in range(3)]).astype(float).reshape(-1,1)
            
            self.mass_weighting_mat = self.mass_weighting_vec @ self.mass_weighting_vec.T
            self.mass_weighting_mat_ = self.mass_weighting_vec_ @ self.mass_weighting_vec_.T
            

            self.linear_check()
            
            if self.is_linear:
                self.num_trivial_modes = int(5)
            else:
                self.num_trivial_modes = int(6)
            
            self.num_internal_coords = int(self.dof - self.num_trivial_modes)
            
            if self.print_level > 0:
                tprint('--> Basic information loaded successfully')
                
            
            if self.print_level > 1:
                
                tprint(f'Chemical formula: {self.ase_obj.get_chemical_formula()}')
                tprint(f'Number of Atoms: {self.num_atoms}')
                tprint(f'System information:\n{self.df_basic.iloc[:,1:]}')
                print('')

        except Exception:
            
            tprint("!!! Basic information did not load successfully")
            traceback.print_exc()

        try:

            regex_zpe = r'Total energy in the final basis set\s+\=\s+(?:-?\d+\.\d+)'
            matches_zpe = re.findall(regex_zpe, out)
            self.zpe = float(matches_zpe[0].split()[-1])
            
            if self.print_level > 0:  
                
                tprint("--> ZPE loaded successfully")

        except Exception:
            tprint("!!! ZPE did not load successfully")
            traceback.print_exc()

        try:
            regex_es1 = r"(?ms)TDDFT/TDA Excitation Energies.*TDDFT Excitation Energies"
            regex_es2 = r"(?ms)TDDFT/TDA Excitation Energies.*Orbital Energies \(a\.u\.\) and Symmetries"

            
            es_info = re.search(regex_es1, out)
            
            if es_info:
                es_info = es_info.group()
            else:
                es_info = re.search(regex_es2, out).group()
            
            regex_es_energy = r'Total energy for state\s?\s?\d+\:.*'
            matches_es_energy = re.findall(regex_es_energy, es_info)

            self.energy_es_states = np.array([float(i.split()[-2]) - self.zpe for i in matches_es_energy])
            self.idx_es_states = [int(i.split(':')[0].split('state')[-1].strip()) for i in matches_es_energy]
            self.num_es_states = len(self.idx_es_states)
            self.symmetry_es_states = ['A' for i in range(self.num_es_states)]
            
            if self.print_level > 0:  
                
                tprint("--> Excitated states energies loaded successfully")

        except Exception:
            
            tprint("!!! Excitated states energies did not load successfully")
            traceback.print_exc()

        try:

            regex_tdm = r'Trans. Mom.\:.*'
            matches_tdm = re.findall(regex_tdm, es_info)

            self.tdm_x = np.array([float(i.split()[2]) for i in matches_tdm])
            self.tdm_y = np.array([float(i.split()[4]) for i in matches_tdm])
            self.tdm_z = np.array([float(i.split()[6]) for i in matches_tdm])
            self.tdm_2 = np.array([i**2+j**2+k**2 for i,j,k in zip(self.tdm_x, self.tdm_y, self.tdm_z)])
            
            if self.print_level > 0:  
                
                tprint("--> Transition dipole moments loaded successfully")
                
        except Exception:
            
            tprint("!!! Transition dipole moments did not load successfully")
            traceback.print_exc()

        try:

            regex_f_osc = r'Strength\s+\:.*'
            matches_f_osc = re.findall(regex_f_osc, es_info)

            self.f_osc = np.array([float(i.split()[-1]) for i in matches_f_osc])
            
            if self.print_level > 0:  
                
                tprint("--> Oscilator strenghts loaded successfully")
            
        except Exception:
            
            tprint("!!! Oscilator strenghts did notload successfully")
            traceback.print_exc()


    def __etl_freq_out__(self):

        try:
        
            freq_out = [os.path.join(self.__freq_dir__,i) for i in os.listdir(self.__freq_dir__) if i.endswith('.out')]
            
            with open(freq_out[0], 'r') as f:
                out = f.read()

        except Exception:
            traceback.print_exc()

        try:

            regex_mwhess = r'(?ms)Mass-Weighted Hessian Matrix:.*Translations and Rotations Projected Out of Hessian'
            matches_mwhess = re.search(regex_mwhess, out).group()
            matches_mwhess = matches_mwhess.split('\n\n')[1:-1]
            matches_mwhess = [np.loadtxt(StringIO(i)) for i in matches_mwhess]

            self.mw_hessian = np.hstack(matches_mwhess)
            self.hessian_mat = self.mw_hessian * self.mass_weighting_mat_
            
            if self.print_level > 0:  
                
                tprint("--> Hessian matrix loaded successfully")
        
        except Exception:
            
            tprint("--> Hessian matrix did not load successfully")
            traceback.print_exc()
        
        
        try:

            regex_freqs = r'Frequency\:\s+(?:-?\d+\.\d+\s+-?\-?\d+\.\d+\s+-?\d+\.\d+)'
            matches_freqs = re.findall(regex_freqs, out)
            matches_freqs = [i.split()[1:] for i in matches_freqs]
            self.freqs_vec = [0 for _ in range(self.num_trivial_modes)] + [float(item) for sublist in matches_freqs for item in sublist]
            self.freqs_vec = np.array(self.freqs_vec).reshape(-1,1)     
            self.symmetry_vib_states = ['A' for i in self.freqs_vec]
            self.idx_vib_states = [i+1 for i in range(len(self.freqs_vec))]
            
            if self.print_level > 0:  
                
                tprint("--> Vibrational frequencies loaded successfully")
        
        except Exception:
            
            tprint("!!! Vibrational frequencies did not load successfully")
            traceback.print_exc()
            
        try:
        
            regex_nmodes = r'(?:\s[A-Z][a-z]?\s+-?\d+\.\d+\s+-?\d+\.\d+\s+-?\d+\.\d+\s+-?\d+\.\d+\s+-?\d+\.\d+\s+-?\d+\.\d+\s+-?\d+\.\d+\s+-?\d+\.\d+\s+-?\d+\.\d+\s{1})+'
            matches_nmodes = re.findall(regex_nmodes, out)
            nmodes_list = [np.zeros([self.dof, 1]) for _ in range(self.num_trivial_modes)]
                    
            for i in matches_nmodes:
                
                nmode_temp1 = np.vstack([j.split()[1:4] for j in i.split('\n')[:-1]]).astype(float).reshape(-1,1)
                nmode_temp2 = np.vstack([j.split()[4:7] for j in i.split('\n')[:-1]]).astype(float).reshape(-1,1)
                nmode_temp3 = np.vstack([j.split()[7:10] for j in i.split('\n')[:-1]]).astype(float).reshape(-1,1)
                
                nmodes_list.extend([nmode_temp1, nmode_temp2, nmode_temp3])
                
            self.normal_modes_mat = np.hstack(nmodes_list)
            if self.print_level > 0:  
                
                tprint("--> Normal modes matrix loaded successfully")
        
        except Exception:
            
            tprint("!!! Normal modes matrix did not load successfully")
            traceback.print_exc()    


    def __etl_grad_out__(self):
        
        try:
            
            grad_files = [os.path.join(self.__grad_dir__,i) for i in os.listdir(self.__grad_dir__) if i.endswith('.out')]
            grad_files = sorted(grad_files)

            self.idx_ecg_states = []
            self.energy_cartesian_grads = []
    
            for file in grad_files:

                with open(file, 'r') as f:
                    out = f.read()
                
                regex = r'(?ms)(CIS)?(RPA)?\s+\d+\s+State Energy.*Gradient time'
    
                matches = re.search(regex, out).group()
    
                regex_idx_grad = r'(\d+)\s+State'
                idx = re.findall(regex_idx_grad, matches)[0]
                self.idx_ecg_states.append(int(idx))
    
                regex_grad = r'\s+\d+\s+\d+\s+\d+\s+\d+\s+\d+\s+\d+\s(\s+\d+\s+.*)+'
                egrad_lines = re.search(regex_grad, matches).group().split('\n')[1:]
    
                sec_num = int(len(egrad_lines)/4)
    
                egrad_x = []
                egrad_y = []
                egrad_z = []
    
                for i in range(sec_num):
                    egrad_x.extend([float(i) for i in egrad_lines[1+(i*4)].split()[1:]])
                    egrad_y.extend([float(i) for i in egrad_lines[2+(i*4)].split()[1:]])
                    egrad_z.extend([float(i) for i in egrad_lines[3+(i*4)].split()[1:]])
    
                egrad_x = np.array(egrad_x).reshape(-1,1)
                egrad_y = np.array(egrad_y).reshape(-1,1)
                egrad_z = np.array(egrad_z).reshape(-1,1)
    
                self.energy_cartesian_grads.append(np.hstack([egrad_x, egrad_y, egrad_z]).reshape([-1,1]))
                
            self.energy_cartesian_grads  = np.hstack(self.energy_cartesian_grads)
                    
            self.num_ecg_states = self.energy_cartesian_grads.shape[1]
            
            if self.print_level > 0:  
                
                tprint("--> Excited states gradients loaded successfully")
        
        except Exception:
            
            tprint("!!! Excited states gradients did not load successfully")
            traceback.print_exc()    

        
    def __etl_nac_out__(self):
        
        try:
            
            nac_out = [os.path.join(self.__nac_dir__,i) for i in os.listdir(self.__nac_dir__) if i.endswith('.out')]
            nac_out = sorted(nac_out)
    
            with open(nac_out[0], 'r') as f:
                nac_out = f.read()
                
            regex_nac_states = r'-+\s+(?:between states \d+\s+and\s+\d+)'
            regex_nac = r'R?P?A?C?I?S? Force Matrix Element\s\s+Atom\s+X\s+Y\s+Z\s+-+\s(?:\s{0,3}\d+\s+-?\d+\.\d+\s+-?\d+\.\d+\s+-?\d+\.\d+\s)+'
            
            matches_nac_states = re.findall(regex_nac_states, nac_out)
            matches_nac = re.findall(regex_nac, nac_out)
            
            nac_states = []
            nac_cols = []
            
            for m in matches_nac_states:
                nac_states.append([m.split('\n')[-1].split()[j] for j in [2,4]])
            
            for m in matches_nac:    
                nac_txt = m.split('\n')[3:-1]
                
                nac = '\n'.join(['    '.join(i.split()[1:]) for i in nac_txt])
                
                nac_cols.append(np.loadtxt(StringIO(nac)).astype(float).reshape(-1,1))
            
            self.idx_nac_states = ['&'.join(i) for i in nac_states]
            self.num_nac_states = len(nac_states)
            self.non_adiabatic_couplings = np.hstack(nac_cols)
            
            if self.print_level > 0:  
                
                tprint("--> Non adiabatic couplings loaded successfully")
        
        except Exception:
            tprint("!!! Non adiabatic couplings did not load successfully")
            traceback.print_exc() 

# %%
