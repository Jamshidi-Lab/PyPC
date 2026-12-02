#%% Libraries

import numpy as np
from PyPC.utils import tprint, unitconvertor

import warnings
warnings.filterwarnings("ignore")


class Operator():

    def __init__(self,
                 PyPC_obj,
                 path:str='' ,
                 title:str='',
                 idx_es_kappa:str=None,
                 idx_vs_kappa:str=None,
                 idx_es_lambda:str=None,
                 idx_vs_lambda:str=None,
                 thr_kappa:float=None,
                 thr_lambda:float=None,
                 unit_freq:str='eV',
                 unit_energy:str='eV',
                 unit_tdm:str='au',
                 unit_kappa:str='eV',
                 unit_lambda:str='eV',
                 tdm_dir:str='Y'):
        
        self.obj = PyPC_obj
        self.path = path
        self.title = title
        self.idx_es_kappa  = idx_es_kappa 
        self.idx_vs_kappa  = idx_vs_kappa 
        self.idx_es_lambda = idx_es_lambda
        self.idx_vs_lambda = idx_vs_lambda

        self.unit_freq = unit_freq
        self.unit_energy = unit_energy
        self.unit_tdm = unit_tdm
        self.unit_kappa = unit_kappa
        self.unit_lambda = unit_lambda
        self.thr_kappa = thr_kappa
        self.thr_lambda = thr_lambda

        self.proc_idx_vs()
        self.proc_idx_kappa(idx_es=idx_es_kappa, idx_vs=idx_vs_kappa)
        if self.obj.lambda_dict: self.proc_idx_lambda(idx_es=idx_es_lambda, idx_vs=idx_vs_lambda)
        self.proc_idx_es(tdm_dir=tdm_dir)
        self.proc_data()
        if thr_kappa: self.proc_thr_kappa()
        if thr_lambda: self.proc_thr_lambda()
        self.proc_modes_states()
        self.gen_operator()
        tprint('--> PyPC successfully created the operator file.')

    def proc_idx_vs(self):

        if self.idx_vs_kappa and self.idx_vs_lambda:

            idx_vs_kappa = np.array([int(i) for i in np.array(self.idx_vs_kappa.strip().split())])
            idx_vs_lambda = np.array([int(i) for i in np.array(self.idx_vs_lambda.strip().split())])
            self.idx_vs = sorted(list(set(list(np.concatenate([idx_vs_kappa, idx_vs_lambda])))))

        elif self.idx_vs_kappa:
            
            idx_vs_kappa = np.array([int(i) for i in np.array(self.idx_vs_kappa.strip().split())])
            self.idx_vs = idx_vs_kappa

        elif self.idx_vs_lambda:

            idx_vs_lambda = np.array([int(i) for i in np.array(self.idx_vs_lambda.strip().split())])
            self.idx_vs = idx_vs_lambda

        else:
            self.idx_vs = self.obj.df_vibrational.iloc[self.obj.num_trivial_modes:].index.values
            
    def proc_idx_kappa(self,
                       idx_es:str=None,
                       idx_vs:str=None):
        
        if idx_vs: self.idx_vs_kappa = np.array([int(i) for i in np.array(idx_vs.strip().split())])
        else: self.idx_vs_kappa = np.array(list(set([(key[1]) for key in self.obj.kappa_dict.keys()])))[self.obj.num_trivial_modes:]

        if idx_es: self.idx_es_kappa = np.array([int(i) for i in np.array(idx_es.strip().split())])
        else: self.idx_es_kappa = np.array(list(set([(key[0]) for key in self.obj.kappa_dict.keys()])))

        self.idx_es_vs_kappa = []
        for es in self.idx_es_kappa:
            for vs in self.idx_vs_kappa:
                self.idx_es_vs_kappa.append((es,vs))
        self.idx_es_vs_kappa = np.array(self.idx_es_vs_kappa)

    def _canonical_lambda_pair(self, es1, es2):
        return tuple(sorted((es1, es2)))

    def _get_lambda_value(self, es1, es2, vs):
        key = (es1, es2, vs)
        if key in self.obj.lambda_dict:
            return self.obj.lambda_dict[key]
        swapped_key = (es2, es1, vs)
        if swapped_key in self.obj.lambda_dict:
            return self.obj.lambda_dict[swapped_key]
        raise KeyError(f"Lambda coupling not found for states '{es1}&{es2}' (mode {vs}).")

    def proc_idx_lambda(self,
                        idx_es:str=None,
                        idx_vs:str=None):
        
        if idx_vs: self.idx_vs_lambda = np.array([int(i) for i in np.array(idx_vs.strip().split())])
        else: self.idx_vs_lambda = np.array(list(set([(key[2]) for key in self.obj.lambda_dict.keys()])))[self.obj.num_trivial_modes:]

        if idx_es:
            normalized_pairs = []
            seen_pairs = set()
            for sublist in idx_es.strip().split():
                es1, es2 = [int(i) for i in sublist.split('&')]
                normalized = self._canonical_lambda_pair(es1, es2)
                if normalized not in seen_pairs:
                    normalized_pairs.append(normalized)
                    seen_pairs.add(normalized)
            self.idx_es_lambda = np.array(normalized_pairs)
        else:
            unique_pairs = {self._canonical_lambda_pair(key[0], key[1]) for key in self.obj.lambda_dict.keys()}
            self.idx_es_lambda = np.array(sorted(unique_pairs))

        self.idx_es1_es2_vs_lambda = []
        for es_pair in self.idx_es_lambda:
            for vs in self.idx_vs_lambda:
                self.idx_es1_es2_vs_lambda.append((es_pair[0],es_pair[1],vs))
        self.idx_es1_es2_vs_lambda = np.array(self.idx_es1_es2_vs_lambda)
        
    def proc_idx_es(self,
                    tdm_dir):

        try:

            self.idx_es_energy = np.concatenate([self.idx_es_kappa ,np.array(list(set(self.idx_es_lambda.flatten())))])
            self.idx_es_energy = list(sorted(set(self.idx_es_energy)))
            self.idx_es_energy = np.array([0]+self.idx_es_energy) if 0 not in self.idx_es_energy else self.idx_es_energy

            self.idx_es_tdm = np.concatenate([self.idx_es_kappa ,np.array(list(set(self.idx_es_lambda.flatten())))])
            self.idx_es_tdm = np.array(list(sorted(x for x in set(self.idx_es_tdm) if x != 0)))

        except:
            self.idx_es_energy = np.concatenate([np.array([0]), self.idx_es_kappa]) if 0 not in self.idx_es_kappa else self.idx_es_kappa

            self.idx_es_tdm = self.idx_es_kappa
        
        tdm_dir_dict = {'X':'tdm_x', 'Y':'tdm_y', 'Z':'tdm_z',}
        self.tdm_dir = tdm_dir_dict[tdm_dir.upper()]

    def proc_data(self):

        self.freq_vs = self.obj.df_vibrational['omega'].loc[self.idx_vs].values
        if self.unit_freq.lower() == 'au':
            self.freq_vs = self.freq_vs * unitconvertor.cmInv2au
        if self.unit_freq.lower() == 'ev':
            self.freq_vs = self.freq_vs * unitconvertor.cmInv2au * unitconvertor.au2ev

        self.energy_es = self.obj.df_electronic['energy'].loc[self.idx_es_energy[1:]].values
        self.energy_es = np.concatenate([np.array([0.0]),self.energy_es])
        if self.unit_energy.lower() == 'ev':
            self.energy_es = self.energy_es * unitconvertor.au2ev
    
        self.tdm_es = self.obj.df_electronic[self.tdm_dir].loc[self.idx_es_tdm]
        if self.unit_tdm.lower() == 'ev':
            self.tdm_es = self.tdm_es * unitconvertor.au2ev

        self.kappa_es_vs = np.array([self.obj.kappa_dict[(i[0], i[1])] for i in self.idx_es_vs_kappa])
        if self.unit_kappa.lower() == 'ev':
           self.kappa_es_vs = self.kappa_es_vs * unitconvertor.au2ev 

        self.kappa_data = {
            'idx_es_vs': self.idx_es_vs_kappa.copy(),
            'value': self.kappa_es_vs.copy()
        }

        try:
            self.lambda_es_vs = np.array([self._get_lambda_value(i[0], i[1], i[2]) for i in self.idx_es1_es2_vs_lambda])
            if self.unit_lambda.lower() == 'ev':
                self.lambda_es_vs = self.lambda_es_vs * unitconvertor.au2ev

            self.lambda_data = {
                'idx_es1_es2_vs': self.idx_es1_es2_vs_lambda.copy(),
                'value': self.lambda_es_vs.copy()
            }
            
        except:
            pass

    def proc_thr_kappa(self):

        idx_to_keep = np.array([i for i, value in enumerate(self.kappa_data['value']) if abs(value) >= self.thr_kappa], dtype=int)
        if idx_to_keep.size == 0:
            raise ValueError("No kappa couplings remain after applying the threshold.")

        self.idx_es_vs_kappa = self.kappa_data['idx_es_vs'][idx_to_keep]
        self.kappa_es_vs = self.kappa_data['value'][idx_to_keep]

        self.idx_es_kappa = np.unique(self.idx_es_vs_kappa[:, 0])
        self.idx_vs_kappa = np.unique(self.idx_es_vs_kappa[:, 1])

        self.kappa_data = {
            'idx_es_vs': self.idx_es_vs_kappa,
            'value': self.kappa_es_vs
        }


    def proc_thr_lambda(self):

        idx_to_keep = np.array([i for i, value in enumerate(self.lambda_data['value']) if abs(value) >= self.thr_lambda], dtype=int)
        if idx_to_keep.size == 0:
            raise ValueError("No lambda couplings remain after applying the threshold.")

        self.idx_es1_es2_vs_lambda = self.lambda_data['idx_es1_es2_vs'][idx_to_keep]
        self.lambda_es_vs = self.lambda_data['value'][idx_to_keep]

        self.idx_es_lambda = np.unique(self.idx_es1_es2_vs_lambda[:, :2], axis=0)
        self.idx_vs_lambda = np.unique(self.idx_es1_es2_vs_lambda[:, 2])

        self.lambda_data = {
            'idx_es1_es2_vs': self.idx_es1_es2_vs_lambda,
            'value': self.lambda_es_vs
        }

    def proc_modes_states(self):

        vib_mode_dict = {int(i):int(s) for i,s in zip(self.idx_vs, np.arange(1, len(self.idx_vs)+1))}

        self.num_modes = len(self.idx_vs) + 1
        self.idx_modes = np.arange(1,self.num_modes+1)
        self.modes = [f"v{i}" for i in self.idx_modes[:-1]] + ['el']

        self.idx_modes_kappa = [vib_mode_dict[i] for i in self.idx_vs_kappa] 
        self.idx_modes_kappa = [int(mode) for _ in range(len(self.idx_es_kappa)) for mode in self.idx_modes_kappa]

        try: 
            self.idx_modes_lambda = [vib_mode_dict[i] for i in self.idx_vs_lambda]
            self.idx_modes_lambda = [int(mode) for _ in range(len(self.idx_es_lambda)) for mode in self.idx_modes_lambda]
        except: 
            pass

        state_dict = {int(i):int(s) for i,s in zip(self.idx_es_energy, np.arange(1, len(self.idx_es_energy)+1))}

        self.pair_state_energy = [f"S{state_dict[i]}&{state_dict[i]}" for i in self.idx_es_energy]
        self.pair_state_tdm = [f"S1&{state_dict[i]}" for i in self.idx_es_tdm]
        self.pair_state_kappa = [f"S{state_dict[i]}&{state_dict[i]}" for i in self.idx_es_kappa for _ in range(len(self.idx_vs_kappa))]
        try: self.pair_state_lambda = [f"S{state_dict[i[0]]}&{state_dict[i[1]]}" for i in self.idx_es_lambda for _ in range(len(self.idx_vs_lambda))]
        except: pass

    def gen_operator(self):
        
        path = self.path + f'PyPC_{self.obj.ase_obj.get_chemical_formula()}_LVC_opr_{self.obj.package_name}.op'
        title = f'{self.obj.ase_obj.get_chemical_formula()} - PyPC Operator File From {self.obj.package_name} Calculations'+ self.title

        max_len = 10
        num_digit = 6

        ##################################################################################################################
        
        wellcome = f"""
OP_DEFINE-SECTION
  TITLE
    {title}
  END-TITLE
END-OP_DEFINE-SECTION

"""
        ##################################################################################################################

        start_param_sec = f"PARAMETER-SECTION\n\n"     

        omega_param =f"###  Frequencies (in {self.unit_freq})  ###\n\n"
        omega_str = '\n'.join([f"omega_{i:<{max_len}} = {f:>{max_len}.{num_digit}f}, {self.unit_freq.lower()}" for i, f in zip(self.idx_vs, self.freq_vs)])
        omega_param = omega_param + omega_str + '\n\n'

        energy_param = f"###  Energies (in {self.unit_energy})  ###\n\n"
        energy_str = '\n'.join([f"E{i:<{max_len}} = {e:>{max_len}.{num_digit}f}, {self.unit_energy.lower()}" for i, e in zip(self.idx_es_energy, self.energy_es)])
        energy_param = energy_param + energy_str + '\n\n'

        tdm_param =f"###  Transition dipole moment in {self.tdm_dir.split('_')[-1].upper()}-direction  ###\n\n"
        tdm_str = '\n'.join([f"mu_{i:<{max_len}} = {mu:>{max_len}.{num_digit}f}" for i, mu in zip(self.idx_es_tdm, self.tdm_es)])
        tdm_param = tdm_param + tdm_str + '\n\n'

        kappa_param = f"###  On-diagonal linear coupling constants (kappa) (in {self.unit_kappa})  ###\n\n"
        kappa_str = '\n'.join([f"K{i[0]}_{i[1]:<{max_len}} = {k:>{max_len}.{num_digit}f}, {self.unit_kappa.lower()}" for i, k in zip(self.idx_es_vs_kappa, self.kappa_es_vs)])
        kappa_param = kappa_param + kappa_str + '\n\n'

        try:
            lambda_param = f"###  Off-diagonal quadratic coupling constants (lambda) (in {self.unit_lambda})   ###\n\n"
            lambda_str = '\n'.join([f"L{i[0]}_{i[1]}_{i[2]:<{max_len}} = {l:>{max_len}.{num_digit}f}, {self.unit_kappa.lower()}" for i, l in zip(self.idx_es1_es2_vs_lambda, self.lambda_es_vs)])
            lambda_param = lambda_param + lambda_str + '\n\n'
        except: 
            pass

        end_param_sec = "END-PARAMETER-SECTION\n\n"

        try: param_sec = start_param_sec + omega_param + energy_param + tdm_param + kappa_param + lambda_param + end_param_sec
        except: param_sec = start_param_sec + omega_param + energy_param + tdm_param + kappa_param + end_param_sec

        ##################################################################################################################

        start_hamiltonian_sec = f"HAMILTONIAN-SECTION\n\n"

        num_cols = 10
        num_rows = self.num_modes // num_cols
        remainder = self.num_modes % num_cols
        
        modes_start = "---------------------------------------------------------------------------\n"
        
        modes_table = []
        for i in range(num_rows):
            modes_row = self.modes[i*num_cols:(i+1)*num_cols]
            modes_row_str = 'modes | ' + ' | '.join(modes_row)
            modes_table.append(modes_row_str)

        if remainder > 0:
            modes_row = self.modes[num_rows*num_cols:]
            modes_row_str ='modes | ' + ' | '.join(modes_row)
            modes_table.append(modes_row_str)

        modes_table = '\n'.join(modes_table)

        modes_end = "\n---------------------------------------------------------------------------\n\n"

        modes_sub_sec = modes_start + modes_table + modes_end

        kinetic_start = "## Kinetic Energy ##\n\n"
        kinetic_str = '\n'.join([f"omega_{i:<{max_len}} |{j:<{max_len}} KE" for i,j in zip(self.idx_vs,self.idx_modes[:-1])])
        kinetic = kinetic_start + kinetic_str + '\n\n'

        harmonic_start = "## Potential for Harmonic oscillator ##\n\n"
        harmonic_str = '\n'.join([f"0.5*omega_{i:<{max_len}} |{j:<{max_len}} q^2" for i,j in zip(self.idx_vs,self.idx_modes[:-1])])
        harmonic = harmonic_start + harmonic_str + '\n\n'

        electronic_start = "## Electronic States ##\n\n"
        electronic_str = '\n'.join([f"E{i:<{max_len}} |{self.idx_modes[-1]:<{max_len}} {s}" for i,s in zip(self.idx_es_energy, self.pair_state_energy)])
        electronic = electronic_start + electronic_str + '\n\n'

        kappa_start = "## Kappa ##\n\n"
        kappa_str = '\n'.join([f"K{i[0]}_{i[1]:<{max_len}} |{j:<{max_len}} {'q':<{max_len}} |{self.idx_modes[-1]:<{max_len}} {s}" for i,j,s in zip(self.idx_es_vs_kappa,self.idx_modes_kappa,self.pair_state_kappa)])
        kappa = kappa_start + kappa_str + '\n\n'

        try:
            lambda_start = "## Lambda ##\n\n"
            lambda_str = '\n'.join([f"L{i[0]}_{i[1]}_{i[2]:<{max_len}} |{j:<{max_len}} {'q':<{max_len}} |{self.idx_modes[-1]:<{max_len}} {s}" for i,j,s in zip(self.idx_es1_es2_vs_lambda,self.idx_modes_lambda,self.pair_state_lambda)])
            lambda_ = lambda_start + lambda_str + '\n\n'
        except:
            pass

        end_hamiltonian_sec = f"END-HAMILTONIAN-SECTION\n\n"

        try: hamiltonian = start_hamiltonian_sec + modes_sub_sec + kinetic + harmonic + electronic + kappa + lambda_ + end_hamiltonian_sec
        except: hamiltonian = start_hamiltonian_sec + modes_sub_sec + kinetic + harmonic + electronic + kappa + end_hamiltonian_sec

        ##################################################################################################################

        start_hamiltonian_sec2 = """
HAMILTONIAN-SECTION_muP
nodiag

-----------------------------------------------------
 modes  | el
-----------------------------------------------------
"""
        mu_str = '\n'.join([f"mu_{i:<{max_len}} |{self.idx_modes[0]:<{max_len}} {s}" for i,s in zip(self.idx_es_tdm, self.pair_state_tdm)])+'\n\n'

        end_hamiltonian_sec2 = "END-HAMILTONIAN-SECTION\n\n"

        hamiltonian2 = start_hamiltonian_sec2 + mu_str + end_hamiltonian_sec2

        operator = wellcome + param_sec + hamiltonian + hamiltonian2 + "END-OPERATOR\n\n"

        with open(path, 'w') as f:
            f.write(operator)


# Backwards compatibility for legacy class name
operator = Operator
