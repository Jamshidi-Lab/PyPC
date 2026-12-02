#%% Libraries
import numpy as np
from . import unitconvertor

#%% Constants
hbar_ev = 6.5821220E-16
c = 299792458
avogadro = 6.0221413e+23
vib_constant = np.sqrt((avogadro*unitconvertor.au2joule*1000)
                        /(unitconvertor.bohr2m*unitconvertor.bohr2m))/(2*np.pi*c*100)
