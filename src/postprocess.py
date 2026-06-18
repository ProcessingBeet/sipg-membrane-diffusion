import numpy as np


''' 
For integrating with respect to diffrent norms, etc.

Naming: [action]_[obj]_[subtype_obj]_[var]

actions:
    norm - calculate norm,
obj:
    fun - function,

subtypes:
    L2 - L2 norm,
    Lmax - Lmax norm

variations:

Parameters order:

1. domain & domain-dependend obj 2. model parameters 3. discretization parameters 4. numerical parameters 5. implementation parameters

'''

def norm_fun_Lmax(uh):
    return max(abs(uh.x.array))