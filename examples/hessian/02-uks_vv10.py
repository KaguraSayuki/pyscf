#!/usr/bin/env python
'''Analytic UKS Hessian of the water radical cation with VV10.'''

from pyscf import dft, gto

mol = gto.M(atom='O 0 0 0; H 0 -.757 .587; H 0 .757 .587',
            basis='6-31g', charge=1, spin=1)

# Both wb97x-v and wb97m-v include VV10 in the SCF and orbital response.
mf = dft.UKS(mol, xc='wb97x-v')
mf.conv_tol = 1e-11
mf.kernel()
assert mf.converged

# As for RKS, full grid response is unavailable for the CPU Hessian.
# Check convergence of both mf.grids and mf.nlcgrids for frequencies.
h = mf.Hessian().kernel()
print(h.shape)  # (atom, atom, Cartesian component, Cartesian component)
