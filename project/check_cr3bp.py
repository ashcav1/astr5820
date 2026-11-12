import numpy as np

from astrotools.nbody.cr3bp import CR3BP
from astrotools.nbody.integrators import integrate, rk4_step

system = CR3BP(9.54e-4)
start = np.array([0.52, 0.86, 0.0, 0.0, 0.0, 0.0])

t, x = integrate(rk4_step, system.derivs, start, (0.0, 20.0 * np.pi), 0.01, store_every=10)


jacobi = system.jacobi(x)

drift = np.abs((jacobi - jacobi[0]) / jacobi[0])
print(np.max(drift))
