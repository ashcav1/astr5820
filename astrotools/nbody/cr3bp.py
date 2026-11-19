import numpy as np
from scipy.optimize import brentq

class CR3BP:

    def __init__(self,mu):
        self.mu = float(mu)

    def distances(self,x,y,z):
        r1 = np.sqrt((x + self.mu) ** 2 + y**2 + z**2)
        r2 = np.sqrt((x - 1.0 + self.mu) ** 2 + y**2 + z**2)
        return r1, r2

    def derivs(self, t, state):
        x, y, z, vx, vy, vz = state
        mu = self.mu
        r1, r2 = self.distances(x, y, z)
        ax = 2.0 * vy + x - (1 - mu) * (x + mu) / r1**3 - mu * (x - 1 + mu) / r2**3
        ay = -2.0 * vx + y - (1 - mu) * y / r1**3 - mu * y / r2**3
        az = -(1 - mu) * z / r1**3 - mu * z / r2**3
        return np.array([vx, vy, vz, ax, ay, az])

    def jacobi(self, state): # works for 1 state or many states (in columnns) 
        state = np.atleast_2d(state)
        x, y, z = state[:, 0], state[:, 1], state[:, 2]
        v2 = state[:, 3] ** 2 + state[:, 4] ** 2 + state[:, 5] ** 2
        r1, r2 = self.distances(x, y, z)
        c = x**2 + y**2 + 2.0 * (1 - self.mu) / r1 + 2.0 * self.mu / r2 - v2
        return np.squeeze(c)

    def _collinear_force(self, x): # helper function for lagrange calc
        mu = self.mu
        return (
            x - (1 - mu) * (x + mu) / abs(x + mu) ** 3 - mu * (x - 1 + mu) / abs(x - 1 + mu) ** 3
        )

    def lagrange_points(self): #5 x 3 size
        mu = self.mu
        eps = 1e-9
        hill = (mu / 3.0) ** (1.0 / 3.0)

        #root finding
        x1 = brentq(self._collinear_force, 1 - mu - 3 * hill, 1 - mu - eps)
        x2 = brentq(self._collinear_force, 1 - mu + eps, 1 - mu + 3 * hill)
        x3 = brentq(self._collinear_force, -2.0, -mu - eps)
        h = np.sqrt(3.0) / 2.0
        return np.array(
            [
                [x1, 0.0, 0.0],
                [x2, 0.0, 0.0],
                [x3, 0.0, 0.0],
                [0.5 - mu, h, 0.0],
                [0.5 - mu, -h, 0.0],
            ]
        )

    
    def potential_hessian(self, x, y, z=0.0):
        mu = self.mu
        r1, r2 = self.distances(x, y, z)
        a = (1 - mu) / r1**3 + mu / r2**3
        b = 3.0 * (1 - mu) / r1**5
        c = 3.0 * mu / r2**5
        uxx = 1.0 - a + b * (x + mu) ** 2 + c * (x - 1 + mu) ** 2
        uyy = 1.0 - a + (b + c) * y**2
        uzz = -a + (b + c) * z**2
        uxy = (b * (x + mu) + c * (x - 1 + mu)) * y
        uxz = (b * (x + mu) + c * (x - 1 + mu)) * z
        uyz = (b + c) * y * z
        return uxx, uyy, uzz, uxy, uxz, uyz

    def linear_matrix(self, x, y, z=0.0): # matrix A
        uxx, uyy, uzz, uxy, uxz, uyz = self.potential_hessian(x, y, z)
        return np.array(
            [
                [0.0, 0.0, 0.0, 1.0, 0.0, 0.0],
                [0.0, 0.0, 0.0, 0.0, 1.0, 0.0],
                [0.0, 0.0, 0.0, 0.0, 0.0, 1.0],
                [uxx, uxy, uxz, 0.0, 2.0, 0.0],
                [uxy, uyy, uyz, -2.0, 0.0, 0.0],
                [uxz, uyz, uzz, 0.0, 0.0, 0.0],
            ]
        )

    def eigenvalues_at(self, index):
        x, y, z = self.lagrange_points()[index]
        return np.linalg.eigvals(self.linear_matrix(x, y, z))