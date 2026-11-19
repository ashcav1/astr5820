import time

import numpy as np
from scipy.integrate import solve_ivp

from astrotools.nbody.cr3bp import CR3BP
from astrotools.nbody.integrators import euler_step, integrate, rk4_step
from astrotools.trojans import plotting

system = CR3BP(9.54e-4)

# label, angle ahead of the planet in degrees, radial offset (fraction of Sun-J distance), number of J orbits to prop for
ORBIT_CASES = [
    ("orbit 1", 80.0, 0.005, 20),
    ("orbit 2", 60.0, 0.04, 50),
    ("orbit 3", 180.0, 0.01, 100),
]


def start_state(angle_deg, delta): # circ orbit at radius + delta, angle(deg) ahead of planet
    radius = 1.0 + delta
    angle = np.radians(angle_deg)
    x = radius * np.cos(angle) - system.mu
    y = radius * np.sin(angle)
    speed = radius**-0.5 - radius
    return np.array([x, y, 0.0, -speed * np.sin(angle), speed * np.cos(angle), 0.0])


def long_orbit(state, n_orbits): 
    span = (0.0, 2.0 * np.pi * n_orbits)
    return solve_ivp(system.derivs, span, state, method="DOP853", rtol=1e-11, atol=1e-12, max_step=0.2).y


def compare_integrators(): #CJ drift
    start = start_state(60.0, 0.04)
    c0 = system.jacobi(start)
    span = (0.0, 20.0 * np.pi)
    print(f"{'Method':<8} {'Step':>8} {'Max |dC/C|':>12} {'Seconds':>9}")
    for name, stepper, dt in [("Euler", euler_step, 1e-3), ("RK4", rk4_step, 1e-3), ("RK4", rk4_step, 1e-2)]:
        begin = time.perf_counter()
        _, states = integrate(stepper, system.derivs, start, span, dt, store_every=10)
        seconds = time.perf_counter() - begin
        drift = np.abs((system.jacobi(states) - c0) / c0).max()
        print(f"{name:<8} {dt:>8.0e} {drift:>12.2e} {seconds:>9.2f}")
    begin = time.perf_counter()
    answer = solve_ivp(system.derivs, span, start, method="DOP853", rtol=1e-12, atol=1e-12)
    seconds = time.perf_counter() - begin
    drift = np.abs((system.jacobi(answer.y.T) - c0) / c0).max()
    print(f"{'DOP853':<8} {'auto':>8} {drift:>12.2e} {seconds:>9.2f}")


def main():
    paths = []
    for label, angle, delta, n_orbits in ORBIT_CASES:
        path = long_orbit(start_state(angle, delta), n_orbits)
        paths.append((label, path[0], path[1]))
    plotting.plot_rotating_orbits(paths, system.mu, system.lagrange_points(), "figures/tadpole_horseshoe.png")
    compare_integrators()
    plotting.show()


if __name__ == "__main__":
    main()