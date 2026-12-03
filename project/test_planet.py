import rebound, reboundx
import numpy as np
from astrotools.trojans import scenarios as sc

sim = sc.sun_jupiter(0.0, 0.0)
sim.move_to_com()
sim.add(**sc.passing_planet_state(sim, 9.54e-4, 13.0, 330.0))
sim.N_active = sim.N   # the planet has gravity too
sim.move_to_com()
sim.integrator = "ias15"
sun, jupiter, planet = sim.particles[0], sim.particles[1], sim.particles[2]
orbit = planet.orbit(primary=sun)
print(f"start: e = {orbit.e:.4f}, distance {orbit.d:.1f} AU")

best = (np.inf, 0.0, 0.0)
for t in np.arange(240.0, 265.0, 0.01):
    sim.integrate(t)
    r = np.hypot(planet.x - sun.x, planet.y - sun.y)
    if r < best[0]:
        angle = np.arctan2(planet.y - sun.y, planet.x - sun.x) - np.arctan2(jupiter.y - sun.y, jupiter.x - sun.x)
        best = (r, t, (np.degrees(angle) + 180) % 360 - 180)
print(f"perihelion {best[0]:.2f} AU at t = {best[1]:.1f} yr, {best[2]:.0f} deg from Jupiter")