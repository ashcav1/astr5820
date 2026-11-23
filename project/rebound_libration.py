import numpy as np
import rebound

from astrotools.trojans import diagnostics as dg
from astrotools.trojans import plotting

A_PLANET_AU = 5.2

# Settings for this run
POINT = "L4"
MU = 9.54e-4
EPSILON = 1e-3


#sets up the rebound params
def build(name, mu, epsilon):
    sim = rebound.Simulation()
    sim.units = ("yr", "AU", "Msun")
    a = A_PLANET_AU
    n = np.sqrt(sim.G * 1.0 / a**3)
    sim.add(m=1.0 - mu, x=-mu * a, vy=-mu * a * n)
    sim.add(m=mu, x=(1.0 - mu) * a, vy=(1.0 - mu) * a * n)
    side = {"L4": 1.0, "L5": -1.0}[name]
    point = np.array([a * (0.5 - mu), side * np.sqrt(3.0) / 2.0 * a])
    position = point * (1.0 + epsilon)
    sim.add(x=position[0], y=position[1], vx=-n * position[1], vy=n * position[0])
    sim.N_active = 2
    sim.integrator = "ias15"
    return sim


def angle_from_star(sim):
    star, planet, particle = sim.particles[0], sim.particles[1], sim.particles[2]
    planet_angle = np.arctan2(planet.y - star.y, planet.x - star.x)
    particle_angle = np.arctan2(particle.y - star.y, particle.x - star.x)
    return float(dg.wrap_degrees(np.degrees(particle_angle - planet_angle)))


def main(name=POINT, mu=MU, epsilon=EPSILON, n_orbits=300, n_samples=6000):
    sim = build(name, mu, epsilon)
    period = 2.0 * np.pi / np.sqrt(sim.G / A_PLANET_AU**3)
    times = np.linspace(0.0, n_orbits * period, n_samples)
    phi = np.empty(n_samples)
    for k, t in enumerate(times):
        sim.integrate(t)
        phi[k] = angle_from_star(sim)
    measured = dg.libration_period(times, phi)
    predicted = period / np.sqrt(27.0 * mu / 4.0)
    print(f"{name}, mu = {mu}, epsilon = {epsilon}: measured period {measured:.2f} yr, prediction {predicted:.2f} yr")
    print(f"phi runs from {phi.min():.2f} to {phi.max():.2f} degrees, amplitude {dg.libration_amplitude(phi):.1f}")
    plotting.plot_time_series(
        times, phi, "Time (yr)", "Angle from planet (deg)",
        f"Particle near {name}, $\\mu$ = {mu}, $\\epsilon$ = {epsilon}",
        f"figures/rebound_{name}_mu{mu}_eps{epsilon}.png",
    )
    plotting.show()


if __name__ == "__main__":
    main()