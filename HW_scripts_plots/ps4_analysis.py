import numpy as np
import matplotlib.pyplot as plt
import rebound

from astrotools.nbody.integrators import rk4_step
from astrotools.nbody.drag import hill_drag_derivs, initial_state, encounter

# 1, check 1
y0 = initial_state(1.0, 0.1, 0.41)
dydt = hill_drag_derivs(0, y0, 0.1, 0.41)
r = np.sqrt(y0[0]**2 + y0[1]**2)

x_accel = abs(dydt[2])
y_accel = abs(dydt[3] + 1.5 * dydt[0])
a_grav = 3 / r**2

print("|x accel| =", x_accel)
print("|y accel + 1.5 vx| =", y_accel)
print("3/r^2 =", a_grav)

# 1, check 2
func = lambda t, y: hill_drag_derivs(t, y, 0.1, 0.41)

y0 = initial_state(1.0, 0.1, 0.41)
cap_1, t_1, ys_1 = encounter(rk4_step, func, y0, 0.05)
print("x0 = 1.0 captured:", cap_1)

y0 = initial_state(2.0, 0.1, 0.41)
cap_2, t_2, ys_2 = encounter(rk4_step, func, y0, 0.05)
print("x0 = 2.0 captured:", cap_2)

theta = np.linspace(0, 2 * np.pi, 100)

plt.figure()
plt.plot(ys_1[:, 1], ys_1[:, 0], color="C1")
plt.plot(ys_2[:, 1], ys_2[:, 0], color="C0")
plt.plot(np.cos(theta), np.sin(theta), "k")
plt.plot(0, 0, "ko")
plt.xlim(-6, 6)
plt.ylim(-3, 3)
plt.gca().set_aspect("equal")
plt.xlabel("y / r_H")
plt.ylabel("x / r_H")
plt.tight_layout()
plt.savefig("ps4_1_check2.png", dpi=200, bbox_inches="tight")
plt.show()

# 2a
st = 0.1
dv = 0.41
r_cap = 0.05
dx0 = 0.05
func = lambda t, y: hill_drag_derivs(t, y, st, dv)

captured = []
mdot = 0
for x0 in np.arange(-4, 6, dx0):
    y0 = initial_state(x0, st, dv)
    cap, t, ys = encounter(rk4_step, func, y0, r_cap)
    if cap:
        captured.append(x0)
        mdot = mdot + abs(y0[3]) * dx0

captured_x0 = np.round(captured, 2)
mdot_shear = 3 * (3 * st)**(2 / 3)
mdot_ratio = mdot / mdot_shear

print("captured x0:", captured_x0)
print("Mdot =", mdot)
print("shear estimate =", mdot_shear)
print("ratio =", mdot_ratio)

plt.figure()
for x0 in [0.85, 1.0, 1.15, 1.3, 1.45, -1.0, 0.0, 0.5, 0.75, 1.6, 2.0, 3.0]:
    y0 = initial_state(x0, st, dv)
    cap, t, ys = encounter(rk4_step, func, y0, r_cap)
    if cap:
        plt.plot(ys[:, 1], ys[:, 0], color="C1")
    else:
        plt.plot(ys[:, 1], ys[:, 0], color="C0")
theta = np.linspace(0, 2 * np.pi, 100)
plt.plot(np.cos(theta), np.sin(theta), "k")
plt.plot(0, 0, "ko")
plt.xlim(-6, 6)
plt.ylim(-3, 3)
plt.gca().set_aspect("equal")
plt.xlabel("y / r_H")
plt.ylabel("x / r_H")
plt.tight_layout()
plt.savefig("ps4_2a.png", dpi=200, bbox_inches="tight")
plt.show()

# 2b
st = 1.0
dv = 0.41
r_cap = 0.05
dx0 = 0.05
func = lambda t, y: hill_drag_derivs(t, y, st, dv)

captured = []
mdot = 0
for x0 in np.arange(-4, 6, dx0):
    y0 = initial_state(x0, st, dv)
    cap, t, ys = encounter(rk4_step, func, y0, r_cap)
    if cap:
        captured.append(x0)
        mdot = mdot + abs(y0[3]) * dx0

captured_x0 = np.round(captured, 2)
mdot_shear = 3 * (3 * st)**(2 / 3)
mdot_ratio = mdot / mdot_shear

print("captured x0:", captured_x0)
print("Mdot =", mdot)
print("shear estimate =", mdot_shear)
print("ratio =", mdot_ratio)


plt.figure()
for x0 in [2.5, 2.7, 2.9, 3.05, 3.25, 0.0, 1.0, 2.0, 2.4, 3.1, 3.4, 4.0]:
    y0 = initial_state(x0, st, dv)
    cap, t, ys = encounter(rk4_step, func, y0, r_cap)
    if cap:
        plt.plot(ys[:, 1], ys[:, 0], color="C1")
    else:
        plt.plot(ys[:, 1], ys[:, 0], color="C0")
theta = np.linspace(0, 2 * np.pi, 100)
plt.plot(np.cos(theta), np.sin(theta), "k")
plt.plot(0, 0, "ko")
plt.xlim(-6, 6)
plt.ylim(-3, 3)
plt.gca().set_aspect("equal")
plt.xlabel("y / r_H")
plt.ylabel("x / r_H")
plt.tight_layout()
plt.savefig("ps4_2b.png", dpi=200, bbox_inches="tight")
plt.show()





vx_01 = -2 * 0.1 * dv / (1 + 0.1**2)
vx_1 = -2 * 1.0 * dv / (1 + 1.0**2)
print("drift speed, St = 0.1:", vx_01)
print("drift speed, St = 1:", vx_1)

# middle of each band: time to cover 12 r_H, times the drift speed
y0 = initial_state(1.15, 0.1, dv)
dx_drift_01 = vx_01 * 12 / abs(y0[3])
print("inward drift on approach, St = 0.1:", dx_drift_01)

y0 = initial_state(2.9, 1.0, dv)
dx_drift_1 = vx_1 * 12 / abs(y0[3])
print("inward drift on approach, St = 1:", dx_drift_1)

bsh_01 = (3 * 0.1)**(1 / 3)
bsh_1 = (3 * 1.0)**(1 / 3)
print("b_sh, St = 0.1:", bsh_01)
print("b_sh, St = 1:", bsh_1)




# 2c
st = 0.1
dv = 0.41
r_cap = 0.01
dx0 = 0.05
func = lambda t, y: hill_drag_derivs(t, y, st, dv)

captured = []
mdot = 0
for x0 in np.arange(-4, 6, dx0):
    y0 = initial_state(x0, st, dv)
    cap, t, ys = encounter(rk4_step, func, y0, r_cap)
    if cap:
        captured.append(x0)
        mdot = mdot + abs(y0[3]) * dx0

captured_x0 = np.round(captured, 2)
mdot_shear = 3 * (3 * st)**(2 / 3)
mdot_ratio = mdot / mdot_shear

print("captured x0:", captured_x0)
print("Mdot =", mdot)
print("shear estimate =", mdot_shear)
print("ratio =", mdot_ratio)




plt.figure()
for x0 in [0.85, 1.0, 1.15, 1.3, 1.45, -1.0, 0.0, 0.5, 0.75, 1.6, 2.0, 3.0]:
    y0 = initial_state(x0, st, dv)
    cap, t, ys = encounter(rk4_step, func, y0, r_cap)
    if cap:
        plt.plot(ys[:, 1], ys[:, 0], color="C1")
    else:
        plt.plot(ys[:, 1], ys[:, 0], color="C0")
theta = np.linspace(0, 2 * np.pi, 100)
plt.plot(np.cos(theta), np.sin(theta), "k")
plt.plot(0, 0, "ko")
plt.xlim(-6, 6)
plt.ylim(-3, 3)
plt.gca().set_aspect("equal")
plt.xlabel("y / r_H")
plt.ylabel("x / r_H")
plt.tight_layout()
plt.savefig("ps4_2c.png", dpi=200, bbox_inches="tight")
plt.show()


st = 1e6
dv = 0.0
r_cap = 0.05
dx0 = 0.02
func = lambda t, y: hill_drag_derivs(t, y, st, dv)

captured = []
mdot_05 = 0
for x0 in np.arange(-2.98, 3, dx0):
    y0 = initial_state(x0, st, dv)
    cap, t, ys = encounter(rk4_step, func, y0, r_cap)
    if cap:
        captured.append(x0)
        mdot_05 = mdot_05 + abs(y0[3]) * dx0

captured_x0 = np.round(captured, 2)
print("captured x0:", captured_x0)
print("Mdot =", mdot_05)






r_cap = 0.01

captured = []
mdot_01 = 0
for x0 in np.arange(-2.98, 3, dx0):
    y0 = initial_state(x0, st, dv)
    cap, t, ys = encounter(rk4_step, func, y0, r_cap)
    if cap:
        captured.append(x0)
        mdot_01 = mdot_01 + abs(y0[3]) * dx0

captured_x0 = np.round(captured, 2)
mdot_ratio = mdot_05 / mdot_01
sqrt_5 = np.sqrt(5)

print("captured x0:", captured_x0)
print("Mdot =", mdot_01)
print("ratio Mdot(0.05) / Mdot(0.01) =", mdot_ratio)
print("sqrt(5) =", sqrt_5)

# 3a
mu = 9.54e-4
eps = 1e-3
a = 5.2

sim = rebound.Simulation()
sim.units = ("yr", "AU", "Msun")
omega = np.sqrt(sim.G * 1 / a**3)
P = 2 * np.pi / omega

sim.add(m=1 - mu, x=-mu * a, y=0, vx=0, vy=-mu * a * omega)
sim.add(m=mu, x=(1 - mu) * a, y=0, vx=0, vy=(1 - mu) * a * omega)


xL4 = a * (0.5 - mu)
yL4 = np.sqrt(3) / 2 * a
rL4 = np.sqrt(xL4**2 + yL4**2)
x = xL4 + eps * a * xL4 / rL4
y = yL4 + eps * a * yL4 / rL4
sim.add(m=0, x=x, y=y, vx=-omega * y, vy=omega * x)

sim.integrator = "ias15"


times = np.linspace(0, 300 * P, 300 * 50 + 1)
phi = np.zeros(len(times))
for k in range(len(times)):
    sim.integrate(times[k])
    star = sim.particles[0]
    planet = sim.particles[1]
    particle = sim.particles[2]
    angle_particle = np.arctan2(particle.y - star.y, particle.x - star.x)
    angle_planet = np.arctan2(planet.y - star.y, planet.x - star.x)
    phi[k] = np.degrees(angle_particle - angle_planet)


phi = (phi + 180) % 360 - 180
t = times / P

phi_min = np.min(phi)
phi_max = np.max(phi)

print("P =", P, "yr")
print("phi min =", phi_min)
print("phi max =", phi_max)

plt.figure()
plt.plot(t, phi)
plt.xlabel("time (orbits)")
plt.ylabel("phi (deg)")
plt.tight_layout()
plt.savefig("ps4_3a.png", dpi=200, bbox_inches="tight")
plt.show()


t_orbit = t[::50]
phi_orbit = phi[::50]
phi_mean = np.mean(phi_orbit)

t_cross = []
for k in range(len(phi_orbit) - 1):
    if phi_orbit[k] < phi_mean and phi_orbit[k + 1] >= phi_mean:
        t_cross.append(t_orbit[k])

period_lib = (t_cross[-1] - t_cross[0]) / (len(t_cross) - 1)
period_pred = 1 / np.sqrt(27 * mu / 4)

period_lib_yr = period_lib * P
period_pred_yr = period_pred * P

print("libration period =", period_lib, "orbits")
print("libration period =", period_lib_yr, "yr")
print("prediction =", period_pred, "orbits")
print("prediction =", period_pred_yr, "yr")

# 3b
mu = 0.03

sim = rebound.Simulation()
sim.units = ("yr", "AU", "Msun")
omega = np.sqrt(sim.G * 1 / a**3)
P = 2 * np.pi / omega

sim.add(m=1 - mu, x=-mu * a, y=0, vx=0, vy=-mu * a * omega)
sim.add(m=mu, x=(1 - mu) * a, y=0, vx=0, vy=(1 - mu) * a * omega)

xL4 = a * (0.5 - mu)
yL4 = np.sqrt(3) / 2 * a
rL4 = np.sqrt(xL4**2 + yL4**2)
x = xL4 + eps * a * xL4 / rL4
y = yL4 + eps * a * yL4 / rL4
sim.add(m=0, x=x, y=y, vx=-omega * y, vy=omega * x)

sim.integrator = "ias15"

times = np.linspace(0, 300 * P, 300 * 50 + 1)
phi = np.zeros(len(times))
for k in range(len(times)):
    sim.integrate(times[k])
    star = sim.particles[0]
    planet = sim.particles[1]
    particle = sim.particles[2]
    angle_particle = np.arctan2(particle.y - star.y, particle.x - star.x)
    angle_planet = np.arctan2(planet.y - star.y, planet.x - star.x)
    phi[k] = np.degrees(angle_particle - angle_planet)

phi = (phi + 180) % 360 - 180
t = times / P

mu_1mu = mu * (1 - mu)
routh_limit = 1 / 27
phi_min = np.min(phi)
phi_max = np.max(phi)

print("mu(1-mu) =", mu_1mu)
print("1/27 =", routh_limit)
print("phi min =", phi_min)
print("phi max =", phi_max)

# libration period: here the libration is only about 2 orbits long,
# so use every output point instead of once per orbit
phi_mean = np.mean(phi)
t_cross = []
for k in range(len(phi) - 1):
    if phi[k] < phi_mean and phi[k + 1] >= phi_mean:
        t_cross.append(t[k])

period_lib = (t_cross[-1] - t_cross[0]) / (len(t_cross) - 1)
period_pred = 1 / np.sqrt(27 * mu / 4)

print("libration period =", period_lib, "orbits")
print("prediction =", period_pred, "orbits")

for k in range(len(phi)):
    if abs(phi[k] - 60) > 20:
        t_leave = t[k]
        print("more than 20 deg from L4 after", t_leave, "orbits")
        break

plt.figure()
plt.plot(t, phi)
plt.xlabel("time (orbits)")
plt.ylabel("phi (deg)")
plt.tight_layout()
plt.savefig("ps4_3b_mu003.png", dpi=200, bbox_inches="tight")
plt.show()

# 3b: mu = 0.05 (same setup as 3a)
mu = 0.05

sim = rebound.Simulation()
sim.units = ("yr", "AU", "Msun")
omega = np.sqrt(sim.G * 1 / a**3)
P = 2 * np.pi / omega

sim.add(m=1 - mu, x=-mu * a, y=0, vx=0, vy=-mu * a * omega)
sim.add(m=mu, x=(1 - mu) * a, y=0, vx=0, vy=(1 - mu) * a * omega)

xL4 = a * (0.5 - mu)
yL4 = np.sqrt(3) / 2 * a
rL4 = np.sqrt(xL4**2 + yL4**2)
x = xL4 + eps * a * xL4 / rL4
y = yL4 + eps * a * yL4 / rL4
sim.add(m=0, x=x, y=y, vx=-omega * y, vy=omega * x)

sim.integrator = "ias15"

times = np.linspace(0, 300 * P, 300 * 50 + 1)
phi = np.zeros(len(times))
for k in range(len(times)):
    sim.integrate(times[k])
    star = sim.particles[0]
    planet = sim.particles[1]
    particle = sim.particles[2]
    angle_particle = np.arctan2(particle.y - star.y, particle.x - star.x)
    angle_planet = np.arctan2(planet.y - star.y, planet.x - star.x)
    phi[k] = np.degrees(angle_particle - angle_planet)

phi = (phi + 180) % 360 - 180
t = times / P

mu_1mu = mu * (1 - mu)
routh_limit = 1 / 27
phi_min = np.min(phi)
phi_max = np.max(phi)

print("mu(1-mu) =", mu_1mu)
print("1/27 =", routh_limit)
print("phi min =", phi_min)
print("phi max =", phi_max)

for k in range(len(phi)):
    if abs(phi[k] - 60) > 20:
        t_leave = t[k]
        print("more than 20 deg from L4 after", t_leave, "orbits")
        break

plt.figure()
plt.plot(t, phi)
plt.xlabel("time (orbits)")
plt.ylabel("phi (deg)")
plt.tight_layout()
plt.savefig("ps4_3b_mu005.png", dpi=200, bbox_inches="tight")
plt.show()
