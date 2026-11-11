import numpy as np
import matplotlib.pyplot as plt
from astrotools import constants as c
from astrotools.nbody.integrators import rk4_step, integrate, euler_step
from astrotools.nbody.twobody import kepler_derivs, initial_conditions, orbital_period, specific_energy, relative_drift, hill_radius, roche_density

# 1 
print("Earth rH =", hill_radius(c.AU, c.M_EARTH), "m", hill_radius(c.AU, c.M_EARTH) / c.AU, "AU")
print("Mimas rho_R =", roche_density(1.855e8, 5.6834e26))
print("rH(8m)/rH(m) =", hill_radius(c.AU, 8 * c.M_EARTH) / hill_radius(c.AU, c.M_EARTH))
print("rhoR(2a)/rhoR(a) =", roche_density(2 * 1.855e8, 5.6834e26) / roche_density(1.855e8, 5.6834e26))

#2
a = c.AU
e = 0.3
p = orbital_period(a)
rp = a * (1 - e)
ra = a * (1 + e)
vp = np.sqrt(c.GM_SUN * (2 / rp - 1 / a))
va = np.sqrt(c.GM_SUN * (2 / ra - 1 / a))
E = -c.GM_SUN / (2 * a)
h = np.sqrt(c.GM_SUN * a * (1 - e**2))

print("--------------------------------")
print(p, vp, va, E, h)
print("P in yr =", p / c.YR)
print("--------------------------------")
print(rp * vp, ra * va)
print("--------------------------------")
y0 = initial_conditions(a, e)
t, y = integrate(rk4_step, kepler_derivs, y0, (0,p), p/1000)

pos_err = np.linalg.norm(y[-1, :2] - y0[:2]) / a
E_err = abs((specific_energy(y[-1]) - specific_energy(y0)) / specific_energy(y0))
print(pos_err, E_err)

print("--------------------------------")
hmax = np.sqrt(c.GM_SUN * c.R_SUN)
hcore = 6.3e16
print(hmax, h, hcore)
print(h / hmax, hcore / h, hcore / hmax)
print("core circular radius =", hcore**2 / c.GM_SUN / c.AU, "AU")

# 3

def orbit_error(step, e, n):
    y0 = initial_conditions(a, e)
    t, y = integrate(step, kepler_derivs, y0, (0, p), p / n)
    return np.linalg.norm(y[-1, :2] - y0[:2]) / a


n_e = np.array([4000, 6500, 10000, 16000, 25000, 40000, 65000, 100000, 160000, 250000, 320000])
n_r = np.array([1000, 1500, 2500, 4000, 6500, 10000, 16000, 25000, 40000, 65000, 100000, 160000, 250000, 320000])
dt_e = 1 / n_e
dt_r = 1 / n_r

err_e = np.array([orbit_error(euler_step, 0.3, x) for x in n_e])
err_r = np.array([orbit_error(rk4_step, 0.3, x) for x in n_r])
err_e9 = np.array([orbit_error(euler_step, 0.9, x) for x in n_e])
err_r9 = np.array([orbit_error(rk4_step, 0.9, x) for x in n_r])


print("euler local slopes", np.diff(np.log10(err_e)) / np.diff(np.log10(dt_e)))
print("rk4 local slopes", np.diff(np.log10(err_r)) / np.diff(np.log10(dt_r)))
print("euler errors", err_e)
print("rk4 errors", err_r)

slope_e = np.polyfit(np.log10(dt_e), np.log10(err_e), 1)[0]
slope_r = np.polyfit(np.log10(dt_r[:4]), np.log10(err_r[:4]), 1)[0]

# 3c
print("euler e=0.9 errors", err_e9)
print("rk4 e=0.9 errors", err_r9)
print("euler e=0.9 / e=0.3", err_e9 / err_e)
print("rk4 e=0.9 / e=0.3", err_r9[:4] / err_r[:4])
print("euler e=0.9 local slopes", np.diff(np.log10(err_e9)) / np.diff(np.log10(dt_e)))
print("rk4 e=0.9 local slopes", np.diff(np.log10(err_r9)) / np.diff(np.log10(dt_r)))

for ecc in [0.3, 0.9]:
    r_peri = a * (1 - ecc)
    v_peri = np.sqrt(c.GM_SUN * (2 / r_peri - 1 / a))
    t_peri = r_peri / v_peri
    print("e =", ecc, "vp =", v_peri, "rp/vp / P =", t_peri / p, "steps per rp/vp at P/1000 =", t_peri / (p / 1000))

ref_e = 0.3 * err_e[0] * (dt_e / dt_e[0])
ref_r = 0.1 * err_r[0] * (dt_r / dt_r[0])**4

plt.figure()
plt.loglog(dt_e, err_e, "o-", label="Euler e=0.3")
plt.loglog(dt_r, err_r, "o-", label="RK4 e=0.3")
plt.loglog(dt_e, err_e9, "s-", label="Euler e=0.9")
plt.loglog(dt_r, err_r9, "s-", label="RK4 e=0.9")

plt.loglog(dt_e, ref_e, "k--", label="slope 1")
plt.loglog(dt_r[:6], ref_r[:6], "k:", label="slope 4")

plt.xlabel(r"$\Delta t/P$")
plt.ylabel("position error / a")
plt.legend()
plt.tight_layout()
plt.savefig("convergence.png", dpi=200)


nper = 500
y0 = initial_conditions(a, 0.3)
t, ye = integrate(euler_step, kepler_derivs, y0, (0, 100 * p), p / nper, store_every=nper)
t, yr = integrate(rk4_step, kepler_derivs, y0, (0, 100 * p), p / nper, store_every=nper)
de = np.abs(relative_drift(specific_energy(ye)))
dr = np.abs(relative_drift(specific_energy(yr)))
orbits = np.arange(101)
rate = np.polyfit(orbits[1:], dr[1:], 1)[0]
print(rate, dr[-1])
print("euler dE/E after 1 and 100 orbits", de[1], de[-1])
print("euler a after 100 orbits =", -c.GM_SUN / (2 * specific_energy(ye[-1])) / c.AU, "AU")

print("rk4 dE/E orbit at 1, 50, 100:", dr[1], dr[50] / 50, dr[100] / 100)

plt.figure()
plt.semilogy(orbits[1:], de[1:], label="Euler")
plt.semilogy(orbits[1:], dr[1:], label="RK4")
plt.axhline(1e-6, color="k", linestyle="--", label="leapfrog bound")
plt.xlabel("orbit number")
plt.ylabel(r"$|\Delta E/E|$")
plt.legend()
plt.tight_layout()
plt.savefig("energy_drift.png", dpi=200)

print(1e-3 / rate)
print(1e-6 / rate)


#4
import pandas as pd

planets = pd.read_csv("data/ps2/planet_elements.csv")
sats = pd.read_csv("data/ps2/satellites.csv")

planet_name = planets["name"].to_numpy()
planet_a = planets["a_au"].to_numpy() * c.AU
planet_e = planets["e"].to_numpy()
planet_mass = planets["mass_kg"].to_numpy()
planet_radius = planets["radius_m"].to_numpy()

sat_planet = sats["planet"].to_numpy()
sat_name = sats["name"].to_numpy()
sat_a = sats["a_m"].to_numpy()
sat_direction = sats["direction"].to_numpy()


# 4a
rh = []

for i in range(len(planet_name)):
    r = hill_radius(planet_a[i], planet_mass[i])
    rh.append(r)
    print(planet_name[i], r, "m", r / c.AU, "AU")

rh = np.array(rh)

earth_rh = rh[2]

print("Earth =", earth_rh, "m")
print("Earth =", earth_rh / c.AU, "AU")


# 4b
p_rh = 1 / np.sqrt(3)
p_half = 0.5**1.5 / np.sqrt(3)

print("Psat/Pplanet at rH =", p_rh)
print("Psat/Pplanet at 0.5 rH =", p_half)

psat = orbital_period(rh[4], c.G * planet_mass[4])
print("Jupiter check:", psat / orbital_period(planet_a[4]))


# 4c
sat_rh = []

for i in range(len(sat_a)):
    j = np.where(planet_name == sat_planet[i])[0][0]
    sat_rh.append(sat_a[i] / rh[j])

sat_rh = np.array(sat_rh)

giants = ["Jupiter", "Saturn", "Uranus", "Neptune"]

for planet in giants:
    pro = sat_rh[(sat_planet == planet) & (sat_direction == "prograde")]
    ret = sat_rh[(sat_planet == planet) & (sat_direction == "retrograde")]
    pro_names = sat_name[(sat_planet == planet) & (sat_direction == "prograde")]
    ret_names = sat_name[(sat_planet == planet) & (sat_direction == "retrograde")]

    print(planet, len(pro), "prograde", len(ret), "retrograde")
    print("prograde max =", np.max(pro), pro_names[np.argmax(pro)])
    print("retrograde max =", np.max(ret), ret_names[np.argmax(ret)])


is_pro = sat_direction == "prograde"
is_ret = sat_direction == "retrograde"

plt.figure()
plt.scatter(sat_planet[is_pro], sat_rh[is_pro], marker="o", label="prograde")
plt.scatter(sat_planet[is_ret], sat_rh[is_ret], marker="x", label="retrograde")
plt.yscale("log")
plt.xlabel("Planet")
plt.ylabel(r"$a_{\rm sat}/r_H$")
plt.legend()
plt.tight_layout()
plt.savefig("satellite_hill.png", dpi=200)


# 4d

ring_edge = 1.368e8

saturn_mass = planet_mass[5]
saturn_radius = planet_radius[5]
rho_rigid = roche_density(ring_edge, saturn_mass)
rho_saturn = saturn_mass / ((4 / 3) * np.pi * saturn_radius**3)
rho_fluid = rho_saturn * (2.44 * saturn_radius / ring_edge)**3
rho_ice = 917

print("rigid limit ice m=", (9 * saturn_mass / (4 * np.pi * rho_ice))**(1/3))
print("fluid limit ice m=", 2.44 * saturn_radius * (rho_saturn / rho_ice)**(1/3))



# 4e
pro = sat_rh[sat_direction == "prograde"]
ret = sat_rh[sat_direction == "retrograde"]

largest_pro = np.max(pro)
largest_ret = np.max(ret)

orbits = np.sqrt(3)


