# Calculations and functions for Jeans mass worksheet

from astrotools import constants as c

rho = c.N_H2_CORE * c.MU_H2 * c.M_H

M_JEANS = (5 * c.K_B * c.T_CORE / (c.G * c.MU_H2 * c.M_H))**(3/2) * (3 / (4 * 3.14159 * rho))**(1/2)

print(f"rho: {rho:.6e} kg/m^3")
print(f"Jeans mass: {M_JEANS:.6e} kg")

print(f"Example core mass: {3*c.M_CORE:.6e} kg")



def potential_energy(mass, radius):
    """Potential energy of uniform sphere.
    mass [kg], radius [m], potential energy [J].
    """
    return -3/5 * c.G * mass**2 / radius

def kinetic_energy(mass, radius):
    """Kinetic energy of uniform sphere.
    mass [kg], radius [m], kinetic energy [J].
    """
    return 3/2 * c.K_B * c.T_CORE * (mass / (c.MU_H2 * c.M_H))

U_core = potential_energy(3*c.M_CORE, c.R_CORE)

k_core = kinetic_energy(3*c.M_CORE, c.R_CORE)

print(f"Potential energy of core: {U_core:.6e} J")
print(f"Twice kinetic energy of core: {2*k_core:.6e} J")

def cloud_radius(mass, density):
    """Radius of uniform sphere.
    mass [kg], density [kg/m^3], radius [m].
    """
    return (3 * mass / (4 * 3.14159 * density))**(1/3)

def jeans_length(density, temperature):
    """Jeans length of uniform sphere.
    density [kg/m^3], temperature [K], Jeans length [m].
    """
    return (15 * c.K_B * temperature / (4 * 3.14159 * c.G * c.MU_H2 * c.M_H * density))**(1/2)

R_example = cloud_radius(3*c.M_CORE, rho)
R_Jeans =jeans_length(rho, c.T_CORE)

print(f"Radius of example core: {R_example:.6e} m")
print(f"Radius of Jeans mass core: {R_Jeans:.6e} m")


print("-----------------------------------------------")
#free fall time (amount of time for a collapsing core to collapse to a point - conceptual, not realistic)
tff = (3 * 3.14159 / (32 * c.G * rho))**(1/2)
print(f"Free fall time: {tff:.6e} s")
#free fall time doesn't depend on mass, just density

print("-----------------------------------------------")
# collapse is isothermal

#how does M_JEANS change with density?

