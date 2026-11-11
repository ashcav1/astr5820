import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from astrotools import constants as c
from astrotools.disk import structure as s
from astrotools.disk import viscous as v

# 1 checks -------------------------------------------------
print("1----------------------------------------------")
#fid disk H = .033 AU and H/r slope = .25
r_chk= np.array([1.0, 10.0]) * c.AU
H_chk= s.scale_height(r_chk, s.temperature(r_chk))
H_AU= H_chk / c.AU
print("H at 1 AU =", H_AU[0], "AU")
Hr_slope= np.log10((H_chk[1] / r_chk[1]) / (H_chk[0] / r_chk[0])) / np.log10(r_chk[1] / r_chk[0])
print("H/r slope =", Hr_slope)

#thick disk slopes at 100 um flat = 4/3, flared = -2/3
d = 150 * c.PC
def T_flat(r):
    return s.temperature(r, 81.0,-0.75)
def T_flare(r):
    return s.temperature(r, 160.0,-3 / 7)
edges_chk= s.radial_grid(0.01 * c.AU, 1e4 * c.AU)
nu_chk= c.C_LIGHT / np.array([101e-6, 99e-6])
nuF_flat= nu_chk * s.sed(nu_chk, edges_chk, T_flat, d)
nuF_flare= nu_chk * s.sed(nu_chk, edges_chk, T_flare, d)
dlog_nu= np.log10(nu_chk[1] / nu_chk[0])
slope_flat= np.log10(nuF_flat[1] / nuF_flat[0]) / dlog_nu
slope_flare= np.log10(nuF_flare[1] / nuF_flare[0]) / dlog_nu

print("flat =", slope_flat)
print("flared =", slope_flare)

#thin 20 K disk -  1
# need funcs for theseso it can return for every radius in the grid
def T_20(r):
    return 20.0 * np.ones(len(r))
def sig_low(r):
    return 1e-6 * np.ones(len(r))
edges_thin= s.radial_grid(1 * c.AU, 100 * c.AU)
area_thin= np.pi * (edges_thin[1:]**2- edges_thin[:-1]**2)
nu13 = c.C_LIGHT / 1.3e-3
F_low= s.sed(nu13, edges_thin, T_20, d, sigma_dust=sig_low, kappa=s.dust_opacity)
M_low= np.sum(1e-6 * area_thin)
F_expect= s.dust_opacity(nu13) * s.planck_nu(nu13, 20.0) * M_low / d**2
thin_ratio= F_low[0] / F_expect
print("thin sed / expected =", thin_ratio)

#ring at tau = 0.1, 40 cells
r0 = 10 * c.AU
nu0 = 1.0e11
m = 0.01 * c.M_SUN
t_unit= r0**2 / (12 * nu0)
g = v.make_grid(1 * c.AU, 1000 * c.AU, 120)
nu_g = np.full(g.n, nu0)
dt = v.cfl_timestep(g, nu_g)
sig0= v.ring_solution(g.r, 0.01 * t_unit, m, r0, nu0)
t, sig, mass= v.evolve(sig0, g, nu_g, 0.09 * t_unit, dt)
exact = v.ring_solution(g.r, 0.1 * t_unit, m, r0, nu0)
ring_err= np.max(np.abs(sig[-1]- exact)) / np.max(exact)
print("ring error / peak =", ring_err)


# 2 -----------------------------------------------------------------------------
# 2a
print("2a----------------------------------------------")
T_star= 4000.0
R_star= 2 * c.R_SUN
lam = np.geomspace(1e-6, 3e-3, 400)
nu = c.C_LIGHT / lam
lam_um= lam * 1e6
edges= s.radial_grid(0.1 * c.AU, 100 * c.AU)

F_star= np.pi * R_star**2 * s.planck_nu(nu, T_star) / d**2 #photosphere
F_flat= s.sed(nu, edges, T_flat, d)
F_flare= s.sed(nu, edges, T_flare, d)
F_tot_flat= F_star + F_flat
F_tot_flare= F_star + F_flare

plt.figure()
plt.loglog(lam_um, nu *F_star, "k", label="photosphere")
plt.loglog(lam_um, nu* F_flat, "b--",label="flat disk")
plt.loglog(lam_um, nu * F_tot_flat,"b",label="flat disk + photosphere")
plt.loglog(lam_um, nu *F_flare, "r--",label="flared disk")
plt.loglog(lam_um, nu *F_tot_flare, "r", label="flared disk + photosphere")
plt.ylim(1e-17, 2e-12)
plt.xlabel("wavelength [um]")
plt.ylabel("nu F_nu [W/m^2]")
plt.legend()
plt.savefig("ps3_sed.png", dpi=200)

lam_ir= np.array([2.2e-6, 24e-6])
nu_ir= c.C_LIGHT / lam_ir
star_ir = np.pi * R_star**2 * s.planck_nu(nu_ir, T_star) / d**2
flat_ir = s.sed(nu_ir, edges, T_flat, d)
flare_ir= s.sed(nu_ir, edges, T_flare, d)
lamF_flat= nu_ir * (star_ir + flat_ir)
lamF_flare= nu_ir * (star_ir + flare_ir)

dlog_lam= np.log10(lam_ir[1] / lam_ir[0])
alpha_flat= np.log10(lamF_flat[1] / lamF_flat[0]) / dlog_lam
alpha_flare= np.log10(lamF_flare[1] / lamF_flare[0]) / dlog_lam
power_flat= -(4- 2 / (3 / 4))
power_flare= -(4- 2 / (3 / 7))
print("alpha_IR flat =", alpha_flat, " power law =", power_flat)
print("alpha_IR flared =", alpha_flare, " power law =", power_flare)
# negative = lam*F_lam drops from 2.2 to 24 um, star is the 2.2 um point

star_share_flat = star_ir[0] / (star_ir[0] + flat_ir[0])
star_share_flare = star_ir[0] / (star_ir[0] + flare_ir[0])
print("star share of flux at 2.2 um: flat", star_share_flat, " flared", star_share_flare)
T_in_flat= T_flat(0.1 * c.AU)
T_in_flare= T_flare(0.1 * c.AU)
print("T at 0.1 AU: flat", T_in_flat, "K flared", T_in_flare, "K")


# 2b
print("2b----------------------------------------------")
def sig_dust(r): # helper func for surface density, 0.01 * sigma_density
    return 0.01 * s.surface_density(r)

edges_b= s.radial_grid(0.1 * c.AU, 30 * c.AU)
r_mid= np.sqrt(edges_b[1:] * edges_b[:-1])
annulus_area= np.pi * (edges_b[1:]**2- edges_b[:-1]**2)
kap13= s.dust_opacity(nu13)

B20 = s.planck_nu(nu13, 20.0)
F13 = s.sed(nu13, edges_b, T_flare, d, sigma_dust=sig_dust, kappa=s.dust_opacity)
F13 = F13[0]

M_survey= F13 * d**2 / (kap13 * B20)
M_true= np.sum(sig_dust(r_mid) * annulus_area)
tau_mid= kap13 * sig_dust(r_mid)
B_mid= s.planck_nu(nu13, T_flare(r_mid))
F13_thin= np.sum(annulus_area * tau_mid * B_mid) / d**2
M_thin= F13_thin * d**2 / (kap13 * B20)


F13_mJy= F13 / 1e-29
M_true_E= M_true / c.M_EARTH
M_survey_E= M_survey / c.M_EARTH
tau_bias= F13 / F13_thin
T_bias= M_thin / M_true
both_bias= M_survey / M_true

print("F(1.3 mm) =", F13_mJy, "mJy")
print("true dust mass =", M_true_E, "M_earth")
print("survey dust mass =", M_survey_E, "M_earth")
print("optical depth alone =", tau_bias)
print("temperature alone =", T_bias)
print("both =", both_bias)


#3--------------------------------------------------------------------------------------------------
# 3a
print("3a----------------------------------------------")
cpd= np.array([20, 25, 30, 40, 50, 60, 70, 80])
err_a = []
steps_a= []

for n_dec in cpd:
    g = v.make_grid(1 * c.AU, 1000 * c.AU, 3 * n_dec)
    nu_g = np.full(g.n, nu0)
    dt = v.cfl_timestep(g, nu_g)
    sig0= v.ring_solution(g.r, 0.01 * t_unit, m, r0, nu0)
    t, sig, mass= v.evolve(sig0, g, nu_g, 0.09 * t_unit, dt, n_out=1)
    exact = v.ring_solution(g.r, 0.1 * t_unit, m, r0, nu0)
    err_a.append(np.max(np.abs(sig[-1]- exact)) / np.max(exact))
    steps_a.append(np.ceil(0.09 * t_unit / dt))

err_a = np.array(err_a)
steps_a= np.array(steps_a)
fit = np.polyfit(np.log10(cpd), np.log10(err_a), 1)
order = -fit[0]
cpd_1pct= 10 ** ((np.log10(0.01)- fit[1]) / fit[0])

print("errors =", err_a)
print("order of convergence =", order)
print("cells per decade for 1% =", cpd_1pct)
print("steps =", steps_a)


plt.figure()
plt.loglog(cpd, err_a, "o-")
plt.axhline(0.01, color="k", linestyle="--", label="1%")
plt.xlabel("cells per decade")
plt.ylabel("max error / peak Sigma at tau = 0.1")
plt.legend()
plt.tight_layout()
plt.savefig("ps3_convergence.png", dpi=200)



# 3b
print("3b----------------------------------------------")

g = v.make_grid(1 * c.AU, 1000 * c.AU, 120)
nu_g = np.full(g.n, nu0)
dt_bad= 1.5 * v.cfl_timestep(g, nu_g, safety=1)
sig0= v.ring_solution(g.r, 0.01 * t_unit, m, r0, nu0)
peak0= np.max(sig0)
t, sig, mass= v.evolve(sig0, g, nu_g, 0.09 * t_unit, dt_bad, n_out=90)
tau = 0.01 + t / t_unit
k_bad= 0

for k in range(len(t)):
    if np.min(sig[k]) < -1e-6 * peak0:
        k_bad= k
        break

r_bad= g.r[np.argmin(sig[k_bad])] / c.AU
tau_bad= tau[k_bad]
print("first negative Sigma at tau =", tau_bad, "at r =", r_bad, "AU")

tau_saw= tau[k_bad + 5]
saw= sig[k_bad + 5][:6] / peak0
print("tau =", tau_saw)
print("first 6 cells / peak =", saw)

blowup= np.max(np.abs(sig[-1])) / peak0
print("max |Sigma| / peak at tau = 0.1 =", blowup)

dr_in= g.r[0]- g.r_pad[0]
s_in= 3 * nu0 * dt_bad / dr_in**2
print("s in the first cell =", s_in)

# 3c
print("3c----------------------------------------------")
for r_in in [1.0, 0.3]:
    n_cells= int(round(40 * np.log10(1000 / r_in)))
    g = v.make_grid(r_in * c.AU, 1000 * c.AU, n_cells)
    nu_g = np.full(g.n, nu0)
    dt = v.cfl_timestep(g, nu_g)
    sig0= v.ring_solution(g.r, 0.01 * t_unit, m, r0, nu0)
    t, sig, mass= v.evolve(sig0, g, nu_g, 0.49 * t_unit, dt, n_out=490)
    tau = 0.01 + t / t_unit
    err = []
    r_err = []
    for k in range(len(t)):
        exact = v.ring_solution(g.r, tau[k] * t_unit, m, r0, nu0)
        diff = np.abs(sig[k]- exact)
        err.append(np.max(diff) / np.max(exact))
        r_err.append(g.r[np.argmax(diff)] / c.AU)
    k1 = 0
    for k in range(len(t)):
        if tau[k] > 0.1 and err[k] > 0.01:
            k1 = k
            break
    exact1 = v.ring_solution(g.r, tau[k1] * t_unit, m, r0, nu0)

    tau_1pct= tau[k1]
    r_1pct= r_err[k1]
    sig_in_frac= exact1[0] / np.max(exact1)
    err_end= err[-1]
    r_end= r_err[-1]
    mass_left= mass[-1] / m

    print("r_in =", r_in, "AU")
    print("  error > 1% first at tau =", tau_1pct)
    print("  largest at r =", r_1pct, "AU")
    print("  analytic Sigma in first cell / peak =", sig_in_frac)
    print("  error at tau = 0.5 =", err_end)
    print("  largest at r =", r_end, "AU")
    print("  mass left =", mass_left)
g_fine= v.make_grid(1e-4 * c.AU, 1e4 * c.AU, 4000)
sig_fine= v.ring_solution(g_fine.r, 0.5 * t_unit, m, r0, nu0)
mass_fine= v.disk_mass(sig_fine, g_fine)
mass_left_an= mass_fine / m
print("analytic mass left at tau = 0.5 =", mass_left_an)


#4--------------------------------------------------------------------------------------------------
# 4a
print("4a----------------------------------------------")
lupus= pd.read_csv("data/ps3/lupus_disks.csv")
F890= lupus["F890_mJy"].to_numpy() * 1e-29 
dist= lupus["distance_pc"].to_numpy() * c.PC
log_mdot= lupus["log_mdot"].to_numpy()
limit= lupus["F890_limit"].to_numpy() == 1 # only an upper limit on the flux
flagged= lupus["flag"].notna().to_numpy() 

# k = 0.337 at 890 um, T = 20 K, gas/dust = 100
nu890= c.C_LIGHT / 890e-6
kap890= 0.337
B890= s.planck_nu(nu890, 20.0)
M_dust= F890 * dist**2 / (kap890 * B890)
M_disk= 100 * M_dust / c.M_SUN
mdot_obs= 10**log_mdot

clean= (limit == False) & (flagged == False)
det_flag= (limit == False) & flagged
lim_clean= limit & (flagged == False)
lim_flag= limit & flagged

n_stars= len(lupus)
n_clean= np.sum(clean)
n_flagged= np.sum(flagged)
n_limit= np.sum(limit)
print("stars =", n_stars)
print("clean =", n_clean)
print("flagged =", n_flagged)
print("upper limits =", n_limit)


# 4b
print("4b----------------------------------------------")
t_acc= M_disk[clean] / mdot_obs[clean] 
t_acc_med= np.median(t_acc) / 1e6 
age_max= t_acc_med / 2 
print("median t_acc =", t_acc_med, "Myr")
print("age upper limit =", age_max, "Myr")


# 4c
print("4c----------------------------------------------")
alpha= 1e-3
r1= 30 * c.AU
M0= 0.05 * c.M_SUN
g = v.make_grid(0.1 * c.AU, 1e4 * c.AU, 100) 
nu_a= v.alpha_viscosity(g.r, alpha, s.temperature) 
nu1= v.alpha_viscosity(r1, alpha, s.temperature)
ts= r1**2 / (3 * nu1) #gamma = 1
dt = v.cfl_timestep(g, nu_a)
sig0= v.similarity_solution(g.r, 0.0, M0, r1, nu1)
t, sig, mass= v.evolve(sig0, g, nu_a, 10 * c.MYR, dt, n_out=100)
mdot_mod= -np.gradient(mass, t) 


t_tilde= 1 + t / ts
M_an= M0 * t_tilde**-0.5
mdot_an= 3 * nu1 * M0 / (2 * r1**2) * t_tilde**-1.5

ts_Myr= ts / c.MYR
M_ratio= mass / M_an
mdot_ratio= mdot_mod / mdot_an
print("t_s =", ts_Myr, "Myr")

print("M / M_analytic at 1 Myr =", M_ratio[10])
print("M / M_analytic at 3 Myr =", M_ratio[30])
print("M / M_analytic at 10 Myr =", M_ratio[100])
print("Mdot / Mdot_analytic at 0.1 Myr =", mdot_ratio[1])
print("Mdot / Mdot_analytic at 1 Myr =", mdot_ratio[10])
print("Mdot / Mdot_analytic at 3 Myr =", mdot_ratio[30])
print("Mdot / Mdot_analytic at 10 Myr =", mdot_ratio[100])

marks= [10, 20, 30]
t_clock= mass[marks] / mdot_mod[marks] / c.MYR
print("model M/Mdot at 1, 2, 3 Myr =", t_clock, "Myr")


# 4 plot
M_mod= mass / c.M_SUN
mdot_mod_yr= mdot_mod * c.YR / c.M_SUN

plt.figure()
plt.scatter(M_disk[clean], mdot_obs[clean], marker="o", color="C0", label="clean")
plt.scatter(M_disk[det_flag], mdot_obs[det_flag], marker="s", color="C1", label="flagged")
plt.scatter(M_disk[lim_clean], mdot_obs[lim_clean], marker="<", color="C0", label="upper limit")
plt.scatter(M_disk[lim_flag], mdot_obs[lim_flag], marker="<", color="C1", label="upper limit, flagged")
plt.plot(M_mod[1:], mdot_mod_yr[1:], "k-", label="viscous model, alpha = 1e-3") # skip t = 0
plt.plot(M_mod[marks], mdot_mod_yr[marks], "k*", markersize=12, label="model at 1, 2, 3 Myr")
plt.xscale("log")
plt.yscale("log")
plt.xlabel("disk mass [Msun]")
plt.ylabel("accretion rate [Msun/yr]")
plt.legend(fontsize=8)
plt.tight_layout()
plt.savefig("ps3_lupus.png", dpi=200)

# 4c plot
plt.figure()
plt.subplot(2, 1, 1)
plt.plot(t / c.MYR, mass / c.M_SUN, label="model")
plt.plot(t / c.MYR, M_an / c.M_SUN, "k:", label="analytic")
plt.ylabel("disk mass [Msun]")
plt.legend()
plt.subplot(2, 1, 2)
plt.plot(t[1:] / c.MYR, mdot_mod_yr[1:], label="model")
plt.plot(t[1:] / c.MYR, mdot_an[1:] * c.YR / c.M_SUN, "k:", label="analytic")
plt.yscale("log")
plt.xlabel("time [Myr]")
plt.ylabel("accretion rate [Msun/yr]")
plt.legend()
plt.tight_layout()
plt.savefig("ps3_mt.png", dpi=200)