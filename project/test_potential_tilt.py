import numpy as np
from scipy.integrate import solve_ivp

MU = 9.54e-4 # jupiter / sun
N0 = 2.0 * np.pi / 11.86 # jupiter's mean motion before the jump, rad/yr


def sigma_equation(t, y, delta_a, tau, t_jump): # day 14's equation for sigma, with jupiter moving out from t_jump on
    sigma, sigma_dot = y
    since = max(t - t_jump, 0.0)
    a = 5.2 + delta_a * (1.0 - np.exp(-since / tau))
    a_dot = delta_a / tau * np.exp(-since / tau) if t > t_jump else 0.0
    n = N0 * (a / 5.2) ** -1.5
    u = 2.0 * abs(np.sin(sigma / 2.0)) # distance to jupiter in units of a
    tilt = 1.5 * n * a_dot / a # c, the constant push from day 14
    return [sigma_dot, -3.0 * MU * n**2 * (1.0 - u**-3) * np.sin(sigma) + tilt]


def amplitude_after(sigma0, delta_a, t_jump, tau=1000.0): # start at rest at sigma0 (deg), jupiter starts moving at t_jump
    t_end = t_jump + 15.0 * tau + 2000.0
    solution = solve_ivp(sigma_equation, (0.0, t_end), [np.radians(sigma0), 0.0], args=(delta_a, tau, t_jump),
                         rtol=1e-10, atol=1e-12, max_step=2.0, dense_output=True)
    sigma = np.degrees(solution.sol(np.linspace(t_end - 2000.0, t_end, 2000))[0]) # the last 2000 yr
    return 0.5 * (sigma.max() - sigma.min())


period = 165.0 # one swing at this amplitude, yr
print("jump starts after       L4 at +110   L5 at -110")
for fraction in np.arange(0.0, 1.0, 0.125):
    t_jump = fraction * period
    print(f"{fraction:5.3f} of a swing    {amplitude_after(110.0, 0.5, t_jump):10.1f}   {amplitude_after(-110.0, 0.5, t_jump):10.1f}")
print(f"no jump at all         {amplitude_after(110.0, 0.0, 0.0):10.1f}   {amplitude_after(-110.0, 0.0, 0.0):10.1f}")