import numpy as np

from astrotools.nbody.cr3bp import CR3BP
from astrotools.trojans import plotting

MU_JUPITER = 9.54e-4


def jacobi_at_rest(system, point): #aka vel is zero
    return float(system.jacobi(np.concatenate([point, np.zeros(3)])))


def print_points(system): #prints lagrange pts and CJ
    print(f"{'Point':<6} {'x':>10} {'y':>10} {'C':>10}")
    for name, point in zip(plotting.LAGRANGE_NAMES, system.lagrange_points()):
        print(f"{name:<6} {point[0]:>10.6f} {point[1]:>10.6f} {jacobi_at_rest(system, point):>10.6f}")


def jacobi_grid(system, x, y):
    xx, yy = np.meshgrid(x, y)
    states = np.zeros((xx.size, 6))
    states[:, 0] = xx.ravel()
    states[:, 1] = yy.ravel()
    return system.jacobi(states).reshape(xx.shape)


def draw_zero_velocity(system, filename):
    points = system.lagrange_points()
    c = [jacobi_at_rest(system, point) for point in points]
    levels = [c[0] + 0.002, 0.5 * (c[1] + c[2]), 0.5 * (c[2] + c[3])]
    titles = [
        "C > C(L1)",
        "C(L3) < C < C(L2)",
        "C(L4) < C < C(L3)",
    ]
    x = np.linspace(-1.5, 1.5, 801)
    y = np.linspace(-1.5, 1.5, 801)
    grid = jacobi_grid(system, x, y)
    plotting.plot_zero_velocity(x, y, grid, levels, titles, system.mu, points, filename)


def main():
    jupiter = CR3BP(MU_JUPITER)
    print_points(jupiter)
    draw_zero_velocity(jupiter, "figures/zero_velocity_curves.png")
    draw_zero_velocity(CR3BP(0.1), "figures/zero_velocity_curves_mu0.1.png")
    plotting.show()


if __name__ == "__main__":
    main()