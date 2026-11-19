import numpy as np
from scipy.integrate import solve_ivp
from scipy.linalg import null_space

INTEGRATOR = {"method": "DOP853", "rtol": 1e-12, "atol": 1e-12}
PHASE_INDEX = {"planar": 1, "vertical": 2}


def stm_derivs(system, t, augmented):
    state = augmented[:6]
    stm = augmented[6:].reshape(6, 6)
    stm_dot = system.linear_matrix(*state[:3]) @ stm
    return np.concatenate([system.derivs(t, state), stm_dot.ravel()])


def propagate_with_stm(system, state, duration):
    augmented = np.concatenate([state, np.eye(6).ravel()])
    answer = solve_ivp(lambda t, y: stm_derivs(system, t, y), (0.0, duration), augmented, **INTEGRATOR)
    final = answer.y[:, -1]
    return final[:6], final[6:].reshape(6, 6)


def propagate(system, state, duration, n_points=4000):
    times = np.linspace(0.0, duration, n_points)
    answer = solve_ivp(system.derivs, (0.0, duration), state, t_eval=times, **INTEGRATOR)
    return times, answer.y


def linear_modes(system, point):
    values, vectors = np.linalg.eig(system.linear_matrix(*point))
    positive = values.imag > 1e-9
    frequencies, vectors = values.imag[positive], vectors[:, positive]
    order = np.argsort(frequencies)
    return frequencies[order], vectors[:, order]


def modes_in_plane(system, point, plane):
    frequencies, vectors = linear_modes(system, point)
    vertical = np.abs(vectors[2]) > np.abs(vectors[0]) + np.abs(vectors[1])
    keep = vertical if plane == "vertical" else ~vertical
    return frequencies[keep], vectors[:, keep]


def initial_guess(point, vector, size, phase_index):
    rotated = vector * np.exp(1j * (np.pi / 2.0 - np.angle(vector[phase_index])))
    delta = np.real(rotated) * size / np.linalg.norm(vector[:3])
    return np.concatenate([point, np.zeros(3)]) + delta


def constraints(system, free_variables, n_arcs, phase_index, phase_value):
    patches = free_variables[:-1].reshape(n_arcs, 6)
    duration = free_variables[-1] / n_arcs
    F = np.zeros(6 * n_arcs)
    DF = np.zeros((6 * n_arcs, 6 * n_arcs + 1))
    for k in range(n_arcs):
        final, stm = propagate_with_stm(system, patches[k], duration)
        following = (k + 1) % n_arcs
        rows = slice(6 * k, 6 * k + 6)
        F[rows] = final - patches[following]
        DF[rows, 6 * k : 6 * k + 6] += stm
        DF[rows, 6 * following : 6 * following + 6] -= np.eye(6)
        DF[rows, -1] = system.derivs(0.0, final) / n_arcs
    redundant = 6 * (n_arcs - 1) + phase_index + 3
    F[redundant] = patches[0, phase_index] - phase_value
    DF[redundant] = 0.0
    DF[redundant, phase_index] = 1.0
    return F, DF


def newton(system, free_variables, n_arcs, phase_index, phase_value, tolerance=1e-10, max_iterations=25):
    history = []
    for _ in range(max_iterations):
        F, DF = constraints(system, free_variables, n_arcs, phase_index, phase_value)
        history.append(np.linalg.norm(F))
        if history[-1] < tolerance:
            return free_variables, history, True
        if history[-1] > 1.0:
            break
        free_variables = free_variables - DF.T @ np.linalg.solve(DF @ DF.T, F)
    return free_variables, history, False


def single_shooting(system, state, period, phase_index=1):
    free_variables = np.append(state, period)
    solution, history, converged = newton(system, free_variables, 1, phase_index, state[phase_index])
    return solution[:6], solution[6], history, converged


def multiple_shooting(system, state, period, n_arcs, phase_index=1):
    _, path = propagate(system, state, period, n_points=n_arcs + 1)
    free_variables = np.append(path[:, :-1].T.ravel(), period)
    solution, history, converged = newton(system, free_variables, n_arcs, phase_index, state[phase_index])
    return solution[:-1].reshape(n_arcs, 6), solution[-1], history, converged


def pseudo_arclength(system, point, state, period, step, n_members, phase_index=1, n_arcs=1):
    phase_value = state[phase_index]
    _, path = propagate(system, state, period, n_points=n_arcs + 1)
    free_variables = np.append(path[:, :-1].T.ravel(), period)
    free_variables, _, converged = newton(system, free_variables, n_arcs, phase_index, phase_value)
    if not converged:
        raise RuntimeError("The first orbit did not converge. Start from a smaller orbit or use more arcs.")
    _, DF = constraints(system, free_variables, n_arcs, phase_index, phase_value)
    tangent = null_space(DF)[:, 0]
    if tangent[:6] @ (free_variables[:6] - np.concatenate([point, np.zeros(3)])) < 0.0:
        tangent = -tangent
    family = [(free_variables[:6], free_variables[-1])]
    while len(family) < n_members:
        previous = free_variables
        free_variables = previous + step * tangent
        for _ in range(25):
            F, DF = constraints(system, free_variables, n_arcs, phase_index, phase_value)
            H = np.append(F, (free_variables - previous) @ tangent - step)
            if np.linalg.norm(H) < 1e-10 or np.linalg.norm(H) > 1.0:
                break
            free_variables = free_variables - np.linalg.solve(np.vstack([DF, tangent]), H)
        if not np.linalg.norm(H) < 1e-10:
            free_variables = previous
            step = step / 2.0
            if abs(step) < 1e-6:
                break
            continue
        new_tangent = null_space(DF)[:, 0]
        tangent = new_tangent if new_tangent @ tangent > 0.0 else -new_tangent
        family.append((free_variables[:6], free_variables[-1]))
    return family
