"""Periodic orbits in the CR3BP: STM, single and multiple shooting, pseudo-arclength continuation."""

import numpy as np
from scipy.integrate import solve_ivp
from scipy.linalg import null_space

INTEGRATOR = {"method": "DOP853", "rtol": 1e-12, "atol": 1e-12}


def stm_derivs(system, t, augmented):
    """Derivative of the 42-element state: the 6 states, then the 6 x 6 STM row by row."""
    state = augmented[:6]
    stm = augmented[6:].reshape(6, 6)
    stm_dot = system.linear_matrix(*state[:3]) @ stm
    return np.concatenate([system.derivs(t, state), stm_dot.ravel()])


def propagate_with_stm(system, state, duration):
    """Final state and STM after `duration`."""
    augmented = np.concatenate([state, np.eye(6).ravel()])
    answer = solve_ivp(lambda t, y: stm_derivs(system, t, y), (0.0, duration), augmented, **INTEGRATOR)
    final = answer.y[:, -1]
    return final[:6], final[6:].reshape(6, 6)


def propagate(system, state, duration, n_points=4000):
    """Trajectory sampled at n_points equally spaced times. Returns (times, path), path of shape (6, n_points)."""
    times = np.linspace(0.0, duration, n_points)
    answer = solve_ivp(system.derivs, (0.0, duration), state, t_eval=times, **INTEGRATOR)
    return times, answer.y


def linear_modes(system, point):
    """Frequencies (slowest first) and 6-element eigenvectors of the oscillating linear modes at an equilibrium point."""
    values, vectors = np.linalg.eig(system.linear_matrix(*point))
    positive = values.imag > 1e-9
    frequencies, vectors = values.imag[positive], vectors[:, positive]
    order = np.argsort(frequencies)
    return frequencies[order], vectors[:, order]


def initial_guess(point, vector, size, phase_index):
    """State on one linear mode with position amplitude `size`, starting where coordinate `phase_index` equals the point's."""
    rotated = vector * np.exp(1j * (np.pi / 2.0 - np.angle(vector[phase_index])))
    delta = np.real(rotated) * size / np.linalg.norm(vector[:3])
    return np.concatenate([point, np.zeros(3)]) + delta


def constraints(system, free_variables, n_arcs, phase_index, phase_value):
    """Constraint vector F and Jacobian DF for n_arcs arcs that join up and close.

    free_variables = [patch point 1 (6), ..., patch point n_arcs (6), T]. Every arc
    lasts T / n_arcs. With n_arcs = 1 this is single shooting.
    """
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
    """Minimum-norm Newton updates until |F| < tolerance. Returns (free variables, |F| history, converged)."""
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
    """Correct one state and the period. Returns (state, period, |F| history, converged)."""
    free_variables = np.append(state, period)
    solution, history, converged = newton(system, free_variables, 1, phase_index, state[phase_index])
    return solution[:6], solution[6], history, converged


def multiple_shooting(system, state, period, n_arcs, phase_index=1):
    """Correct n_arcs patch points and the period. Returns (patch points, period, |F| history, converged)."""
    _, path = propagate(system, state, period, n_points=n_arcs + 1)
    free_variables = np.append(path[:, :-1].T.ravel(), period)
    solution, history, converged = newton(system, free_variables, n_arcs, phase_index, state[phase_index])
    return solution[:-1].reshape(n_arcs, 6), solution[-1], history, converged


def pseudo_arclength(system, point, state, period, step, n_members, phase_index=1, n_arcs=1):
    """Continue a family away from an equilibrium point, starting from one periodic orbit. Returns a list of (state, period).

    Predictor: step along the family tangent, the null space of DF.
    Corrector: Newton on F plus the pseudo-arclength constraint (V - V_previous) . tangent = step.
    If the corrector fails, the step is halved and tried again.
    """
    phase_value = state[phase_index]
    _, path = propagate(system, state, period, n_points=n_arcs + 1)
    free_variables = np.append(path[:, :-1].T.ravel(), period)
    free_variables, _, _ = newton(system, free_variables, n_arcs, phase_index, phase_value)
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
