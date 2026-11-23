import numpy as np


def wrap_degrees(angle): # maps any angle to the range [-180, 180) degrees
    return -((-np.asarray(angle) + 180.0) % 360.0 - 180.0)


def resonant_angle(lam, lam_jupiter): # radians!!!
    return wrap_degrees(np.degrees(lam) - np.degrees(lam_jupiter))


def classify_tadpole(sigma): #retrns 4 5 or 0 for tadpole, horseshoe, or neither
    sigma = np.asarray(sigma)
    if sigma.min() > 0.0 and sigma.max() < 180.0:
        return 4
    if sigma.max() < 0.0 and sigma.min() > -180.0:
        return 5
    return 0


def libration_amplitude(sigma):
    sigma = np.asarray(sigma)
    return 0.5 * (sigma.max() - sigma.min())


def libration_period(time, sigma):
    time, sigma = np.asarray(time), np.asarray(sigma)
    centred = sigma - sigma.mean()
    upward = np.nonzero((centred[:-1] < 0.0) & (centred[1:] >= 0.0))[0]
    if upward.size < 2:
        return np.nan
    fraction = -centred[upward] / (centred[upward + 1] - centred[upward])
    crossings = time[upward] + fraction * (time[upward + 1] - time[upward])
    return np.mean(np.diff(crossings))


def ratio_with_error(n4, n5): # N4/N5 with its poisson error, sigma_R = R sqrt(1/N4 + 1/N5)
    if n5 == 0:
        return np.inf, np.inf
    if n4 == 0:
        return 0.0, 0.0
    ratio = n4 / n5
    return ratio, ratio * np.sqrt(1.0 / n4 + 1.0 / n5)