"""Оцінювання параметрів моделі SEIZ (п. 1.5.3, формула 1.5).

L(θ) = (1/T)·Σ_{t=1..T} [N·i(t;θ) − Obs(t)]² → min, θ = (β, b, p, l, ρ, ε).
Мінімізація — метод диференціальної еволюції. Модель для всіх кандидатів популяції
інтегрується одночасно (векторизовано), що прискорює розрахунок у десятки разів.
"""
from dataclasses import dataclass
import numpy as np
from scipy.optimize import differential_evolution

from .model import Params

# Межі параметрів (β, b, p, l, ρ, ε); швидкості — на годину
BOUNDS = [(0.01, 30.0), (0.0, 30.0), (0.0, 1.0), (0.0, 1.0), (0.0, 30.0), (0.0, 5.0)]
NAMES = ("beta", "b", "p", "l", "rho", "eps")
MAXITER = 200          # найбільша кількість поколінь диференціальної еволюції


def curves(theta, i0, z0, n_hours, dt=0.05):
    """Частка поширювачів i(t) у вузлах t = 0, 1, ..., n_hours−1.

    theta — масив форми (6,) або (6, S): S наборів параметрів рахуються одночасно (RK4).
    Повертає масив форми (n_hours, S).
    """
    th = np.asarray(theta, float).reshape(6, -1)
    beta, b, p, l, rho, eps = th
    S = th.shape[1]
    s = np.full(S, 1.0 - i0 - z0)
    e = np.zeros(S)
    i = np.full(S, i0)
    z = np.full(S, z0)
    steps = int(round(1.0 / dt))

    def f(s, e, i, z):
        inf = beta * s * i
        sk = b * s * z
        return (-inf - sk,
                (1 - p) * inf + (1 - l) * sk - rho * e * i - eps * e,
                p * inf + rho * e * i + eps * e,
                l * sk)

    out = [i.copy()]
    with np.errstate(all="ignore"):
        for _ in range(n_hours - 1):
            for _ in range(steps):
                k1 = f(s, e, i, z)
                k2 = f(s + .5 * dt * k1[0], e + .5 * dt * k1[1], i + .5 * dt * k1[2], z + .5 * dt * k1[3])
                k3 = f(s + .5 * dt * k2[0], e + .5 * dt * k2[1], i + .5 * dt * k2[2], z + .5 * dt * k2[3])
                k4 = f(s + dt * k3[0], e + dt * k3[1], i + dt * k3[2], z + dt * k3[3])
                s = s + dt / 6 * (k1[0] + 2 * k2[0] + 2 * k3[0] + k4[0])
                e = e + dt / 6 * (k1[1] + 2 * k2[1] + 2 * k3[1] + k4[1])
                i = i + dt / 6 * (k1[2] + 2 * k2[2] + 2 * k3[2] + k4[2])
                z = z + dt / 6 * (k1[3] + 2 * k2[3] + 2 * k3[3] + k4[3])
            out.append(i.copy())
    return np.array(out)


def model_curve(prm: Params, N, I0, Z0, n_hours, dt=0.05):
    """Модельна кількість поширювачів N·I(t) у годинах 0..n_hours−1."""
    return N * curves(prm.as_array(), I0 / N, Z0 / N, n_hours, dt)[:, 0]


def metrics(y, yhat):
    """RMSE, MAE, MAPE та RMSE у відсотках від максимуму даних."""
    y, yhat = np.asarray(y, float), np.asarray(yhat, float)
    err = y - yhat
    rmse = float(np.sqrt(np.mean(err ** 2)))
    return {"RMSE": rmse,
            "MAE": float(np.mean(np.abs(err))),
            "MAPE_%": float(100 * np.mean(np.abs(err) / np.maximum(np.abs(y), 1e-9))),
            "RMSE_norm_%": float(100 * rmse / np.max(np.abs(y)))}


@dataclass
class CalibrationResult:
    params: Params
    loss: float
    fit: np.ndarray       # модельна крива на всьому проміжку 0..T
    metrics: dict         # метрики на годинах калібрування 1..fit_hours
    generations: int


def calibrate(obs, N, I0, Z0, fit_hours=None, seed=42, maxiter=None, popsize=15,
              tol=1e-8, dt=0.05, fixed=None):
    """Мінімізація L(θ) методом диференціальної еволюції.

    obs — Obs(t) для t = 0..T; fit_hours — скільки перших годин використовувати
    (для перевірки прогнозу), за замовчуванням — усі T годин;
    fixed — словник параметрів із фіксованими значеннями, наприклад {"l": 0.8}
    (використовується для профілю за параметром l).
    """
    maxiter = MAXITER if maxiter is None else maxiter
    obs = np.asarray(obs, float)
    T = len(obs) - 1
    n = T if fit_hours is None else int(fit_hours)
    target = obs[1:n + 1]
    i0, z0 = I0 / N, Z0 / N
    fixed = fixed or {}
    free = [k for k, name in enumerate(NAMES) if name not in fixed]
    bounds = [BOUNDS[k] for k in free]

    def full(x):
        x = np.asarray(x, float).reshape(len(free), -1)
        th = np.empty((6, x.shape[1]))
        th[free] = x
        for name, v in fixed.items():
            th[NAMES.index(name)] = v
        return th

    def loss(x):
        x = np.asarray(x, float)
        y = N * curves(full(x), i0, z0, n + 1, dt)[1:]    # години 1..n
        L = np.mean((y - target[:, None]) ** 2, axis=0)
        L[~np.isfinite(L)] = 1e30
        return L if x.ndim == 2 else float(L[0])

    res = differential_evolution(loss, bounds, seed=seed, maxiter=maxiter, popsize=popsize,
                                 tol=tol, polish=True, vectorized=True, updating="deferred")
    prm = Params.from_array(full(res.x)[:, 0])
    fit = model_curve(prm, N, I0, Z0, T + 1, dt)
    return CalibrationResult(prm, float(res.fun), fit, metrics(target, fit[1:n + 1]), int(res.nit))
