"""Оптимальне керування керованою моделлю SEIZ (п. 1.7).

Функціонал (1.9):  J = ∫ [A·i + ½·B1·u1² + ½·B2·u2²] dt → min.
Умови оптимальності отримано методом множників Лагранжа:
спряжена система dλ/dt = −∂H/∂x, умови λ(T) = 0,
оптимальні керування (1.10)–(1.11). Розв'язок — метод прямого–зворотного проходу.
"""
from dataclasses import dataclass, replace
import numpy as np

from .model import Params, simulate


@dataclass
class ControlSettings:
    T: float = 72.0        # горизонт планування, год
    dt: float = 0.05       # найбільший крок сітки, год (див. grid_settings)
    A: float = 1.0         # вага шкоди від поширювачів
    B1: float = 0.5        # вартість спростування
    B2: float = 5.0        # вартість навчання медіаграмотності
    u1_max: float = 0.5    # максимальна інтенсивність спростування, 1/год
    u2_max: float = 0.1    # максимальна інтенсивність навчання медіаграмотності, 1/год
    tol: float = 1e-3      # точність δ: допустима середня різниця планів, частка від u_max
    max_iter: int = 1000
    omega0: float = 0.5    # початкова вага нового плану при усередненні


@dataclass
class ControlResult:
    t: np.ndarray
    X: np.ndarray          # стан (частки): s, e, i, z
    Lam: np.ndarray        # множники Лагранжа (спряжені змінні): λS, λE, λI, λZ
    u1: np.ndarray
    u2: np.ndarray
    J: float
    iterations: int
    converged: bool
    omega_final: float = 0.5


def adjoint_rhs(lam, x, prm: Params, A, u1, u2):
    """Права частина спряженої системи dλ/dt = −∂H/∂x."""
    lS, lE, lI, lZ = lam
    s, e, i, z = x
    g_inf = lS - (1 - prm.p) * lE - prm.p * lI   # g1 — множник при контакті S–I
    g_sk = lS - (1 - prm.l) * lE - prm.l * lZ    # g2 — множник при контакті S–Z
    dlS = g_inf * prm.beta * i + g_sk * prm.b * z + (lS - lZ) * u2
    dlE = (lE - lI) * (prm.rho * i + prm.eps)
    dlI = -A + g_inf * prm.beta * s + (lE - lI) * prm.rho * e + (lI - lZ) * u1
    dlZ = g_sk * prm.b * s
    return np.array([dlS, dlE, dlI, dlZ])


def solve_adjoint(t, X, prm, A, u1, u2):
    """Інтегрування спряженої системи назад у часі (RK4) з λ(T) = 0."""
    n = len(t) - 1
    dt = t[1] - t[0]
    Lam = np.zeros((n + 1, 4))
    for k in range(n, 0, -1):
        lam = Lam[k]
        xm = 0.5 * (X[k] + X[k - 1])
        u1m, u2m = 0.5 * (u1[k] + u1[k - 1]), 0.5 * (u2[k] + u2[k - 1])
        k1 = adjoint_rhs(lam, X[k], prm, A, u1[k], u2[k])
        k2 = adjoint_rhs(lam - 0.5 * dt * k1, xm, prm, A, u1m, u2m)
        k3 = adjoint_rhs(lam - 0.5 * dt * k2, xm, prm, A, u1m, u2m)
        k4 = adjoint_rhs(lam - dt * k3, X[k - 1], prm, A, u1[k - 1], u2[k - 1])
        Lam[k - 1] = lam - dt / 6.0 * (k1 + 2 * k2 + 2 * k3 + k4)
    return Lam


def characterize(X, Lam, cs: ControlSettings):
    """Оптимальні керування (1.10)–(1.11)."""
    s, i = X[:, 0], X[:, 2]
    lS, lI, lZ = Lam[:, 0], Lam[:, 2], Lam[:, 3]
    u1 = np.clip((lI - lZ) * i / cs.B1, 0.0, cs.u1_max)
    u2 = np.clip((lS - lZ) * s / cs.B2, 0.0, cs.u2_max)
    return u1, u2


def cost(t, X, u1, u2, cs: ControlSettings):
    """Значення функціонала J (1.9), метод трапецій."""
    integrand = cs.A * X[:, 2] + 0.5 * cs.B1 * u1 ** 2 + 0.5 * cs.B2 * u2 ** 2
    return float(np.trapezoid(integrand, t))


def grid_settings(prm: Params, cs: ControlSettings) -> ControlSettings:
    """Крок сітки Δt = 1/m год, де m — ціле, Δt ≤ cs.dt і Δt·(найбільша швидкість) ≤ 1.

    Так у вузлах сітки завжди є цілі години, а метод Рунге–Кутти лишається точним
    навіть для дуже швидких каскадів.
    """
    rate = max(prm.beta, prm.b, prm.rho, prm.eps, cs.u1_max, cs.u2_max, 1.0)
    m = int(np.ceil(max(1.0 / cs.dt, rate)))
    return replace(cs, dt=1.0 / m)


def optimal_control(prm: Params, x0, cs: ControlSettings) -> ControlResult:
    """Метод прямого–зворотного проходу (п. 1.7.3).

    На кожній ітерації: прямий прохід (модель від 0 до T), зворотний прохід
    (спряжена система від T до 0), новий план за формулами (1.10)–(1.11) і
    усереднення з попереднім: u ← (1 − ω)·u + ω·u_нов. Якщо відхилення нового плану
    від поточного зростає (план «гойдається»), вага ω зменшується.
    Зупинка — коли для кожного керування середня за часом різниця між планом за
    формулами і поточним планом не перевищує tol·u_max (0,1 % від найбільшої
    допустимої інтенсивності).
    """
    n = int(round(cs.T / cs.dt))
    u1 = np.zeros(n + 1)
    u2 = np.zeros(n + 1)
    omega, prev_res = cs.omega0, np.inf
    converged = False
    for it in range(1, cs.max_iter + 1):
        t, X = simulate(prm, x0, cs.T, cs.dt, u1, u2)   # прямий прохід
        Lam = solve_adjoint(t, X, prm, cs.A, u1, u2)     # зворотний прохід
        u1_new, u2_new = characterize(X, Lam, cs)        # формули (1.10)–(1.11)
        # середня різниця нового і поточного плану, частка від u_max
        d1 = np.mean(np.abs(u1_new - u1)) / cs.u1_max
        d2 = np.mean(np.abs(u2_new - u2)) / cs.u2_max
        if d1 <= cs.tol and d2 <= cs.tol:                # критерій зупинки
            converged = True
            u1, u2 = u1_new, u2_new
            break
        res_norm = d1 + d2
        if res_norm > prev_res:                          # план «гойдається»
            omega = max(0.02, 0.7 * omega)
        prev_res = res_norm
        u1 = (1 - omega) * u1 + omega * u1_new           # усереднення з попереднім
        u2 = (1 - omega) * u2 + omega * u2_new
    t, X = simulate(prm, x0, cs.T, cs.dt, u1, u2)
    Lam = solve_adjoint(t, X, prm, cs.A, u1, u2)
    return ControlResult(t, X, Lam, u1, u2, cost(t, X, u1, u2, cs), it, converged, omega)


def evaluate(prm: Params, x0, cs: ControlSettings, u1, u2):
    """Моделювання та J для довільної заданої стратегії."""
    t, X = simulate(prm, x0, cs.T, cs.dt, u1, u2)
    return t, X, cost(t, X, u1, u2, cs)
