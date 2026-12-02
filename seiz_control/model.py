"""Модель SEIZ (1.1)–(1.4) та керована модель SEIZ (1.6)–(1.8).

Стан зберігається в частках аудиторії: s + e + i + z = 1,
тому N у знаменниках дорівнює 1. Абсолютні значення = частка · N.
Одиниця часу — година.
"""
from dataclasses import dataclass, astuple
import numpy as np


@dataclass
class Params:
    beta: float   # β — частота контактів з поширювачами, 1/год
    b: float      # b — частота контактів зі скептиками, 1/год
    p: float      # p — частка тих, хто після контакту з поширювачем одразу почне поширювати
    l: float      # l — частка тих, хто після контакту зі скептиком стане скептиком
    rho: float    # ρ — перехід E→I через повторний контакт з поширювачем, 1/год
    eps: float    # ε — самостійний перехід E→I, 1/год

    NAMES = ("beta", "b", "p", "l", "rho", "eps")

    def as_array(self):
        return np.array(astuple(self), dtype=float)

    @classmethod
    def from_array(cls, a):
        return cls(*map(float, a))


def rhs(x, prm: Params, u1=0.0, u2=0.0):
    """Праві частини керованої моделі (1.6)–(1.8). При u1 = u2 = 0 — модель (1.1)–(1.4)."""
    s, e, i, z = x
    inf = prm.beta * s * i          # контакти S з I
    sk = prm.b * s * z              # контакти S з Z
    ds = -inf - sk - u2 * s
    de = (1 - prm.p) * inf + (1 - prm.l) * sk - prm.rho * e * i - prm.eps * e
    di = prm.p * inf + prm.rho * e * i + prm.eps * e - u1 * i
    dz = prm.l * sk + u1 * i + u2 * s
    return np.array([ds, de, di, dz])


def simulate(prm: Params, x0, T: float, dt: float, u1=None, u2=None):
    """Інтегрування методом Рунге–Кутти 4-го порядку.

    u1, u2 — масиви значень керувань у вузлах сітки (або None = 0).
    Повертає (t, X), де X має розмір (кількість вузлів, 4).
    """
    n = int(round(T / dt))
    t = np.linspace(0.0, T, n + 1)
    u1 = np.zeros(n + 1) if u1 is None else np.asarray(u1, float)
    u2 = np.zeros(n + 1) if u2 is None else np.asarray(u2, float)
    X = np.empty((n + 1, 4))
    X[0] = x0
    for k in range(n):
        a1, a2 = u1[k], u2[k]
        m1, m2 = 0.5 * (u1[k] + u1[k + 1]), 0.5 * (u2[k] + u2[k + 1])
        b1, b2 = u1[k + 1], u2[k + 1]
        x = X[k]
        k1 = rhs(x, prm, a1, a2)
        k2 = rhs(x + 0.5 * dt * k1, prm, m1, m2)
        k3 = rhs(x + 0.5 * dt * k2, prm, m1, m2)
        k4 = rhs(x + dt * k3, prm, b1, b2)
        X[k + 1] = x + dt / 6.0 * (k1 + 2 * k2 + 2 * k3 + k4)
    return t, X


def initial_state(I0: float, N: float, Z0: float = 0.0):
    """S(0) = N − I0 − Z0, E(0) = 0, I(0) = I0, Z(0) = Z0 (у частках)."""
    i0, z0 = I0 / N, Z0 / N
    return np.array([1.0 - i0 - z0, 0.0, i0, z0])
