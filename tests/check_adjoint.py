"""Перевірка правильності спряженої системи dλ/dt = −∂H/∂x.

Параметри моделі тут умовні: перевіряються самі формули, а не конкретний випадок.

Похідна функціонала J за напрямком збурення керування обчислюється двома способами:
  1) чисельно (скінченні різниці);
  2) через спряжені змінні: dJ = ∫ ∂H/∂u · δu dt.
Якщо спряжена система виведена правильно, результати збігаються.
Запуск: python tests/check_adjoint.py
"""
import os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from seiz_control.model import Params, initial_state, simulate
from seiz_control.control import ControlSettings, solve_adjoint, cost

prm = Params(1.2, 1.2, 0.16, 0.16, 0.3, 0.05)
x0 = initial_state(14, 4468)
cs = ControlSettings(T=89, dt=0.05)
t = np.linspace(0, cs.T, int(round(cs.T / cs.dt)) + 1)
u1 = 0.1 + 0.05 * np.sin(t / 10)
u2 = 0.02 + 0.01 * np.cos(t / 7)
_, X = simulate(prm, x0, cs.T, cs.dt, u1, u2)
L = solve_adjoint(t, X, prm, cs.A, u1, u2)

for name, du in [("u1", 0.01 * np.exp(-((t - 20) / 8) ** 2)),
                 ("u2", 0.005 * np.exp(-((t - 10) / 5) ** 2))]:
    Js = []
    for sign in (1, -1):
        a = u1 + sign * du if name == "u1" else u1
        b = u2 + sign * du if name == "u2" else u2
        _, Xs = simulate(prm, x0, cs.T, cs.dt, a, b)
        Js.append(cost(t, Xs, a, b, cs))
    fd = (Js[0] - Js[1]) / 2
    dH = (cs.B1 * u1 - (L[:, 2] - L[:, 3]) * X[:, 2]) if name == "u1" \
        else (cs.B2 * u2 - (L[:, 0] - L[:, 3]) * X[:, 0])
    an = np.trapezoid(dH * du, t)
    err = abs(fd - an) / abs(fd)
    print(f"{name}: скінченні різниці = {fd:.6f}, через спряжену систему = {an:.6f}, "
          f"відносна похибка = {100 * err:.2f} %  {'OK' if err < 0.01 else 'ПОМИЛКА'}")
