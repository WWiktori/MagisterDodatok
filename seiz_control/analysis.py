"""Порівняння стратегій протидії та аналіз чутливості (п. 2.7)."""
from dataclasses import replace
import numpy as np

from .model import Params, simulate
from .control import ControlSettings, optimal_control, evaluate, grid_settings

GREEK = {"beta": "β", "b": "b", "p": "p", "l": "l", "rho": "ρ", "eps": "ε"}


def strategy_metrics(t, X, J, N, prm: Params, u1, u2):
    s, i, z = X[:, 0], X[:, 2], X[:, 3]
    I = i * N
    return {"I_max": float(I.max()),                  # пікова кількість поширювачів
            "t_peak": float(t[int(I.argmax())]),
            "I_total": float(np.trapezoid(I, t)),     # сумарна кількість ∫ I dt (користувач·год)
            "Z_final": float(z[-1] * N),
            "J": float(J),
            # звідки з'явилися скептики: навчання медіаграмотності (u2·S),
            # спростування (u1·I) і контакти зі скептиками (l·b·S·Z/N)
            "Z_from_u2": float(np.trapezoid(u2 * s, t) * N),
            "Z_from_u1": float(np.trapezoid(u1 * i, t) * N),
            "Z_from_contacts": float(np.trapezoid(prm.l * prm.b * s * z, t) * N)}


def gain(x_const, x_opt):
    """Виграш оптимальної стратегії відносно сталої, %."""
    return float(100.0 * (x_const - x_opt) / x_const) if x_const else 0.0


def compare(prm: Params, x0, N, cs: ControlSettings):
    """Три стратегії: без протидії, стала інтенсивність, оптимальна.

    Стала стратегія має ті самі середні (а отже й сумарні) інтенсивності заходів,
    що й оптимальна: ū = (1/T)·∫ u*(t) dt.
    """
    cs = grid_settings(prm, cs)
    opt = optimal_control(prm, x0, cs)
    n = len(opt.t)
    zero = np.zeros(n)
    u1c = np.full(n, np.trapezoid(opt.u1, opt.t) / cs.T)
    u2c = np.full(n, np.trapezoid(opt.u2, opt.t) / cs.T)

    t, X0, J0 = evaluate(prm, x0, cs, zero, zero)
    _, Xc, Jc = evaluate(prm, x0, cs, u1c, u2c)

    res = {
        "none": {"X": X0, "u1": zero, "u2": zero, **strategy_metrics(t, X0, J0, N, prm, zero, zero)},
        "constant": {"X": Xc, "u1": u1c, "u2": u2c, **strategy_metrics(t, Xc, Jc, N, prm, u1c, u2c)},
        "optimal": {"X": opt.X, "u1": opt.u1, "u2": opt.u2, "Lam": opt.Lam,
                    **strategy_metrics(t, opt.X, opt.J, N, prm, opt.u1, opt.u2)},
    }
    res["gain_vs_constant_%"] = {k: gain(res["constant"][k], res["optimal"][k])
                                 for k in ("I_max", "I_total", "J")}
    res["gain_vs_none_%"] = {k: gain(res["none"][k], res["optimal"][k])
                             for k in ("I_max", "I_total")}
    res["t"] = t
    res["opt_info"] = {"iterations": opt.iterations, "converged": opt.converged,
                       "omega_final": opt.omega_final, "dt": cs.dt,
                       "mean_u1": float(u1c[0]), "mean_u2": float(u2c[0])}
    return res


def _row(label, r):
    return {"case": label,
            "I_max_opt": r["optimal"]["I_max"], "I_max_const": r["constant"]["I_max"],
            "I_total_opt": r["optimal"]["I_total"], "I_total_const": r["constant"]["I_total"],
            "gain_I_max_%": r["gain_vs_constant_%"]["I_max"],
            "gain_I_total_%": r["gain_vs_constant_%"]["I_total"],
            "gain_J_%": r["gain_vs_constant_%"]["J"],
            "mean_u1": r["opt_info"]["mean_u1"], "mean_u2": r["opt_info"]["mean_u2"],
            "iterations": r["opt_info"]["iterations"], "converged": r["opt_info"]["converged"]}


def sensitivity(prm: Params, x0, N, cs: ControlSettings, extra=()):
    """Виграш оптимальної стратегії при зміні вартостей, обмежень і параметрів моделі.

    extra — додаткові випадки (назва, параметри, x0, N), наприклад з повторним калібруванням.
    """
    cases = [("базовий випадок", prm, x0, N, cs)]
    for k in (0.5, 2.0):
        kk = f"{k:g}".replace(".", ",")
        cases.append((f"B₁ × {kk}", prm, x0, N, replace(cs, B1=cs.B1 * k)))
        cases.append((f"B₂ × {kk}", prm, x0, N, replace(cs, B2=cs.B2 * k)))
    cases.append(("u₁max × 0,5", prm, x0, N, replace(cs, u1_max=cs.u1_max * 0.5)))
    cases.append(("u₂max × 0,5", prm, x0, N, replace(cs, u2_max=cs.u2_max * 0.5)))
    for name in ("beta", "b", "p"):
        for k in (0.8, 1.2):
            v = getattr(prm, name) * k
            if name == "p":
                v = min(v, 1.0)
            cases.append((f"{GREEK[name]} × {str(k).replace('.', ',')}",
                          replace(prm, **{name: v}), x0, N, cs))
    for label, pr, x, n_, in extra:
        cases.append((label, pr, x, n_, cs))
    return [_row(label, compare(pr, x, n_, c)) for label, pr, x, n_, c in cases]


def details(res, prm: Params, x0, N, cs: ControlSettings):
    """Додаткові характеристики розв'язків для опису результатів (розділ 3).

    Сценарій без протидії розв'язується на дрібній сітці (крок 0,005 год),
    щоб точно визначити моменти досягнення порогів.
    """
    tf, Xf = simulate(prm, x0, cs.T, 0.005)
    S, E, I = Xf[:, 0] * N, Xf[:, 1] * N, Xf[:, 2] * N

    def first_time(y, level):
        """Перший момент, коли y досягає рівня level (лінійна інтерполяція між вузлами)."""
        k = int(np.argmax(y >= level))
        if k == 0:
            return float(tf[0])
        return float(tf[k - 1] + (level - y[k - 1]) / (y[k] - y[k - 1]) * (tf[k] - tf[k - 1]))

    no_control = {"t_I_half": first_time(I, 0.5 * I[-1]), "t_I_90": first_time(I, 0.9 * I[-1]),
                  "t_S_below_1pct": first_time(-S, -0.01 * N),
                  "E_max": float(E.max()), "t_E_max": float(tf[int(E.argmax())])}

    t, opt = res["t"], res["optimal"]
    u1, u2 = opt["u1"], opt["u2"]

    def share(u, h):
        m = t <= h + 1e-9
        return float(np.trapezoid(u[m], t[m]) / np.trapezoid(u, t))

    at_max = np.where(u2 >= cs.u2_max - 1e-9)[0]
    active = np.where(u2 > 0.01 * cs.u2_max)[0]
    optimal = {"u1_start": float(u1[0]), "u1_max": float(u1.max()), "t_u1_max": float(t[int(u1.argmax())]),
               "u2_at_max_until": float(t[at_max.max()]) if at_max.size else 0.0,
               "u2_below_1pct_after": float(t[active.max()]) if active.size else 0.0,
               "share_u2_first_1h": share(u2, 1), "share_u1_first_24h": share(u1, 24),
               "Z_share_at_3h": float(opt["X"][int(np.argmin(np.abs(t - 3))), 3])}
    return {"no_control": no_control, "optimal": optimal}
