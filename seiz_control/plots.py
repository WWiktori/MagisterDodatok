"""Графіки для розділу 3 магістерської роботи.

Назва файла відповідає номеру рисунка: fig3_6_… — рис. 3.6. Підписи рисунків — у тексті роботи.
"""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import ScalarFormatter

plt.rcParams.update({"font.size": 11, "axes.grid": True, "grid.alpha": 0.3,
                     "figure.dpi": 150, "savefig.bbox": "tight", "savefig.dpi": 200})

C_NONE, C_CONST, C_OPT = "#7f7f7f", "#1f6fb4", "#c8371d"
C_GROUPS = [("S – не бачили повідомлення", "#2e8b57"), ("E – вагаються", "#e08a1e"),
            ("I – поширюють", C_OPT), ("Z – скептики", C_CONST)]


class _Comma(ScalarFormatter):
    """Десяткова кома в підписах осей."""
    def __call__(self, x, pos=None):
        return super().__call__(x, pos).replace(".", ",")


def _c(v, d=1):
    return f"{v:.{d}f}".replace(".", ",")


def _save(fig, out, name):
    for ax in fig.axes:
        for axis in (ax.xaxis, ax.yaxis):
            if type(axis.get_major_formatter()) is ScalarFormatter:
                axis.set_major_formatter(_Comma())
    path = os.path.join(out, name)
    fig.savefig(path)
    plt.close(fig)
    return path


def _legend_below(fig, ax, ncol):
    h, l = ax.get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=ncol, frameon=False, bbox_to_anchor=(0.5, 0.0))


def data_overview(summary, cas, out):
    """(а) розміри всіх неправдивих каскадів; (б) обраний каскад."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4))
    sizes = summary["users_T"].to_numpy()
    bins = np.logspace(0, np.log10(sizes.max() + 1), 25)
    ax1.hist(sizes, bins=bins, color="#9aa7b8", edgecolor="white")
    ax1.set_xscale("log")
    ax1.set_xlabel("Користувачів, що поширили чутку за 72 год")
    ax1.set_ylabel("Кількість чуток")
    ax1.set_title("(а) усі неправдиві чутки", fontsize=11)
    ax2.bar(cas.hours[1:], cas.new_per_hour[1:], color="#c9cfd8", label="нові поширювачі за годину (ліва шкала)")
    ax2.set_xlabel("Година від початкового твіту")
    ax2.set_ylabel("Нових поширювачів за годину")
    ax2b = ax2.twinx()
    ax2b.plot(cas.hours, cas.obs, color=C_OPT, lw=2, label="Obs(t) – накопичена кількість (права шкала)")
    ax2b.set_ylabel("Накопичена кількість поширювачів")
    ax2b.grid(False)
    h1, l1 = ax2.get_legend_handles_labels()
    h2, l2 = ax2b.get_legend_handles_labels()
    ax2.legend(h1 + h2, l1 + l2, loc="center right", fontsize=10)
    ax2.set_title("(б) обрана чутка", fontsize=11)
    return _save(fig, out, "fig3_1_data.png")


def calibration_fit(obs, fit, out):
    fig, ax = plt.subplots(figsize=(8, 4))
    h = np.arange(len(obs))
    ax.plot(h, obs, "o", ms=3.5, color="black", label="Obs(t) – дані")
    ax.plot(h, fit, color=C_OPT, lw=2, label="I(t) – модель SEIZ")
    ax.set_xlabel("Година"); ax.set_ylabel("Накопичена кількість поширювачів")
    ax.legend(loc="lower right")
    return _save(fig, out, "fig3_2_calibration.png")


def profile_l(rows, out):
    """Профіль за параметром l: похибка калібрування і виграш оптимальної стратегії."""
    fig, ax = plt.subplots(figsize=(8, 4))
    l = [r["l"] for r in rows]
    ax.plot(l, [r["RMSE_norm_%"] for r in rows], "o-", color="black", lw=2,
            label="похибка калібрування RMSE, % від max Obs(t) (ліва шкала)")
    ax.set_xlabel("Зафіксоване значення параметра l")
    ax.set_ylabel("RMSE, % від max Obs(t)")
    ax.set_ylim(0, max(r["RMSE_norm_%"] for r in rows) * 1.25)
    ax2 = ax.twinx()
    ax2.plot(l, [r["gain_I_total_%"] for r in rows], "s--", color=C_OPT, lw=2,
             label="виграш оптимальної стратегії над сталою, % (права шкала)")
    ax2.set_ylabel("Виграш, %"); ax2.set_ylim(0, 105); ax2.grid(False)
    h1, l1 = ax.get_legend_handles_labels(); h2, l2 = ax2.get_legend_handles_labels()
    fig.legend(h1 + h2, l1 + l2, loc="upper center", ncol=1, frameon=False, bbox_to_anchor=(0.5, 0.0))
    return _save(fig, out, "fig3_3_profile_l.png")


def validation(obs, fit, n_train, out):
    fig, ax = plt.subplots(figsize=(8, 4))
    h = np.arange(len(obs))
    ax.plot(h, obs, "o", ms=3.5, color="black", label="Obs(t) – дані")
    ax.plot(h, fit, color=C_CONST, lw=2, label=f"модель, відкалібрована за перші {n_train} год")
    ax.axvline(n_train, color="gray", ls="--")
    y = min(obs) + 0.1 * (max(obs) - min(obs))
    ax.text(n_train - 1, y, "калібрування", ha="right", color="gray")
    ax.text(n_train + 1, y, "прогноз", ha="left", color="gray")
    ax.set_xlabel("Година"); ax.set_ylabel("Накопичена кількість поширювачів")
    ax.legend(loc="center right")
    return _save(fig, out, "fig3_4_validation.png")


def groups(t, X, N, out, name="fig3_5_groups_no_control.png", zoom=12):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4))
    for ax, tmax in ((ax1, t[-1]), (ax2, zoom)):
        m = t <= tmax + 1e-9
        for k, (lab, c) in enumerate(C_GROUPS):
            ax.plot(t[m], X[m, k] * N, lw=2, color=c, label=lab)
        ax.set_xlabel("Година"); ax.set_ylabel("Кількість користувачів")
    ax1.set_title(f"(а) 0–{t[-1]:g} год", fontsize=11)
    ax2.set_title(f"(б) перші {zoom} год", fontsize=11)
    _legend_below(fig, ax1, 4)
    return _save(fig, out, name)


def controls(t, u1, u2, out, zoom=6):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4))
    for ax, tmax in ((ax1, t[-1]), (ax2, zoom)):
        m = t <= tmax + 1e-9
        ax.plot(t[m], u1[m], lw=2, color=C_OPT, label="u₁(t) – спростування")
        ax.plot(t[m], u2[m], lw=2, color=C_CONST, label="u₂(t) – навчання медіаграмотності")
        ax.set_xlabel("Година"); ax.set_ylabel("Інтенсивність, год⁻¹")
    ax1.set_title(f"(а) 0–{t[-1]:g} год", fontsize=11)
    ax2.set_title(f"(б) перші {zoom} год", fontsize=11)
    _legend_below(fig, ax1, 2)
    return _save(fig, out, "fig3_6_optimal_controls.png")


def comparison(t, res, N, out):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4))
    for key, lab, c in [("none", "без протидії", C_NONE),
                        ("constant", "стала інтенсивність", C_CONST),
                        ("optimal", "оптимальна стратегія", C_OPT)]:
        ax1.plot(t, res[key]["X"][:, 2] * N, lw=2, color=c, label=lab)
        if key != "none":
            ax2.plot(t, res[key]["X"][:, 2] * N, lw=2, color=c, label=lab)
    ax1.set_title("(а) усі сценарії", fontsize=11)
    ax2.set_title("(б) стала та оптимальна стратегії", fontsize=11)
    for ax in (ax1, ax2):
        ax.set_xlabel("Година"); ax.set_ylabel("Активні поширювачі I(t)")
    _legend_below(fig, ax1, 3)
    return _save(fig, out, "fig3_8_comparison.png")


def sensitivity_bars(rows, out):
    fig, ax = plt.subplots(figsize=(8, 5.5))
    labels = [r["case"].replace("0.5", "0,5") for r in rows]
    vals = [r["gain_I_total_%"] for r in rows]
    ax.barh(labels, vals, color=[C_OPT if i == 0 else "#9aa7b8" for i in range(len(rows))])
    ax.invert_yaxis()
    ax.set_xlim(0, 100)
    for y, v in enumerate(vals):
        ax.text(v - 1, y, _c(v), va="center", ha="right", fontsize=9, color="white")
    ax.set_xlabel("Виграш оптимальної стратегії над сталою за ∫I(t)dt, %")
    return _save(fig, out, "fig3_9_sensitivity.png")


def cascades_gain(rows, out):
    fig, ax = plt.subplots(figsize=(9, 4))
    labels = [str(i + 1) for i in range(len(rows))]
    vals = [r["gain_I_total_%"] for r in rows]
    ax.bar(labels, vals, color=C_OPT)
    for x, v in enumerate(vals):
        ax.text(x, v + 1, f"{v:.0f}", ha="center", fontsize=9)
    ax.set_ylim(0, 105)
    ax.set_xlabel("Номер чутки (за спаданням кількості поширювачів)")
    ax.set_ylabel("Виграш над сталою стратегією, %")
    return _save(fig, out, "fig3_10_cascades.png")
