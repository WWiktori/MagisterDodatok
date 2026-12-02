"""Перевірки результатів розрахунку (п. 2.8 роботи).

Запуск після main.py:  python tests/check_results.py <папка результатів>

1) відтворення основного порівняння стратегій за параметрами з results.json;
2) збереження чисельності аудиторії: s + e + i + z = 1 (S + E + I + Z = N);
3) крок інтегрування: розрахунок з удвічі меншим кроком;
4) збіжність методу прямого–зворотного проходу в усіх розрахунках;
5) прискорення одночасного (векторизованого) розрахунку моделі для 90 кандидатів.
Результати друкуються і зберігаються у файл checks.json у папці результатів.
"""
import json
import os
import sys
import time
from dataclasses import replace

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import pandas as pd

from seiz_control.model import Params, initial_state
from seiz_control.calibration import BOUNDS, curves, model_curve
from seiz_control.control import ControlSettings
from seiz_control.analysis import compare

out = sys.argv[1] if len(sys.argv) > 1 else "results"
R = json.load(open(os.path.join(out, "results.json"), encoding="utf-8"))
D = R["data"]
prm = Params(**R["parameters"])
N, I0, Z0 = D["N"], D["I0"], D["Z0"]
x0 = initial_state(I0, N, Z0)
cs = ControlSettings(**R["control_settings"])
C = {}

# 1. відтворення основного порівняння
res = compare(prm, x0, N, cs)
C["reproduced"] = all(abs(res[k][m] - R["strategies"][k][m]) <= 1e-9 * max(1.0, abs(R["strategies"][k][m]))
                      for k in ("none", "constant", "optimal") for m in ("I_max", "I_total", "J"))

# 2. збереження чисельності
C["mass_error_max"] = max(float(np.max(np.abs(res[k]["X"].sum(axis=1) - 1.0)))
                          for k in ("none", "constant", "optimal"))

# 3. удвічі менший крок
fit1 = model_curve(prm, N, I0, Z0, int(cs.T) + 1, dt=0.05)
fit2 = model_curve(prm, N, I0, Z0, int(cs.T) + 1, dt=0.025)
C["half_step_curve_change_max"] = float(np.max(np.abs(fit1 - fit2)))
res2 = compare(prm, x0, N, replace(cs, dt=cs.dt / 2))
C["half_step_gain_change_max_pp"] = max(abs(res["gain_vs_constant_%"][k] - res2["gain_vs_constant_%"][k])
                                        for k in ("I_max", "I_total", "J"))

# 4. збіжність у всіх розрахунках (кількість ітерацій записана в файлах результатів)
runs = [("основний", R["optimization"]["iterations"], R["optimization"]["converged"], False)]
for name, col in (("profile_l.csv", "l"), ("sensitivity.csv", "case"), ("cascades.csv", "rank")):
    p = os.path.join(out, name)
    if os.path.exists(p):
        df = pd.read_csv(p)
        for _, r in df.iterrows():
            same = False                       # чи збігається розрахунок з основним
            if name == "profile_l.csv":
                same = all(abs(r[k] - getattr(prm, k)) < 1e-12 for k in ("beta", "b", "p", "rho", "eps")) \
                       and abs(r["l"] - prm.l) < 1e-12
            elif name == "sensitivity.csv":
                same = r["case"] == "базовий випадок"
            else:
                same = int(r["story_id"]) == int(D["story_id"])
            runs.append((f"{name}: {r[col]}", int(r["iterations"]), bool(r["converged"]), same))
its = [r[1] for r in runs]
C["control_runs"] = len(runs)
C["control_runs_distinct"] = len(runs) - sum(r[3] for r in runs)
C["iterations_min"], C["iterations_max"] = int(min(its)), int(max(its))
C["all_converged"] = all(r[2] for r in runs)

# 5. одночасний розрахунок моделі для 90 кандидатів і по одному
rng = np.random.default_rng(0)
th = np.array([rng.uniform(lo, hi, 90) for lo, hi in BOUNDS])
t0 = time.perf_counter(); curves(th, I0 / N, Z0 / N, int(cs.T) + 1); tv = time.perf_counter() - t0
t0 = time.perf_counter()
for k in range(th.shape[1]):
    curves(th[:, k], I0 / N, Z0 / N, int(cs.T) + 1)
C["vectorized_speedup"] = (time.perf_counter() - t0) / tv

json.dump(C, open(os.path.join(out, "checks.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=2)
print(f"1) основне порівняння відтворено: {C['reproduced']}")
print(f"2) найбільше відхилення s + e + i + z від 1: {C['mass_error_max']:.1e}")
print(f"3) удвічі менший крок: крива I(t) змінилася не більше ніж на {C['half_step_curve_change_max']:.4f} "
      f"користувача, виграш – не більше ніж на {C['half_step_gain_change_max_pp']:.5f} п.п.")
print(f"4) розрахунків керування: {C['control_runs']} (різних: {C['control_runs_distinct']}); "
      f"ітерацій: {C['iterations_min']}–{C['iterations_max']}; усі зійшлися: {C['all_converged']}")
print(f"5) одночасний розрахунок 90 кандидатів швидший у {C['vectorized_speedup']:.0f} разів")
