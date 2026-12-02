"""Головна програма магістерської роботи.

Запуск на даних Twitter15/16:
    python main.py --data rumdetect2017               # оригінальний архів (twitter15/, twitter16/)
    python main.py --data папка_з_таблицями            # event_table_twitter15*.csv + *_label_All.txt
Запуск на тестових даних:
    python main.py --demo
"""
import argparse
import json
import os
import time
from dataclasses import replace

import numpy as np
import pandas as pd

from seiz_control.data import load_dataset, false_cascades, build_cascade
from seiz_control.model import initial_state, simulate
from seiz_control import calibration
from seiz_control.calibration import calibrate, metrics
from seiz_control.control import ControlSettings
from seiz_control.analysis import compare, sensitivity, details
from seiz_control import plots


def parse_args():
    ap = argparse.ArgumentParser(description="Оптимальне керування протидією дезінформації (SEIZ)")
    ap.add_argument("--data", help="папка з даними Twitter15/16")
    ap.add_argument("--demo", action="store_true", help="згенерувати тестові дані")
    ap.add_argument("--out", default="results", help="папка для результатів")
    ap.add_argument("--story", type=int, help="id чутки (за замовчуванням — найбільший неправдивий каскад)")
    ap.add_argument("--hours", type=int, default=72, help="довжина проміжку T, год")
    ap.add_argument("--train", type=int, default=48, help="годин для калібрування під час перевірки прогнозу")
    ap.add_argument("--z0", type=float, default=1.0, help="початкова кількість скептиків Z(0)")
    ap.add_argument("--A", type=float, default=1.0)
    ap.add_argument("--B1", type=float, default=0.5)
    ap.add_argument("--B2", type=float, default=5.0)
    ap.add_argument("--u1max", type=float, default=0.5)
    ap.add_argument("--u2max", type=float, default=0.1)
    ap.add_argument("--cascades", type=int, default=10, help="скільки найбільших чуток перевірити")
    ap.add_argument("--maxiter", type=int, default=200, help="поколінь диференціальної еволюції")
    ap.add_argument("--no-sensitivity", action="store_true")
    return ap.parse_args()


def fmt_params(p):
    return ", ".join(f"{k}={v:.4f}" for k, v in p.__dict__.items())


def main():
    a = parse_args()
    calibration.MAXITER = a.maxiter
    os.makedirs(a.out, exist_ok=True)
    t0 = time.time()

    # ---- 1. Дані -------------------------------------------------------
    if a.demo:
        from seiz_control.demo_data import make_demo_dataset
        a.data = make_demo_dataset(os.path.join(a.out, "demo_data"))
        print("Увага: використовуються ТЕСТОВІ дані, а не реальний датасет.")
    if not a.data:
        raise SystemExit("Вкажіть --data <папка з Twitter15/16> або --demo")
    events, labels = load_dataset(a.data)
    summary = false_cascades(events, a.hours)
    summary.to_csv(os.path.join(a.out, "false_cascades.csv"), index=False)
    lab_counts = labels.groupby(["dataset", "label"]).size().unstack(fill_value=0)
    if a.story:
        row = summary[summary.story_id == a.story].iloc[0]
    else:
        row = summary.iloc[0]
    cas = build_cascade(events, row.dataset, int(row.story_id), a.hours, a.z0)
    print(f"[1] Неправдивих чуток: {len(summary)}; обрано {cas.dataset}/{cas.story_id}: "
          f"{int(cas.obs[-1])} користувачів за {a.hours} год; N = {cas.N:.0f}, "
          f"I(0) = {cas.I0:.0f}, Z(0) = {cas.Z0:g}")

    # ---- 2. Калібрування на всьому проміжку ----------------------------
    x0 = initial_state(cas.I0, cas.N, cas.Z0)
    cs = ControlSettings(T=float(a.hours), A=a.A, B1=a.B1, B2=a.B2,
                         u1_max=a.u1max, u2_max=a.u2max)
    tc = time.time()
    cal_free = calibrate(cas.obs, cas.N, cas.I0, cas.Z0)
    cal_time = time.time() - tc
    print(f"[2] Параметри: {fmt_params(cal_free.params)}  ({cal_free.generations} поколінь, {cal_time:.0f} с)")
    print(f"    Якість: RMSE={cal_free.metrics['RMSE']:.1f}, MAE={cal_free.metrics['MAE']:.1f}, "
          f"RMSE/max={cal_free.metrics['RMSE_norm_%']:.2f} %")

    # ---- 2а. Профіль за параметром l ----------------------------------
    # Різні набори параметрів можуть однаково добре описувати дані. Щоб це перевірити,
    # l фіксується на сітці значень, а решта параметрів підбирається заново.
    profile, cands = [], [("вільне калібрування", cal_free)]
    for lv in (0.5, 0.6, 0.7, 0.8, 0.9, 1.0):
        pc = calibrate(cas.obs, cas.N, cas.I0, cas.Z0, fixed={"l": lv})
        pr = compare(pc.params, x0, cas.N, cs)
        cands.append((f"l = {lv}", pc))
        profile.append({"l": lv, **{k: v for k, v in pc.params.__dict__.items() if k != "l"},
                        "RMSE": pc.metrics["RMSE"], "RMSE_norm_%": pc.metrics["RMSE_norm_%"],
                        "gain_I_max_%": pr["gain_vs_constant_%"]["I_max"],
                        "gain_I_total_%": pr["gain_vs_constant_%"]["I_total"],
                        "gain_J_%": pr["gain_vs_constant_%"]["J"],
                        "iterations": pr["opt_info"]["iterations"], "converged": pr["opt_info"]["converged"]})
        print(f"    профіль l={lv}: RMSE/max={pc.metrics['RMSE_norm_%']:.3f} %, "
              f"виграш ∫I dt {pr['gain_vs_constant_%']['I_total']:.1f} %")
    pd.DataFrame(profile).to_csv(os.path.join(a.out, "profile_l.csv"), index=False)
    best_name, cal = min(cands, key=lambda c: c[1].loss)
    print(f"    Найкращий набір: {best_name}: {fmt_params(cal.params)}, "
          f"RMSE/max={cal.metrics['RMSE_norm_%']:.3f} %")

    # ---- 3. Перевірка прогнозу ----------------------------------------
    val = calibrate(cas.obs, cas.N, cas.I0, cas.Z0, fit_hours=a.train)
    test_m = metrics(cas.obs[a.train + 1:], val.fit[a.train + 1:])
    print(f"[3] Калібрування на {a.train} год: RMSE/max = {val.metrics['RMSE_norm_%']:.2f} %; "
          f"прогноз на {a.hours - a.train} год: RMSE/max = {test_m['RMSE_norm_%']:.2f} %")

    # ---- 4. Оптимальне керування та порівняння -------------------------
    prm = cal.params
    tc = time.time()
    res = compare(prm, x0, cas.N, cs)
    oi = res["opt_info"]
    oi["seconds"] = time.time() - tc
    print(f"[4] Оптимальне керування: {oi['iterations']} ітерацій, збіжність: {oi['converged']}")
    for key, name in [("none", "Без протидії"), ("constant", "Стала"), ("optimal", "Оптимальна")]:
        r = res[key]
        print(f"    {name:13s} I_max={r['I_max']:8.1f}  ∫I dt={r['I_total']:10.1f}  J={r['J']:.4f}")
    g = res["gain_vs_constant_%"]
    print(f"    Виграш оптимальної над сталою: пік {g['I_max']:.1f} %, "
          f"сумарно {g['I_total']:.1f} %, J {g['J']:.1f} %")
    det = details(res, prm, x0, cas.N, cs)

    # ---- 5. Аналіз чутливості ------------------------------------------
    rows, recal = [], []
    if not a.no_sensitivity:
        extra = []
        # Повторне калібрування за іншого N або Z(0); l фіксується на значенні основного
        # набору, щоб різниця в результатах була зумовлена лише зміною N або Z(0).
        for label, nf, z0 in [("N = 1,5·max Obs", 1.5, a.z0), ("N = 3·max Obs", 3.0, a.z0),
                              ("Z(0) = 5", 2.0, 5.0)]:
            c2 = build_cascade(events, cas.dataset, cas.story_id, a.hours, z0, nf)
            cal2 = calibrate(c2.obs, c2.N, c2.I0, c2.Z0, fixed={"l": prm.l})
            extra.append((label, cal2.params, initial_state(c2.I0, c2.N, c2.Z0), c2.N))
            recal.append({"case": label, **cal2.params.__dict__, **cal2.metrics})
            print(f"    повторне калібрування ({label}): RMSE/max={cal2.metrics['RMSE_norm_%']:.2f} %")
        rows = sensitivity(prm, x0, cas.N, cs, extra)
        pd.DataFrame(rows).to_csv(os.path.join(a.out, "sensitivity.csv"), index=False)
        print(f"[5] Аналіз чутливості: {len(rows)} випадків")

    # ---- 6. Перевірка на інших неправдивих чутках ----------------------
    crow = []
    for k, r in summary.head(a.cascades).iterrows():
        if r.story_id == cas.story_id:
            c_cal, c_cas = cal, cas
        else:
            c_cas = build_cascade(events, r.dataset, int(r.story_id), a.hours, a.z0)
            c_cal = calibrate(c_cas.obs, c_cas.N, c_cas.I0, c_cas.Z0)
        cr = compare(c_cal.params, initial_state(c_cas.I0, c_cas.N, c_cas.Z0), c_cas.N, cs)
        crow.append({"rank": k + 1, "dataset": r.dataset, "story_id": int(r.story_id),
                     "users_T": int(c_cas.obs[-1]), **c_cal.params.__dict__,
                     "RMSE_norm_%": c_cal.metrics["RMSE_norm_%"],
                     "gain_I_max_%": cr["gain_vs_constant_%"]["I_max"],
                     "gain_I_total_%": cr["gain_vs_constant_%"]["I_total"],
                     "gain_J_%": cr["gain_vs_constant_%"]["J"],
                     "iterations": cr["opt_info"]["iterations"], "converged": cr["opt_info"]["converged"]})
        print(f"    чутка {k + 1}: {int(c_cas.obs[-1])} кор., RMSE/max={c_cal.metrics['RMSE_norm_%']:.2f} %, "
              f"виграш ∫I dt {cr['gain_vs_constant_%']['I_total']:.1f} %")
    if crow:
        pd.DataFrame(crow).to_csv(os.path.join(a.out, "cascades.csv"), index=False)
        print(f"[6] Перевірено {len(crow)} найбільших неправдивих чуток")

    # ---- 7. Графіки ----------------------------------------------------
    t_nc, X_nc = simulate(prm, x0, cs.T, oi["dt"])
    figs = [plots.data_overview(summary, cas, a.out),
            plots.calibration_fit(cas.obs, cal.fit, a.out),
            plots.profile_l(profile, a.out),
            plots.validation(cas.obs, val.fit, a.train, a.out),
            plots.groups(t_nc, X_nc, cas.N, a.out),
            plots.controls(res["t"], res["optimal"]["u1"], res["optimal"]["u2"], a.out),
            plots.comparison(res["t"], res, cas.N, a.out),
            plots.groups(res["t"], res["optimal"]["X"], cas.N, a.out, "fig3_7_groups_optimal.png")]
    if rows:
        figs.append(plots.sensitivity_bars(rows, a.out))
    if crow:
        figs.append(plots.cascades_gain(crow, a.out))

    # ---- 8. Збереження результатів -------------------------------------
    t = res["t"]
    hourly = np.isclose(t % 1, 0) | np.isclose(t % 1, 1)
    plan = pd.DataFrame({"hour": np.round(t[hourly]).astype(int),
                         "u1_debunking": res["optimal"]["u1"][hourly],
                         "u2_media_literacy": res["optimal"]["u2"][hourly],
                         "I_optimal": res["optimal"]["X"][hourly, 2] * cas.N,
                         "I_constant": res["constant"]["X"][hourly, 2] * cas.N,
                         "I_none": res["none"]["X"][hourly, 2] * cas.N})
    plan.round(5).to_csv(os.path.join(a.out, "optimal_plan_by_hour.csv"), index=False)

    X0 = X_nc
    summary_json = {
        "demo_data": bool(a.demo),
        "data": {"labels": {ds: lab_counts.loc[ds].to_dict() for ds in lab_counts.index},
                 "n_false": int(len(summary)),
                 "false_users_T": {q: float(summary["users_T"].quantile(v))
                                   for q, v in (("median", 0.5), ("q25", 0.25), ("q75", 0.75))},
                 "false_users_T_mean": float(summary["users_T"].mean()),
                 "false_users_T_max": int(summary["users_T"].max()),
                 "dataset": cas.dataset, "story_id": cas.story_id,
                 "users_T": int(cas.obs[-1]), "users_all": cas.users_all,
                 "obs_at_hours": {h: int(cas.obs[h]) for h in (1, 2, 3, 4, 6, 12, 24, 48, 72) if h <= a.hours},
                 "N": cas.N, "I0": cas.I0, "Z0": cas.Z0},
        "parameters": cal.params.__dict__,
        "best_parameter_set": best_name,
        "free_calibration": {"params": cal_free.params.__dict__, "metrics": cal_free.metrics,
                             "loss": cal_free.loss, "generations": cal_free.generations,
                             "seconds": cal_time},
        "profile_l": profile,
        "sensitivity_recalibrated": recal,
        "calibration": {"metrics": cal.metrics, "generations": cal.generations, "loss": cal.loss,
                        "fit_at_hours": {h: float(cal.fit[h]) for h in (1, 2, 3, 4, 6, 12, 24, 48, 72)
                                         if h <= a.hours}},
        "validation": {"train_hours": a.train, "params": val.params.__dict__,
                       "train_metrics": val.metrics, "test_metrics": test_m,
                       "fit_at_hours": {h: float(val.fit[h]) for h in (24, 36, 48, 60, 72) if h <= a.hours},
                       "test_below_data_all_hours": bool(np.all(val.fit[a.train + 1:] < cas.obs[a.train + 1:]))},
        "details": det,
        "no_control_final": {"S": float(X0[-1, 0] * cas.N), "E": float(X0[-1, 1] * cas.N),
                             "I": float(X0[-1, 2] * cas.N), "Z": float(X0[-1, 3] * cas.N)},
        "control_settings": cs.__dict__,
        "strategies": {k: {m: res[k][m] for m in ("I_max", "t_peak", "I_total", "Z_final", "J",
                                                  "Z_from_u2", "Z_from_u1", "Z_from_contacts")}
                       for k in ("none", "constant", "optimal")},
        "gain_vs_constant_%": res["gain_vs_constant_%"],
        "gain_vs_none_%": res["gain_vs_none_%"],
        "optimization": oi,
        "figures": [os.path.basename(f) for f in figs],
        "total_seconds": time.time() - t0,
    }
    with open(os.path.join(a.out, "results.json"), "w", encoding="utf-8") as f:
        json.dump(summary_json, f, ensure_ascii=False, indent=2)
    print(f"Готово за {time.time() - t0:.0f} с. Результати у папці '{a.out}'.")


if __name__ == "__main__":
    main()
