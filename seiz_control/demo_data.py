"""Тестові дані у форматі таблиці подій Twitter15/16 (для перевірки програми без датасету)."""
import os
import numpy as np
import pandas as pd


def make_demo_dataset(folder, seed=0, n_false=30):
    """Створює event_table_twitter15_demo.csv і Twitter15_label_All.txt з умовними каскадами."""
    os.makedirs(folder, exist_ok=True)
    rng = np.random.default_rng(seed)
    rows, labels, eid, uid = [], [], 0, 10_000
    for k in range(n_false + 10):
        sid = 900_000 + k
        size = int(rng.lognormal(5.0, 0.8)) + 5
        # моменти поширення (хвилини): логістичне наростання протягом кількох годин
        center = rng.uniform(60, 240)
        times = np.sort(center + rng.logistic(0, 50, size).clip(-center, None))
        root = uid; uid += 1
        rows.append((eid, "ROOT", root, sid, 0.0)); eid += 1
        for tm in times:
            rows.append((eid, root, uid, sid, float(max(tm, 0.0)))); eid += 1; uid += 1
        labels.append(("false" if k < n_false else "true", sid))
    pd.DataFrame(rows, columns=["event_id", "parent_id", "user_id", "story_id", "time_stamp"]) \
        .to_csv(os.path.join(folder, "event_table_twitter15_demo.csv"), index=False)
    with open(os.path.join(folder, "Twitter15_label_All.txt"), "w", encoding="utf-8") as f:
        for lab, sid in labels:
            f.write(f"{lab}\tE{sid}\t{sid}\n")
    return folder
