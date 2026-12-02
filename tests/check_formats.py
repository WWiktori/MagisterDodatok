"""Перевірка читання даних в обох форматах (п. 2.8 роботи).

Дані кількох чуток із таблиць подій записуються у форматі оригінального архіву
(twitter15/label.txt, twitter15/tree/<id>.txt) у тимчасову папку, після чого обидва
способи читання мають дати однакову кількість користувачів для кожної чутки.

Запуск: python tests/check_formats.py <папка з event_table_twitter15*.csv і Twitter15_label_All.txt>
"""
import glob
import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import pandas as pd

from seiz_control.data import load_dataset, first_share_hours

src = sys.argv[1]
events, labels = load_dataset(src)
ev15 = pd.read_csv(sorted(glob.glob(os.path.join(src, "event_table_twitter15*.csv")))[0])
lab15 = labels[labels.dataset == "twitter15"]
pick = list(lab15[lab15.label == "false"].story_id.head(4)) + list(lab15[lab15.label == "true"].story_id.head(2))

with tempfile.TemporaryDirectory() as tmp:
    d = os.path.join(tmp, "twitter15")
    os.makedirs(os.path.join(d, "tree"))
    with open(os.path.join(d, "label.txt"), "w", encoding="utf-8") as f:
        for sid in pick:
            f.write(f"{lab15[lab15.story_id == sid].label.values[0]}:{sid}\n")
    for sid in pick:
        with open(os.path.join(d, "tree", f"{sid}.txt"), "w", encoding="utf-8") as f:
            for r in ev15[ev15.story_id == sid].itertuples():
                parent = "['ROOT', 'ROOT', '0.0']" if r.parent_id == "ROOT" else f"['{r.parent_id}', '1', '0.0']"
                f.write(f"{parent}->['{r.user_id}', '{r.event_id}', '{r.time_stamp}']\n")
    ev_tree, _ = load_dataset(tmp)

ok = True
for sid in pick:
    a = first_share_hours(events[(events.dataset == "twitter15") & (events.story_id == sid)])
    b = first_share_hours(ev_tree[ev_tree.story_id == sid])
    same = len(a) == len(b) and int((a <= 72).sum()) == int((b <= 72).sum())
    ok &= same
    print(f"чутка {sid}: таблиця подій – {len(a)} користувачів ({int((a <= 72).sum())} за 72 год), "
          f"архів – {len(b)} ({int((b <= 72).sum())})  {'OK' if same else 'ПОМИЛКА'}")
print("Обидва формати дають однаковий результат." if ok else "Є розбіжності!")
