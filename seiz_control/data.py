"""Підготовка даних Twitter15/16 (п. 1.5.1–1.5.2).

Підтримуються два формати вихідних даних:

1) оригінальний архів rumdetect2017 (Ma et al., 2017):
       <папка>/twitter15/label.txt, <папка>/twitter15/tree/<id>.txt
       <папка>/twitter16/label.txt, <папка>/twitter16/tree/<id>.txt
   Рядок дерева: ['uid', 'tweet_id', 'хвилини'] -> ['uid', 'tweet_id', 'хвилини'];

2) таблиця подій (event_id, parent_id, user_id, story_id, time_stamp)
   разом із файлами міток Twitter15_label_All.txt / Twitter16_label_All.txt.

Для кожної чутки рахується, коли кожен користувач уперше її поширив
(ретвіт або відповідь). Кожен користувач враховується один раз.
"""
import ast
import glob
import os
import re
from dataclasses import dataclass

import numpy as np
import pandas as pd


# ----------------------------------------------------------------------------
# Читання вихідних файлів
# ----------------------------------------------------------------------------
def _dataset_name(path: str) -> str:
    m = re.search(r"twitter\s*1([56])", os.path.basename(path), re.IGNORECASE)
    if not m:
        m = re.search(r"twitter\s*1([56])", path, re.IGNORECASE)
    if not m:
        raise ValueError(f"Не вдалося визначити датасет (Twitter15/16) за назвою: {path}")
    return "twitter1" + m.group(1)


def read_labels(path: str) -> pd.DataFrame:
    """Мітки чуток. Формати: 'false:123' (label.txt) або табличний *_label_All.txt."""
    ds = _dataset_name(path)
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            if "\t" in line:                       # label  event  tweet_id  ...
                parts = line.split("\t")
                rows.append((parts[0].strip(), int(parts[2])))
            else:                                  # label:tweet_id
                lab, sid = line.split(":", 1)
                rows.append((lab.strip(), int(sid)))
    df = pd.DataFrame(rows, columns=["label", "story_id"])
    df["dataset"] = ds
    return df


def read_tree_file(path: str) -> pd.DataFrame:
    """Одне дерево поширення з оригінального архіву → (user_id, minutes)."""
    users, minutes = [], []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if "->" not in line:
                continue
            _, child = line.strip().split("->", 1)
            uid, _tid, t = ast.literal_eval(child)
            users.append(str(uid))
            minutes.append(float(t))
    return pd.DataFrame({"user_id": users, "minutes": minutes})


def read_rumdetect_dir(root: str):
    """Оригінальний архів: повертає (events, labels)."""
    ev, lab = [], []
    for ds in ("twitter15", "twitter16"):
        d = os.path.join(root, ds)
        if not os.path.isdir(d):
            continue
        labels = read_labels(os.path.join(d, "label.txt"))
        lab.append(labels)
        for sid in labels["story_id"]:
            p = os.path.join(d, "tree", f"{sid}.txt")
            if not os.path.exists(p):
                continue
            t = read_tree_file(p)
            t["story_id"], t["dataset"] = sid, ds
            ev.append(t)
    if not lab:
        raise FileNotFoundError(f"У папці {root} немає підпапок twitter15/twitter16")
    return pd.concat(ev, ignore_index=True), pd.concat(lab, ignore_index=True)


def read_event_tables(event_files, label_files):
    """Табличний формат: повертає (events, labels)."""
    ev = []
    for p in event_files:
        e = pd.read_csv(p, usecols=["user_id", "story_id", "time_stamp"])
        e = e.rename(columns={"time_stamp": "minutes"})
        e["user_id"] = e["user_id"].astype(str)
        e["dataset"] = _dataset_name(p)
        ev.append(e)
    lab = [read_labels(p) for p in label_files]
    return pd.concat(ev, ignore_index=True), pd.concat(lab, ignore_index=True)


def load_dataset(data_dir=None, event_files=None, label_files=None):
    """Завантажує дані у будь-якому з двох форматів і додає мітки."""
    if data_dir:
        ev_files = sorted(glob.glob(os.path.join(data_dir, "event_table_twitter1[56]*.csv")))
        lb_files = sorted(glob.glob(os.path.join(data_dir, "*witter1[56]*label*.txt")))
        if ev_files and lb_files and not os.path.isdir(os.path.join(data_dir, "twitter15")):
            events, labels = read_event_tables(ev_files, lb_files)
        else:
            events, labels = read_rumdetect_dir(data_dir)
    else:
        events, labels = read_event_tables(event_files, label_files)
    events = events.merge(labels, on=["dataset", "story_id"], how="left")
    return events, labels


# ----------------------------------------------------------------------------
# Побудова часового ряду
# ----------------------------------------------------------------------------
def first_share_hours(g: pd.DataFrame) -> pd.Series:
    """Момент першого поширення кожним користувачем, у годинах.

    Від'ємні затримки (неточності збирання даних) усуваються зсувом усіх моментів у дереві.
    """
    m = g["minutes"].to_numpy(float)
    shift = -m.min() if m.min() < 0 else 0.0
    return (g.assign(h=(g["minutes"] + shift) / 60.0)
             .groupby("user_id")["h"].min())


def false_cascades(events: pd.DataFrame, T: int = 72) -> pd.DataFrame:
    """Зведення для всіх неправдивих чуток: розмір каскаду за T годин і загалом."""
    rows = []
    for (ds, sid), g in events[events["label"] == "false"].groupby(["dataset", "story_id"]):
        h = first_share_hours(g)
        rows.append({"dataset": ds, "story_id": int(sid),
                     "users_T": int((h <= T).sum()), "users_all": int(len(h))})
    return (pd.DataFrame(rows).sort_values("users_T", ascending=False)
              .reset_index(drop=True))


@dataclass
class Cascade:
    dataset: str
    story_id: int
    hours: np.ndarray         # t = 0, 1, ..., T
    obs: np.ndarray           # Obs(t): кількість різних користувачів, що поширили чутку до години t
    new_per_hour: np.ndarray  # нові поширювачі за кожну годину
    N: float                  # оцінка чисельності аудиторії, N = 2·max Obs(t)
    I0: float                 # I(0) = 1 — автор початкового твіту
    Z0: float                 # Z(0) — початкова кількість скептиків
    users_all: int            # усього користувачів у дереві (без обмеження часу)


def build_cascade(events: pd.DataFrame, dataset: str, story_id: int,
                  T: int = 72, z0: float = 1.0, n_factor: float = 2.0) -> Cascade:
    """Накопичений ряд Obs(t) для однієї чутки (п. 1.5.2)."""
    g = events[(events["dataset"] == dataset) & (events["story_id"] == story_id)]
    if g.empty:
        raise ValueError(f"Чутку {story_id} ({dataset}) не знайдено")
    h = first_share_hours(g).to_numpy()
    hours = np.arange(T + 1)
    obs = np.array([(h <= t).sum() for t in hours], dtype=float)
    new = np.diff(obs, prepend=0.0)
    return Cascade(dataset, int(story_id), hours, obs, new,
                   N=n_factor * obs.max(), I0=1.0, Z0=float(z0), users_all=int(len(h)))
