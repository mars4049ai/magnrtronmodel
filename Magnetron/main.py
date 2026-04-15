"""
Симулятор тонкоплёночного осаждения методом магнетронного распыления
======================================================================
Точка входа.  Запускает шесть физических моделей последовательно,
собирает показатели качества, выводит сводную таблицу в консоль и
отображает все графики matplotlib одновременно.

Запуск
------
    python main.py

Зависимости
-----------
    pip install numpy scipy matplotlib pandas
"""

import sys
import os
import time

# ── Корень проекта в sys.path ─────────────────────────────────────────────────
ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)

import matplotlib
# Перебираем backends в порядке предпочтения (Windows)
for _backend in ('TkAgg', 'Qt5Agg', 'QtAgg', 'WXAgg'):
    try:
        matplotlib.use(_backend)
        break
    except Exception:
        continue

# Шрифт DejaVu Sans поддерживает кириллицу «из коробки»
matplotlib.rcParams['font.family']     = 'DejaVu Sans'
matplotlib.rcParams['axes.unicode_minus'] = False

import matplotlib.pyplot as plt

try:
    import pandas as pd
    _PANDAS = True
except ImportError:
    _PANDAS = False


# ── Заголовок ─────────────────────────────────────────────────────────────────

HEADER = """
╔══════════════════════════════════════════════════════════════╗
║    СИМУЛЯТОР МАГНЕТРОННОГО ТОНКОПЛЁНОЧНОГО ОСАЖДЕНИЯ        ║
║    Мишень: Cu  |  Газ: Ar  |  Режим: постоянный ток        ║
╚══════════════════════════════════════════════════════════════╝
"""


# ── Импорт моделей ────────────────────────────────────────────────────────────

from models import plasma
from models import chamber
from models import electron_motion
from models import sputtering
from models import atom_transport
from models import deposition


# ── Запуск всех моделей ───────────────────────────────────────────────────────

def main():
    print(HEADER)

    t_start = time.time()
    all_metrics = {}

    # Модель 1 — Плазма
    m1 = plasma.run()
    all_metrics.update(m1)

    # Модель 2 — Камера и магнитное поле
    m2 = chamber.run()
    all_metrics.update(m2)

    # Модель 3 — Движение электронов (ОДУ — наиболее затратная модель)
    m3 = electron_motion.run()
    all_metrics.update(m3)

    # Модель 4 — Распыление
    m4 = sputtering.run()
    all_metrics.update(m4)

    # Модель 5 — Транспорт атомов (МК)
    # run() возвращает (metrics, flux_density_opt, r_cent, flux_density_std)
    result5 = atom_transport.run()
    m5, flux_density, r_cent, flux_density_std = result5
    all_metrics.update(m5)

    # Модель 6 — Осаждение (используем поток из Модели 5)
    m6 = deposition.run(flux_density=flux_density, r_cent=r_cent)
    all_metrics.update(m6)

    t_end = time.time()

    # ── Сводная таблица показателей качества ──────────────────────────────────
    print("\n\n" + "=" * 62)
    print("  СВОДНАЯ ТАБЛИЦА ПОКАЗАТЕЛЕЙ КАЧЕСТВА")
    print("=" * 62)

    if _PANDAS:
        rows = [{"Показатель": k, "Значение": v} for k, v in all_metrics.items()]
        df   = pd.DataFrame(rows)
        try:
            pd.set_option('display.max_rows', 200)
            pd.set_option('display.width', 95)
            pd.set_option('display.max_colwidth', 58)
            print(df.to_string(index=False))
        except Exception:
            for k, v in all_metrics.items():
                print(f"  {k}: {v}")
    else:
        for k, v in all_metrics.items():
            print(f"  {k}: {v}")

    print(f"\n  Общее время моделирования: {t_end - t_start:.1f} с")
    print("=" * 62)
    print("\nЗакройте окна графиков для выхода.\n")

    plt.show()


if __name__ == "__main__":
    main()
