"""
Модель 4 — Ионные столкновения и распыление атомов
===================================================
Вычисляет выход распыления, энергетическое и угловое распределения
распылённых атомов при бомбардировке мишени Cu ионами Ar⁺.

Физика
------
Выход распыления (модифицированная формула Зигмунда–Ямамуры):
    Y(E) = A · (√E − √E_th)²    при E > E_th

  Калибровка по литературным данным Cu/Ar:
    • E_th ≈ 17 эВ  (порог)
    • Y(500 эВ) ≈ 2.35

Распределение Томсона по энергии распылённых атомов (норм.):
    f(E_s) = 2 U_s · E_s / (E_s + U_s)³
    ОПФ: F(E_s) = [E_s / (E_s + U_s)]²
    Обратная: E_s = U_s · √u / (1 − √u),  u ~ Равном.[0,1)

Косинусное угловое распределение:
    f(θ) = cos θ / π
    Обратная ОПФ: θ = arcsin(√u)

Показатели качества
-------------------
- Выход распыления Y [атом/ион]
- Пороговая энергия E_th [эВ]
- Средняя энергия распылённых атомов [эВ]
- Наиболее вероятная энергия [эВ]
- Пиковый угловой поток [атом/ион/ср]
- Скорость выброса атомов [атом/м²/с]
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from constants import (
    E_CHARGE, U_S_CU, E_TH_CU_AR,
    VOLTAGE, V_PLASMA, ION_CURRENT_DENSITY,
)

# ── Формула выхода распыления ──────────────────────────────────────────────────

_A_YIELD = 2.35 / (np.sqrt(500.0) - np.sqrt(E_TH_CU_AR)) ** 2   # эВ⁻¹


def sputtering_yield(E_ion_eV, E_th=E_TH_CU_AR, A=_A_YIELD):
    """Выход распыления Y [атом/ион] vs энергия иона E_ion [эВ]."""
    E = np.asarray(E_ion_eV, dtype=float)
    Y = np.where(E > E_th, A * (np.sqrt(E) - np.sqrt(E_th)) ** 2, 0.0)
    return Y


# ── Распределение Томсона ──────────────────────────────────────────────────────

def thompson_pdf(E_s, U_s=U_S_CU):
    """Плотность вероятности f(E_s) энергии распылённого атома [1/эВ]."""
    return 2.0 * U_s * E_s / (E_s + U_s) ** 3


def sample_thompson(n, U_s=U_S_CU, rng=None):
    """Выборка энергий [эВ] из распределения Томсона (аналитическая обратная ОПФ)."""
    if rng is None:
        rng = np.random.default_rng(42)
    u  = rng.uniform(0.0, 1.0 - 1e-9, size=n)
    su = np.sqrt(u)
    return U_s * su / (1.0 - su)


# ── Косинусное угловое распределение ──────────────────────────────────────────

def sample_cosine_angle(n, rng=None):
    """Выборка полярного угла θ [рад] из косинусного распределения (обратная ОПФ)."""
    if rng is None:
        rng = np.random.default_rng(42)
    u = rng.uniform(0.0, 1.0, size=n)
    return np.arcsin(np.sqrt(u))


# ── Главная точка входа ────────────────────────────────────────────────────────

def run():
    print("\n" + "=" * 62)
    print("  МОДЕЛЬ 4 — ИОННЫЕ СТОЛКНОВЕНИЯ И РАСПЫЛЕНИЕ АТОМОВ")
    print("=" * 62)

    rng = np.random.default_rng(7)

    E_ion_op = VOLTAGE + V_PLASMA          # рабочая энергия ионов [эВ]
    Y_op     = float(sputtering_yield(E_ion_op))

    # Кривая выхода распыления
    E_range  = np.linspace(0, 1200, 2000)
    Y_range  = sputtering_yield(E_range)

    # Распределение Томсона
    N_SAMPLE = 50000
    E_samp   = sample_thompson(N_SAMPLE, rng=rng)
    E_s_peak = U_S_CU / 2.0              # наиболее вероятная энергия [эВ]
    E_s_mean = U_S_CU / 2.0              # аналитическое среднее [эВ]

    # Угловое распределение
    theta_s  = sample_cosine_angle(N_SAMPLE, rng=rng)

    # Скорость выброса атомов [атом/м²/с]
    ejection_rate = Y_op * ION_CURRENT_DENSITY / E_CHARGE
    peak_flux     = Y_op / np.pi          # атом/ион/ср (нормаль θ=0)

    metrics = {
        "4.01 Энергия ионов E_ion [эВ]"                  : round(E_ion_op, 1),
        "4.02 Выход распыления Y [атом/ион]"              : round(Y_op, 3),
        "4.03 Пороговая энергия E_th [эВ]"                : E_TH_CU_AR,
        "4.04 Ср. энергия распылённых атомов [эВ]"        : round(E_s_mean, 3),
        "4.05 Наиб. вероятная энергия атомов [эВ]"        : round(E_s_peak, 3),
        "4.06 Пиковый угловой поток [атом/ион/ср]"        : round(peak_flux, 4),
        "4.07 Скорость выброса атомов [атом/м²/с]"        : f"{ejection_rate:.3e}",
        "4.08 Энергия связи поверхности U_s [эВ]"         : U_S_CU,
    }

    print("\n  Параметры распыления:")
    for k, v in metrics.items():
        print(f"    {k}: {v}")

    # ── Графики ────────────────────────────────────────────────────
    fig = plt.figure(figsize=(16, 5))
    fig.suptitle("Модель 4 — Ионные столкновения и распыление атомов",
                 fontsize=13, fontweight='bold')
    gs = GridSpec(1, 3, figure=fig, wspace=0.40)

    # График 1 — Выход распыления vs энергия ионов
    ax1 = fig.add_subplot(gs[0])
    ax1.plot(E_range, Y_range, 'steelblue', lw=2.0, label='Y(E)  Ar→Cu')
    ax1.axvline(E_ion_op, color='tomato', ls='--', lw=1.5,
                label=f'Рабочая точка: {E_ion_op:.0f} эВ\nY = {Y_op:.3f}')
    ax1.axvline(E_TH_CU_AR, color='forestgreen', ls=':', lw=1.5,
                label=f'Порог E_th = {E_TH_CU_AR} эВ')
    ax1.plot(E_ion_op, Y_op, 'o', color='tomato', ms=8, zorder=6)
    ax1.set_xlabel('Энергия ионов  [эВ]')
    ax1.set_ylabel('Выход распыления Y  [атом/ион]')
    ax1.set_title('Выход распыления vs энергия ионов')
    ax1.legend(fontsize=8)
    ax1.grid(True, alpha=0.3)

    # График 2 — Распределение Томсона
    ax2 = fig.add_subplot(gs[1])
    E_plot  = np.linspace(0.01, 50, 500)
    pdf_th  = thompson_pdf(E_plot)
    pdf_th /= pdf_th.max()
    bins = np.linspace(0, 50, 60)
    hist, edges = np.histogram(E_samp[E_samp < 50], bins=bins, density=True)
    hist /= hist.max()
    bc   = 0.5 * (edges[:-1] + edges[1:])
    ax2.bar(bc, hist, width=np.diff(edges), color='steelblue', alpha=0.55,
            label='МК-выборка')
    ax2.plot(E_plot, pdf_th, 'tomato', lw=2.0,
             label=f'Распределение Томсона\n(U_s = {U_S_CU} эВ)')
    ax2.axvline(E_s_peak, color='forestgreen', ls='--', lw=1.5,
                label=f'E_peak = {E_s_peak:.2f} эВ')
    ax2.set_xlabel('Энергия атома  [эВ]')
    ax2.set_ylabel('Плотность вероятности (норм.)')
    ax2.set_title('Распределение Томсона по энергии')
    ax2.set_xlim([0, 50])
    ax2.legend(fontsize=8)
    ax2.grid(True, alpha=0.3)

    # График 3 — Угловое распределение (полярный график)
    ax3 = fig.add_subplot(gs[2], projection='polar')
    theta_grid = np.linspace(0, np.pi / 2, 300)
    cosine_pdf = np.cos(theta_grid)
    theta_full = np.concatenate([-theta_grid[::-1], theta_grid])
    cos_full   = np.concatenate([cosine_pdf[::-1], cosine_pdf])
    ax3.plot(theta_full, cos_full / cos_full.max(),
             'steelblue', lw=2.0, label='Косинусное распределение')
    bins_th = np.linspace(0, np.pi / 2, 25)
    hist_th, edges_th = np.histogram(theta_s, bins=bins_th)
    bc_th   = 0.5 * (edges_th[:-1] + edges_th[1:])
    hist_th = hist_th / hist_th.max()
    bc_full   = np.concatenate([-bc_th[::-1], bc_th])
    hist_full = np.concatenate([hist_th[::-1], hist_th])
    ax3.bar(bc_full, hist_full, width=np.diff(edges_th)[0],
            color='tomato', alpha=0.50, label='МК-выборка')
    ax3.set_thetamax(180)
    ax3.set_thetamin(0)
    ax3.set_theta_zero_location('N')
    ax3.set_theta_direction(-1)
    ax3.set_title('Угловое распределение распылённых атомов', va='bottom', pad=15)
    ax3.legend(fontsize=8, loc='lower left', bbox_to_anchor=(1.1, 0.0))

    plt.tight_layout()
    return metrics
