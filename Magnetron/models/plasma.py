"""
Модель 1 — Тлеющий разряд / Генерация плазмы
=============================================
Вычисляет условия пробоя (кривая Пашена), стационарную плотность плазмы,
температуру электронов, длину Дебая и плотность тока Бома.

Показатели качества
-------------------
- Напряжение пробоя V_b [В]
- Минимум Пашена (V_min, (pd)_min)
- Плотность плазмы n_e [м⁻³]
- Температура электронов T_e [эВ]
- Скорость Бома v_B [км/с]
- Длина Дебая λ_D [мм]
- Плотность тока Бома j_B [А/м²]
- Степень ионизации [%]
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from constants import (
    E_CHARGE, M_ELECTRON, M_AR, K_BOLTZMANN, EPS_0,
    PRESSURE, VOLTAGE, T_ELECTRON_EV, ION_CURRENT_DENSITY,
    TARGET_SUBSTRATE_GAP, A_PASCH, B_PASCH, GAMMA_SE,
)


# ── Основные физические функции ────────────────────────────────────────────────

def paschen_voltage(pd_arr, A=A_PASCH, B=B_PASCH, gamma=GAMMA_SE):
    """Напряжение пробоя по закону Пашена.

    Parameters
    ----------
    pd_arr : array-like, произведение p·d [Па·м]
    Returns
    -------
    V_b : ndarray [В], NaN в области неопределённости
    """
    pd = np.asarray(pd_arr, dtype=float)
    ln_gamma_term = np.log(np.log(1.0 + 1.0 / gamma))
    with np.errstate(divide='ignore', invalid='ignore'):
        denom = np.log(A * pd) - ln_gamma_term
        V_b = np.where(denom > 0, B * pd / denom, np.nan)
    return V_b


def bohm_velocity(T_e_eV):
    """Скорость Бома (ион-звуковая): v_B = sqrt(e T_e / m_i)  [м/с]."""
    return np.sqrt(E_CHARGE * T_e_eV / M_AR)


def plasma_density(T_e_eV, j_ion=ION_CURRENT_DENSITY):
    """Плотность плазмы из критерия Бома: n_e = j_ion / (e · v_B)."""
    v_B = bohm_velocity(T_e_eV)
    return j_ion / (E_CHARGE * v_B), v_B


def debye_length(n_e, T_e_eV):
    """Длина экранирования Дебая: λ_D = sqrt(ε₀ e T_e / (n_e e²))  [м]."""
    return np.sqrt(EPS_0 * E_CHARGE * T_e_eV / (n_e * E_CHARGE ** 2))


# ── Главная точка входа ────────────────────────────────────────────────────────

def run():
    print("\n" + "=" * 62)
    print("  МОДЕЛЬ 1 — ТЛЕЮЩИЙ РАЗРЯД / ГЕНЕРАЦИЯ ПЛАЗМЫ")
    print("=" * 62)

    # ── 1. Кривая Пашена ───────────────────────────────────────────
    pd_vals = np.linspace(1e-5, 0.06, 8000)          # Па·м
    V_b_arr = paschen_voltage(pd_vals)

    mask   = ~np.isnan(V_b_arr) & (V_b_arr < 5000)
    pd_op  = PRESSURE * TARGET_SUBSTRATE_GAP          # рабочее pd [Па·м]
    V_b_op = float(paschen_voltage(np.array([pd_op]))[0])

    idx_min = int(np.nanargmin(V_b_arr))
    pd_min  = pd_vals[idx_min]
    V_min   = float(V_b_arr[idx_min])

    # ── 2. Плотность плазмы vs давление (j_ion ~ √p — эмпирически) ──
    pressures = np.linspace(0.1, 5.0, 300)
    j_arr     = ION_CURRENT_DENSITY * np.sqrt(pressures / PRESSURE)
    n_e_arr   = np.array([plasma_density(T_ELECTRON_EV, j)[0] for j in j_arr])

    n_e_op, v_B_op = plasma_density(T_ELECTRON_EV, ION_CURRENT_DENSITY)

    # ── 3. Длина Дебая vs T_e ──────────────────────────────────────
    T_e_range    = np.linspace(0.5, 12.0, 300)
    lambda_D_arr = debye_length(n_e_op, T_e_range)
    lambda_D_op  = debye_length(n_e_op, T_ELECTRON_EV)

    # ── Степень ионизации (нейтральный газ при ~600 К) ─────────────
    T_gas      = 600.0
    n_neutral  = PRESSURE / (K_BOLTZMANN * T_gas)
    ion_degree = n_e_op / n_neutral * 100.0   # %

    # ── Показатели качества ────────────────────────────────────────
    metrics = {
        "1.01 Напряжение пробоя V_b [В]"         : round(V_b_op, 1),
        "1.02 Минимум Пашена V_min [В]"           : round(V_min, 1),
        "1.03 Минимум Пашена (p·d) [Па·см]"      : round(pd_min * 100, 4),
        "1.04 Плотность плазмы n_e [м⁻³]"        : f"{n_e_op:.3e}",
        "1.05 Температура электронов T_e [эВ]"   : T_ELECTRON_EV,
        "1.06 Скорость Бома v_B [км/с]"          : round(v_B_op / 1e3, 3),
        "1.07 Длина Дебая λ_D [мм]"              : round(lambda_D_op * 1e3, 4),
        "1.08 Плотность тока Бома j_B [А/м²]"    : ION_CURRENT_DENSITY,
        "1.09 Степень ионизации [%]"             : f"{ion_degree:.4f}",
    }

    print("\n  Параметры плазмы:")
    for k, v in metrics.items():
        print(f"    {k}: {v}")

    # ── Графики ────────────────────────────────────────────────────
    fig = plt.figure(figsize=(15, 5))
    fig.suptitle("Модель 1 — Тлеющий разряд / Генерация плазмы",
                 fontsize=13, fontweight='bold')
    gs = GridSpec(1, 3, figure=fig, wspace=0.38)

    # График 1 — Кривая Пашена
    ax1 = fig.add_subplot(gs[0])
    pd_cm = pd_vals[mask] * 100          # Па·см для оси X
    ax1.semilogy(pd_cm, V_b_arr[mask], 'steelblue', lw=2.0,
                 label='Кривая Пашена (Ar)')
    ax1.axvline(pd_op * 100, color='tomato', ls='--', lw=1.5,
                label=f'Рабочая точка\np·d = {pd_op*100:.3f} Па·см')
    if not np.isnan(V_b_op):
        ax1.semilogy(pd_op * 100, V_b_op, 'o', color='tomato', ms=7, zorder=6)
    ax1.semilogy(pd_min * 100, V_min, '^', color='forestgreen', ms=8, zorder=6,
                 label=f'Минимум: {V_min:.0f} В\nпри {pd_min*100:.3f} Па·см')
    ax1.set_xlabel('p·d  [Па·см]')
    ax1.set_ylabel('Напряжение пробоя V_b  [В]')
    ax1.set_title('Кривая Пашена (Аргон)')
    ax1.legend(fontsize=8)
    ax1.grid(True, which='both', alpha=0.3)
    ax1.set_xlim([0, pd_cm.max()])

    # График 2 — Плотность плазмы vs давление
    ax2 = fig.add_subplot(gs[1])
    ax2.plot(pressures, n_e_arr, 'steelblue', lw=2.0)
    ax2.axvline(PRESSURE, color='tomato', ls='--', lw=1.5,
                label=f'p = {PRESSURE} Па')
    ax2.plot(PRESSURE, n_e_op, 'o', color='tomato', ms=7, zorder=6,
             label=f'n_e = {n_e_op:.2e} м⁻³')
    ax2.set_xlabel('Давление  [Па]')
    ax2.set_ylabel('Плотность плазмы n_e  [м⁻³]')
    ax2.set_title('Плотность плазмы vs давление')
    ax2.ticklabel_format(axis='y', style='sci', scilimits=(0, 0))
    ax2.legend(fontsize=8)
    ax2.grid(True, alpha=0.3)

    # График 3 — Длина Дебая vs температура электронов
    ax3 = fig.add_subplot(gs[2])
    ax3.plot(T_e_range, lambda_D_arr * 1e3, 'steelblue', lw=2.0)
    ax3.axvline(T_ELECTRON_EV, color='tomato', ls='--', lw=1.5,
                label=f'T_e = {T_ELECTRON_EV} эВ')
    ax3.plot(T_ELECTRON_EV, lambda_D_op * 1e3, 'o', color='tomato', ms=7, zorder=6,
             label=f'λ_D = {lambda_D_op*1e3:.3f} мм')
    ax3.set_xlabel('Температура электронов T_e  [эВ]')
    ax3.set_ylabel('Длина Дебая λ_D  [мм]')
    ax3.set_title('Длина Дебая vs температура электронов')
    ax3.legend(fontsize=8)
    ax3.grid(True, alpha=0.3)

    plt.tight_layout()
    return metrics
