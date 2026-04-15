"""
Модель 2 — Вакуумная камера и магнитное поле
=============================================
Вычисляет 2D-поле (r, z) магнетрона с помощью точного решения Био–Савара
для круговых витков с током (через эллиптические интегралы).
Постоянные магниты представлены парами эквивалентных витков
(верхняя и нижняя грани каждого цилиндрического/кольцевого магнита).

Показатели качества
-------------------
- Пиковое поле B на поверхности мишени [мТл]
- Поле B в центре трека [мТл]
- Коэффициент магнитного зеркала R_m
- Скорость дрейфа E×B в треке [км/с]
- Ларморовский радиус электрона в треке [мм]
- Индекс однородности магнитного поля [%]
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from scipy.special import ellipk, ellipe

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from constants import (
    MU_0, E_CHARGE, M_ELECTRON,
    PRESSURE, VOLTAGE, TARGET_SUBSTRATE_GAP,
    R_INNER_POLE, R_OUTER_POLE,
    I_INNER_EQUIV, I_OUTER_EQUIV,
    Z_MAGNET_TOP, Z_MAGNET_BOT,
    CHAMBER_RADIUS, CHAMBER_HEIGHT,
    R_RACETRACK, R_RACETRACK_INNER, R_RACETRACK_OUTER,
    T_ELECTRON_EV,
)


# ── Закон Био–Савара для кругового витка ──────────────────────────────────────

def _loop_bfield(I, R_loop, r, z, z_loop=0.0):
    """B_r и B_z от одного кругового витка радиуса R_loop на высоте z_loop.

    Точное решение Био–Савара через полные эллиптические интегралы K(k²) и E(k²).
    """
    dz  = z - z_loop
    r   = np.where(r < 1e-12, 1e-12, r)

    k2  = 4.0 * R_loop * r / ((R_loop + r) ** 2 + dz ** 2)
    k2  = np.clip(k2, 0.0, 1.0 - 1e-9)

    K   = ellipk(k2)
    E   = ellipe(k2)

    common  = MU_0 * I / (2.0 * np.pi * np.sqrt((R_loop + r) ** 2 + dz ** 2))
    denom_r = (R_loop - r) ** 2 + dz ** 2

    Bz = common * (
        (R_loop ** 2 - r ** 2 - dz ** 2) / denom_r * E + K
    )
    Br = common * (dz / r) * (
        (R_loop ** 2 + r ** 2 + dz ** 2) / denom_r * E - K
    )

    return Br, Bz


def get_bfield(r, z):
    """Суммарное поле B (B_r, B_z) в точке (r, z) от четырёх эквивалентных витков."""
    r = np.asarray(r, dtype=float)
    z = np.asarray(z, dtype=float)

    Br = np.zeros_like(r)
    Bz = np.zeros_like(z)

    # Внутренний полюс — верхний и нижний витки
    br, bz = _loop_bfield( I_INNER_EQUIV, R_INNER_POLE, r, z, Z_MAGNET_TOP)
    Br += br;  Bz += bz
    br, bz = _loop_bfield(-I_INNER_EQUIV, R_INNER_POLE, r, z, Z_MAGNET_BOT)
    Br += br;  Bz += bz

    # Внешний полюс — верхний и нижний витки
    br, bz = _loop_bfield( I_OUTER_EQUIV, R_OUTER_POLE, r, z, Z_MAGNET_TOP)
    Br += br;  Bz += bz
    br, bz = _loop_bfield(-I_OUTER_EQUIV, R_OUTER_POLE, r, z, Z_MAGNET_BOT)
    Br += br;  Bz += bz

    return Br, Bz


# ── Производные величины ───────────────────────────────────────────────────────

def electric_field():
    """Однородное E_z между мишенью (−VOLTAGE) и подложкой (0 В)."""
    Ez = -VOLTAGE / TARGET_SUBSTRATE_GAP
    return Ez


def exb_drift_speed(Br, Bz, Ez):
    """Азимутальная скорость дрейфа E×B: |v_ExB| = |E_z · B_r| / B²  [м/с]."""
    B2  = Br ** 2 + Bz ** 2
    B2  = np.where(B2 < 1e-20, 1e-20, B2)
    return np.abs(Ez * Br) / B2


def larmor_radius(B_total, T_e_eV=T_ELECTRON_EV):
    """Ларморовский радиус электрона: r_L = sqrt(2 m_e e T_e) / (e B)  [м]."""
    v_perp = np.sqrt(2.0 * E_CHARGE * T_e_eV / M_ELECTRON)
    return M_ELECTRON * v_perp / (E_CHARGE * np.where(B_total < 1e-9, 1e-9, B_total))


# ── Главная точка входа ────────────────────────────────────────────────────────

def run():
    print("\n" + "=" * 62)
    print("  МОДЕЛЬ 2 — ВАКУУМНАЯ КАМЕРА И МАГНИТНОЕ ПОЛЕ")
    print("=" * 62)

    # Сетка r-z (только верхнее полупространство)
    Nr, Nz = 200, 200
    r_1d    = np.linspace(0, CHAMBER_RADIUS, Nr)
    z_1d    = np.linspace(-0.005, CHAMBER_HEIGHT, Nz)
    R2D, Z2D = np.meshgrid(r_1d, z_1d, indexing='ij')

    Br2D, Bz2D = get_bfield(R2D, Z2D)
    B_mag  = np.sqrt(Br2D ** 2 + Bz2D ** 2)

    Ez     = electric_field()
    v_ExB  = exb_drift_speed(Br2D, Bz2D, Ez)
    r_L    = larmor_radius(B_mag)

    # ── Скалярные метрики в ключевых точках ───────────────────────
    r_rt     = R_RACETRACK
    z_rt     = 0.002
    Br_rt, Bz_rt = get_bfield(np.array([r_rt]), np.array([z_rt]))
    B_rt     = float(np.sqrt(Br_rt[0] ** 2 + Bz_rt[0] ** 2))
    v_ExB_rt = float(exb_drift_speed(Br_rt[0], Bz_rt[0], Ez))
    r_L_rt   = float(larmor_radius(B_rt))

    # Пиковое B на поверхности мишени (z = 0)
    r_scan   = np.linspace(1e-4, CHAMBER_RADIUS * 0.9, 500)
    Br_s, Bz_s = get_bfield(r_scan, np.full_like(r_scan, 0.0))
    B_surf   = np.sqrt(Br_s ** 2 + Bz_s ** 2)
    B_peak   = float(B_surf.max())

    # Коэффициент магнитного зеркала
    z_scan   = np.linspace(-0.005, 0.05, 300)
    Br_z, Bz_z = get_bfield(np.full_like(z_scan, r_rt), z_scan)
    B_zline  = np.sqrt(Br_z ** 2 + Bz_z ** 2)
    mirror_ratio = float(B_zline.max() / max(B_zline.min(), 1e-9))

    # Однородность B на поверхности мишени
    B_mean     = B_surf.mean()
    B_std      = B_surf.std()
    uniformity = float(B_std / B_mean * 100)

    # Циклотронная частота в треке
    omega_c  = E_CHARGE * B_rt / M_ELECTRON

    metrics = {
        "2.01 Пиковое B у мишени [мТл]"              : round(B_peak * 1e3, 2),
        "2.02 B в треке (r, z=2мм) [мТл]"            : round(B_rt * 1e3, 2),
        "2.03 Коэффициент магн. зеркала R_m"          : round(mirror_ratio, 2),
        "2.04 Скорость дрейфа E×B в треке [км/с]"    : round(v_ExB_rt / 1e3, 1),
        "2.05 Ларморовский радиус электрона r_L [мм]" : round(r_L_rt * 1e3, 3),
        "2.06 Циклотронная частота ω_c [ГГц]"         : round(omega_c / 1e9, 3),
        "2.07 Электрическое поле E_z [кВ/м]"          : round(abs(Ez) / 1e3, 2),
        "2.08 Однородность поля B  σ/μ [%]"           : round(uniformity, 1),
    }

    print("\n  Параметры камеры и магнитного поля:")
    for k, v in metrics.items():
        print(f"    {k}: {v}")

    # ── Графики ────────────────────────────────────────────────────
    fig = plt.figure(figsize=(16, 5))
    fig.suptitle("Модель 2 — Вакуумная камера и магнитное поле",
                 fontsize=13, fontweight='bold')
    gs = GridSpec(1, 3, figure=fig, wspace=0.40)

    # График 1 — 2D-карта поля B со линиями тока
    ax1 = fig.add_subplot(gs[0])
    zmask  = (z_1d >= 0)
    R_plot = R2D[:, zmask]
    Z_plot = Z2D[:, zmask]
    B_plot = B_mag[:, zmask]

    cf = ax1.contourf(R_plot * 1e2, Z_plot * 1e2,
                      B_plot * 1e3, levels=30, cmap='plasma')
    plt.colorbar(cf, ax=ax1, label='|B| [мТл]')
    r1d_s  = r_1d[::4]
    z1d_s  = z_1d[zmask][::4]
    Br_s2  = Br2D[::4, :][:, zmask][::1, ::4]
    Bz_s2  = Bz2D[::4, :][:, zmask][::1, ::4]
    ax1.streamplot(r1d_s * 1e2, z1d_s * 1e2,
                   Br_s2.T, Bz_s2.T,
                   color='white', linewidth=0.6, density=1.2, arrowsize=0.8)
    ax1.axhline(0, color='gray', lw=0.8, ls='--', label='Поверхность мишени')
    ax1.axvline(R_RACETRACK * 1e2, color='lime', lw=1.0, ls=':', label='Трек распыления')
    ax1.set_xlabel('r  [см]')
    ax1.set_ylabel('z  [см]')
    ax1.set_title('2D-карта магнитного поля')
    ax1.legend(fontsize=7, loc='upper right')

    # График 2 — |B| по радиусу на поверхности мишени
    ax2 = fig.add_subplot(gs[1])
    ax2.plot(r_scan * 1e2, B_surf * 1e3, 'steelblue', lw=2.0, label='B при z = 0')
    ax2.axvline(R_RACETRACK_INNER * 1e2, color='tomato', ls='--', lw=1.2,
                label='Внутр./внешн. граница трека')
    ax2.axvline(R_RACETRACK_OUTER * 1e2, color='tomato', ls='--', lw=1.2)
    ax2.axvline(R_RACETRACK * 1e2, color='forestgreen', ls=':', lw=1.5,
                label=f'Центр трека {R_RACETRACK*1e2:.1f} см')
    ax2.set_xlabel('r  [см]')
    ax2.set_ylabel('|B|  [мТл]')
    ax2.set_title('Поле B на поверхности мишени vs радиус')
    ax2.legend(fontsize=8)
    ax2.grid(True, alpha=0.3)

    # График 3 — Скорость дрейфа E×B на поверхности мишени
    v_ExB_surf = exb_drift_speed(Br_s, Bz_s, Ez)
    ax3 = fig.add_subplot(gs[2])
    ax3.plot(r_scan * 1e2, v_ExB_surf / 1e3, 'darkorange', lw=2.0)
    ax3.axvline(R_RACETRACK_INNER * 1e2, color='tomato', ls='--', lw=1.2,
                label='Границы трека')
    ax3.axvline(R_RACETRACK_OUTER * 1e2, color='tomato', ls='--', lw=1.2)
    ax3.axvline(R_RACETRACK * 1e2, color='forestgreen', ls=':', lw=1.5)
    ax3.set_xlabel('r  [см]')
    ax3.set_ylabel('v_ExB  [км/с]')
    ax3.set_title('Скорость дрейфа E×B на поверхности мишени')
    ax3.legend(fontsize=8)
    ax3.grid(True, alpha=0.3)

    plt.tight_layout()
    return metrics
