"""
Модель 6 — Осаждение плёнки на подложку
========================================
Преобразует распределение потока атомов из Модели 5 в профиль толщины плёнки,
вычисляет скорость роста, однородность и накопленную толщину vs время.

Физика
------
Локальная скорость роста толщины плёнки при радиусе r:

    dh/dt (r) = Φ(r) · M_Cu · s / (ρ_Cu · N_A)

где
    Φ(r) — локальный поток атомов [атом/м²/с] из МК-гистограммы
    M_Cu — молярная масса меди [кг/моль]
    s    — коэффициент прилипания (≈ 1 для Cu на подложке при комн. t)
    ρ_Cu — плотность меди [кг/м³]
    N_A  — число Авогадро

Показатели качества
-------------------
- Скорость осаждения в центре [нм/мин]
- Толщина плёнки в центре/на краю после 60 с [нм]
- Неоднородность NU = (h_max − h_min)/(2 h_mean) × 100 % [%]
- Радиус однородности ±5 % [мм]
- Оценка шероховатости (σ_h) [нм]
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from constants import (
    E_CHARGE, M_CU_MOL, RHO_CU, N_AVOGADRO,
    SUBSTRATE_RADIUS, DEPOSITION_TIME, STICKING_COEFF,
    VOLTAGE, V_PLASMA, ION_CURRENT_DENSITY,
    U_S_CU, E_TH_CU_AR,
)
from models.sputtering import sputtering_yield
from models.atom_transport import run_transport, mean_free_path


# ── Скорость роста плёнки ──────────────────────────────────────────────────────

def thickness_profile(flux_density_norm, r_centres, total_flux):
    """Скорость роста толщины [нм/с] в каждом радиальном бине."""
    flux_local = flux_density_norm * total_flux
    dh_dt      = flux_local * M_CU_MOL * STICKING_COEFF / (RHO_CU * N_AVOGADRO)
    return dh_dt * 1e9   # нм/с


# ── Главная точка входа ────────────────────────────────────────────────────────

def run(flux_density=None, r_cent=None):
    """
    Parameters
    ----------
    flux_density : необязательный ndarray из atom_transport.run()
    r_cent       : необязательный ndarray из atom_transport.run()

    Если не переданы — транспорт пересчитывается внутри.
    """
    print("\n" + "=" * 62)
    print("  МОДЕЛЬ 6 — ОСАЖДЕНИЕ ПЛЁНКИ НА ПОДЛОЖКУ")
    print("=" * 62)

    from numpy.random import default_rng
    rng = default_rng(555)

    # ── Пересчёт транспорта (если данные не переданы) ─────────────
    if flux_density is None or r_cent is None:
        from models.atom_transport import run_transport
        from constants import N_MC_ATOMS
        r_hit, E_hit, _, n_hit, _ = run_transport(N_MC_ATOMS, rng=rng)
        eta = n_hit / N_MC_ATOMS

        n_rbins  = 40
        r_edges  = np.linspace(0.0, SUBSTRATE_RADIUS, n_rbins + 1)
        r_cent   = 0.5 * (r_edges[:-1] + r_edges[1:])
        shell_area = np.pi * (r_edges[1:] ** 2 - r_edges[:-1] ** 2)
        flux_hist, _ = np.histogram(r_hit, bins=r_edges)
        flux_density = flux_hist / shell_area / N_MC_ATOMS
    else:
        # Оценка eta интегрированием flux_density по площадям колец
        dr_est = (r_cent[1] - r_cent[0]) if len(r_cent) > 1 else SUBSTRATE_RADIUS / 40
        r_lo   = np.maximum(r_cent - dr_est / 2, 0.0)
        r_hi   = r_cent + dr_est / 2
        shell_areas_est = np.pi * (r_hi ** 2 - r_lo ** 2)
        eta = float(np.clip(np.sum(flux_density * shell_areas_est), 0.01, 1.0))

    # Нормировка flux_density (интеграл по площади подложки = 1)
    dr            = r_cent[1] - r_cent[0] if len(r_cent) > 1 else 1e-3
    annular_areas = 2.0 * np.pi * r_cent * dr
    total_norm    = np.sum(flux_density * annular_areas)
    flux_norm     = flux_density / total_norm if total_norm > 0 else flux_density

    # Суммарный поток атомов [атом/м²_подложки/с]
    E_ion_op       = VOLTAGE + V_PLASMA
    Y_op           = float(sputtering_yield(E_ion_op))
    Phi_source     = Y_op * ION_CURRENT_DENSITY / E_CHARGE
    target_area    = np.pi * (0.055 ** 2 - 0.020 ** 2)   # кольцо трека
    substrate_area = np.pi * SUBSTRATE_RADIUS ** 2
    total_flux_sub = Phi_source * target_area / substrate_area * eta

    # Профиль скорости роста [нм/с]
    dh_dt     = thickness_profile(flux_norm, r_cent, total_flux_sub)

    # Толщина плёнки после DEPOSITION_TIME [нм]
    h_profile = dh_dt * DEPOSITION_TIME

    # ── Показатели качества ────────────────────────────────────────
    h_centre = float(h_profile[0]) if h_profile[0] > 0 else float(h_profile.max())
    h_edge   = float(h_profile[-1])
    h_max    = float(h_profile.max())
    h_min    = float(h_profile.min())
    h_mean   = float(h_profile.mean())

    NU = (h_max - h_min) / (2.0 * max(h_mean, 1e-9)) * 100.0  # %

    # Радиус однородности ±5 %
    uniform5_mask = np.abs(h_profile - h_centre) / max(h_centre, 1e-9) < 0.05
    r_uniform5    = float(r_cent[uniform5_mask].max()) if uniform5_mask.any() else 0.0

    GR_centre = float(dh_dt[0]) * 60.0   # нм/мин
    sigma_h   = float(h_profile.std())

    # Накопленная толщина в центре vs время
    t_arr   = np.linspace(0.0, 300.0, 300)   # 0–300 с
    h_t_arr = dh_dt[0] * t_arr               # нм

    metrics = {
        "6.01 Выход распыления Y [атом/ион]"              : round(Y_op, 3),
        "6.02 Суммарный поток у подложки [ат/м²/с]"       : f"{total_flux_sub:.3e}",
        "6.03 Скорость осаждения (центр) [нм/мин]"        : round(GR_centre, 2),
        "6.04 Толщина плёнки в центре [нм]"               : round(h_centre, 2),
        "6.05 Толщина плёнки на краю [нм]"                : round(h_edge, 2),
        "6.06 Неоднородность NU [%]"                      : round(NU, 2),
        "6.07 Радиус однородности ±5 % [мм]"              : round(r_uniform5 * 1e3, 1),
        "6.08 Оценка шероховатости σ_h [нм]"              : round(sigma_h, 3),
        "6.09 Время осаждения [с]"                        : DEPOSITION_TIME,
    }

    print("\n  Параметры осаждения плёнки:")
    for k, v in metrics.items():
        print(f"    {k}: {v}")

    # ── Графики ────────────────────────────────────────────────────
    fig = plt.figure(figsize=(16, 5))
    fig.suptitle("Модель 6 — Осаждение плёнки на подложку",
                 fontsize=13, fontweight='bold')
    gs = GridSpec(1, 3, figure=fig, wspace=0.42)

    # График 1 — Профиль толщины h(r)
    ax1 = fig.add_subplot(gs[0])
    ax1.plot(r_cent * 1e2, h_profile, 'steelblue', lw=2.5,
             label=f't = {DEPOSITION_TIME:.0f} с')
    ax1.fill_between(r_cent * 1e2, h_profile, alpha=0.20, color='steelblue')
    if r_uniform5 > 0:
        ax1.axvline(r_uniform5 * 1e2, color='tomato', ls='--', lw=1.5,
                    label=f'Однородность ±5 %: {r_uniform5*1e2:.1f} см')
    ax1.axhline(h_centre * 0.95, color='gray', ls=':', lw=1.0, alpha=0.7)
    ax1.axhline(h_centre * 1.05, color='gray', ls=':', lw=1.0, alpha=0.7)
    ax1.set_xlabel('r  [см]')
    ax1.set_ylabel('Толщина плёнки  [нм]')
    ax1.set_title(f'Профиль толщины  (NU = {NU:.1f} %)')
    ax1.legend(fontsize=8)
    ax1.grid(True, alpha=0.3)

    # График 2 — 2D-карта толщины (тепловая карта)
    ax2 = fig.add_subplot(gs[1])
    n_grid = 200
    x_g    = np.linspace(-SUBSTRATE_RADIUS, SUBSTRATE_RADIUS, n_grid)
    y_g    = np.linspace(-SUBSTRATE_RADIUS, SUBSTRATE_RADIUS, n_grid)
    Xg, Yg = np.meshgrid(x_g, y_g)
    Rg      = np.sqrt(Xg ** 2 + Yg ** 2)
    h_2d    = np.interp(Rg, r_cent, h_profile,
                        left=h_profile[0], right=0.0)
    h_2d[Rg > SUBSTRATE_RADIUS] = np.nan

    im = ax2.imshow(h_2d, origin='lower',
                    extent=[-SUBSTRATE_RADIUS * 1e2, SUBSTRATE_RADIUS * 1e2,
                            -SUBSTRATE_RADIUS * 1e2, SUBSTRATE_RADIUS * 1e2],
                    cmap='inferno', aspect='equal')
    plt.colorbar(im, ax=ax2, label='Толщина [нм]')
    circle = plt.Circle((0, 0), SUBSTRATE_RADIUS * 1e2,
                         color='white', fill=False, lw=1.5, ls='--')
    ax2.add_patch(circle)
    ax2.set_xlabel('x  [см]')
    ax2.set_ylabel('y  [см]')
    ax2.set_title('2D-карта толщины плёнки на подложке')

    # График 3 — Накопленная толщина vs время в центре
    ax3 = fig.add_subplot(gs[2])
    ax3.plot(t_arr, h_t_arr, 'steelblue', lw=2.5)
    ax3.axvline(DEPOSITION_TIME, color='tomato', ls='--', lw=1.5,
                label=f't = {DEPOSITION_TIME:.0f} с → {h_centre:.1f} нм')
    ax3.set_xlabel('Время осаждения  [с]')
    ax3.set_ylabel('Толщина в центре  [нм]')
    ax3.set_title('Накопленная толщина vs время')
    ax3.legend(fontsize=9)
    ax3.grid(True, alpha=0.3)

    plt.tight_layout()
    return metrics
