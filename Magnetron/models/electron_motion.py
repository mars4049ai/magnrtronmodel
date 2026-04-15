"""
Модель 3 — Движение электронов в камере
========================================
Моделирует вторичные электроны, рождённые у поверхности мишени, под
совместным действием электрического и магнитного полей.
Интегрирование методом RK45 (scipy) в 3D декартовых координатах.

Показатели качества
-------------------
- Начальный ларморовский радиус [мм]
- Циклотронная частота ω_c [ГГц]
- Скорость дрейфа E×B [км/с]
- Время удержания [нс]
- Число циклотронных оборотов
- Угол шага [град]
- Максимальное z [мм]
"""

import numpy as np
from scipy.integrate import solve_ivp
from scipy.interpolate import RegularGridInterpolator
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from mpl_toolkits.mplot3d import Axes3D   # noqa: F401

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from constants import (
    E_CHARGE, M_ELECTRON,
    VOLTAGE, TARGET_SUBSTRATE_GAP,
    CHAMBER_RADIUS, CHAMBER_HEIGHT,
    R_RACETRACK, R_RACETRACK_INNER, R_RACETRACK_OUTER,
    T_ELECTRON_EV,
)
from models.chamber import get_bfield


# ── Предварительное построение интерполяторов поля B ──────────────────────────

def _build_bfield_interpolators(Nr=80, Nz=80):
    """Интерполяторы Br(r,z) и Bz(r,z) на регулярной сетке."""
    r_1d = np.linspace(0.0, CHAMBER_RADIUS, Nr)
    z_1d = np.linspace(-0.01, CHAMBER_HEIGHT + 0.01, Nz)
    R2D, Z2D = np.meshgrid(r_1d, z_1d, indexing='ij')
    Br2D, Bz2D = get_bfield(R2D, Z2D)

    interp_Br = RegularGridInterpolator(
        (r_1d, z_1d), Br2D, method='linear', bounds_error=False, fill_value=0.0)
    interp_Bz = RegularGridInterpolator(
        (r_1d, z_1d), Bz2D, method='linear', bounds_error=False, fill_value=0.0)

    def bfield_xyz(x, y, z):
        r = np.sqrt(x**2 + y**2)
        r = max(r, 1e-12)
        Br = float(interp_Br([[r, z]])[0])
        Bz = float(interp_Bz([[r, z]])[0])
        Bx = Br * x / r
        By = Br * y / r
        return np.array([Bx, By, Bz])

    return bfield_xyz


# ── Правая часть ОДУ (сила Лоренца) ───────────────────────────────────────────

def _lorentz_rhs(t, state, bfield_xyz, Ez):
    """Уравнения движения электрона: m_e dv/dt = −e(E + v×B)."""
    x, y, z, vx, vy, vz = state
    B  = bfield_xyz(x, y, z)
    E  = np.array([0.0, 0.0, Ez])
    v  = np.array([vx, vy, vz])
    a  = -(E_CHARGE / M_ELECTRON) * (E + np.cross(v, B))
    return [vx, vy, vz, a[0], a[1], a[2]]


def _terminate_lost(t, state, *args):
    """Событие: электрон достиг плоскости подложки (z = TARGET_SUBSTRATE_GAP)."""
    return state[2] - TARGET_SUBSTRATE_GAP

_terminate_lost.terminal  = True
_terminate_lost.direction = 1


def _terminate_target(t, state, *args):
    """Событие: электрон вернулся к мишени (z = 0)."""
    return state[2]

_terminate_target.terminal  = True
_terminate_target.direction = -1


# ── Главная точка входа ────────────────────────────────────────────────────────

def run():
    print("\n" + "=" * 62)
    print("  МОДЕЛЬ 3 — ДВИЖЕНИЕ ЭЛЕКТРОНОВ В КАМЕРЕ")
    print("=" * 62)

    bfield_xyz = _build_bfield_interpolators()

    # Электрическое поле (усреднённое по оболочке)
    Ez = -VOLTAGE / TARGET_SUBSTRATE_GAP   # В/м

    # Начальные условия — вторичный электрон в точке трека распыления
    r0   = R_RACETRACK
    phi0 = 0.0
    z0   = 5e-4                            # сразу над поверхностью мишени [м]
    x0   = r0 * np.cos(phi0)
    y0   = r0 * np.sin(phi0)

    # Начальная кинетическая энергия ~3 эВ (средняя энергия вторичных e⁻)
    Ek0  = T_ELECTRON_EV * E_CHARGE
    v0   = np.sqrt(2.0 * Ek0 / M_ELECTRON)
    vx0  = 0.0
    vy0  = v0 * 0.3
    vz0  = v0 * 0.95

    state0 = [x0, y0, z0, vx0, vy0, vz0]

    # ── Определение времени интегрирования через циклотронный период ──
    B0     = bfield_xyz(x0, y0, z0)
    B_mag0 = float(np.linalg.norm(B0))
    omega_c = E_CHARGE * B_mag0 / M_ELECTRON
    T_c     = 2.0 * np.pi / omega_c
    t_max   = 120.0 * T_c

    print(f"\n  Циклотронный период T_c = {T_c*1e9:.3f} нс")
    print(f"  Интегрирование на {t_max*1e9:.1f} нс  ({t_max/T_c:.0f} периодов)…")

    sol = solve_ivp(
        fun=_lorentz_rhs,
        t_span=(0.0, t_max),
        y0=state0,
        args=(bfield_xyz, Ez),
        method='RK45',
        max_step=T_c / 40.0,
        rtol=1e-7, atol=1e-10,
        events=[_terminate_lost, _terminate_target],
        dense_output=False,
    )

    t   = sol.t
    x, y, z = sol.y[0], sol.y[1], sol.y[2]
    vx, vy, vz = sol.y[3], sol.y[4], sol.y[5]

    r_traj = np.sqrt(x**2 + y**2)
    v_mag  = np.sqrt(vx**2 + vy**2 + vz**2)
    Ek     = 0.5 * M_ELECTRON * v_mag**2 / E_CHARGE  # эВ

    # ── Показатели качества ────────────────────────────────────────
    Bvec_rt = bfield_xyz(x0, y0, z0)
    B_rt    = np.linalg.norm(Bvec_rt)
    r_L_rt  = M_ELECTRON * v0 / (E_CHARGE * max(B_rt, 1e-9))

    E_vec   = np.array([0.0, 0.0, Ez])
    ExB     = np.cross(E_vec, Bvec_rt)
    v_ExB   = np.linalg.norm(ExB) / max(B_rt**2, 1e-18)

    confinement_time = float(t[-1])
    n_revolutions    = confinement_time / T_c
    pitch_angle      = np.degrees(np.arctan2(np.sqrt(vx0**2 + vy0**2), vz0))
    max_z            = float(z.max())

    metrics = {
        "3.01 Нач. ларморовский радиус r_L [мм]" : round(r_L_rt * 1e3, 3),
        "3.02 Циклотронная частота ω_c [ГГц]"    : round(omega_c / 1e9, 3),
        "3.03 Скорость дрейфа E×B [км/с]"        : round(v_ExB / 1e3, 1),
        "3.04 Начальная скорость электрона [км/с]": round(v0 / 1e3, 1),
        "3.05 Время удержания [нс]"               : round(confinement_time * 1e9, 2),
        "3.06 Число цикл. оборотов"               : round(n_revolutions, 1),
        "3.07 Угол шага [град]"                   : round(pitch_angle, 1),
        "3.08 Максимальное z [мм]"                : round(max_z * 1e3, 2),
        "3.09 Конечная кин. энергия [эВ]"         : round(float(Ek[-1]), 2),
    }

    print("\n  Параметры движения электронов:")
    for k, v in metrics.items():
        print(f"    {k}: {v}")

    # ── Графики ────────────────────────────────────────────────────
    fig = plt.figure(figsize=(16, 5))
    fig.suptitle("Модель 3 — Движение электронов в камере",
                 fontsize=13, fontweight='bold')
    gs = GridSpec(1, 3, figure=fig, wspace=0.38)

    # График 1 — 3D-траектория
    ax1 = fig.add_subplot(gs[0], projection='3d')
    sc  = ax1.scatter(x * 1e2, y * 1e2, z * 1e2,
                      c=t * 1e9, cmap='viridis', s=0.4, lw=0)
    ax1.set_xlabel('x [см]'); ax1.set_ylabel('y [см]'); ax1.set_zlabel('z [см]')
    ax1.set_title('3D-траектория электрона')
    fig.colorbar(sc, ax=ax1, label='t [нс]', shrink=0.6, pad=0.1)

    # График 2 — r(t) и z(t)
    ax2 = fig.add_subplot(gs[1])
    t_ns = t * 1e9
    ax2.plot(t_ns, r_traj * 1e2, 'steelblue', lw=1.0, label='r(t)  [см]')
    ax2_r = ax2.twinx()
    ax2_r.plot(t_ns, z * 1e2, 'tomato', lw=1.0, alpha=0.8, label='z(t)  [см]')
    ax2.set_xlabel('Время  [нс]')
    ax2.set_ylabel('Радиальное положение r  [см]', color='steelblue')
    ax2_r.set_ylabel('Осевое положение z  [см]', color='tomato')
    ax2.set_title('r(t) и z(t)')
    lines1, lbl1 = ax2.get_legend_handles_labels()
    lines2, lbl2 = ax2_r.get_legend_handles_labels()
    ax2.legend(lines1 + lines2, lbl1 + lbl2, fontsize=8, loc='upper right')
    ax2.grid(True, alpha=0.3)

    # График 3 — Кинетическая энергия vs время
    ax3 = fig.add_subplot(gs[2])
    ax3.plot(t_ns, Ek, 'darkorchid', lw=1.2)
    ax3.axhline(T_ELECTRON_EV, color='tomato', ls='--', lw=1.2,
                label=f'Нач. E_k = {T_ELECTRON_EV} эВ')
    ax3.set_xlabel('Время  [нс]')
    ax3.set_ylabel('Кинетическая энергия  [эВ]')
    ax3.set_title('Кин. энергия электрона vs время')
    ax3.legend(fontsize=8)
    ax3.grid(True, alpha=0.3)

    plt.tight_layout()
    return metrics
