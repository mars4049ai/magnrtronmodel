"""
Модель 5 — Транспорт распылённых атомов (с оптимизацией однородности)
=======================================================================
Моделирует баллистический полёт распылённых атомов Cu от мишени к подложке
методом Монте-Карло. Включает полуаналитическое сканирование параметров для
поиска оптимальных условий максимальной однородности осаждения.

Физика улучшений
----------------
1. Обобщённое угловое распределение  f(θ) ∝ cos^n(θ)
   • n < 1 — более изотропное: шире углы, лучше покрытие центра подложки
   • n = 1 — стандартное косинусное (Ламберт)
   • n > 1 — надкосинусное: поток сфокусирован вперёд
   Обратная ОПФ: θ = arccos(v^{1/(n+1)}), v ~ Uniform[0,1]

2. Оптимальное расстояние мишень-подложка H
   Формула потока:  Φ(r) ∝ R_tr ∫₀^{2π} H^{n+1} / d^{n+3} dφ
   где d(φ) = √(r² + R_tr² − 2rR_tr cosφ + H²)
   Полуаналитическое сканирование H ∈ [40,180] мм × n ∈ [0.3,2.5]

3. Вращение подложки (rotate_substrate=True)
   Атомы с радиусом r_hit получают случайный азимут → азимутальная
   однородность устраняется полностью.

Показатели качества
-------------------
- Длина свободного пробега λ [мм]
- Эффективность транспорта η [%]
- Оптимальная высота H_opt [мм] и показатель n_opt
- NU стандарт / оптимум (аналитически и МК) [%]
- Улучшение NU [%пп]
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from constants import (
    K_BOLTZMANN, E_CHARGE, M_CU_ATOM,
    PRESSURE, TARGET_SUBSTRATE_GAP, SUBSTRATE_RADIUS,
    R_RACETRACK_INNER, R_RACETRACK_OUTER, R_RACETRACK,
    U_S_CU, N_MC_ATOMS,
)
from models.sputtering import sample_thompson


# ── Длина свободного пробега ───────────────────────────────────────────────────

def mean_free_path(pressure=PRESSURE, T_gas=600.0, d_Ar=3.40e-10):
    """λ = k_B T / (√2 π d² p)  [м]."""
    return K_BOLTZMANN * T_gas / (np.sqrt(2.0) * np.pi * d_Ar ** 2 * pressure)


# ── Обобщённое угловое распределение cos^n ────────────────────────────────────

def sample_cosine_n_angle(n_atoms, n_exp=1.0, rng=None):
    """Выборка угла θ из f(θ) ∝ cos^n_exp(θ) на [0, π/2].

    Обратная ОПФ: θ = arccos(v^(1/(n_exp+1))),  v ~ Uniform[0,1].
    При n_exp=1 воспроизводит косинусное распределение.
    При n_exp<1 — более изотропное (шире угловой конус → лучше покрытие центра).
    """
    if rng is None:
        rng = np.random.default_rng(42)
    v = rng.uniform(0.0, 1.0 - 1e-9, size=n_atoms)
    return np.arccos(v ** (1.0 / (n_exp + 1.0)))


# ── Полуаналитический радиальный поток ────────────────────────────────────────

def analytic_flux_radial(r_pts, H, n_exp, R_track=None, n_phi=360):
    """Нормированный поток у подложки на радиусах r_pts.

    Формула для кольцевого источника радиуса R_track с cos^n эмиссией:
        Φ(r) ∝ ∫₀^{2π} H^{n+1} / d(φ)^{n+3} dφ
    где d(φ) = √(r² + R_track² − 2·r·R_track·cosφ + H²).

    Векторизован по φ: shape (len(r_pts), n_phi).
    """
    if R_track is None:
        R_track = R_RACETRACK

    phi = np.linspace(0.0, 2.0 * np.pi, n_phi, endpoint=False)   # (n_phi,)
    r   = np.asarray(r_pts, dtype=float).reshape(-1, 1)            # (n_r, 1)

    d2 = r ** 2 + R_track ** 2 - 2.0 * r * R_track * np.cos(phi) + H ** 2
    d2 = np.maximum(d2, 1e-30)

    integrand = H ** (n_exp + 1.0) / d2 ** ((n_exp + 3.0) / 2.0)
    flux = np.mean(integrand, axis=1)   # усредняем по φ → (n_r,)

    fmax = flux.max()
    return flux / fmax if fmax > 1e-30 else flux


# ── Неоднородность NU ─────────────────────────────────────────────────────────

def compute_NU(flux_profile, r_pts, R_sub=SUBSTRATE_RADIUS):
    """NU [%] = (h_max − h_min) / (2 · h_mean) × 100 на диске подложки."""
    mask = np.asarray(r_pts) <= R_sub
    h    = np.asarray(flux_profile)[mask]
    if len(h) < 2 or h.mean() < 1e-30:
        return 100.0
    return float((h.max() - h.min()) / (2.0 * h.mean()) * 100.0)


# ── Сканирование пространства (H, n) ──────────────────────────────────────────

def scan_uniformity(r_pts, R_sub=SUBSTRATE_RADIUS,
                    H_vals=None, n_vals=None, R_track=None, n_phi=360):
    """Аналитическая карта NU(H, n).

    Returns: NU_map [n_H × n_n], H_vals, n_vals
    """
    if H_vals is None:
        H_vals = np.linspace(0.040, 0.180, 25)
    if n_vals is None:
        n_vals = np.linspace(0.3, 2.5, 20)
    if R_track is None:
        R_track = R_RACETRACK

    NU_map = np.zeros((len(H_vals), len(n_vals)))
    for i, H in enumerate(H_vals):
        for j, n in enumerate(n_vals):
            flux = analytic_flux_radial(r_pts, H, n, R_track, n_phi)
            NU_map[i, j] = compute_NU(flux, r_pts, R_sub)

    return NU_map, H_vals, n_vals


def find_optimal_params(NU_map, H_vals, n_vals):
    """Находит (H_opt, n_opt) с минимальной NU. Returns: H_opt, n_opt, NU_opt, i_opt, j_opt."""
    i_opt, j_opt = np.unravel_index(np.argmin(NU_map), NU_map.shape)
    return (float(H_vals[i_opt]), float(n_vals[j_opt]),
            float(NU_map[i_opt, j_opt]), int(i_opt), int(j_opt))


# ── Монте-Карло транспорт ──────────────────────────────────────────────────────

def run_transport(n_atoms=N_MC_ATOMS, ionised_fraction=0.08,
                  H=TARGET_SUBSTRATE_GAP, n_exp=1.0,
                  rotate_substrate=False, rng=None):
    """Запускает n_atoms распылённых атомов Cu и отслеживает их до подложки.

    Parameters
    ----------
    H                : расстояние мишень-подложка [м]
    n_exp            : показатель углового распределения cos^n
    rotate_substrate : вращение подложки (устраняет азимутальную нерав-ть)
    """
    if rng is None:
        rng = np.random.default_rng(2024)

    # Источник: равномерно по кольцевой зоне трека
    r_in  = R_RACETRACK_INNER
    r_out = R_RACETRACK_OUTER
    u_r   = rng.uniform(0.0, 1.0, n_atoms)
    r_src = np.sqrt(r_in ** 2 + u_r * (r_out ** 2 - r_in ** 2))
    phi_s = rng.uniform(0.0, 2.0 * np.pi, n_atoms)
    x_src = r_src * np.cos(phi_s)
    y_src = r_src * np.sin(phi_s)

    # Распределение Томсона
    E_samp = sample_thompson(n_atoms, rng=rng)

    # Обобщённое угловое распределение cos^n_exp
    theta  = sample_cosine_n_angle(n_atoms, n_exp=n_exp, rng=rng)
    phi_v  = rng.uniform(0.0, 2.0 * np.pi, n_atoms)

    sin_t = np.sin(theta)
    cos_t = np.cos(theta)
    dvx   = sin_t * np.cos(phi_v)
    dvy   = sin_t * np.sin(phi_v)
    dvz   = cos_t   # всегда вверх, к подложке

    t_par  = H / np.where(dvz > 1e-9, dvz, 1e-9)

    x_hit     = x_src + dvx * t_par
    y_hit     = y_src + dvy * t_par
    r_hit_all = np.sqrt(x_hit ** 2 + y_hit ** 2)

    # Поправка для ионизированных атомов (дрейф E×B)
    is_ion = rng.random(n_atoms) < ionised_fraction
    if is_ion.any():
        r_L_ion  = 0.005   # ~5 мм
        dphi_ion = rng.uniform(-np.pi, np.pi, is_ion.sum())
        x_hit[is_ion] += r_L_ion * np.cos(dphi_ion)
        y_hit[is_ion] += r_L_ion * np.sin(dphi_ion)
        r_hit_all[is_ion] = np.sqrt(x_hit[is_ion] ** 2 + y_hit[is_ion] ** 2)

    # Вращение подложки: случайный азимут посадки → r_hit без изменений
    if rotate_substrate:
        phi_rand = rng.uniform(0.0, 2.0 * np.pi, n_atoms)
        x_hit = r_hit_all * np.cos(phi_rand)
        y_hit = r_hit_all * np.sin(phi_rand)

    # Отбор попавших на подложку
    mask_hit  = r_hit_all <= SUBSTRATE_RADIUS
    r_hit     = r_hit_all[mask_hit]
    E_hit     = E_samp[mask_hit]
    theta_hit = np.arccos(np.clip(dvz[mask_hit], -1.0, 1.0))

    return r_hit, E_hit, theta_hit, int(mask_hit.sum())


# ── Вспомогательная функция для гистограммы потока ────────────────────────────

def _make_flux_histogram(r_hit, r_edges, n_total):
    """Возвращает flux_density [1/м²] нормированную на 1 запущенный атом."""
    shell_area   = np.pi * (r_edges[1:] ** 2 - r_edges[:-1] ** 2)
    flux_hist, _ = np.histogram(r_hit, bins=r_edges)
    return flux_hist / np.where(shell_area > 0, shell_area, 1e-30) / n_total


# ── Главная точка входа ────────────────────────────────────────────────────────

def run():
    print("\n" + "=" * 62)
    print("  МОДЕЛЬ 5 — ТРАНСПОРТ АТОМОВ (ОПТИМИЗАЦИЯ ОДНОРОДНОСТИ)")
    print("=" * 62)

    rng_std = np.random.default_rng(1337)
    rng_opt = np.random.default_rng(42)

    # ── 1. Длина свободного пробега ───────────────────────────────
    lam           = mean_free_path()
    collisionless = lam > TARGET_SUBSTRATE_GAP

    # ── 2. Стандартный МК-прогон (H=80мм, n=1, без вращения) ─────
    r_hit_std, E_hit_std, theta_std, n_hit_std = run_transport(
        N_MC_ATOMS, H=TARGET_SUBSTRATE_GAP, n_exp=1.0,
        rotate_substrate=False, rng=rng_std)

    n_rbins    = 40
    r_edges    = np.linspace(0.0, SUBSTRATE_RADIUS, n_rbins + 1)
    r_cent     = 0.5 * (r_edges[:-1] + r_edges[1:])

    flux_density_std = _make_flux_histogram(r_hit_std, r_edges, N_MC_ATOMS)
    NU_std_mc        = compute_NU(flux_density_std, r_cent)
    eta_std          = n_hit_std / N_MC_ATOMS * 100.0

    # ── 3. Аналитическое сканирование параметров (H, n) ──────────
    print("\n  Аналитическое сканирование NU(H, n) — подождите…")
    H_vals = np.linspace(0.040, 0.180, 25)
    n_vals = np.linspace(0.3, 2.5, 20)

    NU_map, _, _ = scan_uniformity(r_cent, SUBSTRATE_RADIUS,
                                   H_vals=H_vals, n_vals=n_vals, n_phi=360)

    H_opt, n_opt, NU_opt_an, i_opt, j_opt = find_optimal_params(NU_map, H_vals, n_vals)

    # Аналитическая NU при стандартных параметрах (честное сравнение)
    flux_an_std = analytic_flux_radial(r_cent, TARGET_SUBSTRATE_GAP, 1.0)
    NU_std_an   = compute_NU(flux_an_std, r_cent)

    print(f"  → H_opt = {H_opt*1e3:.0f} мм,  n_opt = {n_opt:.2f}")
    print(f"  → NU: стандарт = {NU_std_an:.1f} %  →  оптимум = {NU_opt_an:.1f} %")

    # ── 4. Оптимизированный МК-прогон (H_opt, n_opt, вращение) ───
    r_hit_opt, E_hit_opt, theta_opt, n_hit_opt = run_transport(
        N_MC_ATOMS, H=H_opt, n_exp=n_opt,
        rotate_substrate=True, rng=rng_opt)

    flux_density_opt = _make_flux_histogram(r_hit_opt, r_edges, N_MC_ATOMS)
    NU_opt_mc        = compute_NU(flux_density_opt, r_cent)
    eta_opt          = n_hit_opt / N_MC_ATOMS * 100.0

    # ── 5. Вспомогательные метрики (из стандартного прогона) ──────
    E_mean_hit  = float(E_hit_std.mean())
    theta_deg   = np.degrees(theta_std)
    q25, q75    = np.percentile(theta_deg, [25, 75])
    angular_iqr = q75 - q25

    centre_flux  = flux_density_std[0] if flux_density_std[0] > 0 else flux_density_std.max()
    uniform_mask = np.abs(flux_density_std - centre_flux) / max(centre_flux, 1e-9) < 0.10
    r_uniform    = float(r_cent[uniform_mask].max()) if uniform_mask.any() else 0.0

    # ── Показатели качества ────────────────────────────────────────
    metrics = {
        "5.01 Длина свободного пробега λ [мм]"          : round(lam * 1e3, 1),
        "5.02 Бесстолкновительный транспорт?"            : "Да" if collisionless else "Нет",
        "5.03 Эффективность транспорта η, стандарт [%]" : round(eta_std, 2),
        "5.04 Эффективность транспорта η, оптимум [%]"  : round(eta_opt, 2),
        "5.05 Ср. энергия атомов у подложки [эВ]"       : round(E_mean_hit, 3),
        "5.06 Ср. энергия атомов у мишени [эВ]"         : round(U_S_CU / 2.0, 3),
        "5.07 Угловой разброс МКД [°]"                  : round(angular_iqr, 1),
        "5.08 Радиус однородности ±10 % [мм]"           : round(r_uniform * 1e3, 1),
        "5.09 Доля ионизированных атомов [%]"           : 8,
        "5.10 Оптимальная высота H_opt [мм]"            : round(H_opt * 1e3, 1),
        "5.11 Оптимальный показатель n_opt"             : round(n_opt, 2),
        "5.12 NU стандарт — аналитически [%]"           : round(NU_std_an, 2),
        "5.13 NU оптимум  — аналитически [%]"           : round(NU_opt_an, 2),
        "5.14 NU стандарт — МК [%]"                     : round(NU_std_mc, 2),
        "5.15 NU оптимум  — МК [%]"                     : round(NU_opt_mc, 2),
        "5.16 Улучшение NU [%пп]"                       : round(NU_std_mc - NU_opt_mc, 2),
        "5.17 Вращение подложки"                        : "Да",
    }

    print("\n  Параметры транспорта атомов:")
    for k, v in metrics.items():
        print(f"    {k}: {v}")

    # ── Графики ────────────────────────────────────────────────────
    fig = plt.figure(figsize=(16, 5))
    fig.suptitle("Модель 5 — Транспорт атомов: оптимизация однородности осаждения",
                 fontsize=13, fontweight='bold')
    gs = GridSpec(1, 3, figure=fig, wspace=0.42)

    # ── График 1: Аналитическая карта NU(H, n) ────────────────────
    ax1 = fig.add_subplot(gs[0])
    im  = ax1.imshow(
        NU_map, origin='lower', aspect='auto', cmap='RdYlGn_r',
        extent=[n_vals[0], n_vals[-1], H_vals[0] * 1e3, H_vals[-1] * 1e3],
        vmin=0, vmax=min(NU_map.max(), 60))
    plt.colorbar(im, ax=ax1, label='NU [%]')
    ax1.plot(n_opt, H_opt * 1e3, 'w*', ms=16, zorder=10,
             label=f'Оптимум\nH={H_opt*1e3:.0f}мм, n={n_opt:.2f}\nNU={NU_opt_an:.1f}%')
    ax1.axhline(TARGET_SUBSTRATE_GAP * 1e3, color='cyan', ls='--', lw=1.3,
                label=f'Стандарт H={TARGET_SUBSTRATE_GAP*1e3:.0f}мм')
    ax1.axvline(1.0, color='cyan', ls=':', lw=1.3, label='n=1 (Ламберт)')
    ax1.set_xlabel('Показатель n  (cos^n θ)')
    ax1.set_ylabel('Высота мишень-подложка H  [мм]')
    ax1.set_title('Карта неоднородности NU(H, n)\n(полуаналитически)')
    ax1.legend(fontsize=7, loc='upper right')

    # ── График 2: Сравнение радиальных профилей потока ────────────
    ax2 = fig.add_subplot(gs[1])
    f_std_norm = flux_density_std / max(flux_density_std.max(), 1e-30)
    f_opt_norm = flux_density_opt / max(flux_density_opt.max(), 1e-30)
    ax2.plot(r_cent * 1e2, f_std_norm, 'steelblue', lw=2.0, ls='--',
             label=f'Стандарт (H=80мм, n=1)\nNU = {NU_std_mc:.1f} %')
    ax2.plot(r_cent * 1e2, f_opt_norm, 'forestgreen', lw=2.5,
             label=f'Оптимум (H={H_opt*1e3:.0f}мм, n={n_opt:.2f})\nNU = {NU_opt_mc:.1f} %')
    ax2.fill_between(r_cent * 1e2, f_opt_norm, alpha=0.15, color='forestgreen')
    ax2.axvline(SUBSTRATE_RADIUS * 1e2, color='gray', ls=':', lw=1.2,
                label='Граница подложки')
    # Горизонтальные пунктиры ±5% от среднего оптимального потока
    opt_mean = f_opt_norm.mean()
    ax2.axhline(opt_mean * 1.05, color='forestgreen', ls=':', lw=0.8, alpha=0.6)
    ax2.axhline(opt_mean * 0.95, color='forestgreen', ls=':', lw=0.8, alpha=0.6,
                label='±5 % от среднего')
    ax2.set_xlabel('r  [см]')
    ax2.set_ylabel('Нормированная плотность потока')
    ax2.set_title('Сравнение радиальных профилей потока')
    ax2.legend(fontsize=8)
    ax2.grid(True, alpha=0.3)

    # ── График 3: Угловые распределения ──────────────────────────
    ax3 = fig.add_subplot(gs[2], projection='polar')
    theta_arr  = np.linspace(0.0, np.pi / 2.0, 300)
    f1 = np.cos(theta_arr) ** 1.0
    fn = np.cos(theta_arr) ** n_opt
    theta_sym = np.concatenate([-theta_arr[::-1], theta_arr])
    f1_sym    = np.concatenate([f1[::-1], f1]) / f1.max()
    fn_sym    = np.concatenate([fn[::-1], fn]) / fn.max()
    ax3.plot(theta_sym, f1_sym, 'steelblue', lw=2.0, ls='--', label='cos¹θ (стандарт)')
    ax3.plot(theta_sym, fn_sym, 'forestgreen', lw=2.5,
             label=f'cos^{{{n_opt:.2f}}}θ (оптимум)')
    ax3.set_thetamax(180)
    ax3.set_thetamin(0)
    ax3.set_theta_zero_location('N')
    ax3.set_theta_direction(-1)
    ax3.set_title('Угловые распределения\ncosθ vs cos^n θ', va='bottom', pad=15)
    ax3.legend(fontsize=8, loc='lower left', bbox_to_anchor=(1.05, 0.0))

    plt.tight_layout(rect=[0, 0, 1, 0.95])

    # Возвращаем 4-tuple: оптимум, стандарт, бины
    return metrics, flux_density_opt, r_cent, flux_density_std
