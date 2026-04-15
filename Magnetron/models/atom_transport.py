"""
Модель 5 — Транспорт распылённых атомов (с оптимизацией однородности)
=======================================================================
Моделирует полёт распылённых атомов Cu от мишени к подложке методом
Монте-Карло. Включает полуаналитическое сканирование параметров для
поиска оптимальных условий максимальной однородности осаждения.

Физика улучшений (v2)
---------------------
1. Обобщённое угловое распределение  f(theta) ~ cos^n(theta)
   - n < 1 -- более изотропное: шире углы, лучше покрытие центра подложки
   - n = 1 -- стандартное косинусное (Ламберт)
   - n > 1 -- надкосинусное: поток сфокусирован вперёд
   Обратная ОПФ: theta = arccos(v^{1/(n+1)}), v ~ Uniform[0,1]

2. Оптимальное расстояние мишень-подложка H
   Формула потока:  Phi(r) ~ R_tr int_0^{2pi} H^{n+1} / d^{n+3} dphi
   где d(phi) = sqrt(r^2 + R_tr^2 - 2rR_tr cos(phi) + H^2)
   Полуаналитическое сканирование H in [30,200] мм x n in [0.2,3.0]

3. Вращение подложки (rotate_substrate=True)
   Атомы с радиусом r_hit получают случайный азимут -> азимутальная
   однородность устраняется полностью.

4. НОВОЕ: Газофазное рассеяние (scattering)
   При давлении ~0.5 Па длина свободного пробега lambda сопоставима
   с зазором H. Часть атомов испытывает столкновения с Ar, что
   рандомизирует направление и снижает энергию. Это заполняет
   центральную зону подложки и сглаживает радиальный профиль.

5. НОВОЕ: Эрозионно-взвешенный источник
   Реальный рейстрек имеет V-образный профиль эрозии. Взвешивание
   эмиссии по глубине эрозии (гауссиан вокруг R_RACETRACK) перераспре-
   деляет поток атомов и улучшает однородность.

6. НОВОЕ: Многокольцевой аналитический поток
   Суммируем вклады от нескольких радиусов через ширину рейстрека
   вместо одного эффективного кольца.

7. НОВОЕ: Радиальное смещение подложки (substrate sweep)
   Осцилляция центра подложки на малую амплитуду усредняет
   радиальные неоднородности.

Показатели качества
-------------------
- Длина свободного пробега lambda [мм]
- Эффективность транспорта eta [%]
- Оптимальная высота H_opt [мм] и показатель n_opt
- NU стандарт / оптимум (аналитически и МК) [%]
- Улучшение NU [%пп]
- Доля рассеянных атомов [%]
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from constants import (
    K_BOLTZMANN, E_CHARGE, M_CU_ATOM, M_AR,
    PRESSURE, TARGET_SUBSTRATE_GAP, SUBSTRATE_RADIUS,
    R_RACETRACK_INNER, R_RACETRACK_OUTER, R_RACETRACK,
    U_S_CU, N_MC_ATOMS,
)
from models.sputtering import sample_thompson


# ── Длина свободного пробега ───────────────────────────────────────────────────

def mean_free_path(pressure=PRESSURE, T_gas=600.0, d_Ar=3.40e-10):
    """lambda = k_B T / (sqrt(2) pi d^2 p)  [м]."""
    return K_BOLTZMANN * T_gas / (np.sqrt(2.0) * np.pi * d_Ar ** 2 * pressure)


# ── Обобщённое угловое распределение cos^n ────────────────────────────────────

def sample_cosine_n_angle(n_atoms, n_exp=1.0, rng=None):
    """Выборка угла theta из f(theta) ~ cos^n_exp(theta) на [0, pi/2].

    Обратная ОПФ: theta = arccos(v^(1/(n_exp+1))),  v ~ Uniform[0,1].
    При n_exp=1 воспроизводит косинусное распределение.
    При n_exp<1 -- более изотропное (шире угловой конус -> лучше покрытие центра).
    """
    if rng is None:
        rng = np.random.default_rng(42)
    v = rng.uniform(0.0, 1.0 - 1e-9, size=n_atoms)
    return np.arccos(v ** (1.0 / (n_exp + 1.0)))


# ── Эрозионный профиль рейстрека (V-groove) ──────────────────────────────────

def erosion_weight(r, R_center=R_RACETRACK, sigma=None):
    """Гауссиан эрозионного профиля вдоль радиуса мишени.

    Реальный рейстрек имеет максимум эрозии на R_center (центр трека)
    и спадает к внутреннему/внешнему краям. sigma определяет ширину
    зоны активной эрозии.

    Returns: ненормированные веса w(r).
    """
    if sigma is None:
        sigma = (R_RACETRACK_OUTER - R_RACETRACK_INNER) / 4.0
    return np.exp(-0.5 * ((r - R_center) / sigma) ** 2)


# ── Полуаналитический радиальный поток (многокольцевой) ───────────────────────

def analytic_flux_radial(r_pts, H, n_exp, R_track=None, n_phi=360,
                         multi_ring=False, n_rings=7):
    """Нормированный поток у подложки на радиусах r_pts.

    Формула для кольцевого источника радиуса R_track с cos^n эмиссией:
        Phi(r) ~ int_0^{2pi} H^{n+1} / d(phi)^{n+3} dphi
    где d(phi) = sqrt(r^2 + R_track^2 - 2*r*R_track*cos(phi) + H^2).

    Если multi_ring=True, суммируем вклады от n_rings колец по ширине
    рейстрека, взвешенных эрозионным профилем.
    """
    if R_track is None:
        R_track = R_RACETRACK

    phi = np.linspace(0.0, 2.0 * np.pi, n_phi, endpoint=False)   # (n_phi,)
    r   = np.asarray(r_pts, dtype=float).reshape(-1, 1)            # (n_r, 1)

    if multi_ring:
        # Суммируем вклады от нескольких радиусов через ширину трека
        R_rings = np.linspace(R_RACETRACK_INNER, R_RACETRACK_OUTER, n_rings)
        weights = erosion_weight(R_rings) * R_rings  # * r для учёта площади
        weights /= weights.sum()

        flux = np.zeros(len(r_pts))
        for R_k, w_k in zip(R_rings, weights):
            d2 = r ** 2 + R_k ** 2 - 2.0 * r * R_k * np.cos(phi) + H ** 2
            d2 = np.maximum(d2, 1e-30)
            integrand = H ** (n_exp + 1.0) / d2 ** ((n_exp + 3.0) / 2.0)
            flux += w_k * np.mean(integrand, axis=1)
    else:
        d2 = r ** 2 + R_track ** 2 - 2.0 * r * R_track * np.cos(phi) + H ** 2
        d2 = np.maximum(d2, 1e-30)
        integrand = H ** (n_exp + 1.0) / d2 ** ((n_exp + 3.0) / 2.0)
        flux = np.mean(integrand, axis=1)

    fmax = flux.max()
    return flux / fmax if fmax > 1e-30 else flux


# ── Неоднородность NU ─────────────────────────────────────────────────────────

def compute_NU(flux_profile, r_pts, R_sub=SUBSTRATE_RADIUS):
    """NU [%] = (h_max - h_min) / (2 * h_mean) x 100 на диске подложки."""
    mask = np.asarray(r_pts) <= R_sub
    h    = np.asarray(flux_profile)[mask]
    if len(h) < 2 or h.mean() < 1e-30:
        return 100.0
    return float((h.max() - h.min()) / (2.0 * h.mean()) * 100.0)


# ── Сканирование пространства (H, n) ──────────────────────────────────────────

def scan_uniformity(r_pts, R_sub=SUBSTRATE_RADIUS,
                    H_vals=None, n_vals=None, R_track=None, n_phi=360,
                    multi_ring=False):
    """Аналитическая карта NU(H, n).

    Returns: NU_map [n_H x n_n], H_vals, n_vals
    """
    if H_vals is None:
        H_vals = np.linspace(0.030, 0.200, 35)
    if n_vals is None:
        n_vals = np.linspace(0.2, 3.0, 30)
    if R_track is None:
        R_track = R_RACETRACK

    NU_map = np.zeros((len(H_vals), len(n_vals)))
    for i, H in enumerate(H_vals):
        for j, n in enumerate(n_vals):
            flux = analytic_flux_radial(r_pts, H, n, R_track, n_phi,
                                        multi_ring=multi_ring)
            NU_map[i, j] = compute_NU(flux, r_pts, R_sub)

    return NU_map, H_vals, n_vals


def find_optimal_params(NU_map, H_vals, n_vals):
    """Находит (H_opt, n_opt) с минимальной NU.

    Returns: H_opt, n_opt, NU_opt, i_opt, j_opt.
    """
    i_opt, j_opt = np.unravel_index(np.argmin(NU_map), NU_map.shape)
    return (float(H_vals[i_opt]), float(n_vals[j_opt]),
            float(NU_map[i_opt, j_opt]), int(i_opt), int(j_opt))


# ── Газофазное рассеяние ──────────────────────────────────────────────────────

def _apply_gas_scattering(x_hit, y_hit, dvx, dvy, dvz, E_samp,
                          H, lam, rng):
    """Моделирует столкновения с атомами Ar в газовой фазе.

    Каждый атом пролетает путь ~ H/cos(theta). Вероятность столкновения:
        P_coll = 1 - exp(-path / lambda)

    При столкновении:
    - Направление рандомизируется (изотропное рассеяние в ЦМ-системе)
    - Энергия уменьшается по кинематическому фактору
      gamma = 4*M_Cu*M_Ar / (M_Cu + M_Ar)^2

    Это заполняет центр подложки и сглаживает «кольцевой» профиль.
    """
    n_atoms = len(x_hit)

    # Длина пути до подложки
    path_length = H / np.where(np.abs(dvz) > 1e-9, np.abs(dvz), 1e-9)

    # Вероятность хотя бы одного столкновения
    P_coll = 1.0 - np.exp(-path_length / lam)
    scattered = rng.random(n_atoms) < P_coll

    n_scattered = int(scattered.sum())
    if n_scattered == 0:
        return x_hit, y_hit, E_samp, n_scattered

    # Кинематический фактор потери энергии (Cu-Ar)
    gamma = 4.0 * M_CU_ATOM * M_AR / (M_CU_ATOM + M_AR) ** 2

    # Для рассеянных атомов: рандомизируем направление в точке столкновения
    # Точка столкновения: случайная доля пройденного пути
    frac = rng.uniform(0.0, 1.0, n_scattered)

    # Позиция столкновения по z (от мишени = 0)
    z_coll = frac * H

    # Позиция столкновения по x, y
    idx = np.where(scattered)[0]
    x_coll = x_hit[idx] * frac   # линейная интерполяция от x_src
    y_coll = y_hit[idx] * frac

    # Новое изотропное направление после столкновения
    cos_theta_new = rng.uniform(-1.0, 1.0, n_scattered)
    phi_new       = rng.uniform(0.0, 2.0 * np.pi, n_scattered)
    sin_theta_new = np.sqrt(1.0 - cos_theta_new ** 2)

    dvx_new = sin_theta_new * np.cos(phi_new)
    dvy_new = sin_theta_new * np.sin(phi_new)
    dvz_new = np.abs(cos_theta_new)   # направляем к подложке

    # Оставшееся расстояние до подложки
    H_rem = H - z_coll
    t_rem = H_rem / np.where(dvz_new > 1e-9, dvz_new, 1e-9)

    x_hit[idx] = x_coll + dvx_new * t_rem
    y_hit[idx] = y_coll + dvy_new * t_rem

    # Потеря энергии: в среднем gamma/2 от начальной при одном столкновении
    E_samp[idx] *= (1.0 - gamma * rng.uniform(0.0, 0.5, n_scattered))

    return x_hit, y_hit, E_samp, n_scattered


# ── Монте-Карло транспорт ──────────────────────────────────────────────────────

def run_transport(n_atoms=N_MC_ATOMS, ionised_fraction=0.08,
                  H=TARGET_SUBSTRATE_GAP, n_exp=1.0,
                  rotate_substrate=False, enable_scattering=False,
                  erosion_weighted=False, sweep_amplitude=0.0,
                  rng=None):
    """Запускает n_atoms распылённых атомов Cu и отслеживает их до подложки.

    Parameters
    ----------
    H                 : расстояние мишень-подложка [м]
    n_exp             : показатель углового распределения cos^n
    rotate_substrate  : вращение подложки (устраняет азимутальную нерав-ть)
    enable_scattering : включить газофазное рассеяние на Ar
    erosion_weighted  : взвешивание источника эрозионным профилем
    sweep_amplitude   : амплитуда радиального смещения подложки [м] (0 = выкл.)
    """
    if rng is None:
        rng = np.random.default_rng(2024)

    # Источник: кольцевая зона трека
    r_in  = R_RACETRACK_INNER
    r_out = R_RACETRACK_OUTER

    if erosion_weighted:
        # Rejection sampling с гауссианом эрозии
        r_src = _sample_erosion_weighted_radius(n_atoms, r_in, r_out, rng)
    else:
        # Равномерно по площади кольца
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

    # Газофазное рассеяние
    n_scattered = 0
    if enable_scattering:
        lam = mean_free_path()
        x_hit, y_hit, E_samp, n_scattered = _apply_gas_scattering(
            x_hit, y_hit, dvx, dvy, dvz, E_samp, H, lam, rng)

    r_hit_all = np.sqrt(x_hit ** 2 + y_hit ** 2)

    # Поправка для ионизированных атомов (дрейф ExB)
    is_ion = rng.random(n_atoms) < ionised_fraction
    if is_ion.any():
        r_L_ion  = 0.005   # ~5 мм
        dphi_ion = rng.uniform(-np.pi, np.pi, is_ion.sum())
        x_hit[is_ion] += r_L_ion * np.cos(dphi_ion)
        y_hit[is_ion] += r_L_ion * np.sin(dphi_ion)
        r_hit_all[is_ion] = np.sqrt(x_hit[is_ion] ** 2 + y_hit[is_ion] ** 2)

    # Вращение подложки: случайный азимут посадки -> r_hit без изменений
    if rotate_substrate:
        phi_rand = rng.uniform(0.0, 2.0 * np.pi, n_atoms)
        x_hit = r_hit_all * np.cos(phi_rand)
        y_hit = r_hit_all * np.sin(phi_rand)

    # Радиальное смещение подложки (sweep)
    if sweep_amplitude > 0:
        # Случайная фаза осцилляции для каждого атома (непрерывное вращение)
        sweep_phase = rng.uniform(0.0, 2.0 * np.pi, n_atoms)
        dx_sweep = sweep_amplitude * np.cos(sweep_phase)
        dy_sweep = sweep_amplitude * np.sin(sweep_phase)
        x_hit -= dx_sweep
        y_hit -= dy_sweep
        r_hit_all = np.sqrt(x_hit ** 2 + y_hit ** 2)

    # Отбор попавших на подложку
    mask_hit  = r_hit_all <= SUBSTRATE_RADIUS
    r_hit     = r_hit_all[mask_hit]
    E_hit     = E_samp[mask_hit]
    theta_hit = np.arccos(np.clip(dvz[mask_hit], -1.0, 1.0))

    return r_hit, E_hit, theta_hit, int(mask_hit.sum()), n_scattered


# ── Вспомогательные функции ───────────────────────────────────────────────────

def _sample_erosion_weighted_radius(n_atoms, r_in, r_out, rng):
    """Выборка радиусов источника с эрозионным V-groove профилем.

    Использует rejection sampling: предлагаем равномерно по площади кольца,
    принимаем с вероятностью ~ erosion_weight(r).
    """
    result = np.empty(n_atoms)
    filled = 0
    batch  = n_atoms * 2   # запас для rejection

    while filled < n_atoms:
        u_r   = rng.uniform(0.0, 1.0, batch)
        r_cand = np.sqrt(r_in ** 2 + u_r * (r_out ** 2 - r_in ** 2))
        w      = erosion_weight(r_cand)
        accept = rng.uniform(0.0, 1.0, batch) < w
        accepted = r_cand[accept]
        take = min(len(accepted), n_atoms - filled)
        result[filled:filled + take] = accepted[:take]
        filled += take

    return result


def _make_flux_histogram(r_hit, r_edges, n_total):
    """Возвращает flux_density [1/м^2] нормированную на 1 запущенный атом."""
    shell_area   = np.pi * (r_edges[1:] ** 2 - r_edges[:-1] ** 2)
    flux_hist, _ = np.histogram(r_hit, bins=r_edges)
    return flux_hist / np.where(shell_area > 0, shell_area, 1e-30) / n_total


# ── Главная точка входа ────────────────────────────────────────────────────────

def run():
    print("\n" + "=" * 62)
    print("  МОДЕЛЬ 5 — ТРАНСПОРТ АТОМОВ (ОПТИМИЗАЦИЯ ОДНОРОДНОСТИ v2)")
    print("=" * 62)

    rng_std = np.random.default_rng(1337)
    rng_opt = np.random.default_rng(42)

    # ── 1. Длина свободного пробега ───────────────────────────────
    lam           = mean_free_path()
    collisionless = lam > TARGET_SUBSTRATE_GAP

    # ── 2. Стандартный МК-прогон (H=80мм, n=1, без улучшений) ─────
    r_hit_std, E_hit_std, theta_std, n_hit_std, _ = run_transport(
        N_MC_ATOMS, H=TARGET_SUBSTRATE_GAP, n_exp=1.0,
        rotate_substrate=False, enable_scattering=False,
        erosion_weighted=False, sweep_amplitude=0.0,
        rng=rng_std)

    n_rbins    = 40
    r_edges    = np.linspace(0.0, SUBSTRATE_RADIUS, n_rbins + 1)
    r_cent     = 0.5 * (r_edges[:-1] + r_edges[1:])

    flux_density_std = _make_flux_histogram(r_hit_std, r_edges, N_MC_ATOMS)
    NU_std_mc        = compute_NU(flux_density_std, r_cent)
    eta_std          = n_hit_std / N_MC_ATOMS * 100.0

    # ── 3. Аналитическое сканирование параметров (H, n) ──────────
    #     Теперь с многокольцевой моделью и расширенным диапазоном
    print("\n  Аналитическое сканирование NU(H, n) — подождите...")
    H_vals = np.linspace(0.030, 0.200, 35)
    n_vals = np.linspace(0.2, 3.0, 30)

    NU_map, _, _ = scan_uniformity(r_cent, SUBSTRATE_RADIUS,
                                   H_vals=H_vals, n_vals=n_vals,
                                   n_phi=360, multi_ring=True)

    H_opt, n_opt, NU_opt_an, i_opt, j_opt = find_optimal_params(
        NU_map, H_vals, n_vals)

    # Аналитическая NU при стандартных параметрах (честное сравнение)
    flux_an_std = analytic_flux_radial(r_cent, TARGET_SUBSTRATE_GAP, 1.0,
                                       multi_ring=True)
    NU_std_an   = compute_NU(flux_an_std, r_cent)

    print(f"  -> H_opt = {H_opt*1e3:.0f} мм,  n_opt = {n_opt:.2f}")
    print(f"  -> NU: стандарт = {NU_std_an:.1f} %  ->  оптимум = {NU_opt_an:.1f} %")

    # ── 4. Оптимизированный МК-прогон ─────────────────────────────
    #     Все улучшения включены: H_opt, n_opt, вращение,
    #     рассеяние, эрозионный профиль, sweep
    SWEEP_AMP = 0.005   # 5 мм радиальное смещение
    r_hit_opt, E_hit_opt, theta_opt, n_hit_opt, n_scat = run_transport(
        N_MC_ATOMS, H=H_opt, n_exp=n_opt,
        rotate_substrate=True, enable_scattering=True,
        erosion_weighted=True, sweep_amplitude=SWEEP_AMP,
        rng=rng_opt)

    flux_density_opt = _make_flux_histogram(r_hit_opt, r_edges, N_MC_ATOMS)
    NU_opt_mc        = compute_NU(flux_density_opt, r_cent)
    eta_opt          = n_hit_opt / N_MC_ATOMS * 100.0
    scat_frac        = n_scat / N_MC_ATOMS * 100.0

    # ── 5. Вспомогательные метрики (из стандартного прогона) ──────
    E_mean_hit  = float(E_hit_std.mean()) if len(E_hit_std) > 0 else 0.0
    theta_deg   = np.degrees(theta_std) if len(theta_std) > 0 else np.array([0.0])
    q25, q75    = np.percentile(theta_deg, [25, 75])
    angular_iqr = q75 - q25

    centre_flux  = flux_density_std[0] if flux_density_std[0] > 0 else flux_density_std.max()
    uniform_mask = np.abs(flux_density_std - centre_flux) / max(centre_flux, 1e-9) < 0.10
    r_uniform    = float(r_cent[uniform_mask].max()) if uniform_mask.any() else 0.0

    # Радиус однородности для оптимизированного прогона (+-5%)
    c_flux_opt    = flux_density_opt[0] if flux_density_opt[0] > 0 else flux_density_opt.max()
    uni5_mask_opt = np.abs(flux_density_opt - c_flux_opt) / max(c_flux_opt, 1e-9) < 0.05
    r_uniform_opt = float(r_cent[uni5_mask_opt].max()) if uni5_mask_opt.any() else 0.0

    # ── Показатели качества ────────────────────────────────────────
    metrics = {
        "5.01 Длина свободного пробега lambda [мм]"     : round(lam * 1e3, 1),
        "5.02 Бесстолкновительный транспорт?"            : "Да" if collisionless else "Нет",
        "5.03 Эфф-ть транспорта eta, стандарт [%]"      : round(eta_std, 2),
        "5.04 Эфф-ть транспорта eta, оптимум [%]"       : round(eta_opt, 2),
        "5.05 Ср. энергия атомов у подложки [эВ]"       : round(E_mean_hit, 3),
        "5.06 Ср. энергия атомов у мишени [эВ]"         : round(U_S_CU / 2.0, 3),
        "5.07 Угловой разброс МКД [deg]"                : round(angular_iqr, 1),
        "5.08 Радиус однородности +-10 % стд [мм]"      : round(r_uniform * 1e3, 1),
        "5.09 Радиус однородности +-5 % опт [мм]"       : round(r_uniform_opt * 1e3, 1),
        "5.10 Доля ионизированных атомов [%]"           : 8,
        "5.11 Доля рассеянных атомов [%]"               : round(scat_frac, 1),
        "5.12 Оптимальная высота H_opt [мм]"            : round(H_opt * 1e3, 1),
        "5.13 Оптимальный показатель n_opt"             : round(n_opt, 2),
        "5.14 NU стандарт -- аналитически [%]"          : round(NU_std_an, 2),
        "5.15 NU оптимум  -- аналитически [%]"          : round(NU_opt_an, 2),
        "5.16 NU стандарт -- МК [%]"                    : round(NU_std_mc, 2),
        "5.17 NU оптимум  -- МК [%]"                    : round(NU_opt_mc, 2),
        "5.18 Улучшение NU [%пп]"                       : round(NU_std_mc - NU_opt_mc, 2),
        "5.19 Вращение подложки"                        : "Да",
        "5.20 Эрозионно-взвешенный источник"            : "Да",
        "5.21 Газофазное рассеяние"                     : "Да",
        "5.22 Амплитуда sweep [мм]"                     : round(SWEEP_AMP * 1e3, 1),
    }

    print("\n  Параметры транспорта атомов:")
    for k, v in metrics.items():
        print(f"    {k}: {v}")

    # ── Графики ────────────────────────────────────────────────────
    fig = plt.figure(figsize=(18, 10))
    fig.suptitle("Модель 5 — Транспорт атомов: оптимизация однородности (v2)",
                 fontsize=14, fontweight='bold')
    gs = GridSpec(2, 3, figure=fig, wspace=0.40, hspace=0.45)

    # ── График 1: Аналитическая карта NU(H, n) ────────────────────
    ax1 = fig.add_subplot(gs[0, 0])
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
    ax1.set_xlabel('Показатель n  (cos^n theta)')
    ax1.set_ylabel('Высота мишень-подложка H  [мм]')
    ax1.set_title('Карта неоднородности NU(H, n)\n(многокольцевая модель)')
    ax1.legend(fontsize=7, loc='upper right')

    # ── График 2: Сравнение радиальных профилей потока ────────────
    ax2 = fig.add_subplot(gs[0, 1])
    f_std_norm = flux_density_std / max(flux_density_std.max(), 1e-30)
    f_opt_norm = flux_density_opt / max(flux_density_opt.max(), 1e-30)
    ax2.plot(r_cent * 1e2, f_std_norm, 'steelblue', lw=2.0, ls='--',
             label=f'Стандарт (H=80мм, n=1)\nNU = {NU_std_mc:.1f} %')
    ax2.plot(r_cent * 1e2, f_opt_norm, 'forestgreen', lw=2.5,
             label=f'Оптимум (H={H_opt*1e3:.0f}мм, n={n_opt:.2f})\nNU = {NU_opt_mc:.1f} %')
    ax2.fill_between(r_cent * 1e2, f_opt_norm, alpha=0.15, color='forestgreen')
    ax2.axvline(SUBSTRATE_RADIUS * 1e2, color='gray', ls=':', lw=1.2,
                label='Граница подложки')
    # Горизонтальные пунктиры +-5% от среднего оптимального потока
    opt_mean = f_opt_norm.mean()
    ax2.axhline(opt_mean * 1.05, color='forestgreen', ls=':', lw=0.8, alpha=0.6)
    ax2.axhline(opt_mean * 0.95, color='forestgreen', ls=':', lw=0.8, alpha=0.6,
                label='+-5 % от среднего')
    ax2.set_xlabel('r  [см]')
    ax2.set_ylabel('Нормированная плотность потока')
    ax2.set_title('Сравнение радиальных профилей потока')
    ax2.legend(fontsize=7)
    ax2.grid(True, alpha=0.3)

    # ── График 3: Угловые распределения ──────────────────────────
    ax3 = fig.add_subplot(gs[0, 2], projection='polar')
    theta_arr  = np.linspace(0.0, np.pi / 2.0, 300)
    f1 = np.cos(theta_arr) ** 1.0
    fn = np.cos(theta_arr) ** n_opt
    theta_sym = np.concatenate([-theta_arr[::-1], theta_arr])
    f1_sym    = np.concatenate([f1[::-1], f1]) / f1.max()
    fn_sym    = np.concatenate([fn[::-1], fn]) / fn.max()
    ax3.plot(theta_sym, f1_sym, 'steelblue', lw=2.0, ls='--',
             label='cos^1 theta (стандарт)')
    ax3.plot(theta_sym, fn_sym, 'forestgreen', lw=2.5,
             label=f'cos^{{{n_opt:.2f}}} theta (оптимум)')
    ax3.set_thetamax(180)
    ax3.set_thetamin(0)
    ax3.set_theta_zero_location('N')
    ax3.set_theta_direction(-1)
    ax3.set_title('Угловые распределения\ncos theta vs cos^n theta',
                  va='bottom', pad=15)
    ax3.legend(fontsize=7, loc='lower left', bbox_to_anchor=(1.05, 0.0))

    # ── График 4: Эрозионный профиль источника ────────────────────
    ax4 = fig.add_subplot(gs[1, 0])
    r_tgt = np.linspace(R_RACETRACK_INNER, R_RACETRACK_OUTER, 200)
    w_eros = erosion_weight(r_tgt)
    # Равномерный по площади (~ r)
    w_flat = r_tgt / r_tgt.max()
    # Эрозионно-взвешенный
    w_combo = w_eros * r_tgt
    w_combo /= w_combo.max()
    ax4.plot(r_tgt * 1e3, w_flat / w_flat.max(), 'steelblue', lw=1.5,
             ls='--', label='Равномерный по площади')
    ax4.plot(r_tgt * 1e3, w_eros / w_eros.max(), 'tomato', lw=1.5,
             ls=':', label='V-groove эрозия')
    ax4.plot(r_tgt * 1e3, w_combo, 'forestgreen', lw=2.5,
             label='Итоговый взвешенный')
    ax4.axvline(R_RACETRACK * 1e3, color='gray', ls=':', lw=1.0, alpha=0.7,
                label=f'R_track = {R_RACETRACK*1e3:.0f} мм')
    ax4.set_xlabel('r мишени [мм]')
    ax4.set_ylabel('Относительная интенсивность эмиссии')
    ax4.set_title('Эрозионный профиль источника')
    ax4.legend(fontsize=7)
    ax4.grid(True, alpha=0.3)

    # ── График 5: Вклад рассеяния ─────────────────────────────────
    ax5 = fig.add_subplot(gs[1, 1])
    # Прогон без рассеяния для сравнения
    rng_no_scat = np.random.default_rng(42)
    r_hit_noscat, _, _, n_hit_noscat, _ = run_transport(
        N_MC_ATOMS, H=H_opt, n_exp=n_opt,
        rotate_substrate=True, enable_scattering=False,
        erosion_weighted=True, sweep_amplitude=SWEEP_AMP,
        rng=rng_no_scat)
    flux_noscat = _make_flux_histogram(r_hit_noscat, r_edges, N_MC_ATOMS)
    NU_noscat   = compute_NU(flux_noscat, r_cent)

    f_noscat_norm = flux_noscat / max(flux_noscat.max(), 1e-30)
    ax5.plot(r_cent * 1e2, f_noscat_norm, 'steelblue', lw=2.0, ls='--',
             label=f'Без рассеяния\nNU = {NU_noscat:.1f} %')
    ax5.plot(r_cent * 1e2, f_opt_norm, 'forestgreen', lw=2.5,
             label=f'С рассеянием\nNU = {NU_opt_mc:.1f} %')
    ax5.fill_between(r_cent * 1e2,
                     f_noscat_norm, f_opt_norm,
                     alpha=0.15, color='tomato',
                     label='Вклад рассеяния')
    ax5.set_xlabel('r  [см]')
    ax5.set_ylabel('Нормированная плотность потока')
    ax5.set_title(f'Эффект газофазного рассеяния\n({scat_frac:.0f}% атомов рассеяны)')
    ax5.legend(fontsize=7)
    ax5.grid(True, alpha=0.3)

    # ── График 6: Суммарное сравнение NU ──────────────────────────
    ax6 = fig.add_subplot(gs[1, 2])
    labels = ['Стандарт\n(H=80, n=1)', 'Оптим.\nбез рассеяния',
              'Оптим.\nс рассеянием']
    NU_values = [NU_std_mc, NU_noscat, NU_opt_mc]
    colors = ['steelblue', 'orange', 'forestgreen']
    bars = ax6.bar(labels, NU_values, color=colors, width=0.6, edgecolor='black',
                   linewidth=0.8)
    for bar, val in zip(bars, NU_values):
        ax6.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.3,
                 f'{val:.1f}%', ha='center', va='bottom', fontsize=10,
                 fontweight='bold')
    ax6.set_ylabel('Неоднородность NU [%]')
    ax6.set_title('Сравнение NU по режимам')
    ax6.grid(True, alpha=0.3, axis='y')

    plt.tight_layout(rect=[0, 0, 1, 0.95])

    # Возвращаем 4-tuple: оптимум, стандарт, бины
    return metrics, flux_density_opt, r_cent, flux_density_std
