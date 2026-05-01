"""
Моделирование Виртуальной Электростанции (VPP) с несколькими СНЭЭ и ВИЭ на базе пакета pandapower.
Дисциплина: Cистемы управления интеллектуальными энергосистемами
"""
import pandapower as pp
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import io
import base64
from pandapower.networks import four_loads_with_branches_out
from flask import Flask, render_template_string, request
from typing import Dict, List, Tuple, Optional, Any
# ============================================================
#  ЛОГИКА VPP (без изменений)
# ============================================================
import warnings
import os
os.environ['NUMBA_DISABLE_JIT'] = '1'  # Отключаем numba warnings
warnings.filterwarnings("ignore")

# Подавляем конкретно numba warnings
import logging
logging.getLogger('numba').setLevel(logging.ERROR)


def create_vpp_network() -> Tuple[Any, List[int], int, int, List[int]]:
    """
    Создание сети VPP на основе стандартной сети pandapower

    Используем стандартную сеть four_loads_with_branches_out из pandapower,
    которая представляет собой простую сеть с 4 нагрузками и радиальными ответвлениями.

    Структура сети:
    - Шина 0 (MV): среднее напряжение (~20 кВ), источник (slack bus)
    - Шины 1-4: низкое напряжение (0.025 кВ = 25 В), нагрузки
    - Линии соединяют шины

    К VPP подключаем:
    - Солнечную генерацию (PV)
    - Ветровую генерацию (Wind)
    - Три накопителя (АКБ) разной ёмкости

    Возвращает:
        net: объект сети pandapower
        load_indices: список индексов нагрузок
        pv_idx: индекс солнечной генерации
        wind_idx: индекс ветровой генерации
        storage_indices: список индексов накопителей
    """
    # Создаём стандартную сеть с 4 нагрузками
    net = four_loads_with_branches_out()

    # Получаем индексы существующих нагрузок в сети
    load_indices = net.load.index.tolist()

    # Определяем шины низкого напряжения
    # В этой сети есть шины с vn_kv=0.025 (25 В)
    low_voltage_buses = net.bus[net.bus.vn_kv < 1.0].index.tolist()

    # Выбираем шину для подключения VPP компонентов
    # Используем вторую шину низкого напряжения
    if len(low_voltage_buses) >= 2:
        vpp_bus = low_voltage_buses[1]
    else:
        vpp_bus = low_voltage_buses[0] if low_voltage_buses else 0

    print(f"Шина VPP: {vpp_bus} (U = {net.bus.at[vpp_bus, 'vn_kv']} кВ)")

    # Добавляем солнечную генерацию (PV)
    # Мощность будет задаваться в контроллере каждый час
    pv_idx = pp.create_sgen(
        net,
        bus=vpp_bus,
        p_mw=0.0,  # Начальная мощность 0, будет управляться
        q_mvar=0.0,
        name="PV_Array",
        type="PV"
    )

    # Добавляем ветровую генерацию
    wind_idx = pp.create_sgen(
        net,
        bus=vpp_bus,
        p_mw=0.0,
        q_mvar=0.0,
        name="Wind_Turbine",
        type="Wind"
    )

    # Добавляем три накопителя (АКБ) разной ёмкости
    storage_indices = []
    capacities = [2.0, 2.5, 3.0]  # Ёмкость в МВт·ч

    for i, capacity in enumerate(capacities):
        storage_idx = pp.create_storage(
            net,
            bus=vpp_bus,
            p_mw=0.0,  # Мощность будет управляться
            max_e_mwh=capacity,  # Максимальная ёмкость
            soc_percent=50,  # Начальное состояние заряда 50%
            min_p_mw=-1.0,  # Максимальная зарядная мощность (отрицательная)
            max_p_mw=1.0,   # Максимальная разрядная мощность (положительная)
            name=f"Battery_{i+1}",
            controllable=True  # Управляемая мощность
        )
        storage_indices.append(storage_idx)

    return net, load_indices, pv_idx, wind_idx, storage_indices


def vpp_controller(net, load_indices, pv_idx, wind_idx, storage_indices,
                   total_load_demand, pv_generation, wind_generation,
                   price_buy, price_sell) -> Tuple[float, List[float], float, float]:
    """
    Эвристический контроллер VPP для управления накопителями

    Алгоритм работы контроллера:
    1. Обновление нагрузки в сети согласно профилю
    2. Обновление генерации ВИЭ (солнце, ветер)
    3. Начальный расчёт потоков мощности
    4. Расчёт целевой мощности батарей на основе дисбаланса и ценовых сигналов
    5. Распределение мощности между батареями с учётом SOC
    6. Финальный расчёт потоков мощности
    7. Обновление SOC батарей
    8. Расчёт затрат/дохода

    Параметры:
        net: сеть pandapower
        load_indices: индексы нагрузок
        pv_idx: индекс солнечной генерации
        wind_idx: индекс ветровой генерации
        storage_indices: индексы накопителей
        total_load_demand: суммарная нагрузка (МВт)
        pv_generation: мощность солнечной генерации (МВт)
        wind_generation: мощность ветровой генерации (МВт)
        price_buy: цена покупки электроэнергии (у.е./МВт·ч)
        price_sell: цена продажи электроэнергии (у.е./МВт·ч)

    Возвращает:
        battery_power: суммарная мощность батарей (МВт)
        soc_list: список SOC батарей (%)
        grid_power: мощность обмена с сетью (МВт, >0 - покупка, <0 - продажа)
        cost: затраты/доход за час (у.е.)
    """

    # 1. Обновляем нагрузку во всех точках потребления
    # Распределяем суммарную нагрузку между 4 потребителями
    load_distribution = [0.3, 0.25, 0.25, 0.2]  # Коэффициенты (сумма = 1.0)

    for i, load_idx in enumerate(load_indices):
        if i < len(load_distribution):
            load_share = total_load_demand * load_distribution[i]
        else:
            load_share = total_load_demand / len(load_indices)
        net.load.at[load_idx, "p_mw"] = load_share

    # 2. Обновляем генерацию ВИЭ
    net.sgen.at[pv_idx, "p_mw"] = pv_generation
    net.sgen.at[wind_idx, "p_mw"] = wind_generation

    # 3. Обнуляем мощности всех батарей для начального расчёта
    for storage_idx in storage_indices:
        net.storage.at[storage_idx, "p_mw"] = 0.0

    # 4. Выполняем начальный расчёт потоков мощности
    try:
        pp.runpp(net, algorithm="nr", max_iteration="auto")
    except Exception:
        pp.runpp(net, algorithm="bfsw", max_iteration=50)

    # Определяем мощность обмена с внешней сетой
    # Положительное значение = покупка энергии, отрицательное = продажа
    grid_power_initial = net.res_ext_grid["p_mw"].sum()

    # 5. Рассчитываем целевую мощность батарей
    # Базовая логика: компенсация дисбаланса мощности
    target_battery_power = -grid_power_initial

    # 6. Учёт ценовых сигналов для эвристической логики
    if grid_power_initial > 0:  # Покупаем энергию (дефицит генерации)
        if price_buy > 1.2:      # Высокая цена покупки → разряжаем батареи
            target_battery_power = max(target_battery_power, 0.5)
        elif price_buy < 1.0:    # Низкая цена покупки → заряжаем батареи
            target_battery_power = min(target_battery_power, -0.5)
    else:  # Продаём энергию (избыток генерации)
        if price_sell > 0.6:     # Хорошая цена продажи → не мешаем продавать
            target_battery_power = max(target_battery_power, 0.0)
        else:                    # Низкая цена продажи → лучше зарядить батареи
            target_battery_power = min(target_battery_power, -0.3)

    # 7. Собираем данные о батареях для распределения мощности
    battery_data = []
    for storage_idx in storage_indices:
        soc = net.storage.at[storage_idx, "soc_percent"]
        battery_data.append({
            'idx': storage_idx,
            'soc': soc,
            'p_min': net.storage.at[storage_idx, "min_p_mw"],
            'p_max': net.storage.at[storage_idx, "max_p_mw"],
            'e_max': net.storage.at[storage_idx, "max_e_mwh"]
        })

    # Фильтруем батареи по SOC для предотвращения переразряда/перезаряда
    if target_battery_power > 0:  # Разряд
        available_batteries = [bat for bat in battery_data if bat['soc'] > 15]
    elif target_battery_power < 0:  # Заряд
        available_batteries = [bat for bat in battery_data if bat['soc'] < 85]
    else:
        available_batteries = battery_data

    # 8. Распределяем мощность между доступными батареями
    total_assigned = 0.0

    if available_batteries:
        if target_battery_power > 0:
            # Режим разряда: пропорционально максимальной мощности разряда
            total_capacity = sum(bat['p_max'] for bat in available_batteries)
            if total_capacity > 0:
                for bat in available_batteries:
                    share = bat['p_max'] / total_capacity
                    assigned_power = min(target_battery_power * share, bat['p_max'])
                    net.storage.at[bat['idx'], "p_mw"] = assigned_power
                    total_assigned += assigned_power

        elif target_battery_power < 0:
            # Режим заряда: пропорционально максимальной мощности заряда
            total_capacity = sum(abs(bat['p_min']) for bat in available_batteries)
            if total_capacity > 0:
                for bat in available_batteries:
                    share = abs(bat['p_min']) / total_capacity
                    assigned_power = max(target_battery_power * share, bat['p_min'])
                    net.storage.at[bat['idx'], "p_mw"] = assigned_power
                    total_assigned += assigned_power

    # 9. Финальный расчёт потоков мощности с учётом работы батарей
    try:
        pp.runpp(net, algorithm="nr", max_iteration="auto")
    except Exception:
        pp.runpp(net, algorithm="bfsw", max_iteration=50)

    grid_power_final = net.res_ext_grid["p_mw"].sum()

    # 10. Обновляем SOC батарей
    # Формула: delta_SOC = -(P_batt / E_max) * 100% за 1 час
    soc_list = []
    for storage_idx in storage_indices:
        power = net.storage.at[storage_idx, "p_mw"]
        soc_old = net.storage.at[storage_idx, "soc_percent"]
        e_max = net.storage.at[storage_idx, "max_e_mwh"]

        delta_soc = -(power / e_max) * 100.0
        soc_new = np.clip(soc_old + delta_soc, 0, 100)

        net.storage.at[storage_idx, "soc_percent"] = soc_new
        soc_list.append(soc_new)

    # 11. Расчёт затрат/дохода
    if grid_power_final > 0:
        cost = grid_power_final * price_buy  # Покупка → затраты
    else:
        cost = grid_power_final * price_sell  # Продажа → доход (отрицательные затраты)

    return total_assigned, soc_list, grid_power_final, cost


def generate_profiles(hours: int = 24, variant_params: Optional[Dict] = None) -> Tuple:
    """
    Генерация суточных профилей для нагрузки, генерации ВИЭ и цен

    Создаёт профили на 24 часа (посасовый расчёт):
    - Нагрузка: синусоидальный профиль с пиком в вечерние часы
    - Солнечная генерация: колоколообразный профиль с пиком в полдень
    - Ветровая генерация: случайный профиль
    - Цены: дневные/ночные тарифы

    Параметры:
        hours: количество часов (по умолчанию 24)
        variant_params: параметры варианта для изменения профилей

    Возвращает:
        Кортеж (load_profile, pv_profile, wind_profile, price_buy, price_sell)
    """
    np.random.seed(42)  # Фиксируем seed для воспроизводимости
    t = np.arange(hours)

    # Профиль нагрузки: синусоида + шум
    load_base = 0.12 + 0.08 * np.sin((t - 6) * np.pi / 12.0)
    load_noise = np.random.randn(hours) * 0.01
    load_profile = np.clip(load_base + load_noise, 0.08, 0.20)

    # Профиль солнечной генерации: гауссово распределение
    pv_base = 0.5 * np.exp(-(((t - 12) / 3.5) ** 2))
    pv_noise = np.random.randn(hours) * 0.02
    pv_profile = np.clip(pv_base + pv_noise, 0.0, None)

    # Профиль ветровой генерации: случайный процесс
    wind_profile = 0.15 + np.random.rand(hours) * 0.4

    # Ценовые профили: дневной (7-22) и ночной тариф
    price_buy = [1.5 if 7 <= h <= 22 else 0.8 for h in t]
    price_sell = [0.7 if 7 <= h <= 22 else 0.4 for h in t]

    # Применение параметров варианта
    if variant_params:
        if 'load_mult' in variant_params:
            load_profile *= variant_params['load_mult']
        if 'pv_mult' in variant_params:
            pv_profile *= variant_params['pv_mult']
        if 'wind_mult' in variant_params:
            wind_profile *= variant_params['wind_mult']
        if 'cost_buy_day' in variant_params:
            for h in t:
                if 7 <= h <= 22:
                    price_buy[h] = variant_params['cost_buy_day']
        if 'cost_buy_night' in variant_params:
            for h in t:
                if not (7 <= h <= 22):
                    price_buy[h] = variant_params['cost_buy_night']
        if 'cost_sell_day' in variant_params:
            for h in t:
                if 7 <= h <= 22:
                    price_sell[h] = variant_params['cost_sell_day']
        if 'cost_sell_night' in variant_params:
            for h in t:
                if not (7 <= h <= 22):
                    price_sell[h] = variant_params['cost_sell_night']
        if 'noise_amplitude' in variant_params:
            noise = np.random.randn(hours) * variant_params['noise_amplitude']
            load_profile = np.clip(load_profile + noise, 0.05, 0.25)

    return load_profile, pv_profile, wind_profile, price_buy, price_sell


# Словарь вариантов симуляции
VARIANTS = {
    1: {"name": "Базовый сценарий", "params": None},
    2: {"name": "Высокие цены покупки днём",
        "params": {"cost_buy_day": 2.0, "cost_buy_night": 0.9,
                   "cost_sell_day": 0.7, "cost_sell_night": 0.4}},
    3: {"name": "Низкие цены покупки (заряд)",
        "params": {"cost_buy_day": 0.9, "cost_buy_night": 0.5,
                   "cost_sell_day": 0.5, "cost_sell_night": 0.3}},
    4: {"name": "Высокие цены продажи (разряд)",
        "params": {"cost_buy_day": 1.5, "cost_buy_night": 0.8,
                   "cost_sell_day": 1.2, "cost_sell_night": 0.6}},
    5: {"name": "Дефицит солнца (облачно)", "params": {"pv_mult": 0.3}},
    6: {"name": "Избыток ветра", "params": {"wind_mult": 2.0}},
    7: {"name": "Пиковая нагрузка (жара)", "params": {"load_mult": 1.8}},
    8: {"name": "Нестабильные цены",
        "params": {"cost_buy_day": 2.5, "cost_buy_night": 0.6,
                   "cost_sell_day": 1.5, "cost_sell_night": 0.3}},
    9: {"name": "Низкая генерация ВИЭ (штиль)",
        "params": {"pv_mult": 0.2, "wind_mult": 0.3}},
    10: {"name": "Шум в нагрузке",
         "params": {"noise_amplitude": 0.02, "load_mult": 1.0}},
}


def create_plots(df: pd.DataFrame, variant: Dict) -> Dict[str, str]:
    """
    Создание графиков результатов симуляции

    Параметры:
        df: DataFrame с результатами
        variant: словарь с информацией о варианте

    Возвращает:
        Словарь с графиками в формате base64
    """
    plots = {}

    # Создаём фигуру с 6 подграфиками
    fig, axes = plt.subplots(3, 2, figsize=(14, 10))
    fig.suptitle(f"VPP: {variant['name']}", fontsize=14, fontweight='bold')

    # График 1: Нагрузка и генерация
    ax1 = axes[0, 0]
    ax1.plot(df['hour'], df['load_mw'], 'b-', label='Нагрузка', linewidth=2)
    ax1.plot(df['hour'], df['pv_mw'], 'y-', label='ФЭП', linewidth=2)
    ax1.plot(df['hour'], df['wind_mw'], 'g-', label='ВЭУ', linewidth=2)
    ax1.set_xlabel('Час')
    ax1.set_ylabel('МВт')
    ax1.set_title('Профили нагрузки и генерации')
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    # График 2: Мощность батарей
    ax2 = axes[0, 1]
    ax2.bar(df['hour'], df['battery_power'], color='r', alpha=0.7, label='Мощность АКБ')
    ax2.axhline(y=0, color='k', linestyle='-', alpha=0.5)
    ax2.set_xlabel('Час')
    ax2.set_ylabel('МВт')
    ax2.set_title('Мощность накопителей (+ разряд, - заряд)')
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    # График 3: Обмен с сетью
    ax3 = axes[1, 0]
    colors = ['green' if p < 0 else 'red' for p in df['grid_power']]
    ax3.bar(df['hour'], df['grid_power'], color=colors, alpha=0.7)
    ax3.axhline(y=0, color='k', linestyle='-', alpha=0.5)
    ax3.set_xlabel('Час')
    ax3.set_ylabel('МВт')
    ax3.set_title('Обмен с сетью (красный = покупка, зелёный = продажа)')
    ax3.grid(True, alpha=0.3)

    # График 4: SOC батарей
    ax4 = axes[1, 1]
    ax4.plot(df['hour'], df['soc_1'], 'b-o', label='АКБ 1 (2.0 МВт·ч)', linewidth=2)
    ax4.plot(df['hour'], df['soc_2'], 'g-s', label='АКБ 2 (2.5 МВт·ч)', linewidth=2)
    ax4.plot(df['hour'], df['soc_3'], 'r-^', label='АКБ 3 (3.0 МВт·ч)', linewidth=2)
    ax4.axhline(y=50, color='k', linestyle='--', alpha=0.3, label='Начальный SOC')
    ax4.set_xlabel('Час')
    ax4.set_ylabel('SOC (%)')
    ax4.set_title('Состояние заряда накопителей')
    ax4.set_ylim(0, 100)
    ax4.legend()
    ax4.grid(True, alpha=0.3)

    # График 5: Накопленные затраты
    ax5 = axes[2, 0]
    ax5.plot(df['hour'], df['cost_cumulative'], 'k-', linewidth=2)
    ax5.fill_between(df['hour'], df['cost_cumulative'], alpha=0.3, color='gray')
    ax5.set_xlabel('Час')
    ax5.set_ylabel('у.е.')
    ax5.set_title('Накопленные затраты (+) / доход (-)')
    ax5.grid(True, alpha=0.3)

    # График 6: Часовые затраты
    ax6 = axes[2, 1]
    colors = ['green' if c < 0 else 'red' for c in df['cost_hourly']]
    ax6.bar(df['hour'], df['cost_hourly'], color=colors, alpha=0.7)
    ax6.axhline(y=0, color='k', linestyle='-', alpha=0.5)
    ax6.set_xlabel('Час')
    ax6.set_ylabel('у.е./час')
    ax6.set_title('Часовые затраты (красный) / доход (зелёный)')
    ax6.grid(True, alpha=0.3)

    plt.tight_layout()

    # Сохраняем в base64 для веб-интерфейса
    buf = io.BytesIO()
    plt.savefig(buf, format='png', dpi=120, bbox_inches='tight')
    buf.seek(0)
    plots['main'] = base64.b64encode(buf.read()).decode('utf-8')
    plt.close(fig)

    # Сохраняем также в файл
    fig2, axes2 = plt.subplots(3, 2, figsize=(14, 10))
    fig2.suptitle(f"VPP: {variant['name']}", fontsize=14, fontweight='bold')

    # Повторяем графики для файла
    axes2[0, 0].plot(df['hour'], df['load_mw'], 'b-', label='Нагрузка', linewidth=2)
    axes2[0, 0].plot(df['hour'], df['pv_mw'], 'y-', label='ФЭП', linewidth=2)
    axes2[0, 0].plot(df['hour'], df['wind_mw'], 'g-', label='ВЭУ', linewidth=2)
    axes2[0, 0].set_xlabel('Час')
    axes2[0, 0].set_ylabel('МВт')
    axes2[0, 0].set_title('Нагрузка и генерация')
    axes2[0, 0].legend()
    axes2[0, 0].grid(True, alpha=0.3)

    axes2[0, 1].bar(df['hour'], df['battery_power'], color='r', alpha=0.7)
    axes2[0, 1].axhline(y=0, color='k', linestyle='-', alpha=0.5)
    axes2[0, 1].set_xlabel('Час')
    axes2[0, 1].set_ylabel('МВт')
    axes2[0, 1].set_title('Мощность накопителей')
    axes2[0, 1].grid(True, alpha=0.3)

    colors2 = ['green' if p < 0 else 'red' for p in df['grid_power']]
    axes2[1, 0].bar(df['hour'], df['grid_power'], color=colors2, alpha=0.7)
    axes2[1, 0].axhline(y=0, color='k', linestyle='-', alpha=0.5)
    axes2[1, 0].set_xlabel('Час')
    axes2[1, 0].set_ylabel('МВт')
    axes2[1, 0].set_title('Обмен с сетью')
    axes2[1, 0].grid(True, alpha=0.3)

    axes2[1, 1].plot(df['hour'], df['soc_1'], 'b-o', label='АКБ 1', linewidth=2)
    axes2[1, 1].plot(df['hour'], df['soc_2'], 'g-s', label='АКБ 2', linewidth=2)
    axes2[1, 1].plot(df['hour'], df['soc_3'], 'r-^', label='АКБ 3', linewidth=2)
    axes2[1, 1].axhline(y=50, color='k', linestyle='--', alpha=0.3)
    axes2[1, 1].set_xlabel('Час')
    axes2[1, 1].set_ylabel('SOC (%)')
    axes2[1, 1].set_title('Состояние заряда')
    axes2[1, 1].set_ylim(0, 100)
    axes2[1, 1].legend()
    axes2[1, 1].grid(True, alpha=0.3)

    axes2[2, 0].plot(df['hour'], df['cost_cumulative'], 'k-', linewidth=2)
    axes2[2, 0].fill_between(df['hour'], df['cost_cumulative'], alpha=0.3)
    axes2[2, 0].set_xlabel('Час')
    axes2[2, 0].set_ylabel('у.е.')
    axes2[2, 0].set_title('Накопленные затраты')
    axes2[2, 0].grid(True, alpha=0.3)

    colors3 = ['green' if c < 0 else 'red' for c in df['cost_hourly']]
    axes2[2, 1].bar(df['hour'], df['cost_hourly'], color=colors3, alpha=0.7)
    axes2[2, 1].axhline(y=0, color='k', linestyle='-', alpha=0.5)
    axes2[2, 1].set_xlabel('Час')
    axes2[2, 1].set_ylabel('у.е./час')
    axes2[2, 1].set_title('Часовые затраты/доход')
    axes2[2, 1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig('vpp_results.png', dpi=120, bbox_inches='tight')
    plt.close(fig2)

    return plots


def run_simulation(variant_num: int = 1, return_images: bool = False) -> Dict[str, Any]:
    """
    Основная функция симуляции VPP

    Выполняет почасовое моделирование работы VPP на 24 часа.
    Возвращает результаты симуляции и при необходимости графики.

    Параметры:
        variant_num: номер варианта симуляции (1-10)
        return_images: возвращать ли графики в формате base64

    Возвращает:
        Словарь с результатами:
        - 'dataframe': DataFrame с почасовыми данными
        - 'statistics': словарь со статистикой
        - 'plots': словарь с графиками base64 (если return_images=True)
    """
    # Выбираем вариант
    variant = VARIANTS.get(variant_num, VARIANTS[1])
    print(f"\nЗапуск симуляции: Вариант {variant_num} — {variant['name']}")

    # Генерируем профили
    load_profile, pv_profile, wind_profile, price_buy, price_sell = generate_profiles(
        hours=24, variant_params=variant['params']
    )

    # Создаём сеть
    net, load_indices, pv_idx, wind_idx, storage_indices = create_vpp_network()

    # Инициализируем результаты
    results = {
        'hour': [], 'load_mw': [], 'pv_mw': [], 'wind_mw': [],
        'battery_power': [], 'grid_power': [], 'cost_hourly': [],
        'soc_1': [], 'soc_2': [], 'soc_3': []
    }

    # Пос часовое моделирование
    print("Выполняется почасовое моделирование...")
    for hour in range(24):
        battery_power, soc_list, grid_power, cost = vpp_controller(
            net=net,
            load_indices=load_indices,
            pv_idx=pv_idx,
            wind_idx=wind_idx,
            storage_indices=storage_indices,
            total_load_demand=load_profile[hour],
            pv_generation=pv_profile[hour],
            wind_generation=wind_profile[hour],
            price_buy=price_buy[hour],
            price_sell=price_sell[hour]
        )

        results['hour'].append(hour)
        results['load_mw'].append(load_profile[hour])
        results['pv_mw'].append(pv_profile[hour])
        results['wind_mw'].append(wind_profile[hour])
        results['battery_power'].append(battery_power)
        results['grid_power'].append(grid_power)
        results['cost_hourly'].append(cost)
        results['soc_1'].append(soc_list[0])
        results['soc_2'].append(soc_list[1])
        results['soc_3'].append(soc_list[2])

    # Создаём DataFrame
    df = pd.DataFrame(results)
    df['cost_cumulative'] = df['cost_hourly'].cumsum()

    # Рассчитываем статистику
    statistics = {
        'total_cost': round(float(df['cost_hourly'].sum()), 2),
        'energy_bought': round(float(df[df['grid_power'] > 0]['grid_power'].sum()), 2),
        'energy_sold': round(float(abs(df[df['grid_power'] < 0]['grid_power'].sum())), 2),
        'charge_hours': int((df['battery_power'] < -0.01).sum()),
        'discharge_hours': int((df['battery_power'] > 0.01).sum()),
        'idle_hours': int((abs(df['battery_power']) <= 0.01).sum()),
        'final_soc': [
            round(float(df['soc_1'].iloc[-1]), 1),
            round(float(df['soc_2'].iloc[-1]), 1),
            round(float(df['soc_3'].iloc[-1]), 1)
        ],
        'variant_name': variant['name'],
        'variant_num': variant_num
    }

    # Выводим статистику
    print("\n" + "=" * 55)
    print(f"  РЕЗУЛЬТАТЫ: Вариант {variant_num} — {variant['name']}")
    print("=" * 55)
    print(f"  Итоговые затраты:      {statistics['total_cost']:+.2f} у.е.")
    print(f"  Куплено из сети:       {statistics['energy_bought']:.2f} МВт·ч")
    print(f"  Продано в сеть:        {statistics['energy_sold']:.2f} МВт·ч")
    print(f"  Сальдо:                {statistics['energy_bought'] - statistics['energy_sold']:+.2f} МВт·ч")
    print(f"  ---")
    print(f"  Часы заряда АКБ:       {statistics['charge_hours']}")
    print(f"  Часы разряда АКБ:      {statistics['discharge_hours']}")
    print(f"  Часы простоя АКБ:      {statistics['idle_hours']}")
    print(f"  ---")
    print(f"  Конечный SOC АКБ 1:    {statistics['final_soc'][0]:.1f}%")
    print(f"  Конечный SOC АКБ 2:    {statistics['final_soc'][1]:.1f}%")
    print(f"  Конечный SOC АКБ 3:    {statistics['final_soc'][2]:.1f}%")
    print("=" * 55)

    # Подготавливаем результат
    result_dict = {
        'dataframe': df,
        'statistics': statistics,
        'plots': {}
    }

    # Создаём графики
    if return_images:
        plots = create_plots(df, variant)
        result_dict['plots'] = plots
    else:
        # Просто сохраняем в файл
        create_plots(df, variant)
        print(f"\nГрафики сохранены: vpp_results.png")

    # Сохраняем CSV
    csv_filename = f'vpp_variant_{variant_num}.csv'
    df.to_csv(csv_filename, index=False)
    print(f"Данные сохранены: {csv_filename}")

    return result_dict


def run_all_variants() -> Dict[int, Dict]:
    """
    Запуск всех 10 вариантов симуляции

    Возвращает:
        Словарь {variant_num: result_dict} для каждого варианта
    """
    all_results = {}

    print("=" * 60)
    print("  ЗАПУСК ВСЕХ ВАРИАНТОВ СИМУЛЯЦИИ VPP")
    print("=" * 60)

    for variant_num in range(1, 11):
        result = run_simulation(variant_num=variant_num, return_images=False)
        all_results[variant_num] = result

    # Сводная таблица
    print("\n\n" + "=" * 70)
    print("  СВОДНАЯ ТАБЛИЦА РЕЗУЛЬТАТОВ")
    print("=" * 70)
    print(f"{'Вариант':<6} {'Название':<35} {'Затраты':>10} {'SOC(%)':>15}")
    print("-" * 70)

    for variant_num, result in all_results.items():
        stats = result['statistics']
        soc_str = f"{stats['final_soc'][0]:.0f}/{stats['final_soc'][1]:.0f}/{stats['final_soc'][2]:.0f}"
        print(f"{variant_num:<6} {stats['variant_name']:<35} {stats['total_cost']:>+10.2f} {soc_str:>15}")

    print("=" * 70)

    return all_results


if __name__ == "__main__":
    print("╔══════════════════════════════════════════════════════╗")
    print("║  VPP Simulation — Виртуальная Электростанция        ║")
    print("║  Сеть: four_loads_with_branches_out (pandapower)    ║")
    print("║  Нагрузка: динамическая (по профилю)                ║")
    print("║  Накопители: 3 АКБ (2.0 / 2.5 / 3.0 МВт·ч)        ║")
    print("╚══════════════════════════════════════════════════════╝")

    # Запуск одного варианта (измените номер для другого варианта)
    #selected_variant = 1
    #result = run_simulation(variant_num=selected_variant, return_images=False)

    # Для запуска всех вариантов раскомментируйте:
    # all_results = run_all_variants()

from flask import Flask, render_template_string, request, jsonify

app = Flask(__name__)

@app.route('/', methods=['GET', 'POST'])
def index():
    results = None
    stats = None
    plot_url = None

    if request.method == 'POST':
        try:
            variant_num = int(request.form.get('variant', 1))

            # Запускаем симуляцию
            result = run_simulation(variant_num=variant_num, return_images=True)

            # Извлекаем данные
            df = result['dataframe']
            stats = result['statistics']  # Это словарь!
            plots = result['plots']

            # График в base64
            if 'main' in plots:
                plot_url = f"data:image/png;base64,{plots['main']}"

            # Подготавливаем данные для таблицы
            results = []
            for _, row in df.iterrows():
                results.append({
                    'hour': int(row['hour']),
                    'load': round(row['load_mw'], 3),
                    'pv': round(row['pv_mw'], 3),
                    'wind': round(row['wind_mw'], 3),
                    'battery': round(row['battery_power'], 3),
                    'grid': round(row['grid_power'], 3),
                    'cost': round(row['cost_hourly'], 3),
                    'soc1': round(row['soc_1'], 1),
                    'soc2': round(row['soc_2'], 1),
                    'soc3': round(row['soc_3'], 1),
                })

        except Exception as e:
            return f"Ошибка: {str(e)}", 500

    return render_template_string(HTML_TEMPLATE,
                                   results=results,
                                   stats=stats,
                                   plot_url=plot_url)


HTML_TEMPLATE = """
<!DOCTYPE html>
<html>
<head>
    <title>VPP Simulation</title>
    <style>
        body { font-family: Arial; margin: 20px; background: #f5f5f5; }
        .container { max-width: 1200px; margin: 0 auto; }
        .card { background: white; padding: 20px; margin: 10px 0; border-radius: 8px; box-shadow: 0 2px 4px rgba(0,0,0,0.1); }
        select, button { padding: 10px 20px; font-size: 16px; border-radius: 4px; }
        button { background: #4CAF50; color: white; border: none; cursor: pointer; }
        button:hover { background: #45a049; }
        table { width: 100%; border-collapse: collapse; margin-top: 10px; }
        th, td { padding: 8px 12px; border: 1px solid #ddd; text-align: center; }
        th { background: #4CAF50; color: white; }
        tr:nth-child(even) { background: #f2f2f2; }
        .stat-grid { display: grid; grid-template-columns: repeat(3, 1fr); gap: 15px; }
        .stat-item { background: #e8f5e9; padding: 15px; border-radius: 8px; text-align: center; }
        .stat-value { font-size: 24px; font-weight: bold; color: #2e7d32; }
        .stat-label { font-size: 12px; color: #666; }
        img { max-width: 100%; border-radius: 8px; }
    </style>
</head>
<body>
    <div class="container">
        <div class="card">
            <h1>🔌 Программа моделирования работы виртуальной электростанции </h1>
            <form method="POST">
                <label>Выберите вариант:</label>
                <select name="variant">
                    <option value="1">1 — Базовый сценарий</option>
                    <option value="2">2 — Высокие цены покупки днём</option>
                    <option value="3">3 — Низкие цены покупки (заряд)</option>
                    <option value="4">4 — Высокие цены продажи (разряд)</option>
                    <option value="5">5 — Дефицит солнца (облачно)</option>
                    <option value="6">6 — Избыток ветра</option>
                    <option value="7">7 — Пиковая нагрузка (жара)</option>
                    <option value="8">8 — Нестабильные цены</option>
                    <option value="9">9 — Низкая генерация ВИЭ (штиль)</option>
                    <option value="10">10 — Шум в нагрузке</option>
                </select>
                <button type="submit">▶ Запустить симуляцию</button>
            </form>
        </div>

            {% if stats %}
        <div class="card">
            <h2>📊 Результаты: {{ stats.variant_name }}</h2>
            <div class="stat-grid">
                <div class="stat-item">
                    <div class="stat-value">{{ "%.2f"|format(stats.total_cost) }}</div>
                    <div class="stat-label">Итоговые затраты (у.е.)</div>
                </div>
                <div class="stat-item">
                    <div class="stat-value">{{ "%.2f"|format(stats.energy_bought) }}</div>
                    <div class="stat-label">Куплено (МВт·ч)</div>
                </div>
                <div class="stat-item">
                    <div class="stat-value">{{ "%.2f"|format(stats.energy_sold) }}</div>
                    <div class="stat-label">Продано (МВт·ч)</div>
                </div>
                <div class="stat-item">
                    <div class="stat-value">{{ stats.charge_hours }}</div>
                    <div class="stat-label">Часы заряда АКБ</div>
                </div>
                <div class="stat-item">
                    <div class="stat-value">{{ stats.discharge_hours }}</div>
                    <div class="stat-label">Часы разряда АКБ</div>
                </div>
                <div class="stat-item">
                    <div class="stat-value">{{ stats.idle_hours }}</div>
                    <div class="stat-label">Часы простоя АКБ</div>
                </div>
                <div class="stat-item">
                    <div class="stat-value">{{ "%.1f"|format(stats.final_soc[0]) }}%</div>
                    <div class="stat-label">SOC АКБ 1 (2.0 МВт·ч)</div>
                </div>
                <div class="stat-item">
                    <div class="stat-value">{{ "%.1f"|format(stats.final_soc[1]) }}%</div>
                    <div class="stat-label">SOC АКБ 2 (2.5 МВт·ч)</div>
                </div>
                <div class="stat-item">
                    <div class="stat-value">{{ "%.1f"|format(stats.final_soc[2]) }}%</div>
                    <div class="stat-label">SOC АКБ 3 (3.0 МВт·ч)</div>
                </div>
            </div>
        </div>
        {% endif %}

        {% if plot_url %}
        <div class="card">
            <h2>📈 Графики</h2>
            <img src="{{ plot_url }}" alt="VPP Results">
        </div>
        {% endif %}

        {% if results %}
        <div class="card">
            <h2>📋 Посасовые данные</h2>
            <table>
                <tr>
                    <th>Час</th><th>Нагрузка</th><th>ФЭП</th><th>ВЭУ</th>
                    <th>АКБ</th><th>Сеть</th><th>Затраты</th><th>SOC1</th><th>SOC2</th><th>SOC3</th>
                </tr>
                {% for row in results %}
                <tr>
                    <td>{{ row.hour }}</td>
                    <td>{{ row.load }}</td>
                    <td>{{ row.pv }}</td>
                    <td>{{ row.wind }}</td>
                    <td>{{ row.battery }}</td>
                    <td>{{ row.grid }}</td>
                    <td>{{ "%.3f"|format(row.cost) }}</td>
                    <td>{{ row.soc1 }}%</td>
                    <td>{{ row.soc2 }}%</td>
                    <td>{{ row.soc3 }}%</td>
                </tr>
                {% endfor %}
            </table>
        </div>
        {% endif %}
    </div>
</body>
</html>
"""


if __name__ == "__main__":
    # Только запуск сервера, БЕЗ автоматической симуляции
    print("Запуск VPP веб-интерфейса...")
    print("Откройте http://127.0.0.1:5000")
    app.run(debug=False, host='127.0.0.1', port=5000)