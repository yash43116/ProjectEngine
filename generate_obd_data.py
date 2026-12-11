"""
Trip data generator for a 1.2 L petrol engine (K12 style), 1 Hz OBD-II signals.

Outputs:
  normal_trips.csv   : healthy trips, no lugging (training baseline)
  lugging_trips.csv  : trips with mild lugging episodes (low rpm, high gear, load on)
  faulty_trips.csv   : trips with injected component faults (test set)
"""
import os
import numpy as np
import pandas as pd

RNG = np.random.default_rng(42)
DISP_M3 = 1.197e-3
RATIOS = [0, 150, 85, 58, 43, 34]   # rpm per km/h for gears 1-5 (approximate)
OUT = "data/"
os.makedirs(OUT, exist_ok=True)

# Rated K12N figures: 66 kW @ 6000 rpm, 113 Nm @ 4400 rpm (full-load torque curve, Nm)
CURVE_RPM = [800, 1000, 1500, 2000, 3000, 4000, 4400, 5000, 6000]
CURVE_NM = [75, 85, 95, 103, 109, 112, 113, 111, 105]
# Engine with about 3 years of use (assumed): ~4% lower output, slightly lower airflow
WEAR_TORQUE = 0.96
WEAR_VE = 0.97
LTFT_WEAR_SHIFT = 0.6


def speed_profile(n):
    v = np.zeros(n)
    cur, t = 0.0, 0
    while t < n:
        mode = RNG.choice(["idle", "city", "cruise", "highway"], p=[.2, .4, .25, .15])
        dur = int(RNG.integers(15, 90))
        target = {"idle": 0, "city": RNG.uniform(15, 45),
                  "cruise": RNG.uniform(40, 65), "highway": RNG.uniform(70, 100)}[mode]
        for _ in range(dur):
            if t >= n:
                break
            cur += np.clip(target - cur, -3.0, 2.0) * 0.5
            v[t] = max(cur + RNG.normal(0, 0.3), 0)
            t += 1
    return v


def add_lugging(v, n):
    """Pick 3-6 episodes where the car crawls along in 4th/5th gear."""
    lug = np.zeros(n, dtype=bool)
    lug_k = np.zeros(n)
    idx = np.arange(n)
    for _ in range(int(RNG.integers(3, 7))):
        dur = int(RNG.integers(20, 60))
        a = int(RNG.integers(60, max(61, n - dur - 5)))
        b = a + dur
        gear = RNG.choice([4, 5], p=[.4, .6])
        target = RNG.uniform(26, 34) if gear == 4 else RNG.uniform(28, 40)
        w = np.minimum(1, np.minimum(idx[a:b] - a, b - idx[a:b]) / 6)
        wobble = 2.5 * np.sin(np.arange(dur) / 7)
        v[a:b] = v[a:b] * (1 - w) + (target + wobble) * w
        lug[a:b] = w > 0.6
        lug_k[a:b] = RATIOS[gear]
    return v, lug, lug_k


def simulate_trip(trip_id, fault=None, lugging=False, minutes=None):
    n = int((minutes or RNG.integers(15, 40)) * 60)
    amb = RNG.uniform(22, 38)
    start_temp = amb + RNG.uniform(0, 6)
    v = speed_profile(n)
    lug = np.zeros(n, dtype=bool)
    lug_k = np.zeros(n)
    if lugging:
        v, lug, lug_k = add_lugging(v, n)

    accel = np.gradient(v)
    load = np.clip(0.15 + (v / 120) ** 2 * 0.5 + np.clip(accel, 0, None) * 0.12
                   + RNG.normal(0, 0.02, n), 0.12, 1.0)
    load[lug] = np.clip(load[lug] + RNG.uniform(0.2, 0.3), 0, 0.85)

    gear = np.digitize(v, [15, 30, 45, 65]) + 1
    k = np.where(lug, lug_k, np.array(RATIOS)[gear])
    rpm = np.maximum(v * k, 0)

    coolant = np.zeros(n)
    coolant[0] = start_temp
    ltft = RNG.normal(1.5 + LTFT_WEAR_SHIFT, 0.5)
    fault_start = int(n * RNG.uniform(0.3, 0.5)) if fault else n

    warm_rate = 0.004 * (0.45 if fault == "slow_thermostat" else 1.0)
    for i in range(1, n):
        cap = 76 if (fault == "slow_thermostat" and i > fault_start) else 90
        coolant[i] = coolant[i-1] + (cap - coolant[i-1]) * warm_rate * (0.5 + load[i])
        if coolant[i] > cap - 2:
            coolant[i] += 0.15 * np.sin(i / 40)
    coolant[lug] += RNG.uniform(0.8, 1.8)          # slight heat build-up under load

    cold_idle = 1 + 0.4 * np.clip((60 - coolant) / 40, 0, 1)
    rpm = np.maximum(rpm, 780 * cold_idle) + RNG.normal(0, 10, n)
    rpm[lug] += RNG.normal(0, 28, lug.sum())       # engine shudder at low rpm

    stft = np.zeros(n)
    for i in range(1, n):
        stft[i] = 0.9 * stft[i-1] + RNG.normal(0, 0.5)
    t_lug = np.arange(lug.sum())
    stft[lug] += 1.6 * np.sin(t_lug / 3) + RNG.normal(0, 0.9, lug.sum())
    ltft_arr = np.full(n, ltft) + RNG.normal(0, 0.05, n)

    ve = (0.3 + 0.6 * load) * WEAR_VE
    maf = DISP_M3 * rpm / 120 * 1184 * ve
    map_kpa = 30 + 70 * load + RNG.normal(0, 1, n)
    iat = amb + 0.15 * (coolant - amb) + RNG.normal(0, 0.3, n)
    throttle = np.clip(load * 80 - 8 + RNG.normal(0, 1, n), 0, 100)
    timing = 8 + 26 * (1 - load) + rpm / 700 + RNG.normal(0, 0.6, n)
    timing[lug] -= RNG.uniform(3, 6, lug.sum())    # knock-protection retard
    label = np.zeros(n, dtype=int)

    sl = slice(fault_start, n)
    if fault == "maf_bias":
        maf[sl] *= 0.85
        stft[sl] += 4
        ltft_arr[sl] += np.linspace(0, 6, n - fault_start)
        label[sl] = 1
    elif fault == "misfire":
        mask = RNG.random(n - fault_start) < 0.04
        rpm[sl] += RNG.normal(0, 60, n - fault_start) * (1 + 3 * mask)
        stft[sl] += mask * RNG.normal(6, 2, n - fault_start)
        label[sl] = 1
    elif fault == "vacuum_leak":
        idle = (v < 2)
        idle[:fault_start] = False
        map_kpa[idle] += 12
        rpm[idle] += 90
        stft[sl] += 3
        ltft_arr[sl] += np.linspace(0, 5, n - fault_start)
        label[sl] = 1
    elif fault == "slow_thermostat":
        label[sl] = 1

    full_load_nm = np.interp(rpm, CURVE_RPM, CURVE_NM)
    torque_nm = np.clip(load * full_load_nm * WEAR_TORQUE, 0, None)
    power_kw = torque_nm * rpm / 9549

    return pd.DataFrame({
        "trip_id": trip_id, "time_s": np.arange(n),
        "vehicle_speed_kmh": v.round(2), "engine_rpm": rpm.round(1),
        "throttle_pct": throttle.round(2), "engine_load_pct": (load * 100).round(2),
        "coolant_temp_c": coolant.round(2), "intake_air_temp_c": iat.round(2),
        "map_kpa": map_kpa.round(2), "maf_gps": maf.round(3),
        "timing_advance_deg": timing.round(2),
        "est_torque_nm": torque_nm.round(1), "est_power_kw": power_kw.round(2),
        "short_fuel_trim_pct": stft.round(2), "long_fuel_trim_pct": ltft_arr.round(2),
        "lugging": lug.astype(int),
        "fault": fault or "none", "is_fault": label,
    })


if __name__ == "__main__":
    pd.concat([simulate_trip(i) for i in range(1, 13)], ignore_index=True) \
        .to_csv(OUT + "normal_trips.csv", index=False)
    pd.concat([simulate_trip(50 + i, lugging=True) for i in range(1, 11)],
              ignore_index=True).to_csv(OUT + "lugging_trips.csv", index=False)
    faults = ["maf_bias", "misfire", "vacuum_leak", "slow_thermostat"] * 2
    pd.concat([simulate_trip(100 + i, f) for i, f in enumerate(faults)],
              ignore_index=True).to_csv(OUT + "faulty_trips.csv", index=False)
