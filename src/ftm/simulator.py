"""Seeded simulator for multirotor/VTOL-style flight telemetry with labelled faults.

Everything here is synthetic. The flight model is deliberately simple (kinematic, not a
physics engine) but it keeps the relationships a monitoring system relies on: current
drives voltage sag and pack temperature, attitude drives the motor mixer, turns drive
roll, and so on. Faults are injected on top of that with ground-truth windows, so the
detectors can be scored.

Determinism: flight ``i`` for seed ``s`` is generated from ``SeedSequence([s, i])``, so a
flight is identical whether you simulate 5 flights or 50.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from ftm.config import CELLS, FAULT_TYPES, HOME_LAT, HOME_LON, NO_FAULT

G = 9.81
M_PER_DEG_LAT = 111_320.0

TELEMETRY_COLUMNS = [
    "flight_id",
    "timestamp",
    "t_s",
    "altitude_m",
    "vertical_speed_ms",
    "airspeed_ms",
    "battery_voltage_v",
    "battery_current_a",
    "battery_temp_c",
    "motor_rpm_1",
    "motor_rpm_2",
    "motor_rpm_3",
    "motor_rpm_4",
    "gps_lat",
    "gps_lon",
    "gps_fix",
    "gps_sats",
    "gps_hdop",
    "roll_deg",
    "pitch_deg",
    "yaw_deg",
    "vibration_ms2",
    "fault_label",
]


@dataclass(frozen=True)
class SimConfig:
    n_flights: int = 24
    seed: int = 42
    hz: float = 2.0
    min_duration_s: float = 420.0
    max_duration_s: float = 720.0
    p_clean_flight: float = 0.25
    max_faults_per_flight: int = 3
    drop_rate: float = 0.003  # random single-sample packet loss
    glitch_rate: float = 0.0006  # corrupt sensor values (data-quality, not faults)


@dataclass
class SimResult:
    telemetry: pd.DataFrame
    faults: pd.DataFrame
    flights: pd.DataFrame


def _smooth_step(x: np.ndarray) -> np.ndarray:
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3.0 - 2.0 * x)


def _ar1(rng: np.random.Generator, n: int, sigma: float, phi: float = 0.9) -> np.ndarray:
    """Coloured noise with stationary std ``sigma``."""
    e = rng.normal(0.0, sigma * np.sqrt(1 - phi * phi), n)
    out = np.empty(n)
    acc = rng.normal(0.0, sigma)
    for i in range(n):
        acc = phi * acc + e[i]
        out[i] = acc
    return out


def _schedule_faults(
    rng: np.random.Generator, cfg: SimConfig, cruise_start: float, cruise_end: float
) -> list[dict]:
    """Pick up to N non-overlapping fault windows inside the cruise phase."""
    if rng.random() < cfg.p_clean_flight:
        return []
    k = int(rng.integers(1, cfg.max_faults_per_flight + 1))
    types = rng.choice(np.array(FAULT_TYPES), size=k, replace=False)
    durations = {
        "battery_sag": (25, 70),
        "motor_imbalance": (30, 90),
        "gps_dropout": (8, 40),
        "vibration_spike": (5, 20),
        "altitude_oscillation": (30, 90),
    }
    windows: list[dict] = []
    for ftype in types:
        lo, hi = durations[str(ftype)]
        for _ in range(50):  # rejection-sample a non-overlapping slot
            dur = float(rng.uniform(lo, hi))
            start = float(rng.uniform(cruise_start + 15, max(cruise_start + 16, cruise_end - dur)))
            end = start + dur
            if end > cruise_end:
                continue
            if all(end + 20 < w["start_s"] or start > w["end_s"] + 20 for w in windows):
                windows.append({"fault_type": str(ftype), "start_s": start, "end_s": end})
                break
    return sorted(windows, key=lambda w: w["start_s"])


def _nuisances(rng: np.random.Generator, t: np.ndarray, t0: float, t1: float) -> dict:
    """Turbulence, aggressive manoeuvres, GPS multipath, thermals and payload current
    spikes. They look a bit like faults on one channel but are normal operation."""
    n = len(t)
    out = {k: np.zeros(n) for k in ("roll", "pitch", "vib", "alt", "vz_noise", "current", "hdop", "sats")}
    kinds = ["turbulence", "manoeuvre", "multipath", "thermal", "payload"]
    for _ in range(int(rng.integers(1, 6))):
        kind = kinds[int(rng.integers(0, len(kinds)))]
        dur = float(rng.uniform(3, 12))
        s = float(rng.uniform(t0, max(t0 + 1, t1 - dur)))
        bump = np.exp(-0.5 * ((t - s - dur / 2) / (dur / 4)) ** 2)
        if kind == "turbulence":
            out["vib"] += float(rng.uniform(5, 20)) * bump
            out["vz_noise"] += float(rng.uniform(0.2, 0.7)) * bump * rng.normal(0, 1, n)
            out["roll"] += float(rng.uniform(2, 6)) * bump * rng.normal(0, 1, n)
        elif kind == "manoeuvre":
            a = float(rng.uniform(8, 20)) * rng.choice([-1, 1])
            out["roll"] += a * bump
            out["pitch"] += abs(a) * float(rng.uniform(0.6, 1.0)) * rng.choice([-1, 1]) * bump
        elif kind == "multipath":
            out["hdop"] += float(rng.uniform(0.5, 2.5)) * bump
            out["sats"] += float(rng.uniform(2, 6)) * bump
        elif kind == "thermal":
            out["alt"] += float(rng.uniform(1.0, 3.5)) * bump
        else:
            out["current"] += float(rng.uniform(6, 15)) * bump
    return out


def simulate_flight(flight_index: int, cfg: SimConfig) -> tuple[pd.DataFrame, list[dict], dict]:
    rng = np.random.default_rng(np.random.SeedSequence([cfg.seed, flight_index]))
    flight_id = f"FLT-{flight_index + 1:04d}"
    hz = cfg.hz
    dt = 1.0 / hz

    duration = float(rng.uniform(cfg.min_duration_s, cfg.max_duration_s))
    target_alt = float(rng.uniform(60, 120))
    climb_rate, descent_rate = 2.5, 1.5
    t_idle0, t_idle1 = 10.0, 6.0
    climb_dur = target_alt / climb_rate
    descent_dur = target_alt / descent_rate
    t_climb_end = t_idle0 + climb_dur
    t_descent_start = duration - t_idle1 - descent_dur
    n = int(duration * hz)
    t = np.arange(n) * dt

    # ---- vertical profile -------------------------------------------------------------
    up = _smooth_step((t - t_idle0) / climb_dur)
    down = _smooth_step((t - t_descent_start) / descent_dur)
    alt = target_alt * (up - down)
    airborne = (t > t_idle0) & (t < duration - t_idle1)
    cruise = (t > t_climb_end + 8) & (t < t_descent_start - 4)
    alt_noise = _ar1(rng, n, 0.25, 0.95) * airborne

    # ---- horizontal track: loiter loop around a centre offset from home ----------------
    cruise_speed = float(rng.uniform(12, 17))
    a = float(rng.uniform(250, 550))
    b = float(rng.uniform(150, 400))
    heading0 = float(rng.uniform(0, 2 * np.pi))
    # blend: 0 while hovering at home, 1 in cruise
    cruise_blend = _smooth_step((t - t_climb_end) / 12.0) * (
        1 - _smooth_step((t - (t_descent_start - 12)) / 12.0)
    )
    speed = cruise_speed * cruise_blend
    # arc-length parameterisation of the ellipse is overkill; approximate angular rate
    mean_r = 0.5 * (a + b)
    theta = np.cumsum(speed / mean_r * dt) + heading0
    cx, cy = a * np.cos(heading0), b * np.sin(heading0)
    x = (a * np.cos(theta) - cx) * cruise_blend + _ar1(rng, n, 0.6, 0.98)
    y = (b * np.sin(theta) - cy) * cruise_blend + _ar1(rng, n, 0.6, 0.98)
    vx, vy = np.gradient(x, dt), np.gradient(y, dt)
    ground_speed = np.hypot(vx, vy)
    yaw = (np.degrees(np.arctan2(vx, vy)) + 360.0) % 360.0
    yaw = np.where(ground_speed < 1.0, float(rng.uniform(0, 360)), yaw)
    yaw_unwrapped = np.unwrap(np.radians(yaw))
    yaw_rate = np.gradient(yaw_unwrapped, dt)  # rad/s

    # wind + gusts (normal confounders, not faults)
    wind = float(rng.uniform(0, 4))
    gust = np.zeros(n)
    for _ in range(int(rng.integers(0, 5))):
        g0 = float(rng.uniform(t_climb_end, max(t_climb_end + 1, t_descent_start - 10)))
        g_dur = float(rng.uniform(3, 10))
        g_amp = float(rng.uniform(2, 5))
        gust += g_amp * np.exp(-0.5 * ((t - g0 - g_dur / 2) / (g_dur / 4)) ** 2)
    airspeed = speed + wind * np.cos(yaw_unwrapped) * cruise_blend + gust * 0.6
    airspeed = np.clip(airspeed + rng.normal(0, 0.3, n) * airborne, 0, None)

    roll = np.degrees(np.arctan2(ground_speed * yaw_rate, G)) * airborne
    roll = np.clip(roll, -35, 35) + (_ar1(rng, n, 0.8) + gust * rng.normal(0, 0.6, n)) * airborne
    pitch = (-2.5 * cruise_blend + _ar1(rng, n, 0.5)) * airborne

    # ---- faults -------------------------------------------------------------------------
    windows = _schedule_faults(rng, cfg, t_climb_end + 8, t_descent_start - 4)
    label = np.full(n, NO_FAULT, dtype=object)
    sag = np.zeros(n)
    motor_extra = np.zeros((4, n))
    vib_extra = np.zeros(n)
    gps_loss = np.zeros(n)  # 0..1 degradation level
    alt_osc = np.zeros(n)
    faults: list[dict] = []
    for j, w in enumerate(windows):
        s, e, ftype = w["start_s"], w["end_s"], w["fault_type"]
        inwin = (t >= s) & (t <= e)
        label[inwin] = ftype
        ramp = _smooth_step((t - s) / 3.0) * (1 - _smooth_step((t - e) / 2.0)) * inwin
        if ftype == "battery_sag":
            mag = float(rng.uniform(0.35, 3.0))  # volts of extra sag
            sag += mag * ramp
        elif ftype == "motor_imbalance":
            mag = float(rng.uniform(150, 900))  # RPM the weak motor has to over-spin
            m = int(rng.integers(0, 4))
            motor_extra[m] += mag * ramp
            for k in range(4):
                if k != m:
                    motor_extra[k] -= mag / 6 * ramp
            vib_extra += mag / 90 * ramp
        elif ftype == "gps_dropout":
            mag = float(rng.uniform(0.0, 1.0))  # how deep the dropout gets (1 = total loss)
            pre = _smooth_step((t - s) / 4.0) * inwin
            gps_loss = np.maximum(gps_loss, pre * (0.35 + 0.65 * mag))
        elif ftype == "vibration_spike":
            mag = float(rng.uniform(10, 55))  # m/s^2 added on top of baseline
            vib_extra += mag * _smooth_step((t - s) / 1.0) * inwin
        elif ftype == "altitude_oscillation":
            amp = float(rng.uniform(0.5, 4.0))
            period = float(rng.uniform(4.0, 9.0))
            mag = amp
            alt_osc += amp * np.sin(2 * np.pi * (t - s) / period) * ramp
        faults.append(
            {
                "fault_id": f"{flight_id}-T{j + 1}",
                "flight_id": flight_id,
                "fault_type": ftype,
                "start_s": round(s, 2),
                "end_s": round(e, 2),
                "magnitude": round(mag, 3),
            }
        )

    # ---- nuisances: real-world events that are NOT faults (sources of false alarms) -----
    nz = _nuisances(rng, t, t_climb_end + 8, t_descent_start - 4)
    roll = roll + nz["roll"]
    pitch = pitch + nz["pitch"]
    vib_extra = vib_extra + nz["vib"]

    altitude = np.clip(alt + alt_noise + alt_osc * cruise + nz["alt"], 0, None)
    vz = np.gradient(altitude, dt) + (rng.normal(0, 0.08, n) + nz["vz_noise"]) * airborne

    # ---- propulsion ----------------------------------------------------------------------
    vz_cmd = np.gradient(alt, dt)
    base_current = np.where(airborne, 24.0 - 6.0 * cruise_blend + 3.2 * vz_cmd, 1.5)
    current = base_current + 0.35 * np.abs(roll) * airborne + 0.6 * gust + nz["current"]
    current += 2.0 * np.abs(np.gradient(alt_osc * cruise, dt)) * airborne
    current = np.clip(current + _ar1(rng, n, 0.7, 0.8), 0.5, None)

    capacity_ah = float(rng.uniform(9.0, 11.0))
    soc0 = float(rng.uniform(0.93, 1.0))
    soc = soc0 - np.cumsum(current * dt) / 3600.0 / capacity_ah
    ocv_cell = 3.45 + 0.62 * soc + 0.13 * soc**3
    r_pack = float(rng.uniform(0.018, 0.03))
    voltage = CELLS * ocv_cell - current * r_pack - sag + rng.normal(0, 0.03, n)

    temp = np.empty(n)
    ambient = float(rng.uniform(12, 32))
    temp_acc = ambient
    heat = current**2 * (r_pack + sag / np.maximum(current, 1.0))
    for i in range(n):
        temp_acc += (heat[i] * 0.004 - 0.004 * (temp_acc - ambient)) * dt
        temp[i] = temp_acc
    temp += rng.normal(0, 0.05, n)

    hover_rpm = float(rng.uniform(4900, 5400))
    thrust_rpm = np.where(airborne, hover_rpm + 90 * vz_cmd - 250 * cruise_blend, 1400.0)
    roll_k, pitch_k, yaw_k = 8.0, 8.0, 60.0
    mixer = np.array([[-1, 1, 1], [1, -1, 1], [1, 1, -1], [-1, -1, -1]], dtype=float)
    cmds = np.vstack([roll * roll_k, pitch * pitch_k, yaw_rate * yaw_k * airborne])
    rpm = thrust_rpm + mixer @ cmds + motor_extra * airborne
    rpm += np.vstack([_ar1(rng, n, 25, 0.7) for _ in range(4)])
    rpm = np.clip(rpm, 0, None)

    vib_base = np.where(airborne, float(rng.uniform(7, 13)), 0.8)
    vibration = vib_base + 0.9 * gust + vib_extra * airborne + np.abs(rng.normal(0, 1.4, n))

    # ---- GPS -------------------------------------------------------------------------------
    sats = float(rng.uniform(12, 18)) + _ar1(rng, n, 0.8, 0.97) - 16 * gps_loss - nz["sats"]
    sats = np.round(sats).clip(0, 30)
    hdop = float(rng.uniform(0.6, 1.0)) + np.abs(_ar1(rng, n, 0.08)) + 9 * gps_loss**3 + nz["hdop"]
    hdop = np.round(hdop, 2)
    gps_fix = (sats >= 6) & (hdop < 5.0)
    lat = HOME_LAT + y / M_PER_DEG_LAT
    lon = HOME_LON + x / (M_PER_DEG_LAT * np.cos(np.radians(HOME_LAT)))
    lat = np.where(gps_fix, lat, np.nan)
    lon = np.where(gps_fix, lon, np.nan)

    start_ts = pd.Timestamp("2026-01-05T06:00:00Z") + pd.Timedelta(hours=7 * flight_index)
    df = pd.DataFrame(
        {
            "flight_id": flight_id,
            "timestamp": start_ts + pd.to_timedelta(t, unit="s"),
            "t_s": np.round(t, 3),
            "altitude_m": np.round(altitude, 2),
            "vertical_speed_ms": np.round(vz, 3),
            "airspeed_ms": np.round(airspeed, 2),
            "battery_voltage_v": np.round(voltage, 3),
            "battery_current_a": np.round(current, 2),
            "battery_temp_c": np.round(temp, 2),
            "motor_rpm_1": np.round(rpm[0]),
            "motor_rpm_2": np.round(rpm[1]),
            "motor_rpm_3": np.round(rpm[2]),
            "motor_rpm_4": np.round(rpm[3]),
            "gps_lat": lat,
            "gps_lon": lon,
            "gps_fix": gps_fix,
            "gps_sats": sats.astype(int),
            "gps_hdop": hdop,
            "roll_deg": np.round(roll, 2),
            "pitch_deg": np.round(pitch, 2),
            "yaw_deg": np.round(yaw, 2),
            "vibration_ms2": np.round(vibration, 2),
            "fault_label": label.astype(str),
        }
    )

    df = _inject_data_quality_issues(df, rng, cfg)
    meta = {
        "flight_id": flight_id,
        "start_time": start_ts,
        "duration_s": round(duration, 1),
        "target_altitude_m": round(target_alt, 1),
        "cruise_speed_ms": round(cruise_speed, 1),
        "n_injected_faults": len(faults),
    }
    return df[TELEMETRY_COLUMNS], faults, meta


def _inject_data_quality_issues(df: pd.DataFrame, rng: np.random.Generator, cfg: SimConfig) -> pd.DataFrame:
    """Packet loss, link-loss gaps, duplicated packets and corrupt sensor values."""
    n = len(df)
    keep = rng.random(n) > cfg.drop_rate
    for _ in range(int(rng.integers(0, 3))):  # link-loss gaps of 2-6 s
        g0 = int(rng.integers(int(0.1 * n), int(0.9 * n)))
        keep[g0 : g0 + int(rng.uniform(2, 6) * cfg.hz)] = False
    df = df[keep].copy()

    glitch_idx = np.flatnonzero(rng.random(len(df)) < cfg.glitch_rate)
    glitch_cols = ["battery_voltage_v", "altitude_m", "motor_rpm_2", "battery_temp_c"]
    glitch_vals = {
        "battery_voltage_v": 655.35,
        "altitude_m": -9999.0,
        "motor_rpm_2": -1.0,
        "battery_temp_c": 250.0,
    }
    for i in glitch_idx:
        col = glitch_cols[int(rng.integers(0, len(glitch_cols)))]
        df.iloc[i, df.columns.get_loc(col)] = glitch_vals[col]

    n_dup = int(rng.integers(0, 3))
    if n_dup:
        dups = df.sample(n=n_dup, random_state=int(rng.integers(0, 2**31 - 1)))
        df = pd.concat([df, dups]).sort_values("t_s", kind="stable")
    return df.reset_index(drop=True)


def simulate(cfg: SimConfig) -> SimResult:
    frames, faults, metas = [], [], []
    for i in range(cfg.n_flights):
        df, f, m = simulate_flight(i, cfg)
        frames.append(df)
        faults.extend(f)
        metas.append(m)
    telemetry = pd.concat(frames, ignore_index=True)
    fault_df = pd.DataFrame(
        faults, columns=["fault_id", "flight_id", "fault_type", "start_s", "end_s", "magnitude"]
    )
    return SimResult(telemetry=telemetry, faults=fault_df, flights=pd.DataFrame(metas))
