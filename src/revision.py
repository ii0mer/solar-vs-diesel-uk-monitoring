"""Revision (v2.0) analyses: thermal-aware multi-year sizing, reliability
indices, price-of-reliability fronts, block-bootstrap return periods.

All analyses run on the engine in ``src/engine.py`` and on a ``Record``
(the hourly multi-year PVGIS series of one site: PV output per kWp under
the two conversion chains, air temperature, plane-of-array irradiance,
soil temperature at the burial depth, and year labels).

    python -m src.revision            -> results/v2/*.json, *.csv
"""
from __future__ import annotations
from dataclasses import dataclass, field, replace, asdict
from pathlib import Path
import json
import math

import numpy as np
import pandas as pd

from .engine import simulate, soil_temperature, outage_stats
from .battery import BatteryDesign
from .load_profile import LoadProfile
from .pv_model import LossChain
from .economics import build_pv_battery_cashflows

RESULTS = Path(__file__).resolve().parents[1] / 'results' / 'v2'

PV_GRID = np.arange(100, 1525, 25, dtype=float)               # Wp, 25 Wp steps
BATTERY_GRID = np.round(np.arange(0.75, 6.01, 0.125), 3)       # kWh, 0.125 kWh steps
PV_GRID_COARSE = np.arange(100, 1300, 50, dtype=float)         # v1 grid
BATTERY_GRID_COARSE = np.array([0.75, 1, 1.25, 1.5, 1.75, 2, 2.25, 2.5, 2.75,
                                3, 3.25, 3.5, 3.75, 4, 5, 7, 10])
CHAINS = ('study', 'pvgis')


# ---------------------------------------------------------------------------
# Scenario parameters
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Thermal:
    """Battery-enclosure thermal configuration.

    mode: 'none'      no temperature effects (v1 central model)
          'ambient'   battery at 2 m air temperature (v1 pessimistic bound)
          'cabinet'   uninsulated above-ground cabinet (lumped node)
          'insulated' insulated above-ground cabinet (lumped node)  [central]
          'buried'    ground-coupled enclosure at ``depth_m`` (lumped node,
                      environment = soil temperature at that depth)
    """
    mode: str = 'insulated'
    ua_w_per_k: float = 1.5            # conductance enclosure -> environment
    c_fixed_j_per_k: float = 15e3      # enclosure, electronics, air
    c_batt_j_per_k_per_kwh: float = 10e3   # ~10 kg/kWh x 1.0 kJ/(kg K)
    f_elec: float = 10.2 / 14.64       # share of the design load dissipated in the enclosure
    solar_aa_m2: float = 0.05          # absorptance x exposed area (light-coloured, above ground)
    ua_vent_w_per_k: float = 8.0       # conductance with the thermostatic vent open
    t_vent_c: float = 25.0             # vent opening temperature
    depth_m: float = 0.75
    soil_alpha_m2_s: float = 0.5e-6
    heater_w: float = 0.0              # self-heating battery, powered by PV surplus
    heater_on_c: float = 3.0
    heater_off_c: float = 6.0


@dataclass(frozen=True)
class Chemistry:
    """Battery chemistry. Defaults: LFP (Section S2.4)."""
    name: str = 'LFP'
    round_trip_eff: float = 0.92
    max_dod: float = 0.80
    self_discharge_pct_month: float = 2.0
    eol_soh: float = 0.80
    life_years: int = 12
    capex_gbp_per_kwh: float = 700.0
    # charge acceptance vs temperature: no charge at or below t_block;
    # c_low (C-rate) between t_block and t_full; unrestricted above.
    t_block_c: float = 0.0
    t_full_c: float = 10.0
    c_low: float = 0.2
    c_high: float = 1.0
    # accessible fraction of the usable window vs temperature
    ft_x: tuple = (-20.0, -10.0, 0.0, 15.0)
    ft_y: tuple = (0.70, 0.82, 0.92, 1.00)


LFP = Chemistry()
LEAD_ACID = Chemistry(name='AGM lead-acid', round_trip_eff=0.80, max_dod=0.50,
                      self_discharge_pct_month=3.0, eol_soh=0.80, life_years=5,
                      capex_gbp_per_kwh=250.0, t_block_c=-20.0, t_full_c=5.0,
                      c_low=0.10, c_high=0.20,
                      ft_x=(-20.0, -10.0, 0.0, 25.0), ft_y=(0.60, 0.72, 0.85, 1.00))


@dataclass(frozen=True)
class Scenario:
    thermal: Thermal = Thermal()
    chem: Chemistry = LFP
    lvd_reconnect: float = 0.10        # reconnect at floor + 10% of usable window
    load_w: float = 14.64
    degradation_pct_yr: float = 0.5
    project_years: int = 25
    backup_w: float = 0.0
    backup_on_frac: float = 0.15
    backup_off_frac: float = 0.60
    backup_min_h: int = 1

    def governing_state(self):
        """(PV factor, battery SoH, governing year): the last year of the
        battery life that ends latest in the project (year 24 for a 12-year
        LFP life in a 25-year project; year 25 for a 5-year lead-acid life)."""
        L = self.chem.life_years
        N = self.project_years
        g = (N // L) * L if N % L == 0 else max(((N - 1) // L) * L, 1)
        if L >= N:
            g = N
        pv = (1.0 - self.degradation_pct_yr / 100.0) ** (g - 1)
        if L >= N:
            soh = 1.0 - (1.0 - self.chem.eol_soh) * N / L
        else:
            soh = self.chem.eol_soh
        return pv, soh, g


CENTRAL = Scenario()
V1_CENTRAL = Scenario(thermal=Thermal(mode='none'), lvd_reconnect=0.0)


# ---------------------------------------------------------------------------
# Record (one site's multi-year hourly data)
# ---------------------------------------------------------------------------

@dataclass
class Record:
    key: str
    name: str
    index: pd.DatetimeIndex
    pv_kwp: dict                   # chain -> W per kWp at the battery bus (year-1 condition)
    t_air: np.ndarray
    g_poa: np.ndarray
    soil: dict = field(default_factory=dict)   # (depth, alpha) -> array
    year_id: np.ndarray = None
    years: list = None

    def soil_at(self, depth: float, alpha: float) -> np.ndarray:
        k = (round(depth, 3), alpha)
        if k not in self.soil:
            self.soil[k] = soil_temperature(self.t_air, np.array([depth]), alpha)[:, 0].copy()
        return self.soil[k]

    @property
    def n_years(self):
        return len(self.years)


def make_record(key, name, series, pv_kwp_by_chain) -> Record:
    idx = series.data.index
    years = sorted(set(idx.year))
    yid = (idx.year.values - years[0]).astype(np.int64)
    return Record(key=key, name=name, index=idx,
                  pv_kwp={k: np.ascontiguousarray(v, dtype=float) for k, v in pv_kwp_by_chain.items()},
                  t_air=np.ascontiguousarray(series.data['temp_air'].values, dtype=float),
                  g_poa=np.ascontiguousarray(series.data['poa_global'].values, dtype=float),
                  year_id=yid, years=years)


def load_records(dataset: str = 'sarah2') -> dict:
    """Records for every site of ``dataset`` ('sarah2': v1 four sites,
    2005-2020; 'sarah3': six sites, 2005-2023, when the files exist)."""
    from . import pvgis_series as ps
    from .validation import chain_from_poa
    from .sites import SITES
    losses = LossChain()
    out = {}
    if dataset == 'sarah2':
        series = ps.load_all()
    else:
        series = ps.load_all_v2()
    for key, s in series.items():
        site = SITES[key]
        pvk = {'study': chain_from_poa(s, site, pdc0_w=1000.0, losses=losses).values,
               'pvgis': (s.data['p_pvgis_w'].values / s.kwp) * losses.derate}
        out[key] = make_record(key, site.name, s, pvk)
    return out


# ---------------------------------------------------------------------------
# Running a design
# ---------------------------------------------------------------------------

def _thermal_arrays(rec: Record, th: Thermal):
    if th.mode == 'buried':
        return rec.soil_at(th.depth_m, th.soil_alpha_m2_s), np.zeros_like(rec.g_poa)
    return rec.t_air, rec.g_poa


def run(rec: Record, chain: str, wp: float, kwh: float, sc: Scenario = CENTRAL,
        pv_factor: float | None = None, soh: float | None = None,
        pv_scale: float = 1.0, load_w: float | None = None,
        backup_blocked: np.ndarray | None = None, two_pass: bool = True,
        pv_w: np.ndarray | None = None, t_env: np.ndarray | None = None,
        g_poa: np.ndarray | None = None):
    """Simulate a design over the record. Returns the engine outputs."""
    g_pv, g_soh, _ = sc.governing_state()
    pvf = g_pv if pv_factor is None else pv_factor
    sh = g_soh if soh is None else soh
    if pv_w is None:
        pv_w = rec.pv_kwp[chain] * (wp / 1000.0) * pvf * pv_scale
    n = pv_w.shape[0]
    lw = sc.load_w if load_w is None else load_w
    load = np.full(n, lw)
    th, ch = sc.thermal, sc.chem
    if t_env is None or g_poa is None:
        te, gp = _thermal_arrays(rec, th)
        t_env = te if t_env is None else t_env
        g_poa = gp if g_poa is None else g_poa
    mode = {'none': 0, 'ambient': 1}.get(th.mode, 2)
    cap = kwh * 1000.0 * sh
    eta = math.sqrt(ch.round_trip_eff)
    sd = (ch.self_discharge_pct_month / 100.0) / 720.0
    C = th.c_fixed_j_per_k + th.c_batt_j_per_k_per_kwh * kwh
    blk = (np.zeros(n, np.uint8) if backup_blocked is None
           else np.ascontiguousarray(backup_blocked, dtype=np.uint8))
    fx = np.array(ch.ft_x, dtype=float)
    fy = np.array(ch.ft_y, dtype=float)
    solar = th.solar_aa_m2 if th.mode in ('cabinet', 'insulated') else 0.0

    def _go(soc0, t0):
        return simulate(pv_w, load, t_env, g_poa, cap, kwh * 1000.0, ch.max_dod, eta, sd,
                        soc0, mode, C, th.ua_w_per_k, th.f_elec, solar, t0,
                        th.ua_vent_w_per_k, th.t_vent_c,
                        ch.t_block_c, ch.t_full_c, ch.c_low, ch.c_high, fx, fy,
                        th.heater_w, th.heater_on_c, th.heater_off_c,
                        sc.lvd_reconnect, sc.backup_w, sc.backup_on_frac,
                        sc.backup_off_frac, sc.backup_min_h, blk)
    soc0, t0 = cap * 0.5, float(t_env[0])
    if two_pass:
        o = _go(soc0, t0)
        soc0, t0 = o[7], o[8]
    return _go(soc0, t0)


def annual_metrics(rec: Record, out, load_w: float) -> dict:
    """Annual reliability indices of one run (Section S2.4 definitions):
    LOLP (share of hours with unmet load), LOLH (unmet hours), EENS (kWh),
    LOEP (EENS / demand), outage events and longest continuous outage."""
    unmet = out[0]
    h, e, ev, lo, overall = outage_stats(unmet, rec.year_id, rec.n_years)
    hours_in_year = np.bincount(rec.year_id, minlength=rec.n_years).astype(float)
    demand_kwh = hours_in_year * load_w / 1000.0
    return {
        'lolp_pct': h / hours_in_year * 100.0,
        'lolh': h,
        'eens_kwh': e / 1000.0,
        'loep_pct': (e / 1000.0) / demand_kwh * 100.0,
        'events': ev,
        'longest_h': lo,
        'longest_overall_h': int(overall),
        'hours_in_year': hours_in_year,
    }


def summarise(m: dict, target_pct: float = 1.0) -> dict:
    l = m['lolp_pct']
    return {
        'years_ok': int((l <= target_pct + 1e-12).sum()),
        'n_years': int(len(l)),
        'mean_lolp_pct': float(l.mean()),
        'max_lolp_pct': float(l.max()),
        'mean_lolh': float(m['lolh'].mean()),
        'max_lolh': float(m['lolh'].max()),
        'mean_eens_kwh': float(m['eens_kwh'].mean()),
        'max_eens_kwh': float(m['eens_kwh'].max()),
        'mean_loep_pct': float(m['loep_pct'].mean()),
        'max_loep_pct': float(m['loep_pct'].max()),
        'mean_events': float(m['events'].mean()),
        'longest_h': int(m['longest_overall_h']),
        'years_with_outage': int((m['lolh'] > 0).sum()),
    }


# ---------------------------------------------------------------------------
# Economics
# ---------------------------------------------------------------------------

def solar_cashflows(wp, kwh, sc: Scenario = CENTRAL, enclosure_gbp: float = 0.0,
                    pv_capex=4.50, visits=2, visit_cost=200.0, om=60.0,
                    energy_kwh: float | None = None, battery_capex: float | None = None,
                    battery_life: int | None = None, extra_capex: float = 0.0,
                    extra_annual: float = 0.0):
    e = 128.2 * sc.load_w / 14.64 if energy_kwh is None else energy_kwh
    cf = build_pv_battery_cashflows(
        pv_capex_gbp_per_wp=pv_capex, pv_size_wp=wp,
        battery_capex_gbp_per_kwh=sc.chem.capex_gbp_per_kwh if battery_capex is None else battery_capex,
        battery_kwh=kwh, annual_energy_delivered_kwh=e,
        battery_lifetime_years=sc.chem.life_years if battery_life is None else battery_life,
        site_install_one_off_gbp=600.0 + enclosure_gbp + extra_capex,
        annual_om_gbp=om + extra_annual, annual_site_visits=visits, visit_cost_gbp=visit_cost)
    return cf


def cost_index(wp, kwh, sc: Scenario = CENTRAL, rate=0.05) -> float:
    return float(solar_cashflows(wp, kwh, sc).total_npv(rate))


# ---------------------------------------------------------------------------
# Grid search
# ---------------------------------------------------------------------------

def grid_eval(rec: Record, sc: Scenario = CENTRAL, pv_grid=PV_GRID, battery_grid=BATTERY_GRID,
              chains=CHAINS, pv_scale: float = 1.0) -> dict:
    """Annual LOLP matrix [design, year] and longest outage per design,
    for every chain. Returns dict with designs, cost, per-chain arrays."""
    designs = [(float(w), float(k)) for w in pv_grid for k in battery_grid]
    cost = np.array([cost_index(w, k, sc) for w, k in designs])
    out = {'designs': designs, 'cost': cost}
    for ch in chains:
        L = np.empty((len(designs), rec.n_years))
        H = np.empty((len(designs), rec.n_years))
        E = np.empty((len(designs), rec.n_years))
        LO = np.empty(len(designs))
        for i, (w, k) in enumerate(designs):
            o = run(rec, ch, w, k, sc, pv_scale=pv_scale)
            m = annual_metrics(rec, o, sc.load_w)
            L[i] = m['lolp_pct']; H[i] = m['lolh']; E[i] = m['eens_kwh']
            LO[i] = m['longest_overall_h']
        out[ch] = {'lolp': L, 'lolh': H, 'eens': E, 'longest': LO}
    return out


def select_design(g: dict, target_pct=1.0, allowance=1, chains=CHAINS,
                  max_longest_h: float | None = None, mask=None):
    """Cheapest design with annual LOLP <= target in all but ``allowance``
    years of the record under every chain (and, optionally, no outage
    longer than ``max_longest_h``). Returns (index, design) or (None, None)."""
    ok = np.ones(len(g['designs']), dtype=bool) if mask is None else mask.copy()
    for ch in chains:
        ok &= (g[ch]['lolp'] > target_pct + 1e-12).sum(axis=1) <= allowance
        if max_longest_h is not None:
            ok &= g[ch]['longest'] <= max_longest_h
    idx = np.where(ok)[0]
    if len(idx) == 0:
        return None, None
    i = idx[np.argmin(g['cost'][idx])]
    return int(i), g['designs'][i]


def tmy_design_on_grid(rec_tmy_pv: dict, sc: Scenario, pv_grid=PV_GRID, battery_grid=BATTERY_GRID):
    """Placeholder kept for API symmetry; the step-1 (TMY) designs come from
    the TMY module (``tmy_sizing``)."""
    raise NotImplementedError


# ---------------------------------------------------------------------------
# Block bootstrap
# ---------------------------------------------------------------------------

def seasonal_block_bootstrap(rec: Record, n_years: int, block_days: int, seed: int = 1):
    """Synthetic hourly sequence of ``n_years`` 365-day years built from
    ``block_days``-day blocks: for each block of calendar days, a source year
    is drawn at random from the record and the same calendar days (and
    hours) are copied, so seasonality and within-block persistence are kept
    while multi-week sequences are recombined across years. Returns the
    index array into the record (hours) and the synthetic year labels."""
    rng = np.random.default_rng(seed)
    idx = rec.index
    years = rec.years
    # start hour of each (year, day-of-year) for non-leap days 1..365
    doy = idx.dayofyear.values
    leap = idx.is_leap_year
    # map 29 Feb out: use day index 0..364 skipping Feb 29
    is_feb29 = (idx.month.values == 2) & (idx.day.values == 29)
    dayidx = doy - 1 - ((leap) & (doy > 59)).astype(int)
    hour_pos = {}
    yrs = idx.year.values
    for i in range(len(idx)):
        if is_feb29[i]:
            continue
        key = (yrs[i], dayidx[i])
        if key not in hour_pos:
            hour_pos[key] = i
    starts = np.full((len(years), 365), -1, dtype=np.int64)
    for (y, d), i in hour_pos.items():
        starts[years.index(y), d] = i
    # every day must have 24 consecutive hours from its start
    out = []
    labels = []
    nb = int(math.ceil(365 / block_days))
    for yy in range(n_years):
        for b in range(nb):
            d0 = b * block_days
            d1 = min(365, d0 + block_days)
            src = int(rng.integers(0, len(years)))
            for d in range(d0, d1):
                s = starts[src, d]
                if s < 0:                      # missing day (first/last hours of record)
                    s = starts[(src + 1) % len(years), d]
                out.append(np.arange(s, s + 24))
        labels.append(np.full(365 * 24, yy))
    return np.concatenate(out), np.concatenate(labels)


def bootstrap_reliability(rec: Record, chain: str, wp: float, kwh: float, sc: Scenario = CENTRAL,
                          n_years: int = 2000, block_days: int = 10, seed: int = 1,
                          target_pct: float = 1.0) -> dict:
    """Annual LOLP distribution of a design over a long synthetic sequence
    (governing-year conditions, continuous simulation)."""
    pos, lab = seasonal_block_bootstrap(rec, n_years, block_days, seed)
    g_pv, g_soh, _ = sc.governing_state()
    pv_w = rec.pv_kwp[chain][pos] * (wp / 1000.0) * g_pv
    te_full, gp_full = _thermal_arrays(rec, sc.thermal)
    te = te_full[pos]; gp = gp_full[pos]
    o = run(rec, chain, wp, kwh, sc, pv_w=pv_w, t_env=te, g_poa=gp)
    h, e, ev, lo, overall = outage_stats(o[0], lab.astype(np.int64), n_years)
    lolp = h / 8760.0 * 100.0
    exceed = (lolp > target_pct).mean()
    return {'n_years': n_years, 'block_days': block_days, 'seed': seed,
            'p_exceed': float(exceed),
            'return_period_years': float(1.0 / exceed) if exceed > 0 else float('inf'),
            'mean_lolp_pct': float(lolp.mean()),
            'p95_lolp_pct': float(np.percentile(lolp, 95)),
            'p99_lolp_pct': float(np.percentile(lolp, 99)),
            'max_lolp_pct': float(lolp.max()),
            'p_any_outage': float((h > 0).mean()),
            'longest_h': int(overall),
            'p99_longest_h': float(np.percentile(lo, 99))}


# ---------------------------------------------------------------------------
# Typical meteorological year (step 1)
# ---------------------------------------------------------------------------

def tmy_record(key: str) -> Record:
    """One-year Record built from the PVGIS TMY of ``key`` with this study's
    chain (step-1 sizing, as in v1). The PVGIS-chain entry repeats the study
    chain: PVGIS publishes no PV power for the TMY."""
    import pvlib
    from .sites import SITES
    from .weather import get_or_create_tmy
    from .pv_model import PVDesign, simulate_pv_dc, ALBEDO
    site = SITES[key]
    w = get_or_create_tmy(site, prefer='real')
    pv = simulate_pv_dc(w, site, PVDesign(nameplate_w=1000.0, n_modules=1)).values
    loc = pvlib.location.Location(site.latitude, site.longitude, altitude=site.altitude, tz='UTC')
    sp = loc.get_solarposition(w.index)
    poa = pvlib.irradiance.get_total_irradiance(
        surface_tilt=site.latitude, surface_azimuth=180.0,
        solar_zenith=sp['apparent_zenith'], solar_azimuth=sp['azimuth'],
        dni=w['dni'], ghi=w['ghi'], dhi=w['dhi'],
        dni_extra=pvlib.irradiance.get_extra_radiation(w.index), albedo=ALBEDO,
        model='haydavies')['poa_global'].fillna(0.0).values
    idx = w.index
    return Record(key=key, name=site.name, index=idx,
                  pv_kwp={'study': np.ascontiguousarray(pv, dtype=float),
                          'pvgis': np.ascontiguousarray(pv, dtype=float)},
                  t_air=np.ascontiguousarray(w['temp_air'].values, dtype=float),
                  g_poa=np.ascontiguousarray(poa, dtype=float),
                  year_id=np.zeros(len(idx), dtype=np.int64), years=[int(idx.year[0])])


def tmy_design(key: str, sc: Scenario = CENTRAL, target_pct: float = 1.0,
               pv_grid=PV_GRID, battery_grid=BATTERY_GRID, rec: Record | None = None):
    """Step 1: cheapest grid design with governing-year LOLP <= target on the TMY."""
    rec = rec or tmy_record(key)
    g = grid_eval(rec, sc, pv_grid, battery_grid, chains=('study',))
    i, d = select_design(g, target_pct=target_pct, allowance=0, chains=('study',))
    return d, g
