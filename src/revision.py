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
    solar_aa_m2: float = 0.0           # solar gain coefficient (m2); 0 = enclosure shaded by the array (central, conservative in winter)
    ua_vent_w_per_k: float = 8.0       # conductance with the thermostatic vent open
    t_vent_c: float = 25.0             # vent opening temperature
    depth_m: float = 0.75
    soil_alpha_m2_s: float = 0.5e-6
    heater_w: float = 0.0              # self-heating battery, powered by PV surplus
    heater_on_c: float = 3.0
    heater_off_c: float = 6.0


@dataclass(frozen=True)
class Chemistry:
    """Battery chemistry. Defaults: LFP (Section S2.3 of the supplement)."""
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


def load_records(dataset: str = 'sarah2', keys=None) -> dict:
    """Records for every site of ``dataset``:
    'sarah2'            v1 inputs: four cities, PVGIS-SARAH2 2005-2020, no horizon
    'sarah3'            v2 inputs: six sites, PVGIS-SARAH3 2005-2023, terrain horizon on
    'sarah3_nohorizon'  as 'sarah3' with the terrain horizon off
    'sarah3_tilt15'     as 'sarah3' with the array tilted at latitude + 15 degrees
    """
    from . import pvgis_series as ps
    from .validation import chain_from_poa
    from .sites import SITES_V2
    losses = LossChain()
    out = {}
    tilt_add = 0.0
    if dataset == 'sarah2':
        series = ps.load_all()
    elif dataset == 'sarah3_tilt15':
        from .sites import SITE_ORDER_V2
        series = {k: ps.load_seriescalc_v2(k, horizon=True, tilt15=True) for k in (keys or SITE_ORDER_V2)}
        tilt_add = 15.0
    else:
        series = ps.load_all_v2(horizon=(dataset != 'sarah3_nohorizon'), keys=keys)
    for key, s in series.items():
        if keys is not None and key not in keys:
            continue
        site = SITES_V2[key]
        pvk = {'study': chain_from_poa(s, site, tilt_deg=min(90.0, site.latitude + tilt_add), pdc0_w=1000.0, losses=losses).values,
               'pvgis': (s.data['p_pvgis_w'].values / s.kwp) * losses.derate}
        out[key] = make_record(key, site.name, s, pvk)
    return out


def subset_years(rec: Record, years) -> Record:
    """The record restricted to ``years`` (hours kept in order)."""
    m = np.isin(rec.index.year.values, list(years))
    idx = rec.index[m]
    ys = sorted(set(idx.year))
    return Record(key=rec.key, name=rec.name, index=idx,
                  pv_kwp={k: np.ascontiguousarray(v[m]) for k, v in rec.pv_kwp.items()},
                  t_air=np.ascontiguousarray(rec.t_air[m]), g_poa=np.ascontiguousarray(rec.g_poa[m]),
                  year_id=(idx.year.values - ys[0]).astype(np.int64), years=ys)


def tmy_from_record(rec: Record, months: dict) -> Record:
    """Typical-year Record assembled from the hourly record itself: month m
    is taken from year ``months[m]`` (the PVGIS TMY selection, ISO 15927-4),
    29 February dropped. Both PV chains, the air temperature and the
    plane-of-array irradiance are therefore the record's own values, so a
    typical-year design and a multi-year design differ only in the weather
    sample."""
    yr = rec.index.year.values
    mo = rec.index.month.values
    dy = rec.index.day.values
    parts = []
    for m in range(1, 13):
        sel = (yr == months[m]) & (mo == m) & ~((mo == 2) & (dy == 29))
        parts.append(np.where(sel)[0])
    pos = np.concatenate(parts)
    assert len(pos) == 8760, len(pos)
    idx = pd.date_range('1990-01-01 00:00', periods=8760, freq='h', tz='UTC') + pd.Timedelta(minutes=int(rec.index[0].minute))
    return Record(key=rec.key, name=rec.name, index=idx,
                  pv_kwp={k: np.ascontiguousarray(v[pos]) for k, v in rec.pv_kwp.items()},
                  t_air=np.ascontiguousarray(rec.t_air[pos]), g_poa=np.ascontiguousarray(rec.g_poa[pos]),
                  year_id=np.zeros(8760, dtype=np.int64), years=[1990])


def auto_grid(rec: Record, sc: 'Scenario', max_designs: int = 4200, chains=None):
    """PV and battery grids for one site: a coarse pass finds the cheapest
    design with no unmet hour in the record under every chain; the fine grid
    spans 100 Wp / 0.75 kWh to 1.3 times that design's PV and 1.4 times its
    battery, in 25 Wp x 0.125 kWh steps where the grid stays below
    ``max_designs`` and 50 Wp x 0.25 kWh otherwise."""
    chains = chains or CHAINS
    pv_c = np.arange(200, 6001, 200, dtype=float)
    b_c = np.array([1, 1.5, 2, 3, 4, 5, 6, 8, 10, 12, 16, 20, 24], dtype=float) * sc.load_w / 14.64
    pv_c = pv_c * sc.load_w / 14.64
    g = grid_eval(rec, sc, pv_c, b_c, chains=chains)
    i, d = select_design(g, 0.0, 0, chains)
    if d is None:
        pv_max, b_max = pv_c[-1], b_c[-1]
    else:
        # cheapest zero-outage design plus the largest PV / battery among near-optimal ones
        ok = np.ones(len(g['designs']), bool)
        for ch in chains:
            ok &= (g[ch]['lolp'] > 1e-12).sum(axis=1) == 0
        near = ok & (g['cost'] <= g['cost'][i] * 1.10)
        pv_max = max(w for (w, k), n in zip(g['designs'], near) if n) * 1.3
        b_max = max(k for (w, k), n in zip(g['designs'], near) if n) * 1.4
    scale = sc.load_w / 14.64
    for dpv, db in ((25.0, 0.125), (50.0, 0.25), (100.0, 0.5)):
        pv = np.arange(100.0 * scale, pv_max + dpv * scale, dpv * scale)
        bat = np.round(np.arange(0.75 * scale, b_max + db * scale, db * scale), 4)
        if len(pv) * len(bat) <= max_designs:
            break
    return pv, bat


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


def select_extending(rec: Record, sc: Scenario, pv_grid, battery_grid, target_pct=1.0, allowance=1,
                     chains=CHAINS, g: dict | None = None, max_rounds: int = 4):
    """``select_design`` on ``pv_grid`` x ``battery_grid``; while the cheapest
    design lies on the upper edge of the grid (largest array or largest
    battery), the grid is extended by half its span in that direction, with
    the same steps, and the search is repeated, so that the design returned
    is interior. If no design on the grid meets the class, the grid is
    extended in both directions in the same way. Returns (design or None,
    number of extensions); None means that no design was found within
    ``max_rounds`` extensions."""
    pv = np.asarray(pv_grid, dtype=float)
    bat = np.asarray(battery_grid, dtype=float)
    g = grid_eval(rec, sc, pv, bat, chains=chains) if g is None else g
    _, d = select_design(g, target_pct, allowance, chains)
    n_ext = 0
    while n_ext < max_rounds and (d is None or d[0] >= pv[-1] - 1e-9 or d[1] >= bat[-1] - 1e-9):
        if d is None or d[0] >= pv[-1] - 1e-9:
            step = pv[1] - pv[0]
            pv = np.arange(pv[0], pv[0] + (pv[-1] - pv[0]) * 1.5 + step / 2, step)
        if d is None or d[1] >= bat[-1] - 1e-9:
            step = bat[1] - bat[0]
            bat = np.arange(bat[0], bat[0] + (bat[-1] - bat[0]) * 1.5 + step / 2, step)
        g = grid_eval(rec, sc, pv, bat, chains=chains)
        _, d = select_design(g, target_pct, allowance, chains)
        n_ext += 1
    return d, n_ext


def tmy_design_on_grid(rec_tmy_pv: dict, sc: Scenario, pv_grid=PV_GRID, battery_grid=BATTERY_GRID):
    """Placeholder kept for API symmetry; the step-1 (TMY) designs come from
    the TMY module (``tmy_sizing``)."""
    raise NotImplementedError


# ---------------------------------------------------------------------------
# Block bootstrap
# ---------------------------------------------------------------------------

_BOOT_CACHE: dict = {}


def seasonal_block_bootstrap(rec: Record, n_years: int, block_days: int, seed: int = 1):
    """Synthetic hourly sequence of ``n_years`` 365-day years built from
    ``block_days``-day blocks: for each block of calendar days a source year
    is drawn at random from the record and the same calendar days (and
    hours) are copied, so the seasonal cycle and the within-block
    persistence are kept while multi-week sequences are recombined across
    years (a seasonal block bootstrap; blocks are contiguous in calendar
    time, so a wet spell longer than one block can still be assembled from
    blocks of different years). 29 February is never drawn. Returns the
    hour positions in the record and the synthetic year labels."""
    ck = (rec.key, len(rec.index), n_years, block_days, seed)
    if ck in _BOOT_CACHE:
        return _BOOT_CACHE[ck]
    rng = np.random.default_rng(seed)
    idx = rec.index
    years = rec.years
    ny = len(years)
    yrs = idx.year.values
    mo = idx.month.values
    dy = idx.day.values
    feb29 = (mo == 2) & (dy == 29)
    # first hour position of every (year, non-leap day-of-year)
    keep = np.where(~feb29)[0]
    starts = keep.reshape(ny, 365, 24)[:, :, 0]          # [year, day] -> position
    nb = int(math.ceil(365 / block_days))
    src = rng.integers(0, ny, size=(n_years, nb))
    day_block = np.minimum(np.arange(365) // block_days, nb - 1)
    src_day = src[:, day_block]                            # [synthetic year, day]
    st = starts[src_day, np.arange(365)[None, :]]          # [n_years, 365]
    pos = (st[:, :, None] + np.arange(24)[None, None, :]).reshape(-1)
    lab = np.repeat(np.arange(n_years), 8760)
    _BOOT_CACHE.clear()
    _BOOT_CACHE[ck] = (pos, lab)
    return pos, lab


BOOT_THRESHOLDS = (0.0, 0.1, 0.5, 1.0, 2.0, 5.0)


def bootstrap_reliability(rec: Record, chain: str, wp: float, kwh: float, sc: Scenario = CENTRAL,
                          n_years: int = 3000, block_days: int = 10, seed: int = 7,
                          chunk_years: int = 500) -> dict:
    """Annual reliability of a design over ``n_years`` synthetic years
    (governing-year ageing), simulated in chunks of ``chunk_years`` with
    independent seeds. Returns exceedance probabilities of annual LOLP at
    BOOT_THRESHOLDS (%), quantiles, and outage-length statistics."""
    g_pv, g_soh, _ = sc.governing_state()
    te_full, gp_full = _thermal_arrays(rec, sc.thermal)
    lolp_all, longest_all = [], []
    overall = 0
    n_chunks = int(math.ceil(n_years / chunk_years))
    for c in range(n_chunks):
        pos, lab = seasonal_block_bootstrap(rec, chunk_years, block_days, seed * 1000 + c)
        pv_w = rec.pv_kwp[chain][pos] * (wp / 1000.0) * g_pv
        o = run(rec, chain, wp, kwh, sc, pv_w=pv_w, t_env=te_full[pos], g_poa=gp_full[pos])
        h, e, ev, lo, ov = outage_stats(o[0], lab.astype(np.int64), chunk_years)
        lolp_all.append(h / 8760.0 * 100.0)
        longest_all.append(lo)
        overall = max(overall, int(ov))
        del o, pv_w
    lolp = np.concatenate(lolp_all)[:n_years]
    lo = np.concatenate(longest_all)[:n_years]
    out = {'n_years': int(len(lolp)), 'block_days': block_days, 'seed': seed,
           'mean_lolp_pct': float(lolp.mean()),
           'quantiles_lolp_pct': {str(q): float(np.percentile(lolp, q)) for q in (50, 80, 90, 95, 98, 99, 99.5)},
           'max_lolp_pct': float(lolp.max()),
           'longest_h': overall, 'p99_longest_h': float(np.percentile(lo, 99))}
    for th in BOOT_THRESHOLDS:
        p = float((lolp > th + 1e-12).mean())
        out[f'p_exceed_{th:g}'] = p
    p1 = out['p_exceed_1']
    out['return_period_1pct_years'] = float(1.0 / p1) if p1 > 0 else None
    p0 = out['p_exceed_0']
    out['return_period_any_outage_years'] = float(1.0 / p0) if p0 > 0 else None
    return out


def tmy_record(key: str, rec: Record | None = None, horizon: bool = True) -> Record:
    """Typical-year Record. With ``rec`` (v2): assembled from the record's
    own months by the PVGIS 5.3 TMY month selection (see ``tmy_from_record``).
    Without ``rec`` (v1 path): the PVGIS TMY file run through this study's
    transposition and chain, as in v1.4.1 (PVGIS chain = study chain)."""
    if rec is not None:
        from . import pvgis_series as ps
        return tmy_from_record(rec, ps.tmy_months_v2(key, horizon=horizon))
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
