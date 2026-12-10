"""Comparator supplies and visit regimes for the revision (v2.0).

Every option serves the same load at the same site and is costed with the
same discounted-cash-flow conventions as the PV-LFP system (economics.py).
Options:

    pv_lfp            PV + LFP (central system; reliability tiers T1/T4)
    pv_leadacid       PV + AGM lead-acid (temperature-tolerant charging)
    pv_lfp_genset     PV + LFP with a 2 kVA-class genset as winter backup
                      (autostart, charging at 30% load), attended on the
                      solar cadence
    pv_lfp_dmfc       PV + LFP with a direct-methanol fuel cell as backup
    diesel_A2         battery-buffered genset (v1 comparator) under three
                      visit regimes: calendar (12/yr), running-hours (2/yr)
                      and shared (tasks folded into the station's own
                      verification visits at marginal cost)
    load_reduction    PV + LFP for a reduced load (enclosure-heater
                      allowance removed; duty-cycled modem)

Parameter values and sources: PARAMS below and Section S2.6 of the revised
supplement. Values marked 'assumption' are engineering estimates carried
through the sensitivity analysis.
"""
from __future__ import annotations
from dataclasses import replace
import math

import numpy as np

from . import revision as R
from .economics import (build_diesel_cashflows, lumpy_replacement_flows, CashFlow,
                        SystemCashFlows)
from .diesel import DieselArchitecture2

PARAMS = {
    # genset backup (same 2 kVA-class set as A2)
    'genset_capex_gbp': 2200.0 + 250.0,      # set + autostart controller
    'genset_tank_gbp': 150.0,                # 50 L bunded tank (small turnover) - assumption
    'genset_enclosure_install_gbp': 800.0 + 300.0,
    'genset_backup_w': 480.0,                # 30% of 1.6 kW into the bus
    'genset_l_per_h': 0.08415 * 1.6 + 0.246 * 0.48,   # Skarstein-Uhlen at 480 W
    'genset_min_run_h': 2,
    'genset_service_h': 250.0,               # oil change / service interval (h) or 12 months
    'genset_service_parts_gbp': 25.0,
    'genset_calendar_life_yr': 15.0,         # assumption
    'genset_exercise_h_per_yr': 13.0,        # 15 min/week autostart exercise - assumption
    # direct-methanol fuel cell backup
    'dmfc_capex_gbp': 6500.0,                # placeholder: updated from datasheets/quotes
    'dmfc_backup_w': 45.0,
    'dmfc_l_per_kwh': 0.9,
    'methanol_gbp_per_l': 7.0,               # placeholder: cartridge price / volume
    'dmfc_life_h': 6500.0,                   # placeholder
    'dmfc_service_gbp_per_yr': 0.0,
    'dmfc_min_run_h': 1,
    # visit regimes for diesel A2
    'visit_cost_gbp': 200.0,
    'shared_station_visits_per_yr': 4,       # station verification visits (NEMS-type cadence)
    'shared_marginal_diesel_gbp': 60.0,      # per shared visit: oil/fuel/exercise check - assumption
    'shared_marginal_solar_gbp': 20.0,       # per shared visit: inspection/cleaning - assumption
    'fuel_ppl': 76.02,
}


def _extra_flows(n_years, capex, annual, repl_capex=0.0, repl_life=None):
    n = n_years + 1
    a = np.zeros(n); a[0] = capex
    b = np.zeros(n); b[1:] = annual
    flows = [CashFlow('Backup capex', a), CashFlow('Backup running', b)]
    if repl_capex and repl_life:
        flows.append(CashFlow('Backup replacement', lumpy_replacement_flows(repl_capex, repl_life, n_years)))
    return flows


def backup_runs(rec, chain, wp, kwh, sc: R.Scenario):
    o = R.run(rec, chain, wp, kwh, sc)
    m = R.annual_metrics(rec, o, sc.load_w)
    hours = o[5].sum() / rec.n_years
    energy_kwh = o[4].sum() / 1000.0 / rec.n_years
    starts = int(((o[5][1:] == 1) & (o[5][:-1] == 0)).sum()) / rec.n_years
    return m, hours, energy_kwh, starts


def hybrid_npv(rec, wp, kwh, kind: str, sc: R.Scenario, rate=0.05, visits=2):
    """NPV of a PV-LFP-backup system; reliability and backup duty from the
    binding chain (the larger backup energy of the two chains)."""
    P = PARAMS
    if kind == 'genset':
        scb = replace(sc, backup_w=P['genset_backup_w'], backup_min_h=P['genset_min_run_h'])
    else:
        scb = replace(sc, backup_w=P['dmfc_backup_w'], backup_min_h=P['dmfc_min_run_h'])
    worst = None
    for ch in R.CHAINS:
        m, h, e, st = backup_runs(rec, ch, wp, kwh, scb)
        if worst is None or e > worst['energy_kwh']:
            worst = {'chain': ch, 'hours': h, 'energy_kwh': e, 'starts': st,
                     'lolh_max': float(m['lolh'].max()), 'longest_h': int(m['longest_overall_h'])}
    base = R.solar_cashflows(wp, kwh, scb, visits=visits)
    N = base.project_years
    if kind == 'genset':
        run_h = worst['hours'] + P['genset_exercise_h_per_yr']
        fuel = run_h * P['genset_l_per_h'] * P['fuel_ppl'] / 100.0
        services = max(1.0, run_h / P['genset_service_h'])
        annual = fuel + services * P['genset_service_parts_gbp']
        capex = P['genset_capex_gbp'] + P['genset_tank_gbp'] + P['genset_enclosure_install_gbp']
        life = min(P['genset_calendar_life_yr'], 8000.0 / max(run_h, 1.0))
        extra = _extra_flows(N, capex, annual, P['genset_capex_gbp'], life)
        worst['fuel_l_per_yr'] = run_h * P['genset_l_per_h']
    else:
        fuel_l = worst['energy_kwh'] * P['dmfc_l_per_kwh']
        annual = fuel_l * P['methanol_gbp_per_l'] + P['dmfc_service_gbp_per_yr']
        life = max(2.0, P['dmfc_life_h'] / max(worst['hours'], 1.0))
        extra = _extra_flows(N, P['dmfc_capex_gbp'], annual, P['dmfc_capex_gbp'], min(life, 25.0 + 1e-9) if life < 25 else None)
        worst['fuel_l_per_yr'] = fuel_l
    cf = SystemCashFlows(label=f'pv_lfp_{kind}', project_years=N,
                         flows=base.flows + extra, annual_energy_kwh=base.annual_energy_kwh)
    return float(cf.total_npv(rate)), float(cf.lcoe_gbp_per_kwh(rate)), worst


def best_hybrid(rec, kind, sc=R.CENTRAL, rate=0.05,
                pv_grid=np.arange(0, 1050, 50.0), bat_grid=np.arange(0.5, 4.01, 0.25)):
    """Cheapest PV/battery size with the backup such that no unmet hour
    occurs in the record under either chain."""
    best = None
    for wp in pv_grid:
        for kwh in bat_grid:
            npv, lcoe, w = hybrid_npv(rec, float(wp), float(kwh), kind, sc, rate)
            if w['lolh_max'] > 0:
                continue
            if best is None or npv < best['npv']:
                best = {'pv_wp': float(wp), 'battery_kwh': float(kwh), 'npv': npv,
                        'lcoe': lcoe, **w}
    return best


def diesel_regimes(rate=0.05, load_kwh=128.2):
    """Diesel A2 lifetime cost under three visit regimes."""
    P = PARAMS
    out = {}
    a = DieselArchitecture2()
    for name, visits in (('calendar_12', 12), ('running_hours_2', 2)):
        arch = replace(a, annual_site_visits=visits)
        cf = build_diesel_cashflows(arch, fuel_price_ppl=P['fuel_ppl'], annual_energy_delivered_kwh=load_kwh)
        out[name] = {'visits': visits, 'npv': float(cf.total_npv(rate)), 'lcoe': float(cf.lcoe_gbp_per_kwh(rate))}
    # shared: no dedicated visits; marginal cost at each station visit
    arch = replace(a, annual_site_visits=0)
    cf = build_diesel_cashflows(arch, fuel_price_ppl=P['fuel_ppl'], annual_energy_delivered_kwh=load_kwh)
    extra = P['shared_station_visits_per_yr'] * P['shared_marginal_diesel_gbp']
    n = cf.project_years + 1
    f = np.zeros(n); f[1:] = extra
    cf.flows.append(CashFlow('Marginal cost at shared visits', f))
    out['shared'] = {'visits': 0, 'marginal_per_yr': extra,
                     'npv': float(cf.total_npv(rate)), 'lcoe': float(cf.lcoe_gbp_per_kwh(rate))}
    return out


def solar_shared_npv(wp, kwh, sc=R.CENTRAL, rate=0.05, enclosure_gbp=0.0):
    """PV-LFP NPV when its tasks are also folded into the station's visits."""
    P = PARAMS
    cf = R.solar_cashflows(wp, kwh, sc, visits=0, enclosure_gbp=enclosure_gbp,
                           extra_annual=P['shared_station_visits_per_yr'] * P['shared_marginal_solar_gbp'])
    return float(cf.total_npv(rate)), float(cf.lcoe_gbp_per_kwh(rate))
