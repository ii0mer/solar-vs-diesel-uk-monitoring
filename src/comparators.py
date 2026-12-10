"""Comparator supplies and visit regimes for the revision (v2.0).

Every option serves the same load at the same site and is costed with the
same discounted-cash-flow conventions as the PV-LFP system (economics.py).

    pv_lfp            PV + LFP (the study system; reliability classes A-D)
    pv_agm            PV + AGM lead-acid (what UK operators mostly deploy)
    pv_lfp_dmfc       PV + LFP + direct-methanol fuel cell as winter backup
    pv_lfp_genset     PV + LFP + 2 kVA-class diesel set as winter backup
    diesel_A2         battery-buffered diesel set (the comparator of the
                      original submission) under three attendance regimes

Parameter values: PARAMS below; sources and the status of each value
(datasheet, retail price, or assumption) are given in Section S2.5 of the
revised supplement.
"""
from __future__ import annotations
from dataclasses import replace

import numpy as np

from . import revision as R
from .economics import (build_diesel_cashflows, lumpy_replacement_flows, CashFlow,
                        SystemCashFlows)
from .diesel import DieselArchitecture2

PARAMS = {
    # --- AGM lead-acid (Victron AGM deep-cycle datasheet; UK retail Dec 2026)
    'agm_capex_gbp_per_kwh': 450.0,          # installed; keeps the retail AGM:LFP price ratio (145:227 GBP/kWh)
    'agm_capex_low_gbp_per_kwh': 250.0,      # low case
    'agm_life_years': 7,                     # 7-10 yr float design life at 20 degC; low end
    # --- direct-methanol fuel cell (SFC EFOY Pro 800 datasheet)
    'dmfc_capex_gbp': 5000.0,                # assumption inside the bracket of two list prices (3,016; 8,666)
    'dmfc_capex_range_gbp': (3016.0, 8666.0),
    'dmfc_backup_w': 45.0,
    'dmfc_l_per_kwh': 0.9,
    'methanol_gbp_per_l': 5.0,               # 10 L cartridge at EUR 71 incl. VAT
    'dmfc_life_h': 4500.0,                   # warranty hours taken as service life
    'dmfc_min_start_c': 3.0,                 # start-up needs +3 degC
    'dmfc_min_run_h': 1,
    # --- diesel set as backup (same set and fuel curve as A2)
    'genset_capex_gbp': 2200.0 + 250.0,      # set + autostart controller (as A2)
    'genset_tank_gbp': 150.0,                # assumption: small tank (the benchmark carries a 200 L bunded tank at 350)
    'genset_enclosure_install_gbp': 800.0 + 300.0,   # housing as the benchmark; installation 300 beside the PV works (benchmark 500)
    'genset_backup_w': 480.0,                # 30% load, as A2
    'genset_l_per_h': 0.08415 * 1.6 + 0.246 * 0.48,
    'genset_min_run_h': 2,
    'genset_service_h': 250.0,               # Hatz 1B: 250 h or 12 months
    'genset_service_parts_gbp': 25.0,
    'genset_calendar_life_yr': 15.0,         # assumption
    'genset_exercise_h_per_yr': 13.0,        # 15 min/week - assumption
    # --- attendance
    'visit_cost_gbp': 200.0,
    'shared_station_visits_per_yr': 4,       # verification visits a hydrometric station receives anyway
    'shared_marginal_diesel_gbp': 60.0,      # assumption: oil, filters, fuel handling per shared visit
    'shared_marginal_solar_gbp': 20.0,       # assumption: inspection and cleaning per shared visit
    'fuel_ppl': 76.02,
    'co2_kg_per_l_diesel': 2.68,
    'co2_kg_per_l_methanol': 1.09,
}

AGM = replace(R.LEAD_ACID, capex_gbp_per_kwh=PARAMS['agm_capex_gbp_per_kwh'],
              life_years=PARAMS['agm_life_years'], self_discharge_pct_month=2.0)


def _extra_flows(n_years, capex, annual, repl_capex=0.0, repl_life=None):
    n = n_years + 1
    a = np.zeros(n); a[0] = capex
    b = np.zeros(n); b[1:] = annual
    flows = [CashFlow('Backup capital', a), CashFlow('Backup fuel and service', b)]
    if repl_capex and repl_life and repl_life < n_years:
        flows.append(CashFlow('Backup replacement', lumpy_replacement_flows(repl_capex, repl_life, n_years)))
    return flows


def _backup_scenario(sc: R.Scenario, kind: str) -> R.Scenario:
    P = PARAMS
    if kind == 'genset':
        return replace(sc, backup_w=P['genset_backup_w'], backup_min_h=P['genset_min_run_h'])
    return replace(sc, backup_w=P['dmfc_backup_w'], backup_min_h=P['dmfc_min_run_h'])


def backup_duty(rec, wp, kwh, kind: str, sc: R.Scenario, pv_scale: float = 1.0):
    """Backup duty and reliability of a hybrid, worst of the two chains.
    The fuel cell cannot start while the enclosure is below +3 degC: a first
    pass gives the enclosure temperature, a second blocks those hours."""
    scb = _backup_scenario(sc, kind)
    worst = None
    for ch in R.CHAINS:
        blocked = None
        if kind == 'dmfc':
            o0 = R.run(rec, ch, wp, kwh, scb, pv_scale=pv_scale)
            blocked = (o0[3] < PARAMS['dmfc_min_start_c']).astype(np.uint8)
        o = R.run(rec, ch, wp, kwh, scb, pv_scale=pv_scale, backup_blocked=blocked)
        m = R.annual_metrics(rec, o, sc.load_w)
        on = o[5]
        res = {'chain': ch, 'hours': float(on.sum() / rec.n_years),
               'energy_kwh': float(o[4].sum() / 1000.0 / rec.n_years),
               'starts': float(((on[1:] == 1) & (on[:-1] == 0)).sum() / rec.n_years),
               'max_hours_in_a_year': float(np.bincount(rec.year_id, weights=on.astype(float)).max()),
               'lolh_max': float(m['lolh'].max()), 'longest_h': int(m['longest_overall_h']),
               'blocked_h_per_yr': 0.0 if blocked is None else float(blocked.sum() / rec.n_years)}
        if worst is None or res['lolh_max'] > worst['lolh_max'] or (
                res['lolh_max'] == worst['lolh_max'] and res['energy_kwh'] > worst['energy_kwh']):
            worst = res
    return worst


def hybrid_cost(wp, kwh, kind: str, duty: dict, sc: R.Scenario, rate=0.05, visits=2,
                enclosure_gbp=250.0, capex_override=None):
    P = PARAMS
    scb = _backup_scenario(sc, kind)
    base = R.solar_cashflows(wp, kwh, scb, visits=visits, enclosure_gbp=enclosure_gbp)
    N = base.project_years
    out = dict(duty)
    if kind == 'genset':
        run_h = duty['hours'] + P['genset_exercise_h_per_yr']
        litres = run_h * P['genset_l_per_h']
        services = max(1.0, run_h / P['genset_service_h'])
        annual = litres * P['fuel_ppl'] / 100.0 + services * P['genset_service_parts_gbp']
        capex = P['genset_capex_gbp'] + P['genset_tank_gbp'] + P['genset_enclosure_install_gbp']
        life = min(P['genset_calendar_life_yr'], 8000.0 / max(run_h, 1.0))
        extra = _extra_flows(N, capex, annual, P['genset_capex_gbp'], life)
        out.update(fuel_l_per_yr=litres, co2_kg_per_yr=litres * P['co2_kg_per_l_diesel'], backup_life_yr=life)
    else:
        capex = P['dmfc_capex_gbp'] if capex_override is None else capex_override
        litres = duty['energy_kwh'] * P['dmfc_l_per_kwh']
        annual = litres * P['methanol_gbp_per_l']
        life = P['dmfc_life_h'] / max(duty['hours'], 1.0)
        extra = _extra_flows(N, capex, annual, capex, life)
        out.update(fuel_l_per_yr=litres, co2_kg_per_yr=litres * P['co2_kg_per_l_methanol'], backup_life_yr=life)
    cf = SystemCashFlows(label=f'pv_lfp_{kind}', project_years=N,
                         flows=base.flows + extra, annual_energy_kwh=base.annual_energy_kwh)
    out.update(npc=float(cf.total_npv(rate)), lcoe=float(cf.lcoe_gbp_per_kwh(rate)))
    return out


def best_hybrid(rec, kind, sc=R.CENTRAL, rate=0.05, pv_grid=None, bat_grid=None):
    """Cheapest PV/battery size with the backup such that no unmet hour
    occurs in the record under either chain."""
    scale = sc.load_w / 14.64
    pv_grid = (np.arange(0, 1601, 100.0) if pv_grid is None else pv_grid) * scale
    bat_grid = (np.arange(0.5, 4.01, 0.5) if bat_grid is None else bat_grid) * scale
    best = None
    for wp in pv_grid:
        for kwh in bat_grid:
            duty = backup_duty(rec, float(wp), float(kwh), kind, sc)
            if duty['lolh_max'] > 0:
                continue
            c = hybrid_cost(float(wp), float(kwh), kind, duty, sc, rate)
            if best is None or c['npc'] < best['npc']:
                best = {'pv_wp': float(wp), 'battery_kwh': float(kwh), **c}
    return best


def diesel_regimes(rate=0.05, load_kwh=128.2):
    """Diesel A2 lifetime cost under three attendance regimes."""
    P = PARAMS
    out = {}
    a = DieselArchitecture2()
    for name, visits in (('standby_code_12', 12), ('wear_based_2', 2)):
        arch = replace(a, annual_site_visits=visits)
        cf = build_diesel_cashflows(arch, fuel_price_ppl=P['fuel_ppl'], annual_energy_delivered_kwh=load_kwh)
        out[name] = {'visits': visits, 'npc': float(cf.total_npv(rate)), 'lcoe': float(cf.lcoe_gbp_per_kwh(rate))}
    arch = replace(a, annual_site_visits=0)
    cf = build_diesel_cashflows(arch, fuel_price_ppl=P['fuel_ppl'], annual_energy_delivered_kwh=load_kwh)
    extra = P['shared_station_visits_per_yr'] * P['shared_marginal_diesel_gbp']
    n = cf.project_years + 1
    f = np.zeros(n); f[1:] = extra
    cf.flows.append(CashFlow('Marginal cost at shared visits', f))
    out['shared'] = {'visits': 0, 'marginal_per_yr': extra,
                     'npc': float(cf.total_npv(rate)), 'lcoe': float(cf.lcoe_gbp_per_kwh(rate))}
    return out


def solar_npc(wp, kwh, sc=R.CENTRAL, rate=0.05, enclosure_gbp=250.0, regime='dedicated_2'):
    """PV-battery NPC under an attendance regime: 'dedicated_2' (two visits a
    year, as in the original submission), 'dedicated_1' or 'shared'."""
    P = PARAMS
    if regime == 'shared':
        cf = R.solar_cashflows(wp, kwh, sc, visits=0, enclosure_gbp=enclosure_gbp,
                               extra_annual=P['shared_station_visits_per_yr'] * P['shared_marginal_solar_gbp'])
    else:
        cf = R.solar_cashflows(wp, kwh, sc, visits=int(regime.split('_')[1]), enclosure_gbp=enclosure_gbp)
    return float(cf.total_npv(rate)), float(cf.lcoe_gbp_per_kwh(rate))
