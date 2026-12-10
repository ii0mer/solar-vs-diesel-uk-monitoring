"""Robustness checks of the revision (v2.0) results.

    python -m src.revision_robust sarah3 <what> [site,site,...]
        -> results/v2/sarah3/robust_<what>_<key>.json

what:
  boot     block-bootstrap exceedance probabilities of classes B, C and D
           with 5- and 20-day blocks (class A is in site_<key>.json);
  lcoe     levelised cost on the energy delivered (year-by-year ageing) for
           every class and for the typical-year designs;
  cash     cash-flow sensitivities of the class designs that need no new
           simulation: battery life, visit cost (PV and diesel), a 15%
           margin on array and battery;
  thermal  classes A and D with a colder air-temperature input and with
           less heat dissipated in the enclosure: the central designs
           re-evaluated, and the designs re-sized on the site grid;
  thermal5c classes A and D under a 5 degC charge limit with the air
           temperature corrected for its bias against the station record
           (graded over the day; and, as a severe case, 3 K colder in every
           hour): the central designs re-evaluated and the three enclosure
           options re-sized. Needs results/v2/temperature_check.json;
  noheater classes A and D without the 3 W ancillary allowance of the
           design load (Table S2 of the supplement), in the insulated
           cabinet and buried;
  factorial the factorial experiment on the class A design (replaces the
           ``factorial_class_A`` entry of econ_<key>.json);
  grids    the design grid of the lead-acid search (step and extent), with a
           check that the stored lead-acid designs are inside it.

Requires results/v2/sarah3/site_<key>.json (python -m src.revision_run).
"""
from __future__ import annotations
import json
import sys
import time
from dataclasses import replace

import numpy as np

from . import revision as R
from . import comparators as C
from .diesel import DieselArchitecture2
from .economics import build_diesel_cashflows
from .revision_econ import delivered_energy_lcoe, factorial as _factorial
from .revision_run import _json, CLASSES, CENTRAL_ENCLOSURE_GBP

BLOCKS = (5, 20)
BOOT_KEYS = ('p_exceed_1', 'p_exceed_0', 'p_exceed_0.1', 'mean_lolp_pct', 'return_period_1pct_years',
             'return_period_any_outage_years')
BATTERY_LIVES = (8, 10, 12, 15)
VISIT_COSTS = (100.0, 200.0, 300.0)
MARGIN = 1.15
# thermal-input variants: (air-temperature offset in K, factor on the heat dissipated in the enclosure)
THERMAL_VARIANTS = {
    'central': (0.0, 1.0),
    'air_minus_3k': (-3.0, 1.0),
    'half_dissipation': (0.0, 0.5),
    'air_minus_3k_half_dissipation': (-3.0, 0.5),
}


def boot(key, rec, site, n_boot=3000):
    sc = R.CENTRAL
    out = {}
    for cn in ('B', 'C', 'D'):
        d = site['classes'].get(cn)
        if not d:
            continue
        for ch in R.CHAINS:
            for b in BLOCKS:
                r = R.bootstrap_reliability(rec, ch, d['pv_wp'], d['battery_kwh'], sc, n_years=n_boot, block_days=b)
                out[f'class{cn}_{ch}_b{b}'] = {k: r[k] for k in BOOT_KEYS}
    return out


def lcoe(key, rec, site):
    sc = R.CENTRAL
    out = {}
    designs = {f'class{cn}': d for cn, d in site['classes'].items() if d}
    designs.update({f'tmy{t}': d for t, d in site['tmy_designs'].items() if d})
    demand = 128.2 * sc.load_w / 14.64
    for name, d in designs.items():
        ld, e_mean = delivered_energy_lcoe(rec, d['pv_wp'], d['battery_kwh'], sc, 0.05, CENTRAL_ENCLOSURE_GBP,
                                           d['binding_chain'])
        out[name] = {'pv_wp': d['pv_wp'], 'battery_kwh': d['battery_kwh'], 'lcoe_nominal_5pct': d['lcoe_5pct'],
                     'lcoe_delivered_5pct': ld, 'delivered_kwh_mean': e_mean,
                     'unserved_kwh_mean': demand - e_mean, 'chain': d['binding_chain']}
    return out


def diesel_visit_cost(rate=0.05, load_kwh=128.2):
    """Diesel benchmark NPC by visit cost (delivery and inspection scaled together)."""
    out = {}
    a = DieselArchitecture2()
    base = a.fuel_delivery_cost_per_visit_gbp + a.inspection_cost_per_visit_gbp
    for v in VISIT_COSTS:
        f = v / base
        row = {}
        for name, visits in (('standby_code_12', 12), ('wear_based_2', 2)):
            arch = replace(a, annual_site_visits=visits,
                           fuel_delivery_cost_per_visit_gbp=a.fuel_delivery_cost_per_visit_gbp * f,
                           inspection_cost_per_visit_gbp=a.inspection_cost_per_visit_gbp * f)
            cf = build_diesel_cashflows(arch, fuel_price_ppl=C.PARAMS['fuel_ppl'], annual_energy_delivered_kwh=load_kwh)
            row[name] = float(cf.total_npv(rate))
        out[str(v)] = row
    return out


def cash(key, rec, site):
    sc = R.CENTRAL
    enc = CENTRAL_ENCLOSURE_GBP
    out = {'classes': {}, 'tmy': {}}
    for t, d in site['tmy_designs'].items():
        if d:
            out['tmy'][t] = {'pv_wp': d['pv_wp'], 'battery_kwh': d['battery_kwh'],
                             'npc_5pct': C.solar_npc(d['pv_wp'], d['battery_kwh'], sc, 0.05, enc)[0],
                             'npc_shared': C.solar_npc(d['pv_wp'], d['battery_kwh'], sc, 0.05, enc, 'shared')[0]}
    for cn, d in site['classes'].items():
        if not d:
            continue
        wp, kwh = d['pv_wp'], d['battery_kwh']
        r = {'pv_wp': wp, 'battery_kwh': kwh, 'npc_5pct': C.solar_npc(wp, kwh, sc, 0.05, enc)[0]}
        r['npc_by_battery_life'] = {str(L): float(R.solar_cashflows(wp, kwh, sc, enclosure_gbp=enc, battery_life=L).total_npv(0.05))
                                    for L in BATTERY_LIVES}
        r['npc_by_visit_cost'] = {str(v): float(R.solar_cashflows(wp, kwh, sc, enclosure_gbp=enc, visit_cost=v).total_npv(0.05))
                                  for v in VISIT_COSTS}
        # capital costs of array and battery 30% lower or higher, at the same design
        cap = {}
        for lab, fp, fb in (('pv_-30', 0.7, 1.0), ('pv_+30', 1.3, 1.0), ('battery_-30', 1.0, 0.7), ('battery_+30', 1.0, 1.3),
                            ('both_-30', 0.7, 0.7), ('both_+30', 1.3, 1.3)):
            cap[lab] = float(R.solar_cashflows(wp, kwh, sc, enclosure_gbp=enc, pv_capex=4.50 * fp,
                                               battery_capex=sc.chem.capex_gbp_per_kwh * fb).total_npv(0.05))
        r['npc_by_capital'] = cap
        # array degradation of 0.3 or 1.0 %/yr instead of 0.5: the array that gives the same output in the governing year
        g = sc.governing_state()[2]
        r['npc_by_degradation'] = {str(d): C.solar_npc(wp * ((1 - sc.degradation_pct_yr / 100.0) / (1 - d / 100.0)) ** (g - 1), kwh, sc, 0.05, enc)[0]
                                   for d in (0.3, 1.0)}
        r['npc_with_margin'] = C.solar_npc(wp * MARGIN, kwh * MARGIN, sc, 0.05, enc)[0]
        r['npc_with_margin_shared'] = C.solar_npc(wp * MARGIN, kwh * MARGIN, sc, 0.05, enc, 'shared')[0]
        r['npc_shared'] = C.solar_npc(wp, kwh, sc, 0.05, enc, 'shared')[0]
        r['npc_dedicated_1'] = C.solar_npc(wp, kwh, sc, 0.05, enc, 'dedicated_1')[0]
        out['classes'][cn] = r
    out['diesel_by_visit_cost'] = diesel_visit_cost()
    return out


def thermal(key, rec, site):
    sc = R.CENTRAL
    g = site['grid']
    pv_grid = np.arange(g['pv'][0], g['pv'][1] + g['pv'][2] / 2, g['pv'][2])
    b_grid = np.round(np.arange(g['battery'][0], g['battery'][1] + g['battery'][2] / 2, g['battery'][2]), 4)
    out = {'grid': g}
    for name, (dt, fq) in THERMAL_VARIANTS.items():
        th = replace(sc.thermal, f_elec=sc.thermal.f_elec * fq)
        scv = replace(sc, thermal=th)
        # the PV series is left as computed (a colder module yields slightly more, so this is on the safe side)
        recv = rec if dt == 0.0 else replace(rec, t_air=np.ascontiguousarray(rec.t_air + dt), soil={})
        res = {'air_offset_k': dt, 'dissipation_factor': fq, 'dissipated_w': sc.load_w * th.f_elec}
        ge = None
        for cn in ('A', 'D'):
            tgt, allow = CLASSES[cn]
            d0 = site['classes'][cn]
            r = {}
            # the central design under this variant
            worst = None
            for ch in R.CHAINS:
                o = R.run(recv, ch, d0['pv_wp'], d0['battery_kwh'], scv)
                m = R.annual_metrics(recv, o, sc.load_w)
                s = {'years_over_target': int((m['lolp_pct'] > tgt + 1e-12).sum()), 'max_lolp_pct': float(m['lolp_pct'].max()),
                     'mean_lolp_pct': float(m['lolp_pct'].mean()), 'longest_h': int(m['longest_overall_h']),
                     't_batt_le0_h_per_yr': float((o[3] <= 0.0).sum() / rec.n_years), 't_batt_min_c': float(o[3].min())}
                if worst is None or s['mean_lolp_pct'] > worst['mean_lolp_pct']:
                    worst = s
            r['central_design'] = {'pv_wp': d0['pv_wp'], 'battery_kwh': d0['battery_kwh'], **worst,
                                   'class_met': bool(worst['years_over_target'] <= allow)}
            if name != 'central':
                if ge is None:
                    ge = R.grid_eval(recv, scv, pv_grid, b_grid)
                d, n_ext = R.select_extending(recv, scv, pv_grid, b_grid, tgt, allow, R.CHAINS, g=ge)
                if d is None:
                    r['resized'] = None
                else:
                    n5 = C.solar_npc(d[0], d[1], scv, 0.05, CENTRAL_ENCLOSURE_GBP)[0]
                    r['resized'] = {'pv_wp': d[0], 'battery_kwh': d[1], 'npc_5pct': n5,
                                    'npc_change_pct': (n5 / d0['npc_5pct'] - 1.0) * 100.0, 'grid_extensions': n_ext}
            res[cn] = r
        out[name] = res
    return out


ANCILLARY_NOMINAL_W = 3.0                   # ancillary allowance of Table S2, before the 20% margin
ANCILLARY_W = ANCILLARY_NOMINAL_W * 1.2     # its share of the 14.64 W design load


def graded_correction(t_air, index, bias_min_by_month, bias_max_by_month, day_start_hour=0):
    """Remove a bias of the daily minimum and of the daily maximum from an
    hourly temperature series: on each day the minimum is lowered by the
    bias of the minimum for its calendar month, the maximum by that of the
    maximum, and the hours between in proportion to their place in the
    day's range. Biases are series minus reference, in K, keyed by month.
    Days run from ``day_start_hour`` (UTC); the correction is made day by
    day and can leave a step at the day boundary."""
    import pandas as pd
    t = pd.Series(np.asarray(t_air, dtype=float), index=index)
    g = t.groupby((index - pd.Timedelta(hours=day_start_hour)).floor('D'))
    tmin, tmax = g.transform('min').values, g.transform('max').values
    rng = tmax - tmin
    w = np.where(rng > 1e-9, (tmax - t.values) / np.where(rng > 1e-9, rng, 1.0), 0.5)     # 1 at the daily minimum
    mo = index.month.values
    bmn = np.array([bias_min_by_month[str(m)] if str(m) in bias_min_by_month else bias_min_by_month[int(m)] for m in mo])
    bmx = np.array([bias_max_by_month[str(m)] if str(m) in bias_max_by_month else bias_max_by_month[int(m)] for m in mo])
    return np.ascontiguousarray(t.values - (bmx + (bmn - bmx) * w))


def station_corrected_air(rec, key, day_start_hour=0):
    """Hourly air temperature of a record with the bias against the station
    record removed (results/v2/temperature_check.json), by calendar month
    and graded over the day (``graded_correction``). Returns (series, the
    station comparison), or (None, None) where no monthly station series
    was compared."""
    tc = json.loads((R.RESULTS / 'temperature_check.json').read_text())['monthly_2005_2023'].get(key)
    if tc is None:
        return None, None
    return graded_correction(rec.t_air, rec.index, tc['tmin_bias_k_by_month'], tc['tmax_bias_k_by_month'], day_start_hour), tc


def frost_days_per_year(t_air, index):
    """Days of air frost a year: days (UTC) whose minimum is below 0 degC, as in ``temperature_check``."""
    import pandas as pd
    dmin = pd.Series(np.asarray(t_air, dtype=float), index=index).groupby(index.floor('D')).min()
    return float((dmin < 0.0).groupby(dmin.index.year).sum().mean())


UNIFORM_OFFSETS_K = (-1.5, -2.0, -2.5, -2.75, -3.0)


def thermal5c(key, rec, site):
    """Classes A and D under a 5 degC charge limit with the air temperature
    corrected for its bias against the station record. Two corrections:
    ``station`` (graded over the day, by calendar month; the central case)
    and ``uniform_3k`` (3 K off every hour: about the bias of the winter
    daily minimum applied to all hours, which is more than the bias of the
    daily mean in any month but less than that of the minimum in December).
    For each: the central designs re-evaluated, and the three enclosure
    options of the 5 degC analysis re-sized on the enclosure grid of the
    site, with the reliability of the re-sized designs. ``uniform_scan``
    shows how the class A central design responds to the size of a uniform
    offset and ``day_boundary_scan`` to the hour at which the days of the
    graded correction begin. Returns None for a site without a monthly
    station comparison."""
    sc = R.CENTRAL
    sc5 = replace(sc, chem=replace(sc.chem, t_block_c=5.0, t_full_c=10.0))
    g = site['grid']
    step = site.get('enclosure_grid_step', [50.0, 0.25])
    pv_e = np.arange(g['pv'][0], g['pv'][1] * 1.5 + 1, step[0])
    b_e = np.arange(g['battery'][0], g['battery'][1] * 1.6 + 0.01, step[1])
    t_st, tc = station_corrected_air(rec, key)
    if t_st is None:
        return None
    recs = {'station': replace(rec, t_air=t_st, soil={}),
            'uniform_3k': replace(rec, t_air=np.ascontiguousarray(rec.t_air - 3.0), soil={})}
    winter = np.isin(rec.index.month.values, (11, 12, 1, 2, 3))
    out = {'charge_block_c': 5.0, 'grid_step': [float(step[0]), float(step[1])],
           'station_correction': {'tmin_bias_k_by_month': tc['tmin_bias_k_by_month'], 'tmax_bias_k_by_month': tc['tmax_bias_k_by_month'],
                                  'mean_change_nov_mar_k': float((t_st - rec.t_air)[winter].mean()),
                                  'mean_change_all_k': float((t_st - rec.t_air).mean()),
                                  'hours_le0_per_yr': float((t_st <= 0.0).sum() / rec.n_years),
                                  'daily_mean_bias_k_by_month': {m: 0.5 * (tc['tmin_bias_k_by_month'][m] + tc['tmax_bias_k_by_month'][m])
                                                                 for m in tc['tmin_bias_k_by_month']},
                                  'air_frost_days_per_year': {'station_record': tc['air_frost_days_per_year']['station'],
                                                              'input': frost_days_per_year(rec.t_air, rec.index),
                                                              'graded': frost_days_per_year(t_st, rec.index),
                                                              'uniform_3k': frost_days_per_year(rec.t_air - 3.0, rec.index)}}}

    def status(r, wp, kwh, scv, tgt, allow):
        worst = None
        for ch in R.CHAINS:
            o = R.run(r, ch, wp, kwh, scv)
            m = R.annual_metrics(r, o, sc.load_w)
            s = {'years_over_target': int((m['lolp_pct'] > tgt + 1e-12).sum()), 'years_over_1pct': int((m['lolp_pct'] > 1.0 + 1e-12).sum()),
                 'max_lolp_pct': float(m['lolp_pct'].max()),
                 'mean_lolp_pct': float(m['lolp_pct'].mean()), 'longest_h': int(m['longest_overall_h']),
                 't_batt_le5_h_per_yr': float((o[3] <= 5.0).sum() / rec.n_years), 't_batt_min_c': float(o[3].min()),
                 'chain': ch}
            if worst is None or (s['years_over_target'], s['max_lolp_pct']) > (worst['years_over_target'], worst['max_lolp_pct']):
                worst = s
        return {'pv_wp': wp, 'battery_kwh': kwh, **worst, 'class_met': bool(worst['years_over_target'] <= allow)}

    opts = {'insulated_cabinet': (R.Thermal(), 250.0),
            'insulated_self_heating': (R.Thermal(heater_w=20.0, heater_on_c=8.0, heater_off_c=11.0), 350.0),
            'buried': (R.Thermal(mode='buried'), 650.0)}
    out['record_temperature'] = {'central_design': {cn: status(rec, site['classes'][cn]['pv_wp'], site['classes'][cn]['battery_kwh'], sc5, *CLASSES[cn])
                                                   for cn in ('A', 'D')}}
    for name, recv in recs.items():
        res = {'central_design': {}, 'central_design_0c_limit': {}, 'enclosures': {}}
        for cn in ('A', 'D'):
            d0 = site['classes'][cn]
            res['central_design'][cn] = status(recv, d0['pv_wp'], d0['battery_kwh'], sc5, *CLASSES[cn])
            res['central_design_0c_limit'][cn] = status(recv, d0['pv_wp'], d0['battery_kwh'], sc, *CLASSES[cn])
        for en, (th, capex) in opts.items():
            sce = replace(sc5, thermal=th)
            ge = R.grid_eval(recv, sce, pv_e, b_e)
            r = {'enclosure_capex_gbp': capex}
            for cn in ('A', 'D'):
                tgt, allow = CLASSES[cn]
                d, n_ext = R.select_extending(recv, sce, pv_e, b_e, tgt, allow, R.CHAINS, g=ge)
                if d is None:
                    r[cn] = None
                    continue
                n5 = C.solar_npc(d[0], d[1], sce, 0.05, capex)[0]
                ref = site['classes'][cn]['npc_5pct']
                st = status(recv, d[0], d[1], sce, tgt, allow)
                r[cn] = {'pv_wp': d[0], 'battery_kwh': d[1], 'npc_5pct': n5, 'reference_npc_5pct': ref,
                         'npc_change_pct': (n5 / ref - 1.0) * 100.0, 'grid_extensions': n_ext,
                         'years_over_1pct': st['years_over_1pct'], 'max_lolp_pct': st['max_lolp_pct'], 'longest_h': st['longest_h'],
                         't_batt_le5_h_per_yr': st['t_batt_le5_h_per_yr']}
            res['enclosures'][en] = r
        out[name] = res
    a0 = site['classes']['A']
    out['day_boundary_scan_class_A'] = []
    for h0 in (0, 6, 12, 18):
        t_h, _ = station_corrected_air(rec, key, day_start_hour=h0)
        st = status(replace(rec, t_air=t_h, soil={}), a0['pv_wp'], a0['battery_kwh'], sc5, *CLASSES['A'])
        out['day_boundary_scan_class_A'].append({'day_start_hour_utc': h0, **{k: st[k] for k in ('years_over_target', 'max_lolp_pct', 'longest_h')}})
    out['uniform_scan_class_A'] = []
    for dt in UNIFORM_OFFSETS_K:
        st = status(replace(rec, t_air=np.ascontiguousarray(rec.t_air + dt), soil={}), a0['pv_wp'], a0['battery_kwh'], sc5, *CLASSES['A'])
        out['uniform_scan_class_A'].append({'air_offset_k': dt, **{k: st[k] for k in ('years_over_target', 'max_lolp_pct', 'longest_h', 't_batt_le5_h_per_yr')}})
    return out


def noheater(key, rec, site):
    """Classes A and D without the ancillary allowance (relays, indicators,
    small heater): 11.04 W, of which 7.2 W (logger and router, before the
    margin) is dissipated in the enclosure."""
    sc = R.CENTRAL
    lw = sc.load_w - ANCILLARY_W
    diss = sc.load_w * sc.thermal.f_elec - ANCILLARY_NOMINAL_W
    out = {'load_w': lw, 'dissipated_w': diss}
    for en, (th, capex) in (('insulated_cabinet', (R.Thermal(), 250.0)), ('buried', (R.Thermal(mode='buried'), 650.0))):
        scv = replace(sc, load_w=lw, thermal=replace(th, f_elec=diss / lw))
        pv_g, b_g = R.auto_grid(rec, scv, max_designs=2600)
        ge = R.grid_eval(rec, scv, pv_g, b_g)
        res = {'grid_step': [float(pv_g[1] - pv_g[0]), float(b_g[1] - b_g[0])], 'enclosure_capex_gbp': capex}
        for cn in ('A', 'D'):
            tgt, allow = CLASSES[cn]
            d, n_ext = R.select_extending(rec, scv, pv_g, b_g, tgt, allow, R.CHAINS, g=ge)
            if d is None:
                res[cn] = None
                continue
            n5 = C.solar_npc(d[0], d[1], scv, 0.05, capex)[0]
            ref = site['classes'][cn]['npc_5pct'] if en == 'insulated_cabinet' else site['enclosures']['buried'][cn]['npc_5pct']
            le0 = max(float((R.run(rec, ch, d[0], d[1], scv)[3] <= 0.0).sum() / rec.n_years) for ch in R.CHAINS)
            res[cn] = {'pv_wp': d[0], 'battery_kwh': d[1], 'npc_5pct': n5, 'reference_npc_5pct': ref,
                       'npc_change_pct': (n5 / ref - 1.0) * 100.0, 't_batt_le0_h_per_yr': le0, 'grid_extensions': n_ext}
        out[en] = res
    return out


def grids(key, rec, site):
    """Grid of the PV with lead-acid search of ``revision_econ`` (not stored
    there), and whether the stored designs lie inside it."""
    sca = replace(R.CENTRAL, chem=C.AGM)
    pv_g, b_g = R.auto_grid(rec, sca, max_designs=2600)
    econ = json.loads((R.RESULTS / 'sarah3' / f'econ_{key}.json').read_text())
    out = {'pv_agm': {'pv_wp': [float(pv_g[0]), float(pv_g[-1]), float(pv_g[1] - pv_g[0])],
                      'battery_kwh': [float(b_g[0]), float(b_g[-1]), float(round(b_g[1] - b_g[0], 4))],
                      'n_designs': int(len(pv_g) * len(b_g))}}
    for cn in ('A', 'D'):
        d = econ['pv_agm'][cn]
        if d:
            on = bool(np.isclose(pv_g, d['pv_wp']).any() and np.isclose(b_g, d['battery_kwh']).any())
            out['pv_agm'][cn] = {'pv_wp': d['pv_wp'], 'battery_kwh': d['battery_kwh'], 'on_grid': on,
                                 'interior': bool(d['pv_wp'] < pv_g[-1] - 1e-9 and d['battery_kwh'] < b_g[-1] - 1e-9)}
    return out


def factorial(key, rec, site):
    a = site['classes']['A']
    return _factorial(rec, a['pv_wp'], a['battery_kwh'], R.CENTRAL)


WHAT = {'boot': boot, 'lcoe': lcoe, 'cash': cash, 'thermal': thermal, 'thermal5c': thermal5c, 'noheater': noheater,
        'factorial': factorial, 'grids': grids}


def main(dataset, what, keys=None):
    outdir = R.RESULTS / dataset
    recs = R.load_records(dataset, keys=keys)
    for key, rec in recs.items():
        t0 = time.time()
        site = json.loads((outdir / f'site_{key}.json').read_text())
        res = WHAT[what](key, rec, site)
        if res is None:
            print(f'[{key}] {what} skipped', flush=True)
            continue
        if what == 'factorial':
            f = outdir / f'econ_{key}.json'
            E = json.loads(f.read_text())
            E['factorial_class_A'] = res
            f.write_text(json.dumps(E, indent=1, default=_json))
        else:
            (outdir / f'robust_{what}_{key}.json').write_text(json.dumps(res, indent=1, default=_json))
        print(f'[{key}] {what} {time.time()-t0:.0f}s', flush=True)
    print('done', flush=True)


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2], sys.argv[3].split(',') if len(sys.argv) > 3 else None)
