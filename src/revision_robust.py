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
  noheater classes A and D without the 3 W ancillary allowance of the
           design load (Table S2 of the supplement), in the insulated
           cabinet and buried;
  factorial the factorial experiment on the class A design (replaces the
           ``factorial_class_A`` entry of econ_<key>.json).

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


ANCILLARY_W = 3.0 * 1.2      # ancillary allowance of the design load with its 20% margin


def noheater(key, rec, site):
    """Classes A and D without the ancillary allowance (relays, indicators,
    small heater): 11.04 W, of which 6.6 W is dissipated in the enclosure."""
    sc = R.CENTRAL
    lw = sc.load_w - ANCILLARY_W
    diss = sc.load_w * sc.thermal.f_elec - ANCILLARY_W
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


def factorial(key, rec, site):
    a = site['classes']['A']
    return _factorial(rec, a['pv_wp'], a['battery_kwh'], R.CENTRAL)


WHAT = {'boot': boot, 'lcoe': lcoe, 'cash': cash, 'thermal': thermal, 'noheater': noheater, 'factorial': factorial}


def main(dataset, what, keys=None):
    outdir = R.RESULTS / dataset
    recs = R.load_records(dataset, keys=keys)
    for key, rec in recs.items():
        t0 = time.time()
        site = json.loads((outdir / f'site_{key}.json').read_text())
        res = WHAT[what](key, rec, site)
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
