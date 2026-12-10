"""Revision (v2.0) economics, comparators, load classes and sensitivity.

    python -m src.revision_econ sarah3 [site,site,...]   -> results/v2/sarah3/econ_<key>.json
Requires results/v2/sarah3/site_<key>.json (python -m src.revision_run).
"""
from __future__ import annotations
import itertools
import json
import sys
import time
from dataclasses import replace

import numpy as np

from . import revision as R
from . import comparators as C
from .revision_run import _json, CLASSES, CENTRAL_ENCLOSURE_GBP, ENCLOSURES, design_report

LOADS_W = {'2 W': 2.0, '5 W': 5.0, '15 W (study)': 14.64, '30 W': 30.0}
INPUT_MARGINS = (1.25, 1.35, 1.45)


def annualised(npc, rate, n=25):
    return npc * rate / (1.0 - (1.0 + rate) ** -n)


def delivered_energy_lcoe(rec, wp, kwh, sc, rate, enclosure_gbp, chain):
    """LCOE on energy delivered: every project year is run through the
    record with that year's PV factor and battery state of health, and the
    mean unserved energy is subtracted from the demand."""
    L = sc.chem.life_years
    demand = 128.2 * sc.load_w / 14.64
    e = np.zeros(sc.project_years + 1)
    for t in range(1, sc.project_years + 1):
        pvf = (1.0 - sc.degradation_pct_yr / 100.0) ** (t - 1)
        age = ((t - 1) % L) + 1
        soh = 1.0 - (1.0 - sc.chem.eol_soh) * age / L
        o = R.run(rec, chain, wp, kwh, sc, pv_factor=pvf, soh=soh)
        e[t] = demand - float(R.annual_metrics(rec, o, sc.load_w)['eens_kwh'].mean())
    cf = R.solar_cashflows(wp, kwh, sc, enclosure_gbp=enclosure_gbp)
    df = 1.0 / (1.0 + rate) ** np.arange(len(e))
    return float(cf.total_npv(rate) / np.sum(e * df)), float(e[1:].mean())


def cashflow_table(wp, kwh, sc, enclosure_gbp):
    cf = R.solar_cashflows(wp, kwh, sc, enclosure_gbp=enclosure_gbp)
    rows = []
    for t in range(cf.project_years + 1):
        row = {'year': t}
        for f in cf.flows:
            row[f.label] = float(f.annual_amounts_gbp[t])
        row['total'] = float(sum(f.annual_amounts_gbp[t] for f in cf.flows))
        row['discount_factor_5pct'] = float(1.0 / 1.05 ** t)
        row['energy_kwh'] = float(cf.annual_energy_kwh[t])
        rows.append(row)
    return rows


def factorial(rec, wp, kwh, sc):
    """Reliability of a fixed design across a full factorial of ageing,
    resource and winter-temperature factors (both chains)."""
    levels = {
        'degradation_pct_yr': (0.3, 0.5, 1.0),
        'battery_life_yr': (10, 12, 15),   # governing years 20, 24 and 15 (lives of 8 and 12 years share year 24)
        'eol_soh': (0.7, 0.8),
        'irradiance_scale': (0.9, 1.0, 1.1),
        'winter_offset_k': (-2.0, 0.0),
    }
    rows = []
    winter = np.isin(rec.index.month.values, (11, 12, 1, 2, 3))
    for d, L, soh, s, dT in itertools.product(*levels.values()):
        scx = replace(sc, chem=replace(sc.chem, life_years=L, eol_soh=soh), degradation_pct_yr=d)
        t_air = rec.t_air + np.where(winter, dT, 0.0)
        res = {}
        for ch in R.CHAINS:
            o = R.run(rec, ch, wp, kwh, scx, pv_scale=s, t_env=t_air)
            res[ch] = R.summarise(R.annual_metrics(rec, o, sc.load_w))
        rows.append({'degradation_pct_yr': d, 'battery_life_yr': L, 'eol_soh': soh,
                     'irradiance_scale': s, 'winter_offset_k': dT,
                     'mean_lolp_pct': max(res[c]['mean_lolp_pct'] for c in R.CHAINS),
                     'max_lolp_pct': max(res[c]['max_lolp_pct'] for c in R.CHAINS),
                     'years_ok': min(res[c]['years_ok'] for c in R.CHAINS),
                     'longest_h': max(res[c]['longest_h'] for c in R.CHAINS)})
    import pandas as pd
    df = pd.DataFrame(rows)
    y = 'mean_lolp_pct'
    grand = df[y].mean()
    main = {f: {str(l): float(df[df[f] == l][y].mean() - grand) for l in lv} for f, lv in levels.items()}
    inter = {}
    for a, b in itertools.combinations(levels, 2):
        g = df.groupby([a, b])[y].mean()
        ia = df.groupby(a)[y].mean(); ib = df.groupby(b)[y].mean()
        res = [float(g[(la, lb)] - ia[la] - ib[lb] + grand) for la in levels[a] for lb in levels[b]]
        inter[f'{a} x {b}'] = float(np.max(np.abs(res)))
    ss_tot = float(((df[y] - grand) ** 2).sum())
    ss_main = {f: float(sum((df[df[f] == l][y].mean() - grand) ** 2 * (df[f] == l).sum() for l in lv)) for f, lv in levels.items()}
    return {'levels': levels, 'n_runs': len(rows), 'grand_mean_lolp_pct': float(grand),
            'range_mean_lolp_pct': [float(df[y].min()), float(df[y].max())],
            'share_of_runs_meeting_class_A': float((df['years_ok'] >= rec.n_years - 1).mean()),
            'share_meeting_class_A_by_irradiance_scale': {str(s): float((df[df['irradiance_scale'] == s]['years_ok'] >= rec.n_years - 1).mean())
                                                          for s in levels['irradiance_scale']},
            'governing_year_by_battery_life': {str(L): replace(sc, chem=replace(sc.chem, life_years=L)).governing_state()[2]
                                               for L in levels['battery_life_yr']},
            'main_effects_pp': main, 'max_abs_interaction_pp': inter,
            'variance_share_main_effects': {f: v / ss_tot for f, v in ss_main.items()},
            'variance_share_interactions': float(1.0 - sum(ss_main.values()) / ss_tot)}


def site_econ(key, rec, site):
    t0 = time.time()
    sc = R.CENTRAL
    E = {'site': rec.name}
    cls = site['classes']
    enc = CENTRAL_ENCLOSURE_GBP
    # ---- PV-LFP by class: cost metrics, attendance regimes, input margins
    pv = {}
    for cn, d in cls.items():
        if not d:
            continue
        wp, kwh = d['pv_wp'], d['battery_kwh']
        r = {'pv_wp': wp, 'battery_kwh': kwh}
        for rate in (0.035, 0.05, 0.08):
            n, l = C.solar_npc(wp, kwh, sc, rate, enc)
            rr = {'npc': n, 'lcoe': l, 'annualised': annualised(n, rate)}
            for reg in ('dedicated_1', 'shared'):
                rr[f'npc_{reg}'] = C.solar_npc(wp, kwh, sc, rate, enc, reg)[0]
            r[str(rate)] = rr
        if cn in ('A', 'D'):
            ld, e_mean = delivered_energy_lcoe(rec, wp, kwh, sc, 0.05, enc, d['binding_chain'])
            r['lcoe_delivered_5pct'] = ld
            r['delivered_kwh_mean'] = e_mean
        r['visit_cost_sensitivity_npc_5pct'] = {str(v): float(R.solar_cashflows(wp, kwh, sc, enclosure_gbp=enc, visit_cost=v).total_npv(0.05)) for v in (100.0, 200.0, 300.0)}
        r['input_margin_npc_5pct'] = {str(m): C.solar_npc(wp * m, kwh * m, sc, 0.05, enc)[0] for m in INPUT_MARGINS}
        cf = R.solar_cashflows(wp, kwh, sc, enclosure_gbp=enc)
        r['cost_breakdown_npv_5pct'] = {f.label: float(f.npv(0.05)) if hasattr(f, 'npv') else float(np.sum(f.annual_amounts_gbp / 1.05 ** np.arange(len(f.annual_amounts_gbp)))) for f in cf.flows}
        pv[cn] = r
    E['pv_lfp'] = pv
    print(f'  [{key}] pv-lfp {time.time()-t0:.0f}s', flush=True)
    # ---- PV + AGM lead-acid (same enclosure, same classes)
    sca = replace(sc, chem=C.AGM)
    pv_g, b_g = R.auto_grid(rec, sca, max_designs=2600)
    ga = R.grid_eval(rec, sca, pv_g, b_g)
    agm = {}
    for cn in ('A', 'D'):
        tgt, allow = CLASSES[cn]
        i, d = R.select_design(ga, tgt, allow, R.CHAINS)
        if d is None:
            agm[cn] = None
            continue
        rep = design_report(rec, d[0], d[1], sca, enclosure=enc, detail=False)
        scl = replace(sca, chem=replace(C.AGM, capex_gbp_per_kwh=C.PARAMS['agm_capex_low_gbp_per_kwh']))
        rep['npc_5pct_low_price'] = C.solar_npc(d[0], d[1], scl, 0.05, enc)[0]
        for life in (5, 10):
            cf = R.solar_cashflows(d[0], d[1], sca, enclosure_gbp=enc, battery_life=life)
            rep[f'npc_5pct_life_{life}'] = float(cf.total_npv(0.05))
        rep['npc_5pct_shared'] = C.solar_npc(d[0], d[1], sca, 0.05, enc, 'shared')[0]
        # the last battery is mid-life at the end of the project: check the final year as well
        pvf25 = (1 - sca.degradation_pct_yr / 100.0) ** (sca.project_years - 1)
        age = sca.project_years - (sca.project_years // C.AGM.life_years) * C.AGM.life_years
        soh25 = 1.0 - (1.0 - C.AGM.eol_soh) * (age or C.AGM.life_years) / C.AGM.life_years
        ok25 = []
        for ch in R.CHAINS:
            o = R.run(rec, ch, d[0], d[1], sca, pv_factor=pvf25, soh=soh25)
            ok25.append(float(R.annual_metrics(rec, o, sca.load_w)['lolp_pct'].max()))
        rep['max_lolp_final_year_pct'] = max(ok25)
        agm[cn] = rep
    E['pv_agm'] = agm
    print(f'  [{key}] agm {time.time()-t0:.0f}s', flush=True)
    # ---- hybrids (no unmet hour in the record by construction of the search)
    for kind in ('dmfc', 'genset'):
        b = C.best_hybrid(rec, kind, sc, 0.05)
        if b:
            duty = {k: b[k] for k in ('chain', 'hours', 'energy_kwh', 'starts', 'max_hours_in_a_year', 'lolh_max', 'longest_h', 'blocked_h_per_yr')}
            b['npc_8pct'] = C.hybrid_cost(b['pv_wp'], b['battery_kwh'], kind, duty, sc, 0.08)['npc']
            b['npc_shared'] = C.hybrid_cost(b['pv_wp'], b['battery_kwh'], kind, duty, sc, 0.05, visits=0)['npc'] + \
                C.PARAMS['shared_station_visits_per_yr'] * (C.PARAMS['shared_marginal_diesel_gbp'] if kind == 'genset' else C.PARAMS['shared_marginal_solar_gbp']) * sum(1 / 1.05 ** t for t in range(1, 26))
            if kind == 'dmfc':
                b['npc_capex_range'] = [C.hybrid_cost(b['pv_wp'], b['battery_kwh'], kind, duty, sc, 0.05, capex_override=c)['npc']
                                        for c in C.PARAMS['dmfc_capex_range_gbp']]
            # robustness to an optimistic irradiance input: PV output scaled by 1/1.35
            d2 = C.backup_duty(rec, b['pv_wp'], b['battery_kwh'], kind, sc, pv_scale=1 / 1.35)
            c2 = C.hybrid_cost(b['pv_wp'], b['battery_kwh'], kind, d2, sc, 0.05)
            b['with_pv_scaled_1_over_1p35'] = {k: c2[k] for k in ('npc', 'hours', 'fuel_l_per_yr', 'lolh_max', 'backup_life_yr')}
        E[f'pv_lfp_{kind}'] = b
        print(f'  [{key}] hybrid {kind} {time.time()-t0:.0f}s', flush=True)
    # ---- load classes (classes A and D)
    loads = {}
    for name, lw in LOADS_W.items():
        sl = replace(sc, load_w=lw)
        if abs(lw - 14.64) < 1e-9:
            res = {cn: {'pv_wp': cls[cn]['pv_wp'], 'battery_kwh': cls[cn]['battery_kwh']} for cn in ('A', 'D') if cls.get(cn)}
        else:
            pv_l, b_l = R.auto_grid(rec, sl, max_designs=1500)
            g = R.grid_eval(rec, sl, pv_l, b_l)
            res = {}
            for cn in ('A', 'D'):
                tgt, allow = CLASSES[cn]
                i, d = R.select_design(g, tgt, allow, R.CHAINS)
                res[cn] = None if d is None else {'pv_wp': d[0], 'battery_kwh': d[1]}
        for cn, r in res.items():
            if r:
                r['pv_wp_per_w'] = r['pv_wp'] / lw
                r['battery_wh_per_w'] = r['battery_kwh'] * 1000.0 / lw
                r['npc_5pct'], r['lcoe_5pct'] = C.solar_npc(r['pv_wp'], r['battery_kwh'], sl, 0.05, enc)
                o = R.run(rec, 'pvgis', r['pv_wp'], r['battery_kwh'], sl)
                r['t_batt_le0_h_per_yr'] = float((o[3] <= 0).sum() / rec.n_years)
        loads[name] = {'load_w': lw, **res}
    E['load_classes'] = loads
    print(f'  [{key}] loads {time.time()-t0:.0f}s', flush=True)
    # ---- factorial sensitivity of the class A design
    if cls.get('A'):
        E['factorial_class_A'] = factorial(rec, cls['A']['pv_wp'], cls['A']['battery_kwh'], sc)
    # ---- enclosure options under a +5 degC charge limit (classes A and D)
    sc5 = replace(sc, chem=replace(sc.chem, t_block_c=5.0, t_full_c=10.0))
    g = site['grid']
    step = site.get('enclosure_grid_step', [50.0, 0.25])
    pv_e = np.arange(g['pv'][0], g['pv'][1] * 1.5 + 1, step[0])
    b_e = np.arange(g['battery'][0], g['battery'][1] * 1.6 + 0.01, step[1])
    e5 = {}
    opts = {'insulated_cabinet': (R.Thermal(), 250.0),
            'insulated_self_heating': (R.Thermal(heater_w=20.0, heater_on_c=8.0, heater_off_c=11.0), 350.0),
            'buried': (R.Thermal(mode='buried'), 650.0)}
    for en, (th, capex) in opts.items():
        sce = replace(sc5, thermal=th)
        ge = R.grid_eval(rec, sce, pv_e, b_e)
        res = {'enclosure_capex_gbp': capex}
        for cn in ('A', 'D'):
            tgt, allow = CLASSES[cn]
            de, _ = R.select_extending(rec, sce, pv_e, b_e, tgt, allow, R.CHAINS, g=ge)
            res[cn] = None if de is None else design_report(rec, de[0], de[1], sce, enclosure=capex, detail=False)
        e5[en] = res
    E['enclosures_charge_limit_5c'] = e5
    print(f'  [{key}] done {time.time()-t0:.0f}s', flush=True)
    return E


def main(dataset, keys=None):
    outdir = R.RESULTS / dataset
    recs = R.load_records(dataset, keys=keys)
    for key, rec in recs.items():
        print(f'== {rec.name}', flush=True)
        site = json.loads((outdir / f'site_{key}.json').read_text())
        E = site_econ(key, rec, site)
        if key == 'liverpool':
            a = site['classes']['A']
            E['cashflow_class_A'] = cashflow_table(a['pv_wp'], a['battery_kwh'], R.CENTRAL, CENTRAL_ENCLOSURE_GBP)
        (outdir / f'econ_{key}.json').write_text(json.dumps(E, indent=1, default=_json))
    common = {'params': C.PARAMS, 'diesel_A2': {str(r): C.diesel_regimes(r) for r in (0.035, 0.05, 0.08)}}
    a2 = C.DieselArchitecture2()
    common['diesel_A2_fuel_l_per_yr'] = 84.0
    (outdir / 'econ_common.json').write_text(json.dumps(common, indent=1, default=_json))
    print('done', flush=True)


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2].split(',') if len(sys.argv) > 2 else None)
