"""Revision (v2.0) economics, comparators and reliability sensitivity.

    python -m src.revision_econ [sarah2|sarah3]   -> results/v2/<dataset>/econ.json
Requires results/v2/<dataset>/revision.json (python -m src.revision_run).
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
from .revision_run import _json, ENCLOSURES

LA_BATTERY_GRID = np.round(np.arange(1.0, 12.01, 0.25), 3)


def delivered_energy_lcoe(rec, wp, kwh, sc, rate, enclosure_gbp=0.0, chain='pvgis'):
    """LCOE on energy actually delivered: for each project year t the PV
    factor (1-d)^(t-1) and the battery SoH of that year are run through the
    record and the mean EENS is subtracted from the demand."""
    L = sc.chem.life_years
    demand = 128.2 * sc.load_w / 14.64
    e = np.zeros(sc.project_years + 1)
    for t in range(1, sc.project_years + 1):
        pvf = (1.0 - sc.degradation_pct_yr / 100.0) ** (t - 1)
        age = ((t - 1) % L) + 1
        soh = 1.0 - (1.0 - sc.chem.eol_soh) * age / L
        o = R.run(rec, chain, wp, kwh, sc, pv_factor=pvf, soh=soh)
        m = R.annual_metrics(rec, o, sc.load_w)
        e[t] = demand - float(m['eens_kwh'].mean())
    cf = R.solar_cashflows(wp, kwh, sc, enclosure_gbp=enclosure_gbp)
    years = np.arange(len(e))
    df = 1.0 / (1.0 + rate) ** years
    return float(cf.total_npv(rate) / np.sum(e * df)), float(e[1:].mean()), float(e[1:].min())


def annualised(npv, rate, n=25):
    return npv * rate / (1.0 - (1.0 + rate) ** -n)


def cashflow_table(wp, kwh, sc, enclosure_gbp=250.0):
    cf = R.solar_cashflows(wp, kwh, sc, enclosure_gbp=enclosure_gbp)
    rows = []
    for t in range(cf.project_years + 1):
        rows.append({'year': t, **{f.label: float(f.annual_amounts_gbp[t]) for f in cf.flows},
                     'energy_kwh': float(cf.annual_energy_kwh[t])})
    return rows


def factorial(rec, wp, kwh, sc):
    """Reliability of a fixed design across a full factorial of ageing,
    resource and temperature factors (both chains, governing year)."""
    levels = {
        'degradation_pct_yr': (0.3, 0.5, 1.0),
        'battery_life_yr': (8, 12, 15),
        'eol_soh': (0.7, 0.8),
        'irradiance_scale': (0.95, 1.0, 1.05),
        'winter_offset_k': (-2.0, 0.0),
    }
    rows = []
    t_air0 = rec.t_air.copy()
    month = rec.index.month.values
    winter = np.isin(month, (11, 12, 1, 2, 3))
    for d, L, soh, s, dT in itertools.product(*levels.values()):
        chem = replace(sc.chem, life_years=L, eol_soh=soh)
        scx = replace(sc, chem=chem, degradation_pct_yr=d)
        t_air = t_air0 + np.where(winter, dT, 0.0)
        res = {}
        for ch in R.CHAINS:
            o = R.run(rec, ch, wp, kwh, scx, pv_scale=s, t_env=t_air if scx.thermal.mode != 'buried' else None)
            m = R.annual_metrics(rec, o, sc.load_w)
            res[ch] = R.summarise(m)
        rows.append({'degradation_pct_yr': d, 'battery_life_yr': L, 'eol_soh': soh,
                     'irradiance_scale': s, 'winter_offset_k': dT,
                     'governing_year': scx.governing_state()[2],
                     **{f'{ch}_{k}': res[ch][k] for ch in R.CHAINS
                        for k in ('years_ok', 'mean_lolp_pct', 'max_lolp_pct', 'longest_h', 'mean_eens_kwh')}})
    # main effects and two-way interactions on mean LOLP (PVGIS chain)
    import pandas as pd
    df = pd.DataFrame(rows)
    y = 'pvgis_mean_lolp_pct'
    grand = df[y].mean()
    main = {f: {str(l): float(df[df[f] == l][y].mean() - grand) for l in lv} for f, lv in levels.items()}
    inter = {}
    for a, b in itertools.combinations(levels, 2):
        g = df.groupby([a, b])[y].mean()
        ia = df.groupby(a)[y].mean(); ib = df.groupby(b)[y].mean()
        res = [float(g[(la, lb)] - ia[la] - ib[lb] + grand) for la in levels[a] for lb in levels[b]]
        inter[f'{a} x {b}'] = float(np.max(np.abs(res)))
    return {'levels': levels, 'runs': rows, 'main_effects_mean_lolp_pp': main,
            'max_abs_interaction_pp': inter}


def main(dataset='sarah2'):
    t0 = time.time()
    outdir = R.RESULTS / dataset
    rev = json.loads((outdir / 'revision.json').read_text())
    recs = R.load_records(dataset)
    sc = R.CENTRAL
    encl_capex = ENCLOSURES['insulated'][1]
    out = {'dataset': dataset, 'params': C.PARAMS, 'diesel': {}, 'sites': {}}
    for rate in (0.05, 0.08):
        out['diesel'][str(rate)] = C.diesel_regimes(rate)
    for key, rec in recs.items():
        print(f'== {rec.name}', flush=True)
        S = {}
        site = rev['sites'][rec.name]
        T = site['tiers']
        for tn in ('T1_archival', 'T4_no_outage'):
            d = T[tn]
            if not d:
                continue
            wp, kwh = d['pv_wp'], d['battery_kwh']
            rec_out = {'pv_wp': wp, 'battery_kwh': kwh}
            for rate in (0.05, 0.08):
                cf = R.solar_cashflows(wp, kwh, sc, enclosure_gbp=encl_capex)
                npv = float(cf.total_npv(rate))
                lc_del, e_mean, e_min = delivered_energy_lcoe(rec, wp, kwh, sc, rate, encl_capex)
                sh_npv, sh_lcoe = C.solar_shared_npv(wp, kwh, sc, rate, encl_capex)
                rec_out[str(rate)] = {'npv': npv, 'lcoe': float(cf.lcoe_gbp_per_kwh(rate)),
                                      'annualised': annualised(npv, rate),
                                      'lcoe_delivered': lc_del, 'delivered_kwh_mean': e_mean,
                                      'delivered_kwh_min': e_min,
                                      'shared_npv': sh_npv, 'shared_lcoe': sh_lcoe}
            S[f'pv_lfp_{tn}'] = rec_out
        # lead-acid comparator (same enclosure, same criteria)
        scl = replace(sc, chem=R.LEAD_ACID)
        gl = R.grid_eval(rec, scl, R.PV_GRID, LA_BATTERY_GRID)
        for tn, (tgt, allow) in (('T1_archival', (1.0, 1)), ('T4_no_outage', (0.0, 0))):
            i, d = R.select_design(gl, tgt, allow, R.CHAINS)
            if d is None:
                S[f'pv_leadacid_{tn}'] = None; continue
            cf = R.solar_cashflows(d[0], d[1], scl, enclosure_gbp=encl_capex)
            S[f'pv_leadacid_{tn}'] = {'pv_wp': d[0], 'battery_kwh': d[1],
                                      '0.05': {'npv': float(cf.total_npv(0.05)), 'lcoe': float(cf.lcoe_gbp_per_kwh(0.05))},
                                      '0.08': {'npv': float(cf.total_npv(0.08)), 'lcoe': float(cf.lcoe_gbp_per_kwh(0.08))}}
        print(f'   lead-acid done {time.time()-t0:.0f}s', flush=True)
        # hybrids (zero outage by construction of the search)
        for kind in ('genset', 'dmfc'):
            b5 = C.best_hybrid(rec, kind, sc, 0.05)
            if b5:
                n8, l8, _ = C.hybrid_npv(rec, b5['pv_wp'], b5['battery_kwh'], kind, sc, 0.08)
                b5['0.08'] = {'npv': n8, 'lcoe': l8}
            S[f'pv_lfp_{kind}'] = b5
        print(f'   hybrids done {time.time()-t0:.0f}s', flush=True)
        # load reduction
        for name, lw in (('no_heater_allowance', 10.2 * 1.2), ('duty_cycled_modem', (1.2 + 2.0 + 1.5 + 1.0) * 1.2)):
            sl = replace(sc, load_w=lw)
            g = R.grid_eval(rec, sl)
            res = {'load_w': lw}
            for tn, (tgt, allow) in (('T1_archival', (1.0, 1)), ('T4_no_outage', (0.0, 0))):
                i, d = R.select_design(g, tgt, allow, R.CHAINS)
                if d is None:
                    res[tn] = None; continue
                cf = R.solar_cashflows(d[0], d[1], sl, enclosure_gbp=encl_capex)
                res[tn] = {'pv_wp': d[0], 'battery_kwh': d[1], 'npv_5pct': float(cf.total_npv(0.05))}
            S[f'load_{name}'] = res
        print(f'   load variants done {time.time()-t0:.0f}s', flush=True)
        # factorial sensitivity on the T1 design
        if T['T1_archival']:
            S['factorial'] = factorial(rec, T['T1_archival']['pv_wp'], T['T1_archival']['battery_kwh'], sc)
        print(f'   factorial done {time.time()-t0:.0f}s', flush=True)
        out['sites'][rec.name] = S
        (outdir / 'econ.json').write_text(json.dumps(out, indent=1, default=_json))
    # year-by-year cash flow, Liverpool T1
    t1 = rev['sites'].get('Liverpool', {}).get('tiers', {}).get('T1_archival')
    if t1:
        out['cashflow_liverpool_T1'] = cashflow_table(t1['pv_wp'], t1['battery_kwh'], sc, encl_capex)
    (outdir / 'econ.json').write_text(json.dumps(out, indent=1, default=_json))
    print(f'done {time.time()-t0:.0f}s')


if __name__ == '__main__':
    main(sys.argv[1] if len(sys.argv) > 1 else 'sarah2')
