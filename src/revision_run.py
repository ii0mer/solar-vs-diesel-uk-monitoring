"""Driver for the revision analyses (v2.0). Writes results/v2/<dataset>/*.json.

    python -m src.revision_run [sarah2|sarah3]
"""
from __future__ import annotations
import json
import sys
import time
from dataclasses import replace
from pathlib import Path

import numpy as np

from . import revision as R

TIERS = {
    # name: (target LOLP %, allowance years, max longest outage h)
    'T1_archival': (1.0, 1, None),        # central criterion (v1 rule)
    'T2_every_year': (1.0, 0, None),
    'T3_0p1pct': (0.1, 1, None),
    'T4_no_outage': (0.0, 0, None),       # warning duty: no unmet hour in the record
}
FRONT_TARGETS = [5.0, 3.0, 2.0, 1.0, 0.5, 0.2, 0.1, 0.05, 0.0]

ENCLOSURES = {
    # name: (Thermal, extra capex GBP)
    'none_reference': (R.Thermal(mode='none'), 0.0),
    'ambient': (R.Thermal(mode='ambient'), 0.0),
    'cabinet': (R.Thermal(mode='cabinet', ua_w_per_k=6.0, ua_vent_w_per_k=6.0), 0.0),
    'insulated': (R.Thermal(), 250.0),
    'insulated_heater': (R.Thermal(heater_w=20.0), 350.0),
    'buried': (R.Thermal(mode='buried'), 650.0),
}


def _json(o):
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(type(o))


def design_report(rec, wp, kwh, sc, chains=R.CHAINS):
    out = {'pv_wp': wp, 'battery_kwh': kwh,
           'npv_5pct': float(R.solar_cashflows(wp, kwh, sc).total_npv(0.05)),
           'lcoe_5pct': float(R.solar_cashflows(wp, kwh, sc).lcoe_gbp_per_kwh(0.05)),
           'lcoe_8pct': float(R.solar_cashflows(wp, kwh, sc).lcoe_gbp_per_kwh(0.08))}
    for ch in chains:
        o = R.run(rec, ch, wp, kwh, sc)
        m = R.annual_metrics(rec, o, sc.load_w)
        s = R.summarise(m)
        s['lolp_by_year'] = {int(y): float(v) for y, v in zip(rec.years, m['lolp_pct'])}
        s['lolh_by_year'] = {int(y): int(v) for y, v in zip(rec.years, m['lolh'])}
        s['longest_by_year'] = {int(y): int(v) for y, v in zip(rec.years, m['longest_h'])}
        s['eens_by_year'] = {int(y): float(v) for y, v in zip(rec.years, m['eens_kwh'])}
        tb = o[3]
        s['t_batt_min_c'] = float(tb.min())
        s['t_batt_max_c'] = float(tb.max())
        s['t_batt_subzero_h_per_yr'] = float((tb <= 0.0).sum() / rec.n_years)
        s['t_batt_below_charge_full_h_per_yr'] = float((tb < sc.chem.t_full_c).sum() / rec.n_years)
        s['t_batt_over_45_h_per_yr'] = float((tb > 45.0).sum() / rec.n_years)
        s['curtailed_kwh_per_yr'] = float(o[1].sum() / 1000.0 / rec.n_years)
        out[ch] = s
    return out


def main(dataset='sarah2', quick=False):
    t0 = time.time()
    outdir = R.RESULTS / dataset
    outdir.mkdir(parents=True, exist_ok=True)
    recs = R.load_records(dataset)
    sc = R.CENTRAL
    res = {'dataset': dataset, 'scenario': {'thermal': sc.thermal.__dict__, 'chem': sc.chem.__dict__,
                                           'lvd_reconnect': sc.lvd_reconnect, 'load_w': sc.load_w},
           'governing_state': sc.governing_state(), 'tiers': TIERS, 'sites': {}}
    for key, rec in recs.items():
        print(f'== {rec.name} ({rec.years[0]}-{rec.years[-1]})', flush=True)
        S = {}
        # --- step 1 (TMY) designs at several targets, central scenario
        trec = R.tmy_record(key)
        tmy = {}
        gt = R.grid_eval(trec, sc, chains=('study',))
        for tgt in (1.0, 0.1, 0.0):
            i, d = R.select_design(gt, target_pct=tgt, allowance=0, chains=('study',))
            tmy[str(tgt)] = d
        S['tmy_designs'] = tmy
        # v1 (no thermal, no LVD) TMY design on the fine grid, for the gap with v1
        gt1 = R.grid_eval(trec, R.V1_CENTRAL, chains=('study',))
        S['tmy_design_v1_model'] = R.select_design(gt1, 1.0, 0, ('study',))[1]
        # --- record grid, central scenario
        g = R.grid_eval(rec, sc)
        np.savez_compressed(outdir / f'grid_{key}.npz', designs=np.array(g['designs']), cost=g['cost'],
                            **{f'{ch}_{k}': v for ch in R.CHAINS for k, v in g[ch].items()})
        tiers = {}
        for tn, (tgt, allow, lmax) in TIERS.items():
            i, d = R.select_design(g, tgt, allow, R.CHAINS, lmax)
            tiers[tn] = None if d is None else design_report(rec, d[0], d[1], sc)
        S['tiers'] = tiers
        # --- TMY designs evaluated on the record (the reliability gap)
        S['tmy_on_record'] = {k: (None if d is None else design_report(rec, d[0], d[1], sc))
                              for k, d in tmy.items()}
        # --- price-of-reliability front: cheapest design with worst-year LOLP <= x (both chains)
        front = []
        for x in FRONT_TARGETS:
            for allow in (0, 1):
                i, d = R.select_design(g, x, allow, R.CHAINS)
                front.append({'target_pct': x, 'allowance': allow,
                              'design': d, 'npv_5pct': None if i is None else float(g['cost'][i])})
        S['front'] = front
        # --- single-chain selections (does the two-chain rule bind?)
        S['tier1_study_only'] = R.select_design(g, 1.0, 1, ('study',))[1]
        S['tier1_pvgis_only'] = R.select_design(g, 1.0, 1, ('pvgis',))[1]
        # --- coarse grid (v1 discretisation) under the central scenario
        gc = R.grid_eval(rec, sc, R.PV_GRID_COARSE, R.BATTERY_GRID_COARSE)
        ic, dc = R.select_design(gc, 1.0, 1, R.CHAINS)
        S['tier1_coarse_grid'] = None if dc is None else {'design': dc, 'npv_5pct': float(gc['cost'][ic])}
        # --- leave-one-year-out on the central grid (T1 rule)
        loo = []
        n = rec.n_years
        for h in range(n):
            keep = [j for j in range(n) if j != h]
            ok = np.ones(len(g['designs']), bool)
            for ch in R.CHAINS:
                ok &= (g[ch]['lolp'][:, keep] > 1.0 + 1e-12).sum(axis=1) <= 1
            idx = np.where(ok)[0]
            if len(idx) == 0:
                loo.append(None); continue
            b = idx[np.argmin(g['cost'][idx])]
            loo.append({'held_out': rec.years[h], 'design': g['designs'][b],
                        **{f'lolp_{ch}': float(g[ch]['lolp'][b, h]) for ch in R.CHAINS}})
        S['loo'] = {'details': loo,
                    'exceedances': {ch: int(sum(1 for r in loo if r and r[f'lolp_{ch}'] > 1.0)) for ch in R.CHAINS},
                    'n': n}
        print(f'   grid + tiers done {time.time()-t0:.0f}s', flush=True)
        # --- enclosure options: re-size the T1 design for each, with enclosure capex
        encl = {}
        for en, (th, capex) in ENCLOSURES.items():
            sce = replace(sc, thermal=th)
            ge = R.grid_eval(rec, sce)
            ie, de = R.select_design(ge, 1.0, 1, R.CHAINS)
            if de is None:
                encl[en] = None; continue
            rep = design_report(rec, de[0], de[1], sce)
            cf = R.solar_cashflows(de[0], de[1], sce, enclosure_gbp=capex)
            rep['enclosure_capex_gbp'] = capex
            rep['npv_5pct_with_enclosure'] = float(cf.total_npv(0.05))
            rep['lcoe_5pct_with_enclosure'] = float(cf.lcoe_gbp_per_kwh(0.05))
            # T4 (no outage) under each enclosure
            i4, d4 = R.select_design(ge, 0.0, 0, R.CHAINS)
            rep['T4_design'] = d4
            rep['T4_npv_5pct_with_enclosure'] = (None if d4 is None else
                                                 float(R.solar_cashflows(d4[0], d4[1], sce, enclosure_gbp=capex).total_npv(0.05)))
            encl[en] = rep
        S['enclosures'] = encl
        print(f'   enclosures done {time.time()-t0:.0f}s', flush=True)
        # --- block bootstrap (T1 design and TMY 1% design), PVGIS chain (binding) and study chain
        t1 = tiers['T1_archival']
        boot = {}
        if t1:
            for ch in R.CHAINS:
                boot[f'T1_{ch}'] = {str(b): R.bootstrap_reliability(rec, ch, t1['pv_wp'], t1['battery_kwh'], sc,
                                                                      n_years=1000 if quick else 3000,
                                                                      block_days=b, seed=7)
                                    for b in (5, 10, 20)}
            d = tmy['1.0']
            if d:
                boot['TMY1_pvgis'] = {'10': R.bootstrap_reliability(rec, 'pvgis', d[0], d[1], sc,
                                                                    n_years=1000 if quick else 3000,
                                                                    block_days=10, seed=7)}
                boot['TMY1_study'] = {'10': R.bootstrap_reliability(rec, 'study', d[0], d[1], sc,
                                                                    n_years=1000 if quick else 3000,
                                                                    block_days=10, seed=7)}
            for tn in ('T3_0p1pct', 'T4_no_outage'):
                d4 = tiers.get(tn)
                if d4:
                    boot[f'{tn}_pvgis'] = {'10': R.bootstrap_reliability(rec, 'pvgis', d4['pv_wp'], d4['battery_kwh'], sc,
                                                                        n_years=1000 if quick else 3000,
                                                                        block_days=10, seed=7, target_pct=1.0)}
        S['bootstrap'] = boot
        print(f'   bootstrap done {time.time()-t0:.0f}s', flush=True)
        res['sites'][rec.name] = S
        (outdir / 'revision.json').write_text(json.dumps(res, indent=1, default=_json))
    print(f'done in {time.time()-t0:.0f}s')
    return res


if __name__ == '__main__':
    main(sys.argv[1] if len(sys.argv) > 1 else 'sarah2', quick='--quick' in sys.argv)
