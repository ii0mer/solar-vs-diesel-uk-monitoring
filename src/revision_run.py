"""Driver for the revision (v2.0) reliability analyses.

    python -m src.revision_run sarah3 [site,site,...]   -> results/v2/sarah3/site_<key>.json
    python -m src.revision_run bridge                    -> results/v2/bridge.json

Per site: resource statistics, typical-year (TMY) designs and their
behaviour over the record, multi-year designs for four reliability classes,
the price-of-reliability front, single-year designs, leave-one-year-out,
block-bootstrap exceedance probabilities and the battery-enclosure options.
"""
from __future__ import annotations
import json
import sys
import time
from dataclasses import replace

import numpy as np

from . import revision as R

# Reliability classes: (annual LOLP target %, years of the record allowed to exceed it)
CLASSES = {
    'A': (1.0, 1),     # archival logging: 1% in all but one year of the record
    'B': (1.0, 0),     # routine telemetry: 1% in every year
    'C': (0.1, 0),     # near-continuous: 0.1% (about 9 h) in every year
    'D': (0.0, 0),     # warning duty: no unmet hour in the record
}
FRONT_TARGETS = [5.0, 3.0, 2.0, 1.5, 1.0, 0.75, 0.5, 0.3, 0.2, 0.1, 0.05, 0.0]
TMY_TARGETS = [1.0, 0.1, 0.0]

ENCLOSURES = {
    # name: (Thermal, extra capital GBP [assumption, Section S2.5])
    'no_temperature_effect': (R.Thermal(mode='none'), 0.0),
    'battery_at_air_temperature': (R.Thermal(mode='ambient'), 0.0),
    'uninsulated_cabinet': (R.Thermal(mode='cabinet', ua_w_per_k=6.0, ua_vent_w_per_k=6.0), 0.0),
    'insulated_cabinet': (R.Thermal(), 250.0),
    'insulated_self_heating': (R.Thermal(heater_w=20.0), 350.0),
    'buried': (R.Thermal(mode='buried'), 650.0),
}
CENTRAL_ENCLOSURE_GBP = ENCLOSURES['insulated_cabinet'][1]


def _json(o):
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, tuple):
        return list(o)
    raise TypeError(type(o))


def npc(wp, kwh, sc, rate=0.05, enclosure=CENTRAL_ENCLOSURE_GBP):
    cf = R.solar_cashflows(wp, kwh, sc, enclosure_gbp=enclosure)
    return float(cf.total_npv(rate)), float(cf.lcoe_gbp_per_kwh(rate))


def design_report(rec, wp, kwh, sc, enclosure=CENTRAL_ENCLOSURE_GBP, chains=R.CHAINS, detail=True):
    n5, l5 = npc(wp, kwh, sc, 0.05, enclosure)
    n8, l8 = npc(wp, kwh, sc, 0.08, enclosure)
    out = {'pv_wp': wp, 'battery_kwh': kwh, 'npc_5pct': n5, 'lcoe_5pct': l5, 'npc_8pct': n8, 'lcoe_8pct': l8,
           'pv_wp_per_w': wp / sc.load_w, 'battery_wh_per_w': kwh * 1000.0 / sc.load_w,
           'autonomy_days_new': kwh * 1000.0 * sc.chem.max_dod / (sc.load_w * 24.0)}
    for ch in chains:
        o = R.run(rec, ch, wp, kwh, sc)
        m = R.annual_metrics(rec, o, sc.load_w)
        s = R.summarise(m)
        if detail:
            s['lolp_by_year'] = {int(y): float(v) for y, v in zip(rec.years, m['lolp_pct'])}
            s['longest_by_year'] = {int(y): int(v) for y, v in zip(rec.years, m['longest_h'])}
            s['eens_by_year'] = {int(y): float(v) for y, v in zip(rec.years, m['eens_kwh'])}
        tb = o[3]
        s['t_batt_min_c'] = float(tb.min())
        s['t_batt_max_c'] = float(tb.max())
        s['t_batt_le0_h_per_yr'] = float((tb <= 0.0).sum() / rec.n_years)
        s['t_batt_lt10_h_per_yr'] = float((tb < 10.0).sum() / rec.n_years)
        s['t_batt_gt40_h_per_yr'] = float((tb > 40.0).sum() / rec.n_years)
        s['curtailed_kwh_per_yr'] = float(o[1].sum() / 1000.0 / rec.n_years)
        s['heater_kwh_per_yr'] = float(o[6].sum() / 1000.0 / rec.n_years)
        out[ch] = s
    # binding chain = the one with the larger mean LOLP
    out['binding_chain'] = max(chains, key=lambda c: out[c]['mean_lolp_pct'])
    return out


def resource_stats(rec, trec):
    out = {}
    ny = rec.n_years
    mo = rec.index.month.values
    for ch in R.CHAINS:
        p = rec.pv_kwp[ch]                      # W per kWp at the bus
        daily = p[: len(p) // 24 * 24].reshape(-1, 24).sum(axis=1) / 1000.0   # kWh/kWp/day
        roll10 = np.convolve(daily, np.ones(10), mode='valid')
        i = int(np.argmin(roll10))
        d0 = rec.index[i * 24]
        tp = trec.pv_kwp[ch]
        tdaily = tp.reshape(-1, 24).sum(axis=1) / 1000.0
        troll = np.convolve(np.concatenate([tdaily, tdaily[:9]]), np.ones(10), mode='valid')
        # annual minima of the 10-day yield (winter-centred years: Jul-Jun)
        days = rec.index[::24][: len(daily)]
        wy = np.where(days.month >= 7, days.year, days.year - 1)[: len(roll10)]
        minima = [float(roll10[wy == y].min()) for y in sorted(set(wy)) if (wy == y).sum() > 300]
        out[ch] = {
            'annual_kwh_per_kwp': float(p.sum() / 1000.0 / ny),
            'dec_daily_kwh_per_kwp': float(p[mo == 12].sum() / 1000.0 / ny / 31.0),
            'djf_daily_kwh_per_kwp': float(p[np.isin(mo, (12, 1, 2))].sum() / 1000.0 / (np.isin(mo, (12, 1, 2)).sum() / 24.0)),
            'min_10day_kwh_per_kwp': float(roll10.min()), 'min_10day_start': str(d0.date()),
            'mean_annual_min_10day': float(np.mean(minima)), 'winters': len(minima),
            'tmy_annual_kwh_per_kwp': float(tp.sum() / 1000.0),
            'tmy_dec_daily_kwh_per_kwp': float(tp[trec.index.month.values == 12].sum() / 1000.0 / 31.0),
            'tmy_min_10day_kwh_per_kwp': float(troll.min()),
        }
    out['t_air_min_c'] = float(rec.t_air.min())
    out['t_air_le0_h_per_yr'] = float((rec.t_air <= 0).sum() / ny)
    out['t_air_mean_c'] = float(rec.t_air.mean())
    out['tmy_t_air_le0_h'] = float((trec.t_air <= 0).sum())
    return out


def site_run(key, rec, dataset, n_boot=int(__import__('os').environ.get('N_BOOT', 3000))):
    t0 = time.time()
    sc = R.CENTRAL
    S = {'site': rec.name, 'years': [rec.years[0], rec.years[-1]], 'n_years': rec.n_years}
    trec = R.tmy_record(key, rec=rec)
    from . import pvgis_series as ps
    S['tmy_months'] = ps.tmy_months_v2(key)
    S['resource'] = resource_stats(rec, trec)

    pv_grid, b_grid = R.auto_grid(rec, sc)
    S['grid'] = {'pv': [float(pv_grid[0]), float(pv_grid[-1]), float(pv_grid[1] - pv_grid[0])],
                 'battery': [float(b_grid[0]), float(b_grid[-1]), float(b_grid[1] - b_grid[0])],
                 'n_designs': int(len(pv_grid) * len(b_grid))}
    # ---- typical-year designs (same grid, same model, both chains)
    gt = R.grid_eval(trec, sc, pv_grid, b_grid)
    tmy = {}
    for tgt in TMY_TARGETS:
        i, d = R.select_design(gt, tgt, 0, R.CHAINS)
        if d is None:
            tmy[str(tgt)] = None
            continue
        rep = design_report(rec, d[0], d[1], sc)
        rep['tmy_lolp_pct'] = {ch: float(gt[ch]['lolp'][i, 0]) for ch in R.CHAINS}
        rep['tmy_longest_h'] = {ch: float(gt[ch]['longest'][i]) for ch in R.CHAINS}
        tmy[str(tgt)] = rep
    S['tmy_designs'] = tmy
    print(f'  [{key}] tmy done {time.time()-t0:.0f}s', flush=True)

    # ---- record grid
    g = R.grid_eval(rec, sc, pv_grid, b_grid)
    np.savez_compressed(R.RESULTS / dataset / f'grid_{key}.npz', designs=np.array(g['designs']), cost=g['cost'],
                        **{f'{ch}_{k}': v for ch in R.CHAINS for k, v in g[ch].items()})
    classes = {}
    for cn, (tgt, allow) in CLASSES.items():
        i, d = R.select_design(g, tgt, allow, R.CHAINS)
        if d is None:
            classes[cn] = None
            continue
        rep = design_report(rec, d[0], d[1], sc)
        # LOLP of the same design in the typical year
        j = gt['designs'].index(d)
        rep['tmy_lolp_pct'] = {ch: float(gt[ch]['lolp'][j, 0]) for ch in R.CHAINS}
        classes[cn] = rep
    S['classes'] = classes
    S['classA_study_only'] = R.select_design(g, 1.0, 1, ('study',))[1]
    S['classA_pvgis_only'] = R.select_design(g, 1.0, 1, ('pvgis',))[1]
    print(f'  [{key}] classes done {time.time()-t0:.0f}s', flush=True)

    # ---- price-of-reliability front (worst-year LOLP <= x in every year, both chains)
    front = []
    for x in FRONT_TARGETS:
        i, d = R.select_design(g, x, 0, R.CHAINS)
        if d is None:
            front.append({'target_pct': x, 'design': None})
            continue
        n5, _ = npc(d[0], d[1], sc)
        front.append({'target_pct': x, 'design': d, 'npc_5pct': n5,
                      'max_lolp_pct': float(max(g[ch]['lolp'][i].max() for ch in R.CHAINS)),
                      'mean_lolp_pct': float(max(g[ch]['lolp'][i].mean() for ch in R.CHAINS))})
    S['front'] = front

    # ---- single-year designs: cheapest design meeting 1% in year y alone, tested on all years
    single = []
    for y in range(rec.n_years):
        ok = np.ones(len(g['designs']), bool)
        for ch in R.CHAINS:
            ok &= g[ch]['lolp'][:, y] <= 1.0 + 1e-12
        idx = np.where(ok)[0]
        b = idx[np.argmin(g['cost'][idx])]
        single.append({'year': rec.years[y], 'design': g['designs'][b], 'npc_index': float(g['cost'][b]),
                       'years_ok': int(min((g[ch]['lolp'][b] <= 1.0 + 1e-12).sum() for ch in R.CHAINS)),
                       'max_lolp_pct': float(max(g[ch]['lolp'][b].max() for ch in R.CHAINS))})
    S['single_year_designs'] = single

    # ---- leave-one-year-out for class A (rule: all but one of the remaining years)
    loo = []
    n = rec.n_years
    for h in range(n):
        keep = [j for j in range(n) if j != h]
        ok = np.ones(len(g['designs']), bool)
        for ch in R.CHAINS:
            ok &= (g[ch]['lolp'][:, keep] > 1.0 + 1e-12).sum(axis=1) <= 1
        idx = np.where(ok)[0]
        b = idx[np.argmin(g['cost'][idx])]
        loo.append({'held_out': rec.years[h], 'design': g['designs'][b],
                    **{f'lolp_{ch}': float(g[ch]['lolp'][b, h]) for ch in R.CHAINS}})
    S['loo'] = {'details': loo,
                'exceedances': {ch: int(sum(1 for r in loo if r[f'lolp_{ch}'] > 1.0)) for ch in R.CHAINS},
                'n': n}

    # ---- block bootstrap
    boot = {}
    for cn, rep in classes.items():
        if not rep:
            continue
        for ch in R.CHAINS:
            for b in ((5, 10, 20) if cn == 'A' else (10,)):
                boot[f'class{cn}_{ch}_b{b}'] = R.bootstrap_reliability(rec, ch, rep['pv_wp'], rep['battery_kwh'], sc,
                                                                      n_years=n_boot, block_days=b)
    for tgt, rep in tmy.items():
        if not rep:
            continue
        for ch in R.CHAINS:
            boot[f'tmy{tgt}_{ch}_b10'] = R.bootstrap_reliability(rec, ch, rep['pv_wp'], rep['battery_kwh'], sc,
                                                                 n_years=n_boot, block_days=10)
    seen = {}
    for f in front:
        d = f['design']
        if d is None:
            continue
        kd = (d[0], d[1])
        if kd not in seen:
            seen[kd] = {ch: R.bootstrap_reliability(rec, ch, d[0], d[1], sc, n_years=n_boot, block_days=10)
                        for ch in R.CHAINS}
        f['bootstrap'] = {ch: {k: seen[kd][ch][k] for k in ('p_exceed_1', 'p_exceed_0', 'p_exceed_0.1', 'mean_lolp_pct',
                                                             'return_period_1pct_years')} for ch in R.CHAINS}
    S['bootstrap'] = boot
    print(f'  [{key}] bootstrap done {time.time()-t0:.0f}s', flush=True)

    # ---- enclosure options on the enclosure grid (50 Wp x 0.25 kWh, or the first coarser step that keeps the
    #      grid within 2,600 designs), classes A and D, enclosure capital included
    encl = {}
    for dpv, db in ((50.0, 0.25), (100.0, 0.5), (200.0, 1.0)):
        pv_e = np.arange(pv_grid[0], pv_grid[-1] * 1.5 + 1, dpv)
        b_e = np.arange(b_grid[0], b_grid[-1] * 1.6 + 0.01, db)
        if len(pv_e) * len(b_e) <= 2600:
            break
    S['enclosure_grid_step'] = [dpv, db]
    for en, (th, capex) in ENCLOSURES.items():
        sce = replace(sc, thermal=th)
        ge = R.grid_eval(rec, sce, pv_e, b_e)
        res = {'enclosure_capex_gbp': capex}
        for cn in ('A', 'D'):
            tgt, allow = CLASSES[cn]
            # include the enclosure capital in the ranking (constant within an option)
            # a design on the upper edge of the grid is not shown to be the cheapest: extend the grid there
            de, n_ext = R.select_extending(rec, sce, pv_e, b_e, tgt, allow, R.CHAINS, g=ge)
            if de is None:
                res[cn] = None
                continue
            res[cn] = design_report(rec, de[0], de[1], sce, enclosure=capex, detail=False)
            if n_ext:
                res[cn]['grid_extensions'] = n_ext
        encl[en] = res
    S['enclosures'] = encl
    # central design re-evaluated with a +5 degC charge block (BMS default with margin)
    alt = {}
    for cn in ('A', 'D'):
        rep = classes.get(cn)
        if rep:
            sc5 = replace(sc, chem=replace(sc.chem, t_block_c=5.0, t_full_c=10.0))
            alt[cn] = design_report(rec, rep['pv_wp'], rep['battery_kwh'], sc5, detail=False)
    S['charge_block_5c_same_design'] = alt
    sc5 = replace(sc, chem=replace(sc.chem, t_block_c=5.0, t_full_c=10.0))
    g5 = R.grid_eval(rec, sc5, pv_e, b_e)
    S['charge_block_5c_resized'] = {}
    for cn in ('A', 'D'):
        tgt, allow = CLASSES[cn]
        d5, _ = R.select_extending(rec, sc5, pv_e, b_e, tgt, allow, R.CHAINS, g=g5)
        S['charge_block_5c_resized'][cn] = None if d5 is None else design_report(rec, d5[0], d5[1], sc5, detail=False)
    print(f'  [{key}] enclosures done {time.time()-t0:.0f}s', flush=True)
    S['runtime_s'] = time.time() - t0
    return S


def main(dataset, keys=None):
    outdir = R.RESULTS / dataset
    outdir.mkdir(parents=True, exist_ok=True)
    recs = R.load_records(dataset, keys=keys)
    for key, rec in recs.items():
        print(f'== {rec.name}', flush=True)
        S = site_run(key, rec, dataset)
        (outdir / f'site_{key}.json').write_text(json.dumps(S, indent=1, default=_json))
    print('done', flush=True)


def bridge():
    """From the original submission to the revision: class-A-type designs of
    the four cities under the v1 model and rule as the inputs and the model
    change one step at a time (v1 grid throughout)."""
    out = {}
    s2 = R.load_records('sarah2')
    s3n = R.load_records('sarah3_nohorizon', keys=list(s2))
    s3h = R.load_records('sarah3', keys=list(s2))
    steps = [
        ('1 submitted: SARAH-2 2005-2020, no horizon, v1 model', s2, None, R.V1_CENTRAL),
        ('2 SARAH-3, 2005-2020', s3n, range(2005, 2021), R.V1_CENTRAL),
        ('3 SARAH-3, 2005-2023', s3n, None, R.V1_CENTRAL),
        ('4 + terrain horizon', s3h, None, R.V1_CENTRAL),
        ('5 + low-voltage disconnect hysteresis', s3h, None, R.Scenario(thermal=R.Thermal(mode='none'))),
        ('6 + enclosure thermal model (central)', s3h, None, R.CENTRAL),
    ]
    for label, recs, years, sc in steps:
        out[label] = {}
        for key, rec in recs.items():
            r = R.subset_years(rec, years) if years is not None else rec
            g = R.grid_eval(r, sc, R.PV_GRID_COARSE, R.BATTERY_GRID_COARSE)
            i, d = R.select_design(g, 1.0, 1, R.CHAINS)
            out[label][rec.name] = None if d is None else {'design': d, 'cost_index_5pct': float(g['cost'][i]),
                                                           'n_years': r.n_years}
        print(label, {k: v and v['design'] for k, v in out[label].items()}, flush=True)
    (R.RESULTS / 'bridge.json').write_text(json.dumps(out, indent=1, default=_json))


def tilt():
    """Classes A and D with the array at latitude + 15 degrees (central scenario)."""
    out = {}
    recs = R.load_records('sarah3_tilt15')
    recs0 = R.load_records('sarah3')
    for key, rec in recs.items():
        site = json.loads((R.RESULTS / 'sarah3' / f'site_{key}.json').read_text())
        pv_g, b_g = R.auto_grid(rec, R.CENTRAL, max_designs=2600)
        g = R.grid_eval(rec, R.CENTRAL, pv_g, b_g)
        g0 = R.grid_eval(recs0[key], R.CENTRAL, pv_g, b_g)      # latitude tilt on the same grid
        res = {'dec_daily_kwh_per_kwp': {ch: float(rec.pv_kwp[ch][rec.index.month.values == 12].sum() / 1000.0 / rec.n_years / 31.0) for ch in R.CHAINS},
               'annual_kwh_per_kwp': {ch: float(rec.pv_kwp[ch].sum() / 1000.0 / rec.n_years) for ch in R.CHAINS}}
        for cn in ('A', 'D'):
            tgt, allow = CLASSES[cn]
            i, d = R.select_design(g, tgt, allow, R.CHAINS)
            i0, d0 = R.select_design(g0, tgt, allow, R.CHAINS)
            res[cn] = None if (d is None or d0 is None) else {
                'design': d, 'npc_5pct': npc(d[0], d[1], R.CENTRAL)[0],
                'latitude_tilt_design': d0, 'latitude_tilt_npc_5pct': npc(d0[0], d0[1], R.CENTRAL)[0],
                'latitude_tilt_design_site_grid': [site['classes'][cn]['pv_wp'], site['classes'][cn]['battery_kwh']]}
        res['grid_step'] = [float(pv_g[1] - pv_g[0]), float(b_g[1] - b_g[0])]
        out[rec.name] = res
        print(rec.name, res, flush=True)
    (R.RESULTS / 'tilt15.json').write_text(json.dumps(out, indent=1, default=_json))


if __name__ == '__main__':
    if sys.argv[1] == 'tilt':
        tilt()
    elif sys.argv[1] == 'bridge':
        bridge()
    else:
        main(sys.argv[1], sys.argv[2].split(',') if len(sys.argv) > 2 else None)
