"""Supplementary runs of the revision (v2.0) that read the site results.

    python -m src.revision_extra [sarah3] [all|designs|resource]
        -> results/v2/extra.json (designs), resource_extra.json and soil_check.json (resource)

1. Input margin: lifetime cost of each class design with array and battery
   scaled by 1.10 and 1.15 (the margin that the test against measured
   irradiance supports, Section 3.1 of the article).
2. Buried enclosure: sensitivity of the re-sized class A and class D designs
   at the three coldest sites to the soil thermal diffusivity (central
   0.5e-6 m2/s; 0.72e-6 and 1.0e-6 m2/s, the medians for loam and clay in
   Busby 2016), on the same grid as the enclosure options of the site run.
3. Winter resource: December yield of every year of the record, the dullest
   thirty days of each winter and the same quantities for the typical year
   (Table S11 of the supplement).
4. Soil model: mean, seasonal range and cold hours of the modelled soil
   temperature at 0.75 m and 1.0 m for three diffusivities, for comparison
   with published UK ground temperatures.
"""
from __future__ import annotations
import json
import sys
import time
from dataclasses import replace

import numpy as np
import pandas as pd

from . import revision as R
from . import revision_run as RR
from .sites import SITE_ORDER_V2

MARGINS = (1.10, 1.15)
ALPHAS = (0.5e-6, 0.72e-6, 1.0e-6)
COLD = ('birmingham', 'eskdalemuir', 'edinburgh')


def margins(S):
    out = {}
    for cn, d in S['classes'].items():
        base = RR.npc(d['pv_wp'], d['battery_kwh'], R.CENTRAL)[0]
        row = {'npc_5pct': base}
        for m in MARGINS:
            n = RR.npc(d['pv_wp'] * m, d['battery_kwh'] * m, R.CENTRAL)[0]
            row[f'{m:.2f}'] = {'npc_5pct': n, 'increase_pct': 100.0 * (n / base - 1.0)}
        out[cn] = row
    return out


def chain_only(S):
    """Class A design and cost if only one PV conversion model had been required."""
    out = {}
    for ch in ('study', 'pvgis'):
        wp, kwh = S[f'classA_{ch}_only']
        out[ch] = {'design': [wp, kwh], 'npc_5pct': RR.npc(wp, kwh, R.CENTRAL)[0]}
    return out


def buried_alpha(key, rec, S):
    pv0, pv1, _ = S['grid']['pv']
    b0, b1, _ = S['grid']['battery']
    dpv, db = S['enclosure_grid_step']
    pv_e = np.arange(pv0, pv1 * 1.5 + 1, dpv)
    b_e = np.arange(b0, b1 * 1.6 + 0.01, db)
    capex = RR.ENCLOSURES['buried'][1]
    out = {}
    for a in ALPHAS:
        sce = replace(R.CENTRAL, thermal=R.Thermal(mode='buried', soil_alpha_m2_s=a))
        ge = R.grid_eval(rec, sce, pv_e, b_e)
        res = {}
        for cn in ('A', 'D'):
            tgt, allow = RR.CLASSES[cn]
            _, de = R.select_design(ge, tgt, allow, R.CHAINS)
            if de is None:
                res[cn] = None
                continue
            rep = RR.design_report(rec, de[0], de[1], sce, enclosure=capex, detail=False)
            b = rep['binding_chain']
            res[cn] = {'pv_wp': rep['pv_wp'], 'battery_kwh': rep['battery_kwh'], 'npc_5pct': rep['npc_5pct'],
                       't_batt_min_c': min(rep[c]['t_batt_min_c'] for c in R.CHAINS),
                       't_batt_le0_h_per_yr': max(rep[c]['t_batt_le0_h_per_yr'] for c in R.CHAINS),
                       't_batt_max_c': max(rep[c]['t_batt_max_c'] for c in R.CHAINS), 'binding_chain': b}
        out[f'{a:.2e}'] = res
    return out


def resource_extra(key, rec):
    """December and thirty-day winter yield of the record against the typical year, per kWp after the loss
    chain and before ageing, for each PV conversion model."""
    trec = R.tmy_record(key, rec)
    res = {}
    for ch in R.CHAINS:
        s = pd.Series(np.asarray(rec.pv_kwp[ch], float) / 1000.0, index=rec.index)      # kWh per kWp in each hour
        daily = s.resample('D').sum()
        dec = daily[daily.index.month == 12]
        dec_by_year = dec.groupby(dec.index.year).mean()
        roll30 = daily.rolling(30).sum()
        r30 = roll30[roll30.index.month.isin([12, 1, 2])]
        r30y = np.where(r30.index.month == 12, r30.index.year + 1, r30.index.year)
        g = pd.Series(r30.values, index=r30y).groupby(level=0)
        full = [y for y, n in g.count().items() if n >= 89]
        min30 = g.min().loc[full]
        ts = pd.Series(np.asarray(trec.pv_kwp[ch], float) / 1000.0, index=trec.index)
        td = ts.resample('D').sum()
        tdec = float(td[td.index.month == 12].mean())
        tmin30 = float(pd.concat([td, td]).rolling(30).sum().min())
        res[ch] = {'dec_min': float(dec_by_year.min()), 'dec_median': float(dec_by_year.median()),
                   'dec_max': float(dec_by_year.max()), 'dec_min_year': int(dec_by_year.idxmin()),
                   'dec_cv_pct': float(100 * dec_by_year.std(ddof=1) / dec_by_year.mean()),
                   'dec_min_over_median': float(dec_by_year.min() / dec_by_year.median()),
                   'dec_over_june': float(dec.mean() / daily[daily.index.month == 6].mean()),
                   'tmy_dec': tdec, 'tmy_dec_over_median': float(tdec / dec_by_year.median()),
                   'decembers_below_tmy': int((dec_by_year < tdec).sum()), 'n_decembers': int(len(dec_by_year)),
                   'min30_record': float(min30.min()), 'min30_median_winter': float(min30.median()),
                   'min30_tmy': tmin30, 'winters_with_min30_below_tmy': int((min30 < tmin30).sum()),
                   'n_winters': int(len(min30))}
    return res


def soil_check(rec):
    """Modelled soil temperature at 0.75 m and 1.0 m for the three diffusivities."""
    res = {}
    for alpha in ALPHAS:
        for depth in (0.75, 1.0):
            ts = pd.Series(np.asarray(rec.soil_at(depth, alpha), float), index=rec.index)
            mm = ts.groupby([ts.index.year, ts.index.month]).mean().unstack()
            clim = mm.mean(axis=0)
            res[f'{alpha:.2e}_{depth}'] = {
                'mean_c': float(ts.mean()), 'range_of_monthly_means_k': float(clim.max() - clim.min()),
                'coldest_month_mean_c': float(clim.min()), 'warmest_month_mean_c': float(clim.max()),
                'min_hourly_c': float(ts.min()), 'hours_le0_per_yr': float((ts <= 0).sum() / rec.n_years),
                'hours_le5_per_yr': float((ts <= 5).sum() / rec.n_years)}
    return res


def main(dataset='sarah3', what='all'):
    res = R.RESULTS / dataset
    if what in ('all', 'designs'):
        X = {'margins': {}, 'chain_only': {}, 'buried_soil_diffusivity': {}, 'alphas_m2_s': list(ALPHAS),
             'margin_factors': list(MARGINS)}
        recs = None
        for key in SITE_ORDER_V2:
            S = json.loads((res / f'site_{key}.json').read_text())
            X['margins'][key] = margins(S)
            X['chain_only'][key] = chain_only(S)
            if key in COLD:
                if recs is None:
                    recs = R.load_records(dataset, COLD)
                t0 = time.time()
                X['buried_soil_diffusivity'][key] = buried_alpha(key, recs[key], S)
                print(f'  [{key}] buried sensitivity {time.time() - t0:.0f}s', flush=True)
        (R.RESULTS / 'extra.json').write_text(json.dumps(X, indent=1, default=RR._json))
        print('written', R.RESULTS / 'extra.json')
    if what in ('all', 'resource'):
        recs = R.load_records(dataset, SITE_ORDER_V2)
        rx = {key: resource_extra(key, recs[key]) for key in SITE_ORDER_V2}
        (R.RESULTS / 'resource_extra.json').write_text(json.dumps(rx, indent=1))
        sc = {key: soil_check(recs[key]) for key in SITE_ORDER_V2 if key != 'liverpool'}
        (R.RESULTS / 'soil_check.json').write_text(json.dumps(sc, indent=1))
        print('written', R.RESULTS / 'resource_extra.json', R.RESULTS / 'soil_check.json')


if __name__ == '__main__':
    main(sys.argv[1] if len(sys.argv) > 1 else 'sarah3', sys.argv[2] if len(sys.argv) > 2 else 'all')
