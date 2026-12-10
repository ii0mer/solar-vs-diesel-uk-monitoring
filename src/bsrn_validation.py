"""Validation of the irradiance input against ground measurements (v2.0).

Baseline Surface Radiation Network (BSRN) one-minute measurements at
Lerwick (station 51; the northern study site) and Camborne (station 50;
south-west England) are compared with the PVGIS series used in the study:

1. horizontal global irradiance: bias, mean absolute deviation and RMS
   deviation of hourly, daily and monthly means, for the whole year and for
   November-February, for PVGIS-SARAH3 (the study input), PVGIS-SARAH2 (the
   input of the original submission) and PVGIS-ERA5;
2. the winter low tail: ten-day winter means, measured against satellite;
3. plane of array: PVGIS's tilted components against the measured direct
   and diffuse components transposed to the same plane;
4. end to end: the same PV chain and battery model driven by measured and
   by satellite plane-of-array irradiance - annual loss-of-load of a fixed
   design, and the design each input selects.

    python -m src.bsrn_validation <dir with <station>_bsrn_hourly.csv>   -> results/v2/validation_bsrn.json

The hourly measured files are produced from the PANGAEA series
(doi:10.1594/PANGAEA.945264 Lerwick, doi:10.1594/PANGAEA.945262 Camborne;
BSRN-1.0 licence) by ``tools/bsrn_hourly.py``.
"""
from __future__ import annotations
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from . import pvgis_series as ps
from . import revision as R
from .pv_model import LossChain
from .sites import Site, SITES_V2
from .validation import chain_from_poa

STATIONS = {
    'lerwick': SITES_V2['lerwick'],
    'camborne': Site(name='Camborne', latitude=50.2167, longitude=-5.3167, altitude=88.0,
                     annual_ghi_proposal=float('nan')),
}
WINTER = (11, 12, 1, 2)


def _load_meas(path) -> pd.DataFrame:
    m = pd.read_csv(path, parse_dates=['time']).set_index('time')
    if m.index.tz is None:
        m.index = m.index.tz_localize('UTC')
    return m


def _load_h(key, db):
    """Horizontal-plane PVGIS series of ``db`` at ``key``."""
    name = {'sarah3': f'{key}_sarah3_2005_2023_ghi.csv', 'sarah2': f'{key}_sarah2_2005_2020_ghi.csv',
            'era5': f'{key}_era5_2005_2023_ghi.csv'}[db]
    path = ps._v2_path(name)
    text = ps._read_text(path)
    lines = text.splitlines()
    start = next(i for i, l in enumerate(lines) if l.startswith('time,'))
    end = start + 1
    while end < len(lines) and lines[end].strip() and lines[end][0].isdigit():
        end += 1
    import io
    df = pd.read_csv(io.StringIO('\n'.join(lines[start:end])))
    df['time'] = pd.to_datetime(df['time'], format='%Y%m%d:%H%M', utc=True)
    df = df.set_index('time')
    df['ghi'] = df['Gb(i)'] + df['Gd(i)'] + df['Gr(i)']
    return df


def _dev(sat: np.ndarray, meas: np.ndarray) -> dict:
    d = sat - meas
    mm = float(meas.mean())
    return {'n': int(len(d)), 'mean_measured': mm, 'bias': float(d.mean()),
            'bias_pct': float(d.mean() / mm * 100.0) if mm else None,
            'mad': float(np.abs(d).mean()), 'mad_pct': float(np.abs(d).mean() / mm * 100.0) if mm else None,
            'rmsd': float(np.sqrt((d ** 2).mean()))}


def ghi_comparison(meas: pd.DataFrame, sat: pd.DataFrame) -> dict:
    """Deviation statistics of satellite against measured GHI (W/m2)."""
    # align on the hour (stamps differ by a few minutes between databases)
    a = meas[['ghi', 'ghi_valid']].copy()
    a.index = a.index.floor('h')
    b = sat[['ghi']].copy()
    b.index = b.index.floor('h')
    j = a.join(b, how='inner', rsuffix='_sat')
    j = j[j['ghi_valid']]
    out = {}
    for label, mask in (('all', np.ones(len(j), bool)), ('winter', np.isin(j.index.month, WINTER))):
        x = j[mask]
        res = {}
        day = x[(x['ghi'] > 5) | (x['ghi_sat'] > 5)]
        res['hourly_daylight'] = _dev(day['ghi_sat'].values, day['ghi'].values)
        g = x.groupby(x.index.floor('D'))
        full = g['ghi'].count() == 24
        dm = g[['ghi', 'ghi_sat']].mean()[full]
        res['daily'] = _dev(dm['ghi_sat'].values, dm['ghi'].values)
        res['daily']['r'] = float(np.corrcoef(dm['ghi_sat'], dm['ghi'])[0, 1])
        gm = dm.groupby([dm.index.year, dm.index.month])
        ok = gm['ghi'].count() >= 20
        mmn = gm.mean()[ok]
        res['monthly'] = _dev(mmn['ghi_sat'].values, mmn['ghi'].values)
        if label == 'winter':
            # ten-day means inside the winter months (all ten days measured)
            s = dm.copy()
            roll = s.rolling(10).mean()
            cnt = s['ghi'].rolling('10D').count()
            okr = (cnt == 10) & np.isin(roll.index.month, WINTER) & roll['ghi'].notna()
            r10 = roll[okr]
            res['ten_day'] = _dev(r10['ghi_sat'].values, r10['ghi'].values)
            res['ten_day']['measured_min'] = float(r10['ghi'].min())
            res['ten_day']['satellite_min'] = float(r10['ghi_sat'].min())
            res['ten_day']['measured_p05'] = float(np.percentile(r10['ghi'], 5))
            res['ten_day']['satellite_p05'] = float(np.percentile(r10['ghi_sat'], 5))
            res['ten_day']['r'] = float(np.corrcoef(r10['ghi_sat'], r10['ghi'])[0, 1])
            # monthly winter bias by calendar month
            res['bias_pct_by_month'] = {}
            for mth in WINTER:
                z = dm[dm.index.month == mth]
                if len(z) > 30:
                    res['bias_pct_by_month'][str(mth)] = float((z['ghi_sat'].mean() - z['ghi'].mean()) / z['ghi'].mean() * 100.0)
        out[label] = res
    return out


def end_to_end(key: str, meas: pd.DataFrame, years=range(2005, 2017)) -> dict:
    site = STATIONS[key]
    s = ps.load_seriescalc_v2(key, horizon=True)
    losses = LossChain()
    d = s.data
    stamp = d.index
    m = meas.reindex(stamp)
    valid = m['poa_valid'].fillna(False).values.astype(bool)
    dm = d.copy()
    for c in ('poa_direct', 'poa_sky_diffuse', 'poa_ground_diffuse'):
        dm[c] = np.where(valid, m[c].values, d[c].values)
    dm['poa_global'] = dm['poa_direct'] + dm['poa_sky_diffuse'] + dm['poa_ground_diffuse']
    sm = ps.PvgisSeries(site_key=key, kwp=1.0, slope_deg=s.slope_deg, elevation_m=s.elevation_m,
                        latitude=s.latitude, longitude=s.longitude, horizon=True, data=dm)
    pv_sat = chain_from_poa(s, site, pdc0_w=1000.0, losses=losses).values
    pv_meas = chain_from_poa(sm, site, pdc0_w=1000.0, losses=losses).values
    rec_sat = R.subset_years(R.make_record(key, site.name, s, {'study': pv_sat, 'pvgis': pv_sat}), years)
    rec_meas = R.subset_years(R.make_record(key, site.name, sm, {'study': pv_meas, 'pvgis': pv_meas}), years)
    yr = stamp.year.values
    mo = stamp.month.values
    daylight = d['sun_elevation'].values > 0
    cov = {}
    for y in years:
        w = (yr == y) & daylight & np.isin(mo, (10, 11, 12, 1, 2, 3))
        cov[y] = float(valid[w].mean() * 100.0)
    good = [y for y in years if cov[y] >= 95.0]
    out = {'winter_daylight_measured_pct': cov, 'years_compared': good}
    # plane-of-array deviation (valid hours only), all year and winter
    sel = valid & np.isin(yr, list(years))
    for label, mask in (('all', sel), ('winter', sel & np.isin(mo, WINTER))):
        dd = pd.DataFrame({'sat': d['poa_global'].values[mask], 'meas': dm['poa_global'].values[mask]},
                          index=stamp[mask])
        g = dd.groupby(dd.index.floor('D'))
        full = g['sat'].count() == 24
        day = g.mean()[full]
        out[f'poa_daily_{label}'] = _dev(day['sat'].values, day['meas'].values)
        pp = pd.DataFrame({'sat': pv_sat[mask], 'meas': pv_meas[mask]}, index=stamp[mask])
        out[f'pv_energy_ratio_sat_over_meas_{label}'] = float(pp['sat'].sum() / pp['meas'].sum())
    # reliability of a fixed design, and the design each input selects (study chain, central scenario)
    sc = R.CENTRAL
    pv_g, b_g = R.auto_grid(rec_sat, sc, chains=('study',))
    gs = R.grid_eval(rec_sat, sc, pv_g, b_g, chains=('study',))
    gm = R.grid_eval(rec_meas, sc, pv_g, b_g, chains=('study',))
    gi = [list(years).index(y) for y in good]
    res = {}
    for cn, (tgt, allow) in (('A', (1.0, 1)), ('B', (1.0, 0)), ('D', (0.0, 0))):
        # select on the well-measured years only, under each input
        def sel_on(g):
            ok = (g['study']['lolp'][:, gi] > tgt + 1e-12).sum(axis=1) <= allow
            idx = np.where(ok)[0]
            if len(idx) == 0:
                return None
            return int(idx[np.argmin(g['cost'][idx])])
        i_s, i_m = sel_on(gs), sel_on(gm)
        r = {}
        if i_s is not None:
            r['design_from_satellite'] = gs['designs'][i_s]
            r['cost_index_satellite_design'] = float(gs['cost'][i_s])
            r['satellite_design_lolp_by_year'] = {
                'satellite_input': {int(y): float(gs['study']['lolp'][i_s, list(years).index(y)]) for y in good},
                'measured_input': {int(y): float(gm['study']['lolp'][i_s, list(years).index(y)]) for y in good}}
            r['satellite_design_longest_h'] = {'satellite_input': float(gs['study']['longest'][i_s]),
                                               'measured_input': float(gm['study']['longest'][i_s])}
        if i_m is not None:
            r['design_from_measured'] = gm['designs'][i_m]
            r['cost_index_measured_design'] = float(gm['cost'][i_m])
        # smallest array margin on the satellite-selected design that meets the class under measured input
        if i_s is not None:
            wp0, kwh0 = gs['designs'][i_s]
            for mode in ('array_only', 'array_and_battery'):
                found = None
                for mlt in np.arange(1.0, 2.501, 0.05):
                    kwh = kwh0 * (mlt if mode == 'array_and_battery' else 1.0)
                    o = R.run(rec_meas, 'study', wp0 * mlt, kwh, sc)
                    lol = R.annual_metrics(rec_meas, o, sc.load_w)['lolp_pct'][gi]
                    if (lol > tgt + 1e-12).sum() <= allow:
                        found = float(round(mlt, 2))
                        break
                r[f'min_margin_{mode}'] = found
        res[cn] = r
    out['designs'] = res
    # ---- the study's own design rule (both chains, whole satellite record) tested under measured input
    from .revision_run import CLASSES
    rec19 = R.make_record(key, site.name, s, {'study': pv_sat, 'pvgis': (d['p_pvgis_w'].values / s.kwp) * losses.derate})
    pv19, b19 = R.auto_grid(rec19, sc)
    g19 = R.grid_eval(rec19, sc, pv19, b19)
    rule = {}
    for cn, (tgt, allow) in CLASSES.items():
        i, dsg = R.select_design(g19, tgt, allow, R.CHAINS)
        if dsg is None:
            rule[cn] = None
            continue
        r = {'design': dsg, 'cost_index': float(g19['cost'][i])}
        o = R.run(rec_meas, 'study', dsg[0], dsg[1], sc)
        mm = R.annual_metrics(rec_meas, o, sc.load_w)
        lol = mm['lolp_pct'][gi]
        r['measured_input_lolp_by_year'] = {int(y): float(v) for y, v in zip(good, lol)}
        r['measured_input_longest_h'] = float(mm['longest_h'][gi].max())
        rs = R.subset_years(rec19, years)
        for ch in R.CHAINS:
            os_ = R.run(rs, ch, dsg[0], dsg[1], sc)
            ls = R.annual_metrics(rs, os_, sc.load_w)['lolp_pct'][gi]
            r[f'satellite_input_{ch}_chain_lolp_by_year'] = {int(y): float(v) for y, v in zip(good, ls)}
        allow_m = 1 if (cn == 'A' and len(good) >= 10) else 0
        r['class_met_under_measured_input'] = bool((lol > tgt + 1e-12).sum() <= allow_m)
        found = None
        for mlt in np.arange(1.0, 2.501, 0.05):
            o = R.run(rec_meas, 'study', dsg[0] * mlt, dsg[1] * mlt, sc)
            l2 = R.annual_metrics(rec_meas, o, sc.load_w)['lolp_pct'][gi]
            if (l2 > tgt + 1e-12).sum() <= allow_m:
                found = float(round(mlt, 2))
                break
        r['min_margin_array_and_battery'] = found
        found = None
        for mlt in np.arange(1.0, 3.001, 0.05):
            o = R.run(rec_meas, 'study', dsg[0] * mlt, dsg[1], sc)
            l2 = R.annual_metrics(rec_meas, o, sc.load_w)['lolp_pct'][gi]
            if (l2 > tgt + 1e-12).sum() <= allow_m:
                found = float(round(mlt, 2))
                break
        r['min_margin_array_only'] = found
        rule[cn] = r
    out['design_rule_test'] = rule
    return out


def main(meas_dir):
    out = {}
    for key in STATIONS:
        meas = _load_meas(Path(meas_dir) / f'{key}_bsrn_hourly.csv')
        st = {'ghi': {}}
        for db in ('sarah3', 'sarah2', 'era5'):
            st['ghi'][db] = ghi_comparison(meas, _load_h(key, db))
        # measurement uncertainty indicator: pyranometer global against component sum
        v = meas[meas['ghi_valid'] & meas['ghi_sum'].notna() & (meas['ghi'] > 20)]
        st['global_vs_component_sum_bias_pct'] = float((v['ghi'].mean() - v['ghi_sum'].mean()) / v['ghi_sum'].mean() * 100.0)
        st['end_to_end'] = end_to_end(key, meas)
        out[key] = st
        print(key, 'done', flush=True)
    (R.RESULTS).mkdir(parents=True, exist_ok=True)
    (R.RESULTS / 'validation_bsrn.json').write_text(json.dumps(out, indent=1, default=float))
    return out


if __name__ == '__main__':
    main(sys.argv[1])
