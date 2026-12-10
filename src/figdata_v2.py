"""Extra data for the v2.0 figures -> results/v2/figdata.json

    python -m src.figdata_v2 <dir with <station>_bsrn_hourly.csv>

(i) quantiles of ten-day winter plane-of-array irradiation, measured (BSRN)
and satellite (PVGIS-SARAH3), at Lerwick and Camborne; (ii) hours per year
at or below a battery temperature for each enclosure option (class D design
of the central scenario) at the three sites with regular air frost.
"""
from __future__ import annotations
import json
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

from . import pvgis_series as ps
from . import revision as R
from . import bsrn_validation as B
from .revision_run import ENCLOSURES


def tenday_quantiles(key, meas_dir):
    meas = B._load_meas(Path(meas_dir) / f'{key}_bsrn_hourly.csv')
    d = ps.load_seriescalc_v2(key, horizon=True).data
    m = meas.reindex(d.index)
    valid = m['poa_valid'].fillna(False).values.astype(bool)
    df = pd.DataFrame({'meas': (m['poa_direct'] + m['poa_sky_diffuse'] + m['poa_ground_diffuse']).values,
                       'sat': d['poa_global'].values}, index=d.index)[valid]
    g = df.groupby(df.index.floor('D'))
    full = g['meas'].count() == 24
    day = g.sum()[full] / 1000.0
    idx = pd.date_range(day.index.min(), day.index.max(), freq='D')
    r = day.reindex(idx).rolling(10, min_periods=10).sum().dropna()
    r = r[np.isin(r.index.month, B.WINTER)]
    qs = [1, 2, 5, 10, 15, 20, 30, 40, 50, 60, 70, 80, 90, 95, 98, 99]
    return {'n_windows': int(len(r)), 'q': qs,
            'measured': [float(np.percentile(r['meas'], q)) for q in qs],
            'satellite': [float(np.percentile(r['sat'], q)) for q in qs],
            'mean_ratio': float(r['sat'].mean() / r['meas'].mean()),
            'winter_days': int(np.isin(day.index.month, B.WINTER).sum())}


def battery_temperature_curves(recs):
    out = {}
    temps = np.arange(-16.0, 20.01, 0.5)
    for key in ('birmingham', 'eskdalemuir', 'edinburgh'):
        rec = recs[key]
        site = json.loads((R.RESULTS / 'sarah3' / f'site_{key}.json').read_text())
        d = site['classes']['D']
        res = {'design': [d['pv_wp'], d['battery_kwh']], 'temps_c': temps.tolist(),
               'air': [float((rec.t_air <= t).sum() / rec.n_years) for t in temps]}
        for en, (th, _) in ENCLOSURES.items():
            if en == 'no_temperature_effect':
                continue
            sc = replace(R.CENTRAL, thermal=th)
            o = R.run(rec, 'pvgis', d['pv_wp'], d['battery_kwh'], sc)
            res[en] = [float((o[3] <= t).sum() / rec.n_years) for t in temps]
        out[key] = res
    return out


def main(meas_dir):
    out = {'tenday_winter_poa_quantiles': {k: tenday_quantiles(k, meas_dir) for k in B.STATIONS}}
    recs = R.load_records('sarah3', keys=['birmingham', 'eskdalemuir', 'edinburgh'])
    out['battery_temperature_hours_at_or_below'] = battery_temperature_curves(recs)
    (R.RESULTS / 'figdata.json').write_text(json.dumps(out, indent=1))
    print('ok')


if __name__ == '__main__':
    main(sys.argv[1])
