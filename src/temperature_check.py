"""Check of the air-temperature input against Met Office station records (v2.0).

    python -m src.temperature_check   -> results/v2/temperature_check.json

PVGIS 5.3 takes 2 m air temperature from the ERA5-Land reanalysis (ERA5 near
the coast) without downscaling to the station height. Two comparisons:

1. Lerwick and Eskdalemuir, month by month for 2005-2023: mean daily minimum
   and maximum temperature and days of air frost (minimum below 0 degC) from
   the Met Office historic station series (data/metoffice) against the same
   statistics of the PVGIS hourly series;
2. the four city sites: December-February mean daily minimum and days of air
   frost a year of the PVGIS series (2005-2023) against the 1991-2020
   averages of the nearest Met Office climate station.
"""
from __future__ import annotations
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

from . import pvgis_series as ps

ROOT = Path(__file__).resolve().parents[1]
STATION_FILES = {'lerwick': 'lerwickdata.txt', 'eskdalemuir': 'eskdalemuirdata.txt'}
# 1991-2020 averages, Met Office location-specific long-term averages
# (https://www.metoffice.gov.uk/research/climate/maps-and-data/location-specific-long-term-averages/<id>),
# read on 10 December 2026: mean daily minimum temperature of December, January, February (degC)
# and days of air frost a year.
NORMALS_1991_2020 = {
    'southampton': {'station': 'Southampton, Mayflower Park', 'id': 'gcp1841xu', 'tmin_djf': (3.50, 3.16, 2.96), 'air_frost_days': 26.12},
    'birmingham': {'station': 'Winterbourne, University of Birmingham', 'id': 'gcqdkhzw', 'tmin_djf': (1.86, 1.62, 1.61), 'air_frost_days': 41.66},
    'liverpool': {'station': 'Crosby', 'id': 'gcmzeprdp', 'tmin_djf': (3.12, 2.82, 2.74), 'air_frost_days': 28.42},
    'edinburgh': {'station': 'Edinburgh, Royal Botanic Garden No 2', 'id': 'gcvwq1kzq', 'tmin_djf': (1.57, 1.67, 1.72), 'air_frost_days': 42.68},
}
WINTER = (11, 12, 1, 2, 3)


def read_station(name: str) -> pd.DataFrame:
    rows = []
    for ln in (ROOT / 'data' / 'metoffice' / STATION_FILES[name]).read_text(encoding='latin-1').splitlines():
        p = ln.split()
        if len(p) >= 5 and re.fullmatch(r'\d{4}', p[0]) and re.fullmatch(r'\d{1,2}', p[1]):
            def num(x):
                x = x.replace('*', '').replace('#', '')
                return np.nan if x.startswith('---') else float(x)
            rows.append((int(p[0]), int(p[1]), num(p[2]), num(p[3]), num(p[4])))
    return pd.DataFrame(rows, columns=['year', 'month', 'tmax', 'tmin', 'af'])


def pvgis_daily(key: str) -> pd.DataFrame:
    s = ps.load_seriescalc_v2(key, horizon=True)
    t = s.data['temp_air']
    g = t.groupby(t.index.floor('D'))
    d = pd.DataFrame({'tmin': g.min(), 'tmax': g.max()})
    d['year'] = d.index.year
    d['month'] = d.index.month
    d.attrs['elevation_m'] = float(s.elevation_m)
    d.attrs['hours_le0_per_year'] = float((t <= 0.0).sum() / len(set(t.index.year)))
    return d


def monthly_comparison(key: str) -> dict:
    d = pvgis_daily(key)
    pm = d.groupby(['year', 'month']).agg(tmin=('tmin', 'mean'), tmax=('tmax', 'mean'),
                                           af=('tmin', lambda x: int((x < 0.0).sum()))).reset_index()
    st = read_station(key)
    m = pm.merge(st, on=['year', 'month'], suffixes=('_pvgis', '_station')).dropna()
    full = m.groupby('year').size() == 12
    yrs = m.groupby('year')[['af_pvgis', 'af_station']].sum()[full]
    w = m[m.month.isin(WINTER)]
    djf = m[m.month.isin((12, 1, 2))]
    return {'months_compared': int(len(m)), 'years': [int(m.year.min()), int(m.year.max())],
            'pvgis_elevation_m': d.attrs['elevation_m'],
            'air_frost_days_per_year': {'pvgis': float(yrs.af_pvgis.mean()), 'station': float(yrs.af_station.mean())},
            'tmin_nov_mar': {'pvgis': float(w.tmin_pvgis.mean()), 'station': float(w.tmin_station.mean()),
                             'bias_k': float((w.tmin_pvgis - w.tmin_station).mean())},
            'tmax_nov_mar_bias_k': float((w.tmax_pvgis - w.tmax_station).mean()),
            'tmin_djf': {'pvgis': float(djf.tmin_pvgis.mean()), 'station': float(djf.tmin_station.mean())},
            'tmin_bias_k_by_month': {int(mo): float(v) for mo, v in (m.tmin_pvgis - m.tmin_station).groupby(m.month).mean().items()},
            'tmin_all_months_bias_k': float((m.tmin_pvgis - m.tmin_station).mean()),
            'tmax_bias_k_by_month': {int(mo): float(v) for mo, v in (m.tmax_pvgis - m.tmax_station).groupby(m.month).mean().items()},
            'tmax_all_months_bias_k': float((m.tmax_pvgis - m.tmax_station).mean()),
            'pvgis_hours_le0_per_year': d.attrs['hours_le0_per_year']}


def normals_comparison(key: str) -> dict:
    d = pvgis_daily(key)
    n_years = d['year'].nunique()
    djf = d[d.month.isin((12, 1, 2))]
    ref = NORMALS_1991_2020[key]
    return {'station': ref['station'], 'pvgis_elevation_m': d.attrs['elevation_m'],
            'air_frost_days_per_year': {'pvgis_2005_2023': float((d.tmin < 0.0).sum() / n_years), 'station_1991_2020': ref['air_frost_days']},
            'tmin_djf': {'pvgis_2005_2023': float(djf.groupby('month').tmin.mean().mean()), 'station_1991_2020': float(np.mean(ref['tmin_djf']))},
            'pvgis_hours_le0_per_year': d.attrs['hours_le0_per_year']}


def main():
    out = {'monthly_2005_2023': {k: monthly_comparison(k) for k in STATION_FILES},
           'normals': {k: normals_comparison(k) for k in NORMALS_1991_2020}}
    (ROOT / 'results' / 'v2' / 'temperature_check.json').write_text(json.dumps(out, indent=1))
    for k, r in out['monthly_2005_2023'].items():
        print(k, r['air_frost_days_per_year'], 'Nov-Mar tmin bias %.2f K' % r['tmin_nov_mar']['bias_k'])
    for k, r in out['normals'].items():
        print(k, r['air_frost_days_per_year'], r['tmin_djf'])


if __name__ == '__main__':
    main()
