"""Tests of the grid-edge extension and of the cash-flow sensitivities (v2.0)."""
import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from src import revision as R

ROOT = Path(__file__).resolve().parents[1]
SITE = ROOT / 'results' / 'v2' / 'sarah3'


def _toy_record(n_years=2):
    """Two synthetic years: PV follows a seasonal sine, mild air temperature."""
    import pandas as pd
    idx = pd.date_range('2005-01-01', periods=8760 * n_years, freq='h', tz='UTC')
    doy = idx.dayofyear.values
    hod = idx.hour.values
    season = 0.55 - 0.45 * np.cos(2 * np.pi * (doy - 172) / 365.0)          # low in winter
    day = np.clip(np.sin(np.pi * (hod - 6) / 12.0), 0, None)
    pv = 600.0 * season * day                                               # W per kWp
    years = sorted(set(idx.year))
    return R.Record(key='toy', name='Toy', index=idx, pv_kwp={'study': pv, 'pvgis': pv * 0.95},
                    t_air=np.full(len(idx), 8.0), g_poa=pv, year_id=(idx.year.values - years[0]).astype(np.int64),
                    years=years)


def test_select_extending_returns_interior_design():
    rec = _toy_record()
    sc = R.CENTRAL
    # a grid whose battery axis is too short: the zero-outage optimum must lie beyond it
    pv = np.arange(200.0, 1401.0, 200.0)
    bat = np.arange(0.5, 1.51, 0.5)
    d0 = R.select_design(R.grid_eval(rec, sc, pv, bat), 0.0, 0)[1]
    d, n_ext = R.select_extending(rec, sc, pv, bat, 0.0, 0)
    assert d is not None
    if d0 is not None and (d0[0] >= pv[-1] or d0[1] >= bat[-1]):
        assert n_ext >= 1
    # the search stopped before the rounds ran out, so the design is inside the grid finally searched
    assert n_ext < 4, 'the toy case must be solved before the rounds run out'
    step_b = bat[1] - bat[0]
    b_last = bat[-1]
    for _ in range(n_ext):                      # the longest the battery axis can have become
        b_last = np.arange(bat[0], bat[0] + (b_last - bat[0]) * 1.5 + step_b / 2, step_b)[-1]
    assert d[1] < b_last - 1e-9
    assert (d[1] - bat[0]) / step_b == pytest.approx(round((d[1] - bat[0]) / step_b))   # on the grid


def test_select_extending_extends_when_no_design_meets_the_class():
    rec = _toy_record()
    sc = R.CENTRAL
    # a grid on which nothing can carry the load through the winter without an unmet hour
    pv = np.arange(100.0, 301.0, 100.0)
    bat = np.arange(0.25, 0.51, 0.25)
    g = R.grid_eval(rec, sc, pv, bat)
    assert R.select_design(g, 0.0, 0)[1] is None
    d, n_ext = R.select_extending(rec, sc, pv, bat, 0.0, 0, g=g, max_rounds=6)
    assert d is not None and n_ext >= 1
    assert d[0] > pv[-1] or d[1] > bat[-1]
    # with no round allowed, the result is None as before
    assert R.select_extending(rec, sc, pv, bat, 0.0, 0, g=g, max_rounds=0) == (None, 0)


def test_select_extending_no_extension_when_interior():
    rec = _toy_record()
    pv = np.arange(200.0, 3001.0, 200.0)
    bat = np.arange(0.5, 12.01, 0.5)
    g = R.grid_eval(rec, R.CENTRAL, pv, bat)
    d0 = R.select_design(g, 1.0, 1)[1]
    d, n_ext = R.select_extending(rec, R.CENTRAL, pv, bat, 1.0, 1, g=g)
    assert n_ext == 0 and d == d0


@pytest.mark.skipif(not (SITE / 'robust_cash_liverpool.json').exists(), reason='results not present')
def test_cash_sensitivities_are_consistent():
    c = json.loads((SITE / 'robust_cash_liverpool.json').read_text())
    for cn, r in c['classes'].items():
        life = r['npc_by_battery_life']
        assert life['8'] > life['10'] > life['12'] > life['15']                    # a shorter battery life costs more
        assert life['12'] == pytest.approx(r['npc_5pct'])
        assert r['npc_by_visit_cost']['200.0'] == pytest.approx(r['npc_5pct'])
        cap = r['npc_by_capital']
        assert cap['both_-30'] < r['npc_5pct'] < cap['both_+30']
        assert cap['both_+30'] - r['npc_5pct'] == pytest.approx(r['npc_5pct'] - cap['both_-30'])   # linear in capital
        assert r['npc_with_margin'] > r['npc_5pct'] > r['npc_shared']
    d = c['diesel_by_visit_cost']
    assert d['100.0']['wear_based_2'] < d['200.0']['wear_based_2'] < d['300.0']['wear_based_2']


@pytest.mark.skipif(not (SITE / 'site_eskdalemuir.json').exists(), reason='results not present')
def test_no_selected_design_on_grid_edge():
    for f in SITE.glob('site_*.json'):
        s = json.loads(f.read_text())
        g = s['grid']
        for cn, d in s['classes'].items():
            assert d['pv_wp'] < g['pv'][1] and d['battery_kwh'] < g['battery'][1], (f.name, cn)


def test_graded_correction_moves_daily_extremes_by_their_bias():
    import pandas as pd
    from src.revision_robust import graded_correction
    idx = pd.date_range('2005-01-01', periods=24 * 59, freq='h', tz='UTC')            # January and February
    t = 5.0 + 3.0 * np.sin(2 * np.pi * (idx.hour.values - 9) / 24.0) + 0.01 * np.arange(len(idx)) / 24.0
    bmin = {str(m): 0.0 for m in range(1, 13)}; bmax = dict(bmin)
    bmin['1'], bmax['1'] = 3.0, 1.0                                                   # January only
    c = pd.Series(graded_correction(t, idx, bmin, bmax), index=idx)
    o = pd.Series(t, index=idx)
    day = idx.floor('D')
    dmin, dmax = (o.groupby(day).min() - c.groupby(day).min()), (o.groupby(day).max() - c.groupby(day).max())
    jan = dmin.index.month == 1
    assert np.allclose(dmin[jan], 3.0) and np.allclose(dmax[jan], 1.0)                # extremes moved by their own bias
    assert np.allclose(dmin[~jan], 0.0) and np.allclose(dmax[~jan], 0.0)              # other months untouched
    diff = (o - c)[idx.month == 1]
    assert diff.min() >= 1.0 - 1e-9 and diff.max() <= 3.0 + 1e-9                      # hours between: in proportion
