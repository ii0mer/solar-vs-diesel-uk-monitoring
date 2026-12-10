"""Tests for the v2.0 engine (src/engine.py) and revision helpers."""
import math

import numpy as np
import pytest

from src import revision as R
from src.engine import simulate, soil_temperature, outage_stats
from src.multiyear import simulate_multiyear


@pytest.fixture(scope='module')
def recs():
    return R.load_records('sarah2')


def test_engine_reduces_to_v1_bucket(recs):
    """With no thermal effects, no LVD hysteresis and no backup the engine
    reproduces the v1.4.1 energy bucket hour by hour."""
    rec = recs['edinburgh']
    sc = R.V1_CENTRAL
    pvf, soh, _ = sc.governing_state()
    for chain, wp, kwh in (('pvgis', 850.0, 1.75), ('study', 550.0, 2.0)):
        o = R.run(rec, chain, wp, kwh, sc)
        ref_unmet, ref_curt = simulate_multiyear(rec.pv_kwp[chain] * wp / 1000.0 * pvf,
                                                 sc.load_w, kwh, battery_soh=soh)
        assert np.abs(o[0] - ref_unmet).max() < 1e-9
        assert np.abs(o[1] - ref_curt).max() < 1e-9


def test_v1_final_designs_recovered_on_v1_grid(recs):
    """The v1 selection rule on the v1 grid returns the v1.4.1 final designs."""
    expect = {'southampton': (500.0, 2.0), 'birmingham': (800.0, 1.5),
              'liverpool': (550.0, 2.0), 'edinburgh': (850.0, 1.75)}
    for key in ('southampton', 'edinburgh'):
        g = R.grid_eval(recs[key], R.V1_CENTRAL, R.PV_GRID_COARSE, R.BATTERY_GRID_COARSE)
        _, d = R.select_design(g)
        assert d == expect[key]


def test_energy_balance_closes(recs):
    """PV = load served + curtailment + losses + change in stored energy."""
    rec = recs['liverpool']
    sc = R.V1_CENTRAL
    wp, kwh = 600.0, 2.0
    pvf, soh, _ = sc.governing_state()
    pv = rec.pv_kwp['study'] * wp / 1000.0 * pvf
    n = len(pv)
    cap = kwh * 1000.0 * soh
    eta = math.sqrt(sc.chem.round_trip_eff)
    z = np.zeros(n)
    fx = np.array([-20.0, 0.0]); fy = np.array([1.0, 1.0])
    o = simulate(pv, np.full(n, sc.load_w), rec.t_air, z, cap, kwh * 1000.0, sc.chem.max_dod,
                 eta, 0.0, cap * 0.5, 0, 3e4, 1.5, 1.0, 0.0, 5.0, 8.0, 25.0,
                 0.0, 10.0, 0.2, 1e9, fx, fy, 0.0, 3.0, 6.0, 0.0, 0.0, 0.15, 0.6, 1,
                 np.zeros(n, np.uint8))
    unmet, curt, socf = o[0], o[1], o[2]
    served = sc.load_w * n - unmet.sum()
    d_soc = socf[-1] * cap - cap * 0.5
    # with zero self-discharge: pv - curtail - served = d_soc + conversion losses >= d_soc
    lhs = pv.sum() - curt.sum() - served
    assert lhs >= d_soc - 1e-6
    # conversion loss is bounded by (1/eta - eta) of the throughput
    assert lhs - d_soc < (1 / eta - eta) * pv.sum()


def test_soil_temperature_damps_with_depth(recs):
    rec = recs['edinburgh']
    st = soil_temperature(rec.t_air, np.array([0.3, 0.75, 1.5]), 0.5e-6)
    amp = st.max(axis=0) - st.min(axis=0)
    assert amp[0] > amp[1] > amp[2]
    assert amp[0] < rec.t_air.max() - rec.t_air.min()
    # annual mean is preserved to within 0.5 K
    assert np.abs(st.mean(axis=0) - rec.t_air.mean()).max() < 0.5
    # analytical check: a pure annual sinusoid is damped by exp(-z/d)
    n = 8760 * 6
    t = np.arange(n)
    surf = 10.0 + 8.0 * np.sin(2 * np.pi * t / 8760.0)
    z = 1.0
    alpha = 0.5e-6
    s = soil_temperature(surf, np.array([z]), alpha, 12.0, 0.05, 3)[:, 0]
    d = math.sqrt(alpha * 8760 * 3600 / math.pi)
    amp_model = (s[-8760:].max() - s[-8760:].min()) / 2.0
    assert amp_model == pytest.approx(8.0 * math.exp(-z / d), rel=0.03)


def test_outage_stats_counts_events():
    u = np.array([0, 1, 1, 0, 0, 2, 0, 3, 3, 3, 0], dtype=float)
    yid = np.zeros(len(u), dtype=np.int64)
    h, e, ev, lo, overall = outage_stats(u, yid, 1)
    assert h[0] == 6 and e[0] == 13 and ev[0] == 3 and lo[0] == 3 and overall == 3


def test_cold_battery_cannot_charge(recs):
    """A battery held below the charge-block temperature accepts no charge."""
    rec = recs['edinburgh']
    sc = R.Scenario(thermal=R.Thermal(mode='ambient'), lvd_reconnect=0.0)
    t_env = np.full(len(rec.t_air), -5.0)
    o = R.run(rec, 'study', 800.0, 2.0, sc, t_env=t_env, two_pass=False)
    assert o[2][-1] < 0.25          # state of charge falls to the floor and stays there
    assert (o[0] > 0).mean() > 0.5


def test_lvd_hysteresis_lengthens_outages_not_shortens(recs):
    rec = recs['edinburgh']
    a = R.run(rec, 'pvgis', 600.0, 1.5, R.Scenario(thermal=R.Thermal(mode='none'), lvd_reconnect=0.0))
    b = R.run(rec, 'pvgis', 600.0, 1.5, R.Scenario(thermal=R.Thermal(mode='none'), lvd_reconnect=0.10))
    ma = R.annual_metrics(rec, a, 14.64); mb = R.annual_metrics(rec, b, 14.64)
    assert mb['events'].sum() <= ma['events'].sum()
    assert mb['longest_overall_h'] >= ma['longest_overall_h'] - 24


def test_backup_removes_outages(recs):
    from dataclasses import replace
    rec = recs['edinburgh']
    sc = replace(R.CENTRAL, backup_w=480.0, backup_min_h=2)
    o = R.run(rec, 'pvgis', 300.0, 1.0, sc)
    assert (o[0] > 0).sum() == 0
    assert o[5].sum() > 0


def test_bootstrap_index_is_seasonal(recs):
    rec = recs['southampton']
    pos, lab = R.seasonal_block_bootstrap(rec, 5, 10, seed=3)
    assert len(pos) == 5 * 8760 and len(lab) == 5 * 8760
    months = rec.index.month.values[pos]
    # first 31 days of every synthetic year are January, last 31 December
    for y in range(5):
        assert (months[y * 8760: y * 8760 + 31 * 24] == 1).all()
        assert (months[(y + 1) * 8760 - 31 * 24: (y + 1) * 8760] == 12).all()
