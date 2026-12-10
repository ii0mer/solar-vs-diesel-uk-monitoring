"""Revision engine (v2.0): hourly PV-battery(-backup) simulation with a
battery-enclosure thermal node, temperature-dependent charge acceptance,
low-temperature capacity, a low-voltage disconnect (LVD) with reconnect
hysteresis, and an optional dispatchable backup source (genset or fuel
cell). Written for numba; every quantity is per hour (W x 1 h = Wh).

The v1.4.1 energy bucket (``multiyear._bucket_loop``) is the special case
``thermal_mode = 0`` (no temperature effects), ``lvd_reconnect = 0`` and
``backup_w = 0``; ``tests/test_engine.py`` checks that the two agree to
machine precision.

Thermal node (lumped, one capacitance C in J/K, conductance UA in W/K to
the environment temperature T_env, which is the 2 m air temperature for an
above-ground enclosure or the soil temperature at the burial depth for a
ground-coupled one):

    T(t+1) = T_env + (T(t) - T_env) * a + (Q / UA) * (1 - a),  a = exp(-UA*3600/C)

and, above ``t_vent_c``, a thermostatic vent that raises the conductance to
``ua_vent_w_per_k`` (summer overheating control). The internal heat is
Q = f_e * (load served) + battery conversion losses
+ heater power + solar gain (absorptance-area product x plane-of-array
irradiance, above-ground only). The electronics' dissipation enters only
when the load is served, so an outage also removes the heat that would
have warmed the enclosure.

LFP temperature behaviour (Section S2.4 of the revised supplement):
    - charge power limit  P_c,max(T) = c_rate(T) * C_nom, with c_rate = 0
      at or below ``t_block`` and ``c_low`` up to ``t_full``;
    - accessible usable energy fraction f(T), piecewise linear through
      (T_k, f_k) supplied by the caller (reversible capacity loss).
"""
from __future__ import annotations
import math
import numpy as np

try:
    from numba import njit
except Exception:                                   # pragma: no cover
    def njit(*a, **k):
        if a and callable(a[0]):
            return a[0]
        return lambda f: f


@njit(cache=True)
def _interp(x, xs, ys):
    n = xs.shape[0]
    if x <= xs[0]:
        return ys[0]
    if x >= xs[n - 1]:
        return ys[n - 1]
    for k in range(n - 1):
        if x <= xs[k + 1]:
            w = (x - xs[k]) / (xs[k + 1] - xs[k])
            return ys[k] + w * (ys[k + 1] - ys[k])
    return ys[n - 1]


@njit(cache=True)
def simulate(pv_wh, load_wh, t_env, g_poa,
             cap_wh, cap_nom_wh, dod, eta, self_dis, soc0,
             thermal_mode, c_j_per_k, ua_w_per_k, f_elec, solar_aa_m2, t0,
             ua_vent_w_per_k, t_vent_c,
             t_block, t_full, c_low, c_high, ft_x, ft_y,
             heater_w, heater_on_c, heater_off_c,
             lvd_reconnect,
             backup_w, backup_on_frac, backup_off_frac, backup_min_h,
             backup_blocked):
    """Run the hourly balance. Arrays: pv_wh, load_wh, t_env, g_poa, backup_blocked (uint8).

    thermal_mode: 0 none (no temperature effects), 1 battery at T_env
    (no enclosure dynamics; the v1 'ambient proxy'), 2 lumped enclosure node.

    Returns unmet, curtail, soc_frac, t_bat, backup_wh, backup_on (uint8),
    heater_wh, final_soc_wh, final_t.
    """
    n = pv_wh.shape[0]
    unmet = np.empty(n)
    curtail = np.empty(n)
    socf = np.empty(n)
    tbat = np.empty(n)
    bk_wh = np.zeros(n)
    bk_on = np.zeros(n, dtype=np.uint8)
    heat_wh = np.zeros(n)

    soc = soc0
    floor = cap_wh * (1.0 - dod)
    usable = cap_wh - floor
    T = t0
    a = 1.0
    a_v = 1.0
    if thermal_mode == 2:
        a = math.exp(-ua_w_per_k * 3600.0 / c_j_per_k)
        a_v = math.exp(-ua_vent_w_per_k * 3600.0 / c_j_per_k)
    disconnected = False
    running = False
    run_h = 0
    heater = False

    for i in range(n):
        # --- battery temperature at the start of the hour
        if thermal_mode == 1:
            T = t_env[i]
        tb = T if thermal_mode > 0 else 25.0

        # temperature-dependent limits
        if thermal_mode > 0:
            if tb <= t_block:
                crate = 0.0
            elif tb < t_full:
                crate = c_low
            else:
                crate = c_high
            fT = _interp(tb, ft_x, ft_y)
        else:
            crate = c_high
            fT = 1.0
        chg_max = crate * cap_nom_wh            # Wh into the cells this hour
        eff_floor = cap_wh - fT * usable        # accessible floor rises when cold

        soc *= (1.0 - self_dis)

        # --- heater (self-heating battery): powered by PV surplus only
        h_w = 0.0
        if heater_w > 0.0 and thermal_mode == 2:
            if heater:
                if tb >= heater_off_c:
                    heater = False
            elif tb <= heater_on_c:
                heater = True
        pv_avail = pv_wh[i]
        if heater:
            surplus0 = pv_avail - load_wh[i]
            if surplus0 > 0.0:
                h_w = heater_w if surplus0 > heater_w else surplus0
                pv_avail -= h_w
        heat_wh[i] = h_w

        # --- backup dispatch (hysteresis on accessible state of charge)
        bw = 0.0
        if backup_w > 0.0:
            acc = (soc - eff_floor) / usable if usable > 0 else 0.0
            if running:
                if (acc >= backup_off_frac and run_h >= backup_min_h) or backup_blocked[i] == 1:
                    running = False
                    run_h = 0
            elif acc <= backup_on_frac and backup_blocked[i] == 0:
                running = True
                run_h = 0
            if running:
                bw = backup_w
                run_h += 1
                bk_on[i] = 1

        # --- LVD state: reconnect only above floor + hysteresis
        if disconnected:
            if soc >= eff_floor + lvd_reconnect * usable or bw > 0.0:
                disconnected = False

        load = load_wh[i]
        served = 0.0
        loss_heat = 0.0
        src = pv_avail + bw                      # energy at the DC bus this hour
        if disconnected:
            # load off; all bus energy available for charging
            surplus = src
            deficit = 0.0
            un = load
        else:
            net = src - load
            if net >= 0.0:
                surplus = net
                deficit = 0.0
                served = load
                un = 0.0
            else:
                surplus = 0.0
                deficit = -net
                served = src
                un = 0.0

        # charge
        cur = 0.0
        bk_used = 0.0
        if surplus > 0.0:
            headroom = cap_wh - soc
            if headroom < 0.0:
                headroom = 0.0
            e_in = surplus
            lim = headroom / eta
            if e_in > lim:
                e_in = lim
            if e_in * eta > chg_max:
                e_in = chg_max / eta
            soc += e_in * eta
            loss_heat += e_in * (1.0 - eta)
            cur = surplus - e_in
            # spill: backup energy not stored is not produced (genset throttles);
            # attribute curtailment to PV first
            if bw > 0.0:
                pv_spill = cur
                if pv_spill > pv_avail:
                    pv_spill = pv_avail
                bk_used = bw - (cur - pv_spill)
                cur = pv_spill
            else:
                bk_used = 0.0
        else:
            bk_used = bw
        if bw > 0.0:
            bk_wh[i] = bk_used

        # discharge
        if deficit > 0.0:
            avail = (soc - eff_floor) * eta
            if avail < 0.0:
                avail = 0.0
            e_out = deficit if deficit < avail else avail
            soc -= e_out / eta
            loss_heat += e_out * (1.0 / eta - 1.0)
            served += e_out
            un = deficit - e_out
            if un > 1e-9:
                # LVD trips: load disconnected for the rest of the hour and
                # until the reconnect threshold is reached
                if lvd_reconnect > 0.0:
                    disconnected = True
        unmet[i] = un
        curtail[i] = cur
        socf[i] = soc / cap_wh

        # --- thermal update to the end of the hour
        if thermal_mode == 2:
            q = f_elec * served + loss_heat + h_w + solar_aa_m2 * g_poa[i]
            if T > t_vent_c and ua_vent_w_per_k > ua_w_per_k:
                # thermostatic vent open: higher conductance to ambient
                T = t_env[i] + (T - t_env[i]) * a_v + (q / ua_vent_w_per_k) * (1.0 - a_v)
            else:
                T = t_env[i] + (T - t_env[i]) * a + (q / ua_w_per_k) * (1.0 - a)
        tbat[i] = tb
    return unmet, curtail, socf, tbat, bk_wh, bk_on, heat_wh, soc, T


@njit(cache=True)
def soil_temperature(t_air, depths_m, alpha_m2_s, z_max=6.0, dz=0.05, spin_years=3):
    """Hourly soil temperature at ``depths_m`` from 1-D transient conduction
    (Crank-Nicolson, Thomas algorithm) driven by the hourly air temperature
    at the surface (Dirichlet; snow insulation and surface radiation are
    neglected, which is conservative for winter cold), zero flux at
    ``z_max``. The first ``spin_years`` x 8,760 hours of forcing are run
    first from a uniform profile at the record mean, then discarded."""
    nz = int(z_max / dz) + 1
    dt = 3600.0
    r = alpha_m2_s * dt / (dz * dz)
    n = t_air.shape[0]
    mean = 0.0
    for i in range(n):
        mean += t_air[i]
    mean /= n
    T = np.full(nz, mean)
    out = np.empty((n, depths_m.shape[0]))
    idx = np.empty(depths_m.shape[0], dtype=np.int64)
    for k in range(depths_m.shape[0]):
        idx[k] = int(round(depths_m[k] / dz))
    # tridiagonal coefficients (interior nodes 1..nz-1; node nz-1 zero-flux)
    m = nz - 1
    aa = np.full(m, -r / 2.0)
    bb = np.full(m, 1.0 + r)
    cc = np.full(m, -r / 2.0)
    cc[m - 1] = 0.0
    aa[m - 1] = -r                # ghost node for zero flux
    cp = np.empty(m)
    dp = np.empty(m)
    rhs = np.empty(m)
    spin = spin_years * 8760
    if spin > n:
        spin = n
    total = spin + n
    for step in range(total):
        j = step if step < spin else step - spin
        ts = t_air[j]
        # right-hand side
        for q in range(m):
            node = q + 1
            left = T[node - 1]
            if node == nz - 1:
                right = T[node - 1]
            else:
                right = T[node + 1]
            rhs[q] = (r / 2.0) * left + (1.0 - r) * T[node] + (r / 2.0) * right
        rhs[0] += (r / 2.0) * ts           # new surface value
        # Thomas
        cp[0] = cc[0] / bb[0]
        dp[0] = rhs[0] / bb[0]
        for q in range(1, m):
            den = bb[q] - aa[q] * cp[q - 1]
            cp[q] = cc[q] / den
            dp[q] = (rhs[q] - aa[q] * dp[q - 1]) / den
        T[m] = dp[m - 1]
        for q in range(m - 2, -1, -1):
            T[q + 1] = dp[q] - cp[q] * T[q + 2]
        T[0] = ts
        if step >= spin:
            for k in range(depths_m.shape[0]):
                out[step - spin, k] = T[idx[k]]
    return out


@njit(cache=True)
def outage_stats(unmet, year_id, n_years):
    """Per-year unmet hours, EENS (Wh), outage events and longest
    continuous outage (h); events that straddle a year boundary are
    attributed to the year in which they start. Also returns the overall
    longest outage."""
    hours = np.zeros(n_years)
    eens = np.zeros(n_years)
    events = np.zeros(n_years)
    longest = np.zeros(n_years)
    run = 0
    start_year = 0
    overall = 0
    for i in range(unmet.shape[0]):
        y = year_id[i]
        if unmet[i] > 1e-9:
            hours[y] += 1.0
            eens[y] += unmet[i]
            if run == 0:
                events[y] += 1.0
                start_year = y
            run += 1
            if run > longest[start_year]:
                longest[start_year] = run
            if run > overall:
                overall = run
        else:
            run = 0
    return hours, eens, events, longest, overall
