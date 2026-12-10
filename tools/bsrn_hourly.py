"""BSRN 1-min basic radiation measurements -> hourly series on the PVGIS
time stamps (run with python -I; paths as arguments).

usage: bsrn_hourly.py <dir with *_radiation_YYYY-MM.tab> <lat> <lon> <alt_m> <stamp_minute> <out.csv> [qc] [fallback_zenith]

qc (default ``bsrn``):
  basic     'physically possible' limits only (the screen of the first v2.0 runs);
  bsrn      the BSRN Global Network recommended QC tests V2.0 (Long & Dutton):
            physically possible limits, extremely rare limits and the two
            comparison tests, minute by minute;
  bsrn+trk  as ``bsrn`` plus the 'tracker off' test of QCRad (Long & Shi, 2008)
            with the clear-sky power law fitted to the station's own clear minutes.

Limits (mu0 = cos(zenith), Sa = extraterrestrial normal irradiance):
  physically possible  GHI -4 .. 1.5*Sa*mu0^1.2 + 100;  DIF -4 .. 0.95*Sa*mu0^1.2 + 50;  DNI -4 .. Sa
  extremely rare       GHI -2 .. 1.2*Sa*mu0^1.2 + 50;   DIF -2 .. 0.75*Sa*mu0^1.2 + 30;  DNI -2 .. 0.95*Sa*mu0^0.2 + 10
  closure              GHI/(DIF + DNI*mu0) within 8% of 1 (zenith < 75 deg) or 15% (75-93 deg), sum > 50 W/m2
                       -> all three components rejected
  diffuse ratio        DIF/GHI < 1.05 (zenith < 75 deg) or < 1.10 (75-93 deg), GHI > 50 W/m2
                       -> global and diffuse rejected
  tracker off          DIF > 50 W/m2, Sum/ClrSW > 0.85 and DIF/Sum > 0.85 (Global in place of Sum where the sum is
                       missing), ClrSW = a*(Sa/1361)*mu0^b -> direct and diffuse rejected

Hourly value = mean of the 60 one-minute values centred on the PVGIS stamp
(HH:mm - 30 min .. HH:mm + 29 min); an hour is valid when at least 45
minutes are valid. Plane of array (tilt = latitude, due south): measured
direct normal x cos(incidence), Hay-Davies sky diffuse from the measured
diffuse, ground-reflected with albedo 0.20. Where the pyrheliometer value is
missing and global and diffuse are valid, DNI = (GHI - DIF)/cos(zenith) for
zenith < fallback_zenith (default 75 deg; 0 = never; the first v2.0 runs used 84).
A sidecar <out.csv>.qc.json records the number of minutes rejected by each test.

The BSRN files are not redistributed with this repository (BSRN data release
guidelines); download them from PANGAEA (doi:10.1594/PANGAEA.945264 Lerwick,
doi:10.1594/PANGAEA.945262 Camborne).
"""
import sys, glob, os, io, re, json
import numpy as np
import pandas as pd
import pvlib

src, lat, lon, alt, stamp_min, out = sys.argv[1], float(sys.argv[2]), float(sys.argv[3]), float(sys.argv[4]), int(sys.argv[5]), sys.argv[6]
qc = sys.argv[7] if len(sys.argv) > 7 else 'bsrn'
fb_zen = float(sys.argv[8]) if len(sys.argv) > 8 else 75.0
assert qc in ('basic', 'bsrn', 'bsrn+trk'), qc
S0_MEAN = 1361.0

files = sorted(glob.glob(os.path.join(src, '*_radiation_20*.tab')))
frames = []
for f in files:
    ym = re.search(r'(\d{4})-(\d{2})\.tab$', f)
    y = int(ym.group(1))
    if y < 2005:
        continue
    with open(f, 'r', encoding='utf-8', errors='ignore') as fh:
        lines = fh.read().splitlines()
    i = next(k for k, l in enumerate(lines) if l.strip() == '*/')
    df = pd.read_csv(io.StringIO('\n'.join(lines[i + 1:])), sep='\t')
    cols = {}
    for c in df.columns:
        if c.startswith('Date/Time'): cols[c] = 'time'
        elif c.startswith('SWD [') and 'swd' not in cols.values(): cols[c] = 'swd'
        elif c.startswith('DIR [') and 'dir' not in cols.values(): cols[c] = 'dir'
        elif c.startswith('DIF [') and 'dif' not in cols.values(): cols[c] = 'dif'
    df = df.rename(columns=cols)
    keep = [c for c in ('time', 'swd', 'dir', 'dif') if c in df.columns]
    df = df[keep]
    for c in ('swd', 'dir', 'dif'):
        if c not in df.columns:
            df[c] = np.nan
    frames.append(df)
d = pd.concat(frames, ignore_index=True)
d['time'] = pd.to_datetime(d['time'], utc=True, errors='coerce')
print('unparsed rows', int(d['time'].isna().sum()))
d = d.dropna(subset=['time']).drop_duplicates('time').set_index('time').sort_index()
full = pd.date_range(d.index[0].floor('D'), d.index[-1].ceil('D') - pd.Timedelta(minutes=1), freq='min', tz='UTC')
d = d.reindex(full)
print('minutes', len(d), 'from', d.index[0], 'to', d.index[-1], flush=True)

# solar geometry at the middle of each minute
t = d.index + pd.Timedelta(seconds=30)
sp = pvlib.solarposition.ephemeris(t, lat, lon)
zen = sp['apparent_zenith'].values
zen_true = sp['zenith'].values
az = sp['azimuth'].values
mu0 = np.clip(np.cos(np.radians(zen_true)), 0.0, None)
s0 = pvlib.irradiance.get_extra_radiation(d.index).values
swd, dnr, dif = d['swd'].values.astype(float), d['dir'].values.astype(float), d['dif'].values.astype(float)
day = zen_true < 90.0
flags = {'qc': qc, 'fallback_zenith_deg': fb_zen, 'daytime_minutes': int(day.sum()),
         'daytime_minutes_with_global': int((day & np.isfinite(swd)).sum()),
         'daytime_minutes_with_three_components': int((day & np.isfinite(swd) & np.isfinite(dnr) & np.isfinite(dif)).sum())}

# 1. physically possible limits
p1 = (swd < -4) | (swd > s0 * 1.5 * mu0 ** 1.2 + 100)
p2 = (dif < -4) | (dif > s0 * 0.95 * mu0 ** 1.2 + 50)
p3 = (dnr < -4) | (dnr > s0)
flags['physically_possible'] = int((p1 | p2 | p3).sum())
swd[p1] = np.nan; dif[p2] = np.nan; dnr[p3] = np.nan

if qc in ('bsrn', 'bsrn+trk'):
    # 2. extremely rare limits
    e1 = (swd < -2) | (swd > s0 * 1.2 * mu0 ** 1.2 + 50)
    e2 = (dif < -2) | (dif > s0 * 0.75 * mu0 ** 1.2 + 30)
    e3 = (dnr < -2) | (dnr > s0 * 0.95 * mu0 ** 0.2 + 10)
    flags['extremely_rare'] = int((e1 | e2 | e3).sum())
    swd[e1] = np.nan; dif[e2] = np.nan; dnr[e3] = np.nan
    # 3. comparison tests
    lo = zen_true < 75.0
    hi = (zen_true >= 75.0) & (zen_true < 93.0)
    ssum = dif + dnr * mu0
    with np.errstate(divide='ignore', invalid='ignore'):
        ratio = swd / ssum
        dr = dif / swd
    cf = np.isfinite(ratio) & (ssum > 50) & ((lo & (np.abs(ratio - 1) > 0.08)) | (hi & (np.abs(ratio - 1) > 0.15)))
    df_ = np.isfinite(dr) & (swd > 50) & ((lo & (dr >= 1.05)) | (hi & (dr >= 1.10)))
    flags['closure_testable'] = int((np.isfinite(ratio) & (ssum > 50) & (lo | hi)).sum())
    flags['closure'] = int(cf.sum())
    flags['diffuse_ratio_testable'] = int((np.isfinite(dr) & (swd > 50) & (lo | hi)).sum())
    flags['diffuse_ratio'] = int(df_.sum())
    swd[cf | df_] = np.nan
    dif[cf | df_] = np.nan
    dnr[cf] = np.nan

if qc == 'bsrn+trk':
    # 4. tracker-off test; clear-sky power law fitted to clear minutes of the station
    ok3 = np.isfinite(swd) & np.isfinite(dnr) & np.isfinite(dif)
    ssum = dif + dnr * mu0
    with np.errstate(divide='ignore', invalid='ignore'):
        clear = ok3 & (ssum > 50) & (zen_true < 80.0) & (dif / np.where(swd > 0, swd, np.nan) < 0.25)
    b_fit, loga = np.polyfit(np.log(mu0[clear]), np.log(swd[clear] * S0_MEAN / s0[clear]), 1)
    a_fit = float(np.exp(loga))
    clrsw = a_fit * s0 / S0_MEAN * mu0 ** b_fit
    ref = np.where(np.isfinite(ssum), ssum, swd)
    with np.errstate(divide='ignore', invalid='ignore'):
        tr = np.isfinite(ref) & np.isfinite(dif) & (dif > 50) & (ref / clrsw > 0.85) & (dif / ref > 0.85)
    flags['clear_sky_fit'] = {'a_w_m2': a_fit, 'b': float(b_fit), 'clear_minutes': int(clear.sum())}
    flags['tracker_off'] = int(tr.sum())
    dif[tr] = np.nan
    dnr[tr] = np.nan

swd = np.clip(swd, 0, None); dif = np.clip(dif, 0, None); dnr = np.clip(dnr, 0, None)
night = zen_true > 93.0
for a in (swd, dif, dnr):
    a[night & ~np.isfinite(a)] = 0.0          # missing night minutes carry no energy
# DNI fallback from global and diffuse
fb = ~np.isfinite(dnr) & np.isfinite(swd) & np.isfinite(dif) & (zen_true < fb_zen)
dnr_use = dnr.copy()
dnr_use[fb] = np.clip((swd[fb] - dif[fb]) / np.cos(np.radians(zen_true[fb])), 0, s0[fb])
flags['dni_from_global_minus_diffuse_daytime_minutes'] = int((fb & day).sum())
# diffuse fallback from global and direct
fb2 = ~np.isfinite(dif) & np.isfinite(swd) & np.isfinite(dnr)
dif_use = dif.copy()
dif_use[fb2] = np.clip(swd[fb2] - dnr[fb2] * mu0[fb2], 0, None)
flags['diffuse_from_global_minus_direct_daytime_minutes'] = int((fb2 & day).sum())
ghi_sum = dnr_use * mu0 + dif_use

tilt = lat
aoi = pvlib.irradiance.aoi(tilt, 180.0, zen, az)
cos_aoi = np.clip(np.cos(np.radians(aoi)), 0, None)
poa_dir = dnr_use * cos_aoi
poa_dir[zen > 90.0] = 0.0
sky = pvlib.irradiance.haydavies(tilt, 180.0, dif_use, dnr_use, s0, solar_zenith=zen, solar_azimuth=az)
sky = np.clip(np.nan_to_num(np.asarray(sky, dtype=float), nan=np.nan), 0, None)
ghi_for_ground = np.where(np.isfinite(swd), swd, ghi_sum)
grd = ghi_for_ground * 0.20 * (1 - np.cos(np.radians(tilt))) / 2.0

m = pd.DataFrame({'ghi': swd, 'ghi_sum': ghi_sum, 'dni': dnr_use, 'dhi': dif_use,
                  'poa_direct': poa_dir, 'poa_sky_diffuse': sky, 'poa_ground_diffuse': grd,
                  'day': day.astype(float)}, index=d.index)
m['poa_ok'] = (np.isfinite(poa_dir) & np.isfinite(sky) & np.isfinite(grd)).astype(float)
m['ghi_ok'] = np.isfinite(swd).astype(float)
flags['daytime_minutes_with_array_plane_value'] = int((day & (m['poa_ok'].values > 0)).sum())
# hour windows centred on the PVGIS stamp
shift = pd.Timedelta(minutes=30 - stamp_min)
grp = (m.index + shift).floor('h')
agg = m.groupby(grp).agg(ghi=('ghi', 'mean'), ghi_sum=('ghi_sum', 'mean'), dni=('dni', 'mean'), dhi=('dhi', 'mean'),
                         poa_direct=('poa_direct', 'mean'), poa_sky_diffuse=('poa_sky_diffuse', 'mean'),
                         poa_ground_diffuse=('poa_ground_diffuse', 'mean'),
                         n_ghi=('ghi_ok', 'sum'), n_poa=('poa_ok', 'sum'), n=('day', 'size'), day_min=('day', 'sum'))
agg.index = agg.index + pd.Timedelta(minutes=stamp_min)
agg['ghi_valid'] = (agg['n_ghi'] >= 45) & (agg['n'] == 60)
agg['poa_valid'] = (agg['n_poa'] >= 45) & (agg['n'] == 60)
agg.index.name = 'time'
agg.round(3).to_csv(out)
flags['hours'] = int(len(agg)); flags['hours_ghi_valid'] = int(agg['ghi_valid'].sum()); flags['hours_poa_valid'] = int(agg['poa_valid'].sum())
flags['first_minute'] = str(d.index[0]); flags['last_minute'] = str(d.index[-1])
with open(out + '.qc.json', 'w') as fh:
    json.dump(flags, fh, indent=1)
print(json.dumps(flags))
yr = agg.groupby(agg.index.year)
print(pd.DataFrame({'hours': yr.size(), 'ghi_valid_%': (yr['ghi_valid'].mean() * 100).round(1),
                    'poa_valid_%': (yr['poa_valid'].mean() * 100).round(1),
                    'ghi_kwh_m2': (yr['ghi'].sum() / 1000).round(0)}).to_string())
