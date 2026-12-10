"""BSRN 1-min basic radiation measurements -> hourly series on the PVGIS
time stamps (run with python -I; paths as arguments).

usage: bsrn_hourly.py <dir with *_radiation_YYYY-MM.tab> <lat> <lon> <alt_m> <stamp_minute> <out.csv>

Quality control: BSRN 'physically possible' limits (Long & Dutton):
  GHI: -4 .. S0*1.5*mu0^1.2 + 100;  DIF: -4 .. S0*0.95*mu0^1.2 + 50;  DNI: -4 .. S0
Hourly value = mean of the 60 one-minute values centred on the PVGIS stamp
(HH:mm - 30 min .. HH:mm + 29 min); an hour is valid when at least 45
minutes are valid. Plane of array (tilt = latitude, due south): measured
direct normal x cos(incidence), Hay-Davies sky diffuse from the measured
diffuse, ground-reflected with albedo 0.20. Where the pyrheliometer value is
missing and global and diffuse are valid, DNI = (GHI - DIF)/cos(zenith) for
zenith < 84 deg.
"""
import sys, glob, os, io, re
import numpy as np
import pandas as pd
import pvlib

src, lat, lon, alt, stamp_min, out = sys.argv[1], float(sys.argv[2]), float(sys.argv[3]), float(sys.argv[4]), int(sys.argv[5]), sys.argv[6]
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
raw_valid = {k: np.isfinite(v) for k, v in (('swd', swd), ('dir', dnr), ('dif', dif))}
swd[(swd < -4) | (swd > s0 * 1.5 * mu0 ** 1.2 + 100)] = np.nan
dif[(dif < -4) | (dif > s0 * 0.95 * mu0 ** 1.2 + 50)] = np.nan
dnr[(dnr < -4) | (dnr > s0)] = np.nan
swd = np.clip(swd, 0, None); dif = np.clip(dif, 0, None); dnr = np.clip(dnr, 0, None)
night = zen_true > 93.0
for a in (swd, dif, dnr):
    a[night & ~np.isfinite(a)] = 0.0          # missing night minutes carry no energy
# DNI fallback from global and diffuse
fb = ~np.isfinite(dnr) & np.isfinite(swd) & np.isfinite(dif) & (zen_true < 84.0)
dnr_use = dnr.copy()
dnr_use[fb] = np.clip((swd[fb] - dif[fb]) / np.cos(np.radians(zen_true[fb])), 0, s0[fb])
# diffuse fallback from global and direct
fb2 = ~np.isfinite(dif) & np.isfinite(swd) & np.isfinite(dnr)
dif_use = dif.copy()
dif_use[fb2] = np.clip(swd[fb2] - dnr[fb2] * mu0[fb2], 0, None)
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
                  'day': (zen_true < 90.0).astype(float)}, index=d.index)
m['poa_ok'] = (np.isfinite(poa_dir) & np.isfinite(sky) & np.isfinite(grd)).astype(float)
m['ghi_ok'] = np.isfinite(swd).astype(float)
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
yr = agg.groupby(agg.index.year)
print(pd.DataFrame({'hours': yr.size(), 'ghi_valid_%': (yr['ghi_valid'].mean() * 100).round(1),
                    'poa_valid_%': (yr['poa_valid'].mean() * 100).round(1),
                    'ghi_kwh_m2': (yr['ghi'].sum() / 1000).round(0)}).to_string())
