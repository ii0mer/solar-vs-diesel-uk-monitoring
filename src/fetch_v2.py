"""Fetch the v2.0 inputs: PVGIS 5.3 hourly series (PVGIS-SARAH3, 2005-2023)
and TMYs for the six revision sites, with and without the PVGIS terrain
horizon.

    python -m src.fetch_v2

Requests (https://re.jrc.ec.europa.eu/api/v5_3/seriescalc):
    raddatabase=PVGIS-SARAH3, startyear=2005, endyear=2023, pvcalculation=1,
    peakpower=1, loss=0, trackingtype=0, angle=<latitude>, aspect=0,
    pvtechchoice=crystSi, mountingplace=free, usehorizon=0|1, components=1
and the TMY (https://re.jrc.ec.europa.eu/api/v5_3/tmy, usehorizon=0|1).
Files land in data/pvgis_v2/. Requires network access to re.jrc.ec.europa.eu.
"""
from __future__ import annotations
import pathlib
import sys
import time

import requests

OUT = pathlib.Path(__file__).resolve().parents[1] / 'data' / 'pvgis_v2'
BASE = 'https://re.jrc.ec.europa.eu/api/v5_3'

SITES_V2 = {
    # key: (lat, lon)
    'southampton': (50.9097, -1.4044),
    'birmingham': (52.4862, -1.8904),
    'liverpool': (53.4084, -2.9916),
    'edinburgh': (55.9533, -3.1883),
    'eskdalemuir': (55.3110, -3.2060),   # Met Office Eskdalemuir Observatory, upland
    'lerwick': (60.1390, -1.1830),       # Met Office Lerwick Observatory, Shetland
}


def _get(url, params, path, min_bytes):
    for attempt in range(1, 6):
        try:
            r = requests.get(url, params=params, timeout=300)
            if r.status_code == 200 and len(r.content) > min_bytes:
                path.write_bytes(r.content)
                print(f'  ok {path.name} {len(r.content)/1e6:.1f} MB', flush=True)
                return True
            print(f'  {path.name}: HTTP {r.status_code}, {len(r.content)} bytes; retry', flush=True)
        except Exception as e:      # noqa: BLE001
            print(f'  {path.name}: {e}; retry', flush=True)
        time.sleep(10 * attempt)
    return False


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    ok = True
    for key, (lat, lon) in SITES_V2.items():
        for hz in (0, 1):
            tag = '' if hz == 0 else '_horizon'
            p = OUT / f'{key}_sarah3_2005_2023{tag}.csv'
            if not p.exists():
                ok &= _get(f'{BASE}/seriescalc', dict(
                    lat=lat, lon=lon, raddatabase='PVGIS-SARAH3', startyear=2005, endyear=2023,
                    pvcalculation=1, peakpower=1, loss=0, trackingtype=0, angle=round(lat, 2),
                    aspect=0, pvtechchoice='crystSi', mountingplace='free', usehorizon=hz,
                    components=1, outputformat='csv'), p, 1_000_000)
            p = OUT / f'{key}_tmy{tag}.csv'
            if not p.exists():
                ok &= _get(f'{BASE}/tmy', dict(lat=lat, lon=lon, usehorizon=hz, outputformat='csv'),
                           p, 100_000)
            # horizontal-plane series (GHI) for the ground-station comparison
            p = OUT / f'{key}_sarah3_2005_2023_ghi.csv'
            if not p.exists() and hz == 0:
                ok &= _get(f'{BASE}/seriescalc', dict(
                    lat=lat, lon=lon, raddatabase='PVGIS-SARAH3', startyear=2005, endyear=2023,
                    pvcalculation=0, angle=0, aspect=0, usehorizon=0, components=1,
                    outputformat='csv'), p, 1_000_000)
    if not ok:
        sys.exit('some downloads failed; re-run')


if __name__ == '__main__':
    main()
