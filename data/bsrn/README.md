# BSRN measurements (not redistributed)

The test against measurements uses one-minute global, direct-normal and diffuse irradiance from the two UK stations of
the Baseline Surface Radiation Network (BSRN), January 2005 to July 2017:

- Lerwick (station LER): doi:10.1594/PANGAEA.945264
- Camborne (station CAM): doi:10.1594/PANGAEA.945262

The data are released for bona fide research under the BSRN data release guidelines
(https://bsrn.awi.de/data/conditions-of-data-release), which do not allow them to be passed on. Download the monthly
`*_radiation_YYYY-MM.tab` files from PANGAEA into two folders and convert them:

```bash
python -I tools/bsrn_hourly.py <folder with LER files> 60.13891 -1.18466 80 11 data/bsrn/lerwick_bsrn_hourly.csv
python -I tools/bsrn_hourly.py <folder with CAM files> 50.21666 -5.31666 88 10 data/bsrn/camborne_bsrn_hourly.csv
python -m src.bsrn_validation data/bsrn
python -m src.figdata_v2 data/bsrn
```

The fifth argument is the minute of the PVGIS hourly time stamp at the station. The default screen is the BSRN Global
Network recommended QC tests V2.0 (Long and Dutton); `basic` and `bsrn+trk` as a seventh argument give the two
variants of the sensitivity analysis (`python -m src.bsrn_validation data/bsrn basic=<dir> tracker=<dir>`).

The statistics derived from the measurements are committed in `results/v2/validation_bsrn.json`,
`validation_components.json`, `validation_qc_sensitivity.json` and `figdata.json`.
