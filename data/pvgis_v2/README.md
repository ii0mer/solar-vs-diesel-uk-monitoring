# PVGIS 5.3 series for v2.0

Hourly series 2005-2023 from the Photovoltaic Geographical Information System (PVGIS) 5.3, radiation database
PVGIS-SARAH3, downloaded in December 2026 with `python -m src.fetch_v2`, gzip-compressed:

- `<site>_sarah3_2005_2023[_horizon][_tilt15].csv.gz`: plane-of-array components, sun elevation, air temperature,
  wind speed and PVGIS PV power for a south-facing crystalline-silicon array tilted at the site latitude (or 15 degrees
  steeper), with or without the terrain horizon;
- `<site>_tmy[_horizon].csv.gz`: the PVGIS typical meteorological year and the months it selects;
- `<station>_{sarah3,sarah2,era5}_..._ghi.csv.gz`: horizontal-plane series at Lerwick and Camborne for the comparison
  with measurements.

Sites: Southampton, Birmingham, Liverpool, Eskdalemuir, Edinburgh, Lerwick; Camborne is a measurement station only.
PVGIS data (c) European Union, 2001-2026.
