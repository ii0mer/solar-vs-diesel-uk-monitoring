# Met Office historic station data

`lerwickdata.txt` and `eskdalemuirdata.txt` are the monthly historic station
series published by the Met Office (mean daily maximum and minimum
temperature, days of air frost, rainfall, sunshine), downloaded on
10 December 2026 from

    https://www.metoffice.gov.uk/pub/data/weather/uk/climate/stationdata/lerwickdata.txt
    https://www.metoffice.gov.uk/pub/data/weather/uk/climate/stationdata/eskdalemuirdata.txt

They contain public sector information licensed under the Open Government
Licence v3.0 (© Crown copyright, Met Office). `python -m src.temperature_check`
compares them with the PVGIS air temperature used by the model.

The 1991-2020 station averages used for the four city sites are typed into
`src/temperature_check.py` from the Met Office "location-specific long-term
averages" pages, whose addresses are given there.
