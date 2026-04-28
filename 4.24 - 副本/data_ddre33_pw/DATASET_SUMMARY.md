# DDRE-33 PV/Wind Training Dataset

- Source directory: `C:\Users\20347\Desktop\项目一\4.24\33节点pw发电`
- Base data directory: `data`
- Scenario selection: `mean`
- Rows: `16224`
- Output schema: same as `data/34_node_time_series.csv`
- Power convention: CSV values are kW; DDRE actual MW values are multiplied by 1000.

## Renewable Mapping

|   node | type   | source_file             |   mean_mw |   max_mw |   energy_mwh |
|-------:|:-------|:------------------------|----------:|---------:|-------------:|
|     18 | PV     | node_18_PV_actual.csv   | 0.0581965 | 0.362406 |      236.045 |
|     22 | wind   | node_22_wind_actual.csv | 0.0388441 | 0.185738 |      157.552 |
|     25 | wind   | node_25_wind_actual.csv | 0.0289656 | 0.126878 |      117.484 |
|     33 | PV     | node_33_PV_actual.csv   | 0.0872568 | 0.548935 |      353.914 |

## Aggregate Checks

- Load MW min/mean/max: 2.3181 / 4.3931 / 7.8652
- Renewable MW min/mean/max: 0.0051 / 0.2133 / 1.0425
- Renewable surplus steps: 0
- Renewable surplus ratio: 0.00%