# Method

## Pipeline

| Task | Script | What it does |
|---|---|---|
| 00 | `00_check_environment.py` | packages, SNAP, drift code, inputs, writable output folder |
| 01 | `01_scene_catalogue.py` | Sentinel-1 EW GRDM 1SDH scenes in the search box (lon 27–46°E, lat 81.6–83.95°N) for the period plus one day |
| 02 | `02_passes_triplets.py` | passes (slices of one datatake) and triplets t−24 h, t, t+24 h whose common area holds at least one chip; a triplet belongs to the month of t |
| 03 | `03_locate_raw.py` | the raw slice files of every triplet; missing slices are listed |
| 04 | `04_snap_passes.py` | per slice border and thermal noise removal, slice assembly, calibration to γ⁰ and terrain correction (GETASSE30) to EPSG:3413 at 100 m |
| 05 | `05_carra2_wind.py` | mean of the 8 CARRA2 10 m wind analyses starting at the one nearest t, rotated from grid-relative to EPSG:3413 axes |
| 06 | `06_stacks.py` | common area of the three passes, drift t → t−24 and t → t+24, wind and ice-chart mask on that grid |
| 07 | `07_chips.py` | non-overlapping fully valid 1024 × 1024 chips that pass the vector and ice-chart rules |
| 08 | `08_summary.py` | per-month statistics, checks and figures |
| 09 | `09_year_summary.py` | coverage, progress and storage of a year |

### Ice-chart rule

A chip is kept only if every pixel has a sea ice concentration above 25 % (classes 25 < SIC ≤ 100) on the
charts nearest to all three dates. Land, open water, very open drift ice and pixels without a chart value fail.

### Bands

Stack (13 bands): `sar_hh_gamma0`, `sar_hv_gamma0`, `incidence_angle_deg`, `past_drift_u_m_s`,
`past_drift_v_m_s`, `future_wind_u_m_s`, `future_wind_v_m_s`, `future_drift_u_m_s`, `future_drift_v_m_s`,
`valid_sar`, `icechart_ok`, `past_dist_to_vector_km`, `future_dist_to_vector_km`.

Chip (9 bands): the 7 inputs (HH, HV, incidence angle, past drift u/v, future wind u/v) and the 2 targets
(future drift u/v). SAR is linear γ⁰; conversion to dB and normalisation are part of the model input
pipeline. Velocities are in m/s with u along the image columns and v down the rows, for wind and drift alike.
