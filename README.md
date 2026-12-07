# IceBox: scene-based Sentinel-1 sea ice drift dataset

Builds training data for a U-Net that predicts 24 h sea ice drift from Sentinel-1 SAR, the observed drift of
the previous 24 h and the mean wind of the next 24 h. Every image is a single Sentinel-1 pass processed with
ESA SNAP. The pipeline and the data products are described in [docs/METHOD.md](docs/METHOD.md).

## Layout

| Path | Content |
|---|---|
| `00_check_environment.py` … `08_summary.py` | tasks of one run (usually one month), run in order |
| `09_year_summary.py` | coverage, progress and storage of all months of a year |
| `make_configs.py` | year configuration and twelve month configurations from one template |
| `src/icebox_step1/` | shared functions |
| `tests/` | pytest |
| `config/config_example.json` | all paths and parameters of a run |
| `graphs/` | SNAP graphs (per slice: noise removal; per pass: calibration and terrain correction) |
| `environment.yml` | conda-forge environment `icebox-sid` |

## Installation

ESA SNAP 14 (`gpt`, with the GETASSE30 DEM available offline on compute nodes) and a clone of
[SAR-Sea-Ice-Prediction](https://github.com/Alessimc/SAR-Sea-Ice-Prediction) next to this repository, whose
feature tracking and pattern matching code is used for the drift (`drift_code_dir` in the configuration).

## Inputs

- Sentinel-1 EW GRDM 1SDH slices (SAFE zip), in an archive with day folders `<sat>/<YYYY>/<MM>/<DD>/EW`
  or in a flat folder (`raw_dirs`)
- scene, pass and triplet catalogues (`catalogue_dir`)
- CARRA2 10 m wind analyses, GRIB files of 5 days (`carra2_dir`)
- gridded ice charts with `sic` classes (`icechart_file`)

## Running

```bash
cp config/config_example.json config/config.json      # then set the paths
python 00_check_environment.py config/config.json
python 01_scene_catalogue.py config/config.json
python 02_passes_triplets.py config/config.json
python 03_locate_raw.py config/config.json
python 04_snap_passes.py config/config.json
python 05_carra2_wind.py config/config.json
python 06_stacks.py config/config.json
python 07_chips.py config/config.json
python 08_summary.py config/config.json
```

### A whole year

```bash
python make_configs.py config/config.json 2019              # writes config/2019/
python 09_year_summary.py config/2019/config_2019.json      # coverage and storage estimate, any time
```

## Outputs

- `06_stacks/<id>_stack.tif`: one stack per triplet on EPSG:3413 at 100 m over the common area of the three
  passes (13 bands: SAR, incidence angle, past and future drift, future wind, validity masks, distances to
  the nearest drift vector)
- `07_chips/chips/<id>/<chip>.tif`: 1024 × 1024 training chips with 7 inputs and 2 targets, and
  `chips_index.csv` with every candidate and the reason for rejection
- `08_summary/`: per-month tables, report and figures

Velocities are in m/s with u along the image columns and v down the rows.
