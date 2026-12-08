# U-Net drift forecast

A U-Net predicts the 24 h drift t → t+24 h of every chip from the SAR image at t, the drift of the previous
24 h and the mean wind of the next 24 h. Tasks 10–17 run on the chips of Stage 1 (tasks 00–07) and need the
`icebox-unet` environment (`environment_unet.yml`, PyTorch with CUDA). All settings of an experiment are in
one configuration; `config/unet_example.json` is the setup used for the 2019 results.

## Tasks

| Task | Script | What it does |
|---|---|---|
| 10 | `10_unet_data.py` | chip table and split, wind factor, normalisation statistics |
| 11 | `11_unet_train.py` | training with early stopping on the validation loss |
| 12 | `12_unet_evaluate.py` | metrics against persistence and the wind baseline |
| 13 | `13_chip_vectors.py` | tracked vectors and land / open-water distances of every chip (Stage 1 environment) |
| 14 | `14_figures.py` | retrieval, buoy validation, model comparison and prediction-case figures |
| 15 | `15_wind_days.py` | CARRA2 wind for days 1–3 after t (Stage 1 environment) |
| 16 | `16_trajectories.py` | 1- to 3-day forecasts scored against LIMoSAT ice trajectories |
| 17 | `17_scene.py` | whole-scene forecast, chip locator and choice of case chips |

```bash
python 10_unet_data.py config/unet.json
python 11_unet_train.py config/unet.json            # --max-steps 20 --epochs 1 for a quick check
python 12_unet_evaluate.py config/unet.json --split test
python 13_chip_vectors.py config/unet.json --icechart ICECHARTS.nc
python 15_wind_days.py config/unet.json --stage1-config config/2019/config_2019.json
python 16_trajectories.py config/unet.json --limosat LIMOSAT_DIR --stage1-config config/2019/config_2019.json
python 17_scene.py config/unet.json pick
python 17_scene.py config/unet.json scene --trip TRIP_ID --stage1-config config/2019/config_2019.json
```

Outputs go to `<output_dir>/<experiment>/`, except task 13, which writes next to the chips.

## Inputs and target

| Band | Preprocessing |
|---|---|
| HH, HV γ⁰ | dB, clipped to `sar_db_bounds` (HH −18.88 to −7.12 dB, HV −34.88 to −17.88 dB) |
| incidence angle | as is |
| past drift u, v (t−24 h → t) | m/s |
| future wind u, v (t → t+24 h) | m/s |

Every band is standardised with the mean and standard deviation of the training chips; missing pixels are set
to 0 after standardisation and left out of the loss. `inputs` in the configuration selects a subset of the seven
bands.

With `"target": "drift"` the network predicts the drift. With `"target": "wind_residual"` it predicts
drift − a·wind, where a is a complex wind factor (speed ratio and turning angle) fitted on the training chips,
and a·wind is added back to the output. With `"target_source": "vectors"` the loss is computed at the tracked
vectors of task 13 only instead of on the interpolated field.

## Split

`"mode": "blocks"` cuts every month into one block of consecutive days per split (`fractions`, 0.7 / 0.15 /
0.15), with `"rotate": true` changing the block order from month to month. Wherever the split changes from one
day to the next, `gap_days` days are left out, taken from the training block. All chips of a day are in the same
split. Without `mode`, `split` lists the months (or years) of each split.

## Model and training

U-Net with `depth` down-sampling levels (two 3 × 3 convolutions with group normalisation and ReLU per
level, max pooling, transposed convolutions and skip connections), `base` channels at the first level; 4 levels and
16 channels give 1.9 M parameters. Adam with learning rate `lr`, batch `batch_size`, bf16 mixed precision.
The learning rate is multiplied by `lr_factor` after `lr_patience` epochs without improvement of the validation
loss, and training stops after `patience` such epochs. The loss is the MSE of u and v; `div_weight` > 0 adds an
L1 penalty on divergence where the target divergence is strongest.

## Evaluation

Baselines: persistence (the past drift as forecast), the wind baseline drift = a·wind, and no motion. Skill is
1 − MSE / MSE of persistence, with the MSE pooled over all valid pixels of all chips of the split. Task 12 also
reports metrics per chip and month, at the tracked vectors only, by regime (distance to land and open water,
wind speed, deformation) and for divergence and shear on 12.8 km blocks.

Task 16 rolls the U-Net forward three days: day 1 uses the chip inputs; day k + 1 uses the SAR images moved by
the day-k forecast, the day-k forecast as past drift and the CARRA2 wind of day k + 1 (task 15). LIMoSAT
features observed within 3 h of t inside a chip are moved through each method’s daily fields in 24 h steps and
compared with their positions at t + 24, 48 and 72 h, interpolated linearly between observations at most 30 h
apart and only after direct, unflagged displacements. Features that leave the chip are dropped for all methods.

Task 17 runs the U-Net over a whole stack in 1024 px windows that overlap by 256 px, blending them with weights
that fall off linearly towards each window’s edge.
