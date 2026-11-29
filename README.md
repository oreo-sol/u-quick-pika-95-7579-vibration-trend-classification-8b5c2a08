# Vibration Trend Classification and Onset Estimation

[![make.fun bounty](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08.svg)](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)
[![rank](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/oreo-sol/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/rank.svg)](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)
[![reward](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/oreo-sol/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/reward.svg)](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)

Entry for make.fun's [Vibration Trend Classification and Onset Estimation](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08) bounty ($20).

## What it does

`main.py` (Python 3.13, standard library only) reads one irregularly sampled
vibration series and classifies its trend as `sustained_rise`, `step_stable`,
`spike_recovery`, `no_change`, or `insufficient_data`, estimating the onset
time of any change. It works in the log domain with a robust changepoint
classifier: a floor/active split for low inactive readings, a glitch filter
for isolated sensor spikes, a binned log-median two-segment fit (flat
baseline, then a line) with a spike scan, walk-back onset estimation, and
the explicit A/B/C insufficient-data rules. Dev examples: 8/8, onsets within
0.61 days.

## How to run

```sh
MAKEFUN_INPUT_DIR=/input MAKEFUN_OUTPUT_DIR=/output python3 main.py
```

It reads every `.in` file in `MAKEFUN_INPUT_DIR` (one UTF-8 JSON line:
`{"timestamps": [...], "values": [...]}`) and writes the matching `.out`
file in `MAKEFUN_OUTPUT_DIR` (one UTF-8 JSON line:
`{"label": ..., "onset_time": ...}`, same stem). Defaults are `/input` and
`/output`. Runtime is ~80 ms per case (cap 1.2 s), deterministic: two runs
write byte-identical output.
