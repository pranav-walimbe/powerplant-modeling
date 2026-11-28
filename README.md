<h1 align="center">Detecting Changes in Power Plant NO<sub>x</sub> Emissions Using Deep Learning and TEMPO Satellite Imagery</h1>

<p align="center">Pranav Walimbe · Hikari Murayama · Ron Cohen</p>

<p align="center">
  <a href="https://eartharxiv.org/repository/view/15747/">
    <img src="https://img.shields.io/badge/EarthArXiv-Preprint-247BA0" alt="Read the preprint on EarthArXiv">
  </a>
</p>

Official implementation of [Detecting Changes in Power Plant NOx Emissions Using Deep Learning and TEMPO Satellite Imagery](https://eartharxiv.org/repository/view/15747/).

## Overview

- NASA’s TEMPO satellite instrument measures atmospheric NO₂ over North America roughly once an hour during daylight.
- We develop a deep learning model that combines sequences of TEMPO observations with weather and plume transport inputs to classify a power plant’s NOₓ emissions as decreasing, steady, or increasing.
- Our model outperforms a baseline that uses only time of day and seasonality, suggesting that our satellite-based approach can help detect changes in power plant activity and be a useful framework for short-term monitoring.

## Example Sequence

<p align="center">
  <a href="assets/paper/visuals/preprint/sample-construction.pdf">
    <img src="assets/readme/sample-construction.png" width="1000" alt="Decrease-labeled five-observation sequence showing TEMPO NO2, wind, temperature, transport residuals, and temporal features.">
  </a>
</p>

Example decrease-labeled sequence from an AOI centered on the Hugh L. Spurlock Generating Station in Maysville, Kentucky, on February 26, 2025. Panels show five NO2 observations, wind and temperature rasters, four transport residuals, and temporal features.

## Model Architecture

<p align="center">
  <a href="assets/paper/visuals/preprint/convgru-architecture.pdf">
    <img src="assets/readme/convgru-architecture.png" width="1000" alt="ConvGRU architecture with separate observation and transport-residual encoders, recurrent updates, spatial pooling, and fusion with temporal features.">
  </a>
</p>

ConvGRU architecture. Separate convolutional encoders process observation rasters and transport residuals across five timesteps. The final hidden state is fused with temporal features to classify the emissions trajectory as increasing, steady, or decreasing.

## Performance

<p align="center">
  <a href="assets/paper/visuals/preprint/classification-performance-test.pdf">
    <img src="assets/readme/classification-performance-test.png" width="1000" alt="Test-set per-class F1, recall, and macro-F1 comparing the time-only baseline MLP with ConvGRU.">
  </a>
</p>

Test performance on 22K+ sequences covering 116 active U.S. power plants. The baseline MLP uses only the four temporal features described above. Panels show per-class F1, per-class recall, and macro-F1.

## Performance By Month

<p align="center">
  <img src="assets/readme/monthly-model-accuracy.png"
       width="44%" alt="Model accuracy by month">
</p>

Test-set classification accuracy of the baseline MLP and ConvGRU by month.

## Setup + Usage

See the [setup and pipeline guide](assets/docs/setup_and_pipeline.md)

## Repo Layout

```text
.                                      # Repository root
├── src/                               # Pipeline source
│   ├── config.py                      # Shared settings
│   ├── data-scraping/                 # Data collection and facility enrichment
│   └── delta-model/                   # Emissions change pipeline
│       ├── preprocessing/             # Mapping, splits, and raster generation
│       └── modeling/                  # Training, evaluation, and ablations
├── scripts/                           # Launchers and figure generation
│   ├── launch_dataset_generation.sh   # Sharded dataset launcher
│   ├── slurm/                         # Slurm job wrappers
│   └── visuals/                       # Preprint and JGR plotting scripts
└── assets/                            # Documentation, paper, and figures
    ├── docs/                          # Setup and pipeline guide
    ├── paper/                         # preprint-paper.pdf and figures for both versions
    └── readme/                        # PNGs displayed in this README
```

## Citation

```bibtex
@misc{walimbe2026tempochange,
  title = {Detecting Changes in Power Plant NOx Emissions Using Deep Learning and TEMPO Satellite Imagery},
  author = {Walimbe, Pranav and Murayama, Hikari and Cohen, Ronald C.},
  year = {2026},
  publisher = {EarthArXiv},
  doi = {10.31223/X50J7K},
  url = {https://eartharxiv.org/repository/view/15747/}
}
```
