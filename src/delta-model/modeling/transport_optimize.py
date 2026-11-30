"""Sweep reduced-order NO2 transport parameters on steady-emission raster pairs.

The transport formulation follows a two-dimensional advection-diffusion-loss
model for satellite NO2 columns (https://doi.org/10.5194/acp-19-12835-2019).
Gaussian plume spread and exponential effective loss follow
https://doi.org/10.5194/amt-14-7929-2021. Temperature is evaluated as a
diagnostic because surface temperature alone does not determine OH or
photolysis-driven NOx lifetime (https://doi.org/10.5194/acp-22-2745-2022).
"""

from __future__ import annotations

import argparse
import os
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import datetime, timezone
from itertools import product
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
import torch
from modeling.transport import (
    TransportConfig,
    advect_no2,
    decay_no2,
    disperse_no2,
    estimate_edge_background,
)

from config import (
    DATASET_DF,
    DATASET_DIR,
    IMG_SIZE,
    MODEL_TARGET_COL,
    NUM_CORES,
    RUNS_DIR,
    SEQUENCE_TIMESTEPS,
    STRATIFICATION_WINDOW_THRESHOLD,
)

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

RASTER_PATH_COL = "raster_bundle_path"
AOI_COL = "aoi_id"
NO2_KEY = "no2"
NO2_MASK_KEY = "no2_mask"
WIND_U_KEY = "wind_u_80m_mps"
WIND_V_KEY = "wind_v_80m_mps"
TEMPERATURE_KEY = "temperature_2m_k"
TRANSITIONS = SEQUENCE_TIMESTEPS - 1
TIMESTAMP_COLUMNS = tuple(f"t{index}_timestamp" for index in range(SEQUENCE_TIMESTEPS))
NOX_COLUMNS = tuple(f"t{index}_nox" for index in range(SEQUENCE_TIMESTEPS))
SECONDS_PER_HOUR = 3_600.0
NO2_DISPLAY_SCALE = 1e15
DEFAULT_SEED = 42
DEFAULT_TRAIN_SAMPLES = 10_000
DEFAULT_VALIDATION_SAMPLES = 2_500
DEFAULT_BATCH_SIZE = 256
DEFAULT_WORKERS = 4
DECAY_LIFETIMES = (None, 12.0, 8.0, 6.0, 4.0, 3.0, 2.0)
DISPERSION_SIGMAS = (0.0, 0.25, 0.5, 0.75, 1.0)
NEXT_WIND_WEIGHTS = (0.0, 0.5, 1.0)
WIND_SPEED_MULTIPLIERS = (0.8, 1.0, 1.2)
BASELINE_KEY = (None, 0.0, 0.5, 1.0)
TEMPERATURE_BIN_COUNT = 5
FIGURE_DPI = 160


@dataclass(frozen=True)
class PairData:
    """Physical raster inputs and metadata for adjacent observations."""

    source_no2: np.ndarray
    current_no2: np.ndarray
    source_quality: np.ndarray
    current_quality: np.ndarray
    current_wind: np.ndarray
    next_wind: np.ndarray
    elapsed_hours: np.ndarray
    mean_temperature_k: np.ndarray
    aoi_ids: np.ndarray


@dataclass(frozen=True)
class SweepEvaluation:
    """Per-configuration losses for one geographically fixed split."""

    results: pd.DataFrame
    filled_l1: np.ndarray
    observed_l1: np.ndarray


def _parse_args() -> argparse.Namespace:
    # Parse deterministic sample and output settings
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-samples", type=int, default=DEFAULT_TRAIN_SAMPLES)
    parser.add_argument("--validation-samples", type=int, default=DEFAULT_VALIDATION_SAMPLES)
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    parser.add_argument("--workers", type=int, default=min(DEFAULT_WORKERS, NUM_CORES))
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--dataset-dir", type=Path, default=Path(DATASET_DIR))
    parser.add_argument("--dataframe-dir", type=Path, default=Path(DATASET_DF))
    run_id = os.getenv("SLURM_JOB_ID") or datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%f")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(RUNS_DIR) / f"transport_sweep_{run_id}",
        help="New directory for sweep results and sampled pair manifests.",
    )
    return parser.parse_args()


def _sample_pairs(frame_path: Path, sample_count: int, seed: int) -> pd.DataFrame:
    # Select one pairwise-steady transition from each randomly chosen steady sequence
    required = [AOI_COL, MODEL_TARGET_COL, RASTER_PATH_COL, *TIMESTAMP_COLUMNS, *NOX_COLUMNS]
    frame = pd.read_csv(frame_path, usecols=required).reset_index(names="record_index")
    frame = frame.loc[frame[MODEL_TARGET_COL] == "steady"].copy()
    candidates = []
    for transition in range(TRANSITIONS):
        delta_nox = frame[NOX_COLUMNS[transition + 1]] - frame[NOX_COLUMNS[transition]]
        transition_frame = frame.loc[delta_nox.abs() <= STRATIFICATION_WINDOW_THRESHOLD].copy()
        transition_frame["transition"] = transition
        transition_frame["delta_nox"] = delta_nox.loc[transition_frame.index]
        candidates.append(transition_frame)
    candidate_frame = pd.concat(candidates, ignore_index=True)
    candidate_frame = candidate_frame.sample(frac=1.0, random_state=seed)
    candidate_frame = candidate_frame.drop_duplicates("record_index", keep="first")
    if len(candidate_frame) < sample_count:
        raise ValueError(
            f"Requested {sample_count:,} unique pairwise-steady records but found {len(candidate_frame):,}"
        )
    return (
        candidate_frame.sample(n=sample_count, random_state=seed + 1)
        .sort_values("record_index")
        .reset_index(drop=True)
    )


def _fill_no2_gaps(values: np.ndarray, valid: np.ndarray) -> np.ndarray:
    # Interpolate along rows, then columns, while preserving observed values
    if values.shape != (IMG_SIZE, IMG_SIZE) or valid.shape != values.shape:
        raise ValueError("NO2 values and masks must match the configured raster shape")
    if not np.any(valid):
        raise ValueError("Cannot interpolate an empty NO2 raster")
    filled = np.where(valid, values, np.nan).astype(np.float64, copy=True)
    positions = np.arange(IMG_SIZE)
    for row in range(IMG_SIZE):
        finite = np.isfinite(filled[row])
        if np.any(finite):
            filled[row] = np.interp(positions, positions[finite], filled[row, finite])
    for column in range(IMG_SIZE):
        finite = np.isfinite(filled[:, column])
        if np.any(finite):
            filled[:, column] = np.interp(positions, positions[finite], filled[finite, column])
    if not np.isfinite(filled).all():
        filled = np.nan_to_num(filled, nan=float(np.nanmedian(values[valid])))
    filled[valid] = values[valid]
    return filled.astype(np.float32)


def _resolve_raster_path(serialized_path: object, dataset_dir: Path) -> Path:
    # Resolve a stored raster path against the dataset root
    path = Path(str(serialized_path))
    return path if path.is_absolute() else dataset_dir / path


def _load_pair(task: tuple[dict[str, object], Path]) -> tuple[np.ndarray, ...]:
    # Load and fill one adjacent raster pair
    row, dataset_dir = task
    transition = int(row["transition"])
    raster_path = _resolve_raster_path(row[RASTER_PATH_COL], dataset_dir)
    required_keys = (NO2_KEY, NO2_MASK_KEY, WIND_U_KEY, WIND_V_KEY, TEMPERATURE_KEY)
    with np.load(raster_path, allow_pickle=False) as bundle:
        missing = set(required_keys).difference(bundle.files)
        if missing:
            raise ValueError(f"Raster bundle {raster_path} is missing {sorted(missing)}")
        source_quality = np.asarray(bundle[NO2_MASK_KEY][transition], dtype=np.float32)
        current_quality = np.asarray(bundle[NO2_MASK_KEY][transition + 1], dtype=np.float32)
        source_no2 = _fill_no2_gaps(
            np.asarray(bundle[NO2_KEY][transition], dtype=np.float32),
            source_quality.astype(bool),
        )
        current_no2 = _fill_no2_gaps(
            np.asarray(bundle[NO2_KEY][transition + 1], dtype=np.float32),
            current_quality.astype(bool),
        )
        current_wind = np.stack(
            (
                np.asarray(bundle[WIND_U_KEY][transition], dtype=np.float32),
                np.asarray(bundle[WIND_V_KEY][transition], dtype=np.float32),
            )
        )
        next_wind = np.stack(
            (
                np.asarray(bundle[WIND_U_KEY][transition + 1], dtype=np.float32),
                np.asarray(bundle[WIND_V_KEY][transition + 1], dtype=np.float32),
            )
        )
        temperature = 0.5 * (
            np.asarray(bundle[TEMPERATURE_KEY][transition], dtype=np.float32)
            + np.asarray(bundle[TEMPERATURE_KEY][transition + 1], dtype=np.float32)
        )
    source_time = pd.Timestamp(row[TIMESTAMP_COLUMNS[transition]])
    current_time = pd.Timestamp(row[TIMESTAMP_COLUMNS[transition + 1]])
    elapsed_hours = (current_time - source_time).total_seconds() / SECONDS_PER_HOUR
    if elapsed_hours <= 0 or not np.isfinite(elapsed_hours):
        raise ValueError(f"Invalid elapsed time for record {row['record_index']}")
    return (
        source_no2,
        current_no2,
        source_quality,
        current_quality,
        current_wind,
        next_wind,
        np.float32(elapsed_hours),
        np.float32(np.nanmean(temperature)),
        np.int64(row[AOI_COL]),
    )


def _load_pairs(manifest: pd.DataFrame, dataset_dir: Path, workers: int, split: str) -> PairData:
    # Load selected pairs concurrently from the sharded raster store
    tasks = [(row, dataset_dir) for row in manifest.to_dict(orient="records")]
    with ThreadPoolExecutor(max_workers=workers) as executor:
        loaded = list(executor.map(_load_pair, tasks))
    columns = tuple(zip(*loaded, strict=True))
    print(f"Loaded {len(loaded):,} {split} raster pairs")
    return PairData(
        source_no2=np.stack(columns[0]),
        current_no2=np.stack(columns[1]),
        source_quality=np.stack(columns[2]),
        current_quality=np.stack(columns[3]),
        current_wind=np.stack(columns[4]),
        next_wind=np.stack(columns[5]),
        elapsed_hours=np.asarray(columns[6], dtype=np.float32),
        mean_temperature_k=np.asarray(columns[7], dtype=np.float32),
        aoi_ids=np.asarray(columns[8], dtype=np.int64),
    )


def _configurations() -> list[TransportConfig]:
    # Enumerate the fixed factorial sweep
    return [
        TransportConfig(
            decay_lifetime_hours=lifetime,
            dispersion_sigma_pixels_at_one_hour=sigma,
            next_wind_weight=wind_weight,
            wind_speed_multiplier=wind_multiplier,
        )
        for lifetime, sigma, wind_weight, wind_multiplier in product(
            DECAY_LIFETIMES,
            DISPERSION_SIGMAS,
            NEXT_WIND_WEIGHTS,
            WIND_SPEED_MULTIPLIERS,
        )
    ]


def _config_key(config: TransportConfig) -> tuple[float | None, float, float, float]:
    # Return the stable key used to align configuration metrics
    return (
        config.decay_lifetime_hours,
        config.dispersion_sigma_pixels_at_one_hour,
        config.next_wind_weight,
        config.wind_speed_multiplier,
    )


def _aoi_macro_mean(losses: np.ndarray, aoi_ids: np.ndarray) -> np.ndarray:
    # Give every AOI equal weight regardless of record count
    _, inverse = np.unique(aoi_ids, return_inverse=True)
    counts = np.bincount(inverse)
    macro = np.empty(losses.shape[0], dtype=np.float64)
    for config_index, config_losses in enumerate(losses):
        aoi_means = np.bincount(inverse, weights=config_losses) / counts
        macro[config_index] = aoi_means.mean()
    return macro


def _evaluate_sweep(data: PairData, batch_size: int, split: str) -> SweepEvaluation:
    # Reuse each advection across all dispersion and decay settings
    configurations = _configurations()
    config_indices = {_config_key(config): index for index, config in enumerate(configurations)}
    sample_count = len(data.elapsed_hours)
    filled_l1 = np.empty((len(configurations), sample_count), dtype=np.float32)
    observed_l1 = np.empty_like(filled_l1)

    with torch.inference_mode():
        for start in range(0, sample_count, batch_size):
            stop = min(start + batch_size, sample_count)
            source = torch.from_numpy(data.source_no2[start:stop, None])
            current = torch.from_numpy(data.current_no2[start:stop, None])
            source_quality = torch.from_numpy(data.source_quality[start:stop, None])
            current_quality = torch.from_numpy(data.current_quality[start:stop, None])
            current_wind = torch.from_numpy(data.current_wind[start:stop])
            next_wind = torch.from_numpy(data.next_wind[start:stop])
            elapsed = torch.from_numpy(data.elapsed_hours[start:stop])
            background = estimate_edge_background(source)

            for wind_weight, wind_multiplier in product(NEXT_WIND_WEIGHTS, WIND_SPEED_MULTIPLIERS):
                wind_config = TransportConfig(
                    next_wind_weight=wind_weight,
                    wind_speed_multiplier=wind_multiplier,
                )
                advected, advected_quality = advect_no2(
                    source,
                    source_quality,
                    current_wind,
                    next_wind,
                    elapsed,
                    wind_config,
                )
                for sigma in DISPERSION_SIGMAS:
                    dispersion_config = TransportConfig(
                        dispersion_sigma_pixels_at_one_hour=sigma,
                        next_wind_weight=wind_weight,
                        wind_speed_multiplier=wind_multiplier,
                    )
                    dispersed, dispersed_quality = disperse_no2(
                        advected,
                        advected_quality,
                        background,
                        elapsed,
                        dispersion_config,
                    )
                    weights = current_quality * dispersed_quality
                    weight_sum = weights.sum(dim=(1, 2, 3)).clamp_min(1e-12)
                    for lifetime in DECAY_LIFETIMES:
                        config = TransportConfig(
                            decay_lifetime_hours=lifetime,
                            dispersion_sigma_pixels_at_one_hour=sigma,
                            next_wind_weight=wind_weight,
                            wind_speed_multiplier=wind_multiplier,
                        )
                        predicted = decay_no2(dispersed, background, elapsed, config)
                        absolute_error = (current - predicted).abs()
                        config_index = config_indices[_config_key(config)]
                        filled_l1[config_index, start:stop] = (
                            absolute_error.mean(dim=(1, 2, 3)).numpy() / NO2_DISPLAY_SCALE
                        )
                        observed_l1[config_index, start:stop] = (
                            (absolute_error * weights).sum(dim=(1, 2, 3)).numpy()
                            / weight_sum.numpy()
                            / NO2_DISPLAY_SCALE
                        )
            print(f"{split} sweep: {stop:,}/{sample_count:,} pairs")

    rows = []
    filled_macro = _aoi_macro_mean(filled_l1, data.aoi_ids)
    observed_macro = _aoi_macro_mean(observed_l1, data.aoi_ids)
    for index, config in enumerate(configurations):
        rows.append(
            {
                "config_index": index,
                "decay_lifetime_hours": np.inf if config.decay_lifetime_hours is None else config.decay_lifetime_hours,
                "dispersion_sigma_pixels_at_one_hour": config.dispersion_sigma_pixels_at_one_hour,
                "next_wind_weight": config.next_wind_weight,
                "wind_speed_multiplier": config.wind_speed_multiplier,
                "filled_l1_mean": float(filled_l1[index].mean()),
                "filled_l1_median": float(np.median(filled_l1[index])),
                "filled_l1_aoi_macro": float(filled_macro[index]),
                "observed_l1_mean": float(observed_l1[index].mean()),
                "observed_l1_aoi_macro": float(observed_macro[index]),
            }
        )
    return SweepEvaluation(pd.DataFrame(rows), filled_l1, observed_l1)


def _combine_results(train: SweepEvaluation, validation: SweepEvaluation) -> pd.DataFrame:
    # Join split metrics on the physical configuration
    parameter_columns = [
        "config_index",
        "decay_lifetime_hours",
        "dispersion_sigma_pixels_at_one_hour",
        "next_wind_weight",
        "wind_speed_multiplier",
    ]
    train_results = train.results.rename(
        columns={column: f"train_{column}" for column in train.results.columns if column not in parameter_columns}
    )
    validation_results = validation.results.rename(
        columns={
            column: f"validation_{column}"
            for column in validation.results.columns
            if column not in parameter_columns
        }
    )
    return train_results.merge(validation_results, on=parameter_columns, validate="one_to_one")


def _lifetime_label(value: float) -> str:
    # Format finite lifetimes and the no-decay baseline
    return "inf" if np.isinf(value) else f"{value:g}"


def _temperature_bins(temperature_k: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    # Build equal-count surface-temperature bins
    boundaries = np.quantile(temperature_k, np.linspace(0.0, 1.0, TEMPERATURE_BIN_COUNT + 1))
    boundaries = np.maximum.accumulate(boundaries)
    bins = np.digitize(temperature_k, boundaries[1:-1], right=True)
    return bins, boundaries


def _annotate_heatmap(axis: plt.Axes, values: np.ndarray) -> None:
    # Write compact values into a small parameter heatmap
    threshold = float(np.nanmedian(values))
    for row in range(values.shape[0]):
        for column in range(values.shape[1]):
            color = "white" if values[row, column] < threshold else "black"
            axis.text(column, row, f"{values[row, column]:.3f}", ha="center", va="center", fontsize=7, color=color)


def _write_summary_figure(
    combined: pd.DataFrame,
    train: SweepEvaluation,
    train_data: PairData,
    train_count: int,
    validation_count: int,
    output_path: Path,
) -> pd.Series:
    # Summarize configuration rankings and temperature sensitivity
    ranked = combined.sort_values("validation_filled_l1_aoi_macro").reset_index(drop=True)
    best = ranked.iloc[0]
    baseline = combined.loc[
        np.isinf(combined["decay_lifetime_hours"])
        & (combined["dispersion_sigma_pixels_at_one_hour"] == BASELINE_KEY[1])
        & (combined["next_wind_weight"] == BASELINE_KEY[2])
        & (combined["wind_speed_multiplier"] == BASELINE_KEY[3])
    ].iloc[0]
    improvement = 100.0 * (
        baseline["validation_filled_l1_aoi_macro"] - best["validation_filled_l1_aoi_macro"]
    ) / baseline["validation_filled_l1_aoi_macro"]

    figure, axes = plt.subplots(2, 3, figsize=(18, 12), constrained_layout=True)
    fixed_wind = combined.loc[
        (combined["next_wind_weight"] == best["next_wind_weight"])
        & (combined["wind_speed_multiplier"] == best["wind_speed_multiplier"])
    ]
    decay_dispersion = fixed_wind.pivot(
        index="decay_lifetime_hours",
        columns="dispersion_sigma_pixels_at_one_hour",
        values="validation_filled_l1_aoi_macro",
    ).reindex(index=[np.inf, 12.0, 8.0, 6.0, 4.0, 3.0, 2.0], columns=DISPERSION_SIGMAS)
    image = axes[0, 0].imshow(decay_dispersion.to_numpy(), cmap="viridis_r", aspect="auto")
    _annotate_heatmap(axes[0, 0], decay_dispersion.to_numpy())
    axes[0, 0].set_xticks(range(len(DISPERSION_SIGMAS)), DISPERSION_SIGMAS)
    axes[0, 0].set_yticks(
        range(len(decay_dispersion.index)),
        [_lifetime_label(value) for value in decay_dispersion.index],
    )
    axes[0, 0].set_xlabel("Dispersion sigma at 1 h [pixels]")
    axes[0, 0].set_ylabel("Decay lifetime [h]")
    axes[0, 0].set_title("Validation AOI-macro L1 at best wind settings")
    figure.colorbar(image, ax=axes[0, 0], label="L1 / 1e15")

    fixed_chemistry = combined.loc[
        (combined["decay_lifetime_hours"] == best["decay_lifetime_hours"])
        & (
            combined["dispersion_sigma_pixels_at_one_hour"]
            == best["dispersion_sigma_pixels_at_one_hour"]
        )
    ]
    wind_grid = fixed_chemistry.pivot(
        index="next_wind_weight",
        columns="wind_speed_multiplier",
        values="validation_filled_l1_aoi_macro",
    ).reindex(index=NEXT_WIND_WEIGHTS, columns=WIND_SPEED_MULTIPLIERS)
    image = axes[0, 1].imshow(wind_grid.to_numpy(), cmap="viridis_r", aspect="auto")
    _annotate_heatmap(axes[0, 1], wind_grid.to_numpy())
    axes[0, 1].set_xticks(range(len(WIND_SPEED_MULTIPLIERS)), WIND_SPEED_MULTIPLIERS)
    axes[0, 1].set_yticks(range(len(NEXT_WIND_WEIGHTS)), NEXT_WIND_WEIGHTS)
    axes[0, 1].set_xlabel("Wind-speed multiplier")
    axes[0, 1].set_ylabel("Next-wind weight")
    axes[0, 1].set_title("Validation AOI-macro L1 at best decay/dispersion")
    figure.colorbar(image, ax=axes[0, 1], label="L1 / 1e15")

    top = ranked.head(12).iloc[::-1]
    labels = [
        f"tau={_lifetime_label(row.decay_lifetime_hours)}, s={row.dispersion_sigma_pixels_at_one_hour:g}, "
        f"a={row.next_wind_weight:g}, w={row.wind_speed_multiplier:g}"
        for row in top.itertuples()
    ]
    axes[0, 2].barh(labels, top["validation_filled_l1_aoi_macro"], color="#3977af")
    axes[0, 2].axvline(
        baseline["validation_filled_l1_aoi_macro"],
        color="#d65f4a",
        linestyle="--",
        label="Advection baseline",
    )
    axes[0, 2].set_xlabel("Validation AOI-macro L1 / 1e15")
    axes[0, 2].set_title("Top validation configurations")
    axes[0, 2].legend(fontsize=8)

    axes[1, 0].scatter(
        combined["train_filled_l1_aoi_macro"],
        combined["validation_filled_l1_aoi_macro"],
        s=14,
        alpha=0.55,
    )
    axes[1, 0].scatter(
        best["train_filled_l1_aoi_macro"],
        best["validation_filled_l1_aoi_macro"],
        s=80,
        color="#2ca02c",
        label="Selected",
    )
    axes[1, 0].scatter(
        baseline["train_filled_l1_aoi_macro"],
        baseline["validation_filled_l1_aoi_macro"],
        s=80,
        color="#d65f4a",
        label="Baseline",
    )
    axes[1, 0].set_xlabel("Train AOI-macro L1 / 1e15")
    axes[1, 0].set_ylabel("Validation AOI-macro L1 / 1e15")
    axes[1, 0].set_title("Train versus validation generalization")
    axes[1, 0].legend()

    temperature_bins, temperature_boundaries = _temperature_bins(train_data.mean_temperature_k)
    chemistry_match = combined.loc[
        (combined["dispersion_sigma_pixels_at_one_hour"] == best["dispersion_sigma_pixels_at_one_hour"])
        & (combined["next_wind_weight"] == best["next_wind_weight"])
        & (combined["wind_speed_multiplier"] == best["wind_speed_multiplier"])
    ].copy()
    chemistry_match["lifetime_order"] = chemistry_match["decay_lifetime_hours"].map(
        {value: index for index, value in enumerate([np.inf, 12.0, 8.0, 6.0, 4.0, 3.0, 2.0])}
    )
    chemistry_match = chemistry_match.sort_values("lifetime_order")
    lifetime_labels = [_lifetime_label(value) for value in chemistry_match["decay_lifetime_hours"]]
    for bin_index in range(TEMPERATURE_BIN_COUNT):
        in_bin = temperature_bins == bin_index
        config_indices = chemistry_match["config_index"].to_numpy(dtype=int)
        bin_losses = train.filled_l1[config_indices][:, in_bin].mean(axis=1)
        label = f"{temperature_boundaries[bin_index]:.1f}-{temperature_boundaries[bin_index + 1]:.1f} K"
        axes[1, 1].plot(lifetime_labels, bin_losses, marker="o", label=label)
    axes[1, 1].set_xlabel("Decay lifetime [h]")
    axes[1, 1].set_ylabel("Train filled L1 / 1e15")
    axes[1, 1].set_title("Temperature diagnostic at selected transport settings")
    axes[1, 1].legend(fontsize=7)

    axes[1, 2].axis("off")
    summary = (
        f"Selected on validation\n"
        f"decay lifetime: {_lifetime_label(best['decay_lifetime_hours'])} h\n"
        f"dispersion sigma at 1 h: {best['dispersion_sigma_pixels_at_one_hour']:.2f} px\n"
        f"next-wind weight: {best['next_wind_weight']:.2f}\n"
        f"wind-speed multiplier: {best['wind_speed_multiplier']:.2f}\n\n"
        f"Validation AOI-macro L1: {best['validation_filled_l1_aoi_macro']:.4f} x 1e15\n"
        f"Advection baseline: {baseline['validation_filled_l1_aoi_macro']:.4f} x 1e15\n"
        f"Relative improvement: {improvement:.2f}%\n\n"
        f"Pairs: {train_count:,} train + {validation_count:,} validation\n"
        f"Configurations: {len(combined):,}\n"
        "Primary metric: filled-raster physical L1\n"
        "Selection metric: validation AOI-macro L1\n"
        "Test split: untouched\n\n"
        "Caveat: steady facilities still emit continuously.\n"
        "This score is next-frame forecast error rather than\n"
        "a source-free estimate of transport error."
    )
    axes[1, 2].text(0.02, 0.98, summary, va="top", family="monospace", fontsize=10)

    figure.suptitle(
        "NO2 transport parameter sweep: advection + Gaussian dispersion + effective decay\n"
        "Pairwise-steady records; row and column gap filling; temperature used diagnostically",
        fontsize=15,
    )
    figure.text(
        0.5,
        0.002,
        "Design basis: Kong et al. (2019), doi:10.5194/acp-19-12835-2019; "
        "Griffin et al. (2021), doi:10.5194/amt-14-7929-2021; "
        "Lange et al. (2022), doi:10.5194/acp-22-2745-2022",
        ha="center",
        fontsize=8,
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=FIGURE_DPI, bbox_inches="tight")
    plt.close(figure)
    return best


def main() -> None:
    """Evaluate transport parameters on training and validation pairs."""
    args = _parse_args()
    if args.train_samples <= 0 or args.validation_samples <= 0 or args.batch_size <= 0 or args.workers <= 0:
        raise ValueError("sample counts, batch size, and workers must be positive")
    args.output_dir.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(args.workers)
    train_manifest = _sample_pairs(
        args.dataframe_dir / "train_df.csv",
        args.train_samples,
        args.seed,
    )
    validation_manifest = _sample_pairs(
        args.dataframe_dir / "val_df.csv",
        args.validation_samples,
        args.seed + 10_000,
    )
    train_data = _load_pairs(train_manifest, args.dataset_dir, args.workers, "train")
    validation_data = _load_pairs(validation_manifest, args.dataset_dir, args.workers, "validation")
    train_evaluation = _evaluate_sweep(train_data, args.batch_size, "train")
    validation_evaluation = _evaluate_sweep(validation_data, args.batch_size, "validation")
    combined = _combine_results(train_evaluation, validation_evaluation)

    combined.sort_values("validation_filled_l1_aoi_macro").to_csv(
        args.output_dir / "transport_sweep_results.csv",
        index=False,
    )
    train_manifest.to_csv(args.output_dir / "train_pairs.csv", index=False)
    validation_manifest.to_csv(args.output_dir / "validation_pairs.csv", index=False)
    summary_path = args.output_dir / "transport_sweep_summary.png"
    best = _write_summary_figure(
        combined,
        train_evaluation,
        train_data,
        len(train_manifest),
        len(validation_manifest),
        summary_path,
    )
    print(f"Saved transport sweep summary to {summary_path}")
    print(
        "Selected configuration: "
        f"tau={_lifetime_label(best['decay_lifetime_hours'])} h, "
        f"sigma={best['dispersion_sigma_pixels_at_one_hour']:.2f} px, "
        f"next_wind_weight={best['next_wind_weight']:.2f}, "
        f"wind_multiplier={best['wind_speed_multiplier']:.2f}"
    )


if __name__ == "__main__":
    main()
