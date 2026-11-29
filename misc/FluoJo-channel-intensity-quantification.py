"""Calculate per-sample arithmetic mean intensities for configurable cell types.

Each *_analysis_results.csv is one sample; each row is one cell. Cells receive
equal weight within each sample and cell type. No additional normalization is
applied. Missing intensity values are omitted from that channel's mean; an
empty group or a group with only missing values produces a blank CSV field.
Missing gate/channel columns leave the affected means blank with a warning;
a missing gate column is never interpreted as an all-zero gate.

Run from the directory containing interactive_quantification_results, or use:
    python channel-intensity-quantification.py --results-dir /path/to/results

Requires pandas. Source CSVs are read only. Rerunning replaces the summaries.
"""

from pathlib import Path
import argparse
import sys

import pandas as pd


# ========================== USER SETTINGS ==========================
# 1. Cell types: output column name -> {gate column: required value}.
#    ALL conditions in a cell type must match (logical AND).
#    Add/remove cell types or edit their gate conditions here.
CELL_TYPES = {
    "PGCs": {"Epi": 1, "PGC": 1},
    "Non-PGCs": {"Epi": 1, "PGC": 0},
}

# 2. Channels: enter x to quantify the input column "Mean_x_zcorr".
#    Names are case-sensitive and must match the CSV column names.
CHANNELS = ["p53", "pSmad"]

# 3. Folders: relative paths are relative to where you run the script.
RESULTS_DIR = Path("interactive_quantification_results")
# None saves to RESULTS_DIR / "mean_intensity_summaries".
# Alternatively, set a folder explicitly, e.g. Path("my_summaries").
OUTPUT_DIR = None
# ===================================================================


def summarize_samples(results_dir, cell_types, channels):
    """Read and validate all samples, then return one summary per channel."""
    if not cell_types or any(not conditions for conditions in cell_types.values()):
        raise ValueError("Define at least one cell type, each with gate conditions.")
    if "Sample" in cell_types:
        raise ValueError("'Sample' is reserved for the sample-name column.")
    if not channels or len(set(channels)) != len(channels):
        raise ValueError("CHANNELS must contain at least one name, without duplicates.")
    if any(not name or "/" in name or "\\" in name for name in channels):
        raise ValueError("Channel names must be nonempty and contain no path separators.")

    csv_paths = sorted(Path(results_dir).glob("*_analysis_results.csv"))
    if not csv_paths:
        raise FileNotFoundError(
            f"No *_analysis_results.csv files found in {Path(results_dir).resolve()}. "
            "Set RESULTS_DIR or pass --results-dir."
        )

    gate_columns = {gate for conditions in cell_types.values() for gate in conditions}
    intensity_columns = {channel: f"Mean_{channel}_zcorr" for channel in channels}
    required_columns = gate_columns | set(intensity_columns.values())
    rows = {channel: [] for channel in channels}

    for csv_path in csv_paths:
        sample_name = csv_path.name[:-len("_analysis_results.csv")]
        df = pd.read_csv(csv_path)
        missing = required_columns - set(df.columns)
        if missing:
            print(
                f"Warning: {csv_path.name}: missing columns: {', '.join(sorted(missing))}; "
                "affected means will be blank.", file=sys.stderr
            )

        for column in sorted(required_columns - missing):
            try:
                df[column] = pd.to_numeric(df[column], errors="raise")
            except (ValueError, TypeError) as exc:
                raise ValueError(f"{csv_path.name}: nonnumeric value in '{column}'.") from exc
            if df[column].isin([float("inf"), float("-inf")]).any():
                raise ValueError(f"{csv_path.name}: infinite value in '{column}'.")

        masks = {}
        for cell_type, conditions in cell_types.items():
            if set(conditions) & missing:
                masks[cell_type] = None
                continue
            mask = pd.Series(True, index=df.index)
            for gate, required_value in conditions.items():
                # A missing gate value never matches, including for PGC == 0.
                mask &= df[gate].eq(required_value)
            masks[cell_type] = mask

        for channel, column in intensity_columns.items():
            sample_means = {"Sample": sample_name}
            for cell_type, mask in masks.items():
                if mask is None or column in missing:
                    sample_means[cell_type] = float("nan")
                    continue
                values = df.loc[mask, column]
                sample_means[cell_type] = values.mean()
                if values.count() == 0:
                    print(
                        f"Warning: {sample_name}, {cell_type}, {channel}: "
                        "no measured cells; output is blank.", file=sys.stderr
                    )
                elif values.isna().any():
                    print(
                        f"Warning: {sample_name}, {cell_type}, {channel}: "
                        f"omitted {values.isna().sum()} missing intensity value(s).",
                        file=sys.stderr
                    )
            rows[channel].append(sample_means)

    return {
        channel: pd.DataFrame(channel_rows, columns=["Sample", *cell_types])
        for channel, channel_rows in rows.items()
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--results-dir", type=Path, default=RESULTS_DIR,
        help="Folder containing *_analysis_results.csv (default: %(default)s).",
    )
    parser.add_argument(
        "--output-dir", type=Path, default=OUTPUT_DIR,
        help="Output folder (default: <results-dir>/mean_intensity_summaries).",
    )
    args = parser.parse_args()

    try:
        # Validate and calculate every sample before writing any output files.
        summaries = summarize_samples(args.results_dir, CELL_TYPES, CHANNELS)
        output_dir = args.output_dir or args.results_dir / "mean_intensity_summaries"
        output_dir.mkdir(parents=True, exist_ok=True)
        for channel, summary in summaries.items():
            output_path = output_dir / f"{channel}_mean_intensity_summary.csv"
            summary.to_csv(output_path, index=False, na_rep="")
            print(f"Saved {len(summary)} samples: {output_path.resolve()}")
    except (OSError, ValueError, pd.errors.ParserError) as exc:
        parser.exit(1, f"Error: {exc}\n")


if __name__ == "__main__":
    main()
