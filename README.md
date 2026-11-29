# FluoJo: spatial gating for 3D fluorescence imaging

FluoJo brings flow cytometry-style gating to whole-mount fluorescence imaging. Starting with Cellpose-derived per-cell measurements and a labelled mask TIFF, it corrects fluorescence intensities for a fitted Z-depth trend, lets you select cell populations in 1D and 2D plots, and maps those selections onto a 3D view of cell centroids.

<img width="1234" height="809" alt="Screenshot 2026-11-29 at 01 41 37" src="https://github.com/user-attachments/assets/8bed75a8-78c6-4f79-9c2d-887ee3469d6a" />

The current workflow uses the Python scripts in [`main/`](main/). Run the preparation script first, then choose **v6 for stable use** or **v9 for the latest HTML export features**.

| Step / version | Script | Purpose |
| --- | --- | --- |
| 1. Prepare measurements | [`1_prep_cellpose_csv_for_bokeh.py`](main/1_prep_cellpose_csv_for_bokeh.py) | Prepare per-cell CSVs and calculate Z-corrected intensities. |
| 2. Stable dashboard | [`2_FluoJo_v6.py`](main/2_FluoJo_v6.py) | Gate cells and export HTML plots with highlighted cells; drawn polygon/lasso outlines are not retained. |
| 2. Latest dashboard | [`2_FluoJo_v9.py`](main/2_FluoJo_v9.py) | Export HTML plots with both highlighted cells and the latest completed polygon/lasso outline on each 2D plot. Also provides individual PNG export and set difference between gates. |

Both dashboards support saved gates, sub-gating, intersections and unions, linear/log axes, CSV export, and reloading saved workspaces. Choose one dashboard per session; both use the same prepared inputs and Conda dependencies.

## Installation

Both FluoJo and FluoPanel use the same **`bokeh` Conda environment**. Their `bokeh_environment.yml` files are identical: create the environment once, then reuse it for either application.

The shared environment includes Python 3.11, NumPy, pandas, Panel, Bokeh, scikit-image, scikit-learn, Plotly, Pillow, tifffile, and imagecodecs. Core versions match the locally checked environment, including **Panel 1.8.10 / Bokeh 3.9.0 / Plotly 6.6.0 / Pillow 12.2.0**. It covers the current preparation scripts and dashboards in both repositories. Segmentation outputs must already exist; Cellpose, StarDist, TensorFlow, and Jupyter are not required to run these workflows.

Install [Conda](https://docs.conda.io/projects/conda/en/stable/user-guide/install/index.html) through Miniconda or Anaconda, and Git if you want to clone the repository. In a terminal (Anaconda Prompt on Windows), get the code:

```bash
git clone https://github.com/anfuw/FluoJo.git
cd FluoJo
```

If you downloaded a ZIP, extract it and open a terminal in the extracted `FluoJo` directory instead.

### First installation

If you do not already have a `bokeh` environment, create it from [`bokeh_environment.yml`](bokeh_environment.yml):

```bash
conda env create --file bokeh_environment.yml
conda activate bokeh
```

### Existing shared environment

If you already use `bokeh` for FluoJo or FluoPanel, update it from this repository instead of creating it again:

```bash
conda env update --name bokeh --file bokeh_environment.yml
conda activate bokeh
```

Run the update from either repository; the files specify the same dependencies. This updates the shared environment used by both applications. The command omits `--prune` to retain additional installed packages where compatible.

Check the shared dependencies:

```bash
python -c "import numpy, pandas, panel, bokeh, skimage, sklearn, plotly, PIL, tifffile, imagecodecs; print('FluoJo and FluoPanel dependencies are ready')"
```

For later sessions, run `conda activate bokeh` and follow the application's launch instructions below. The YAML specifies application dependencies without a machine-specific `prefix` or operating-system library pins; Conda resolves platform-specific builds. See the [Conda environment guide](https://docs.conda.io/projects/conda/en/stable/user-guide/tasks/manage-environments.html) for environment management.

## 1. Prepare your input files

Create a `Cellpose_output/` folder in the repository root and place each sample's summary CSV and labelled mask TIFF there. For a sample named `Sample1`, the default layout is:

```text
FluoJo/
├── bokeh_environment.yml
├── main/
│   ├── 1_prep_cellpose_csv_for_bokeh.py
│   ├── 2_FluoJo_v6.py
│   └── 2_FluoJo_v9.py
└── Cellpose_output/
    ├── Sample1_summary_table.csv
    └── Sample1_3Dflow__cellposed_filtered_cp_masks.tif
```

The preparation script scans this folder for `*_summary_table.csv` files. It does not search subfolders. The dashboard pairs each resulting `Sample1-corrected.csv` with `Sample1_3Dflow__cellposed_filtered_cp_masks.tif`. Keep the shared sample prefix identical and preserve the **double underscore after `3Dflow`**.

### CSV columns and channel names

The expected per-cell columns are:

| Column | Meaning |
| --- | --- |
| `ObjectID` | Cell/object label corresponding to the mask. |
| `Centroid_Z`, `Centroid_Y`, `Centroid_X` | Numeric cell centroid coordinates. All three are needed for the dashboard. |
| `MeanIntensity_C0`, `MeanIntensity_C1`, … | Numeric mean fluorescence intensities for the channels in your experiment. |

Edit `CHANNEL_MAP` near the top of the preparation script to match your channels **before running it**. The supplied example is:

```python
CHANNEL_MAP = {
    "MeanIntensity_C0": "Mean_DAPI",
    "MeanIntensity_C1": "Mean_Oct4",
    "MeanIntensity_C2": "Mean_GFP",
    "MeanIntensity_C3": "Mean_tdtom",
    "MeanIntensity_C4": "Mean_Stella",
}
```

Keep destination intensity names prefixed with `Mean_`, because the script uses that prefix to identify channels for correction. Unlisted columns are discarded, and absent mapped channels are skipped. Supply finite numeric centroid and intensity values and enough valid cells to fit each channel's regression; the script does not fully clean missing or invalid values.

**The preparation script always removes the final CSV row**, assuming it contains global summary values. If your CSV contains only cell rows, change:

```python
raw_df = pd.read_csv(csv).iloc[:-1].copy()
```

to:

```python
raw_df = pd.read_csv(csv).copy()
```

Otherwise, the last cell will be lost. The mask must contain integer cell labels, with background labelled `0`. The dashboard compares the CSV row count with the maximum mask label; this check assumes consecutive labels `1…N` and does not validate each cell's identity.

### Run Z-depth correction

With the environment activated, run from the **repository root**:

```bash
python main/1_prep_cellpose_csv_for_bokeh.py
```

For every matching summary CSV, the script writes a `*-corrected.csv` file alongside the input. For example:

```text
Cellpose_output/Sample1-corrected.csv
```

The output retains the selected identifiers, centroids and renamed original intensities, and adds a `_zcorr` column for each mapped intensity, such as `Mean_GFP_zcorr`.

For each channel and sample, a robust linear Huber regression fits intensity against `Centroid_Z`. The additive correction is:

```text
corrected intensity = max(0, measured intensity − predicted intensity at Z + fitted intercept)
```

This removes the fitted linear depth trend. Inspect original and corrected distributions: a biological intensity gradient along Z may also contribute to the fitted trend. Rerunning preparation replaces corrected files with the same names.

## 2. Launch a dashboard

Stay in the repository root. Both scripts locate `Cellpose_output/` relative to the terminal's current working directory.

**Stable version — v6:**

```bash
python main/2_FluoJo_v6.py
```

**Latest version — v9:**

```bash
python main/2_FluoJo_v9.py
```

Each script starts a local Panel server and opens the dashboard in your browser using Panel's [`.show()` method](https://panel.holoviz.org/how_to/server/programmatic.html). If the browser does not open, copy the local URL printed in the terminal. Keep that terminal running while analysing data; press `Ctrl+C` to stop it after exporting your work. No notebook is needed.

## 3. Select cells and save gates

1. **Load a sample.** Choose it under **Select File Pair**. Only corrected CSVs with matching mask TIFFs appear. Check the loading status and resolve any mismatch before analysing the sample.
2. **Choose the parent population.** Start with **All_Cells**, or choose an existing gate under **Base Population (Parent Gate)** to sub-gate it.
3. **Add a plot.** Choose **Feature X** and **Feature Y**, then click **Add Plot to Workspace**. Set Y to `None` for a 1D histogram. For a 2D scatter plot, optionally choose **Feature Color (Z - Optional)** to colour points by another measurement; this is separate from the spatial Z coordinate. Choose original or `_zcorr` intensities as appropriate.
4. **Select cells.** For a 2D plot, activate the polygon or lasso selection tool in its toolbar. Click vertices and double-click to finish a polygon, or drag and release to finish a lasso. The selected cells appear in red in the 3D centroid view. For a histogram, review or edit the suggested Otsu threshold, then click **Confirm Threshold** to select cells strictly above it.
5. **Save the selection.** Enter a descriptive **Gate Name**, then click **Save Current Gate**. Use unique names that do not match measurement columns or the reserved `All_Cells` name; reusing a gate name replaces its membership.
6. **Inspect or refine populations.** Select a saved gate as the parent for a new plot. Choose saved subgroups before adding a 2D plot to overlay them in colour. Click a gate row in the counts table to highlight it in 3D.

The **X Thresh** and **Y Thresh** controls on 2D scatter plots move reference lines; they do not automatically select a quadrant. Use polygon/lasso selection for 2D gates. Plot settings are captured when a plot is added, so add a new plot after changing features, parent population, or subgroup overlays.

Log axes display only positive values on the selected axes. Those hidden rows remain in the underlying dataset and CSV export. The **3D Base/Context Display** setting limits the blue/grey background points to 2,500 or 5,000, or displays all of them; gate membership and counts still use the full dataset, and selected cells are displayed in full.

### Combine saved gates

Choose a base population, select subgroups in the subgroup control, and enter a new gate name. Then click:

| Action | Saved population |
| --- | --- |
| **Calculate Intersection** | Cells in the base population and every selected subgroup. |
| **Calculate Union** | Cells in the base population and at least one selected subgroup. |
| **Calculate Set Difference (Base − 1 Subgroup)** — v9 | Cells in the base population excluding exactly one selected subgroup. |

These buttons save the calculated gate immediately. In v6 the subgroup control is labelled **Highlight Subgroups (2D only)**; in v9 it is **Subgroups (2D highlight and gate calculations)**.

## 4. Export and reload your work

Click **Export Analysis CSV** in v6 or **Export CSV + HTML Workspace** in v9. Both buttons write a CSV and an HTML workspace to the automatically created `interactive_quantification_results/` folder.

| Output | Contents |
| --- | --- |
| `Sample1_analysis_results.csv` — both versions | All prepared cell rows and measurements, plus one `0`/`1` membership column per saved gate. `All_Cells` is implicit. |
| `Sample1_workspace_plots.html` — v6 | Workspace plots and the current 3D view, including highlighted cells. Drawn polygon/lasso outlines are not retained. |
| `Sample1_v9_workspace_plots.html` — v9 | Workspace plots and the current 3D view, including highlighted cells and the latest completed polygon/lasso outline per 2D plot. |

**“Highlighted cells” describes the HTML display, not a selected-cells-only CSV.** Both versions export all cells to CSV; filter a named gate column to `1` for its members. Save selections as named gates before exporting if you need their membership in the CSV.

Exports with the same sample/version filename overwrite earlier exports. Both versions share the same CSV filename, so copy or rename results you want to retain before exporting another analysis of that sample.

### View or share the HTML

Open the HTML in a browser to view the exported plots. Standalone HTML supports browser interactions such as zooming and rotating the 3D view, but the Python-backed analysis operations require the running dashboard. In particular, new 2D selections in standalone HTML do not update the 3D view or save named gates.

In v9, the HTML also supports drawing/clearing 2D selections, moving threshold reference lines, and **Save PNG** for an individual plot with its visible outline. It retains only the latest completed outline on each 2D plot, rather than an outline for every saved gate. Changes made while viewing the HTML do not rewrite the saved file; reload and export through FluoJo to persist an updated analysis.

v9 requests inline resources for its HTML export. v6 uses Panel's default resource handling, so internet access may be needed to load external JavaScript resources.

### Resume an editable workspace

1. Keep the exported HTML in `interactive_quantification_results/` and the original corrected CSV and mask TIFF in `Cellpose_output/`.
2. Launch the corresponding FluoJo version, click **Refresh Saved Workspaces** if needed, select the HTML under **Load Saved HTML Workspace**, and click **Load Saved Workspace**.
3. Continue analysing and export again to save changes.

The HTML contains saved gate memberships and plot settings. v9 also restores each 2D plot's selected cells and polygon/lasso outline. v6 restores named gates and plot settings, but does not store per-plot selection state for editable reload; use saved subgroup overlays or recall a gate to highlight it again.

Keep the source corrected CSV unchanged, including its row order: saved gate membership uses row positions. The HTML does not replace the source CSV and mask needed for editable reload. Export before switching samples or closing the dashboard, as there is no automatic save.

## Troubleshooting

| Symptom | Check |
| --- | --- |
| Preparation prints nothing / produces no files | Run from the repository root and check for `Cellpose_output/*_summary_table.csv`. The search is not recursive. |
| Sample is absent from **Select File Pair** | Run preparation first; check the exact corrected CSV/mask suffixes and shared prefix. Restart the dashboard after adding new files. |
| CSV/TIFF count mismatch | Check whether the CSV has a trailing summary row, whether preparation removed a real cell, and whether mask labels are consecutive. Confirm that the files belong to the same sample. |
| Missing columns or regression errors | Check centroid headers, `CHANNEL_MAP`, numeric values, missing/infinite values and the number of valid cells. |
| No points on a log plot | The selected feature must have positive values within the chosen parent population. Try a linear axis to inspect zeros or negative values. |
| **Save Current Gate** does nothing | Enter a name and make a non-empty selection; on a histogram, click **Confirm Threshold** first. |
| Dashboard is slow | Use **Fast (2,500 points)** for 3D context and reduce the number of open plots. Gate counts and CSV rows remain unchanged. |
| HTML controls do not perform an analysis action | Reload the workspace in the running Python dashboard. Standalone HTML has no Python server. |
| Workspace cannot reload or restores incorrect cells | Restore the original filenames and unchanged corrected CSV, including row order. |

To customise folders or naming conventions, edit `data_dir` and `csv_suffix` in the preparation script, and `data_dir`, `output_dir`, `csv_suffix` and `mask_suffix` in the chosen dashboard. Keep the preprocessing output name consistent with the dashboard's expected corrected CSV suffix.

## Repository layout

- [`main/`](main/): the current preparation script and v6/v9 dashboards described here.
- [`legacy_versions/`](legacy_versions/): earlier dashboard versions retained for reference.
- [`misc/`](misc/): additional analysis scripts outside this workflow; they may require different inputs or dependencies.
- `Cellpose_output/` and `interactive_quantification_results/`: local data and analysis outputs, excluded from Git by `.gitignore`.

## Note
This project was developed with AI-assisted coding, with AI tools supporting code development and documentation.
