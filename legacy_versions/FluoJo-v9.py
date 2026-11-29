import os
import base64
import json
import re
import numpy as np
import pandas as pd
from pathlib import Path
from skimage import io
from skimage.filters import threshold_otsu
import panel as pn
import plotly.graph_objects as go
from bokeh.plotting import figure
from bokeh.models import (
    ColumnDataSource, PolySelectTool, LassoSelectTool, Span, ColorBar,
    CustomJS, SaveTool,
)
from bokeh.transform import linear_cmap
from bokeh.palettes import Turbo256

pn.extension('plotly', sizing_mode="stretch_width")

class FluoJo:
    def __init__(self):
        self.current_dir = Path(os.getcwd()).resolve()
        self.data_dir = self.current_dir/"Cellpose_output"
        self.output_dir = self.current_dir/"interactive_quantification_results"
        self.output_dir.mkdir(parents=False, exist_ok=True)

        self.csv_suffix = "-corrected.csv"
        self.mask_suffix = "_3Dflow__cellposed_filtered_cp_masks.tif"
        
        self.df = None
        self.gating_history = {} 
        self.current_global_selection = []
        self._centroid_xyz = None
        self._last_3d_base_mask = None
        self._last_3d_parent_name = 'All_Cells'
        self.plot_records = []
        
        # --- UI Elements ---
        self.file_selector = pn.widgets.Select(name='Select File Pair', options=self.get_file_pairs())
        self.saved_workspace_selector = pn.widgets.Select(
            name='Load Saved HTML Workspace',
            options=self.get_saved_workspaces(),
        )
        self.load_workspace_btn = pn.widgets.Button(
            name='Load Saved Workspace',
            button_type='primary',
        )
        self.load_workspace_btn.on_click(self.load_saved_workspace)
        self.refresh_workspaces_btn = pn.widgets.Button(
            name='Refresh Saved Workspaces',
            button_type='light',
        )
        self.refresh_workspaces_btn.on_click(self.refresh_saved_workspaces)
        self.base_population = pn.widgets.Select(name='Base Population (Parent Gate)', options=['All_Cells'])
        
        self.highlight_subgroups = pn.widgets.MultiChoice(
            name='Subgroups (2D highlight and gate calculations)', options=[],
            placeholder='Select gates to overlay or combine...'
        )
        
        # Calculated gate buttons
        self.calc_copos_btn = pn.widgets.Button(
            name='Calculate Intersection',
            button_type='success',
            width=165,
        )
        self.calc_copos_btn.on_click(self.calculate_copositive)

        self.calc_union_btn = pn.widgets.Button(
            name='Calculate Union',
            button_type='primary',
            width=165,
        )
        self.calc_union_btn.on_click(self.calculate_union)

        self.calc_difference_btn = pn.widgets.Button(
            name='Calculate Set Difference (Base − 1 Subgroup)',
            button_type='warning',
            width=335,
        )
        self.calc_difference_btn.on_click(self.calculate_set_difference)
        
        self.feature_x = pn.widgets.Select(name='Feature X')
        self.feature_y = pn.widgets.Select(name='Feature Y (Select "None" for 1D)', options=['None'])
        self.feature_z = pn.widgets.Select(name='Feature Color (Z - Optional)', options=['None'])
        self.x_axis_scale = pn.widgets.Select(
            name='X Axis Scale',
            options=['linear', 'log'],
            value='linear',
            width=130,
        )
        self.y_axis_scale = pn.widgets.Select(
            name='Y Axis Scale',
            options=['linear', 'log'],
            value='linear',
            width=130,
        )
        self.display_3d_limit = pn.widgets.Select(
            name='3D Base/Context Display',
            options={
                'Fast (2,500 points)': 2500,
                'Balanced (5,000 points)': 5000,
                'Full (all points)': 0,
            },
            value=5000,
        )
        self.display_3d_limit.param.watch(self.refresh_3d_display, 'value')
        
        self.add_plot_btn = pn.widgets.Button(name='Add Plot to Workspace', button_type='warning')
        self.add_plot_btn.on_click(self.add_2d_plot)
        
        self.clear_plots_btn = pn.widgets.Button(name='Clear Workspace', button_type='danger')
        self.clear_plots_btn.on_click(self.clear_workspace)
        
        self.gate_name_input = pn.widgets.TextInput(name='Gate Name', placeholder='e.g., Epiblast_High_GFP')
        
        self.save_gate_btn = pn.widgets.Button(name='Save Current Gate', button_type='primary')
        self.save_gate_btn.on_click(self.save_current_gate)
        
        # Remove Gate UI
        self.remove_gate_select = pn.widgets.Select(name='Select Gate to Remove', options=[])
        self.remove_gate_btn = pn.widgets.Button(name='Remove Saved Gate', button_type='danger')
        self.remove_gate_btn.on_click(self.remove_gate)
        
        self.export_csv_btn = pn.widgets.Button(name='Export CSV + HTML Workspace', button_type='success')
        self.export_csv_btn.on_click(self.export_data)
        
        self.status_text = pn.pane.Markdown("Status: Ready to load data.")
        
        self.file_selector.param.watch(self.load_data, 'value')
        
        self.plots_workspace = pn.FlexBox(align_items='start', justify_content='start')
        self.plot_3d_pane = pn.pane.Plotly()
        self.stats_table = pn.widgets.DataFrame(
            height=150,
            sizing_mode="stretch_width",
            auto_edit=False,
            show_index=False,
        )
        self.stats_table.param.watch(self.recall_saved_gate, 'selection')

    @staticmethod
    def _column_data_source(frame, columns):
        unique_columns = list(dict.fromkeys(columns))
        return ColumnDataSource({
            column: frame[column].to_numpy(copy=False)
            for column in unique_columns
        })

    def _get_centroid_xyz(self):
        if self.df is None:
            return None
        if self._centroid_xyz is None or len(self._centroid_xyz) != len(self.df):
            required = ['Centroid_X', 'Centroid_Y', 'Centroid_Z']
            missing = [column for column in required if column not in self.df.columns]
            if missing:
                raise ValueError(
                    f"Missing centroid column(s): {', '.join(missing)}"
                )
            self._centroid_xyz = self.df[required].to_numpy(
                dtype=np.float32,
                copy=True,
            )
        return self._centroid_xyz

    @staticmethod
    def _downsample_indices(indices, limit):
        indices = np.asarray(indices, dtype=int)
        if limit <= 0:
            return np.empty(0, dtype=int)
        if len(indices) <= limit:
            return indices
        positions = np.linspace(0, len(indices) - 1, num=limit, dtype=int)
        return indices[positions]

    def _display_indices(self, base_mask):
        parent_indices = np.flatnonzero(base_mask)
        context_indices = np.flatnonzero(~base_mask)
        limit = int(self.display_3d_limit.value or 0)
        total = len(parent_indices) + len(context_indices)

        if limit <= 0 or total <= limit:
            return context_indices, parent_indices
        if len(parent_indices) == 0:
            return self._downsample_indices(context_indices, limit), parent_indices
        if len(context_indices) == 0:
            return context_indices, self._downsample_indices(parent_indices, limit)

        proportional_parent = int(round(limit * len(parent_indices) / total))
        minimum_parent = min(len(parent_indices), max(1, limit // 2))
        parent_budget = min(
            len(parent_indices),
            max(proportional_parent, minimum_parent),
        )
        context_budget = min(len(context_indices), limit - parent_budget)

        remaining = limit - parent_budget - context_budget
        if remaining > 0:
            extra_parent = min(len(parent_indices) - parent_budget, remaining)
            parent_budget += extra_parent
            remaining -= extra_parent
        if remaining > 0:
            context_budget += min(
                len(context_indices) - context_budget,
                remaining,
            )

        return (
            self._downsample_indices(context_indices, context_budget),
            self._downsample_indices(parent_indices, parent_budget),
        )

    def refresh_3d_display(self, event=None):
        if self.df is None:
            return
        base_mask = self._last_3d_base_mask
        if base_mask is None or len(base_mask) != len(self.df):
            base_mask = np.ones(len(self.df), dtype=bool)
        self.update_3d_plot(
            base_mask=base_mask,
            parent_name=self._last_3d_parent_name,
            highlight_global_indices=self.current_global_selection,
        )

    def get_file_pairs(self):
        if not self.data_dir.exists():
            return {"(Data Directory Not Found)": None}
        csv_files = list(self.data_dir.glob(f"*{self.csv_suffix}"))
        pairs = {"-- Select a File --": None}
        for csv in csv_files:
            prefix = csv.name.replace(self.csv_suffix, "")
            expected_tif = self.data_dir / f"{prefix}{self.mask_suffix}"
            if expected_tif.exists():
                pairs[prefix] = {"csv": csv, "tif": expected_tif}
        return pairs

    def get_saved_workspaces(self):
        workspaces = {"-- Select a Saved Workspace --": None}
        for html_path in sorted(self.output_dir.glob("*_workspace_plots.html")):
            workspaces[html_path.name] = html_path
        return workspaces

    def refresh_saved_workspaces(self, event=None):
        self.saved_workspace_selector.options = self.get_saved_workspaces()

    def _load_selection(self, selection):
        if not selection: return
        try:
            self.status_text.object = "Status: Loading and validating data..."
            self.plots_workspace[:] = []
            self.plot_records = []
            self.current_global_selection = []

            csv_path = selection["csv"]
            tif_path = selection["tif"]

            self.df = pd.read_csv(csv_path)
            self.df['_orig_index'] = np.arange(len(self.df))
            self._centroid_xyz = None
            self._get_centroid_xyz()

            mask = io.imread(tif_path)
            num_tif_cells = np.max(mask)
            del mask

            if len(self.df) != num_tif_cells:
                self.status_text.object = f"⚠️ **Mismatch!** CSV: {len(self.df)}, TIF: {num_tif_cells} cells."
            else:
                self.status_text.object = f"✅ Success! Loaded {len(self.df)} cells."

            self.gating_history = {'All_Cells': np.ones(len(self.df), dtype=bool)}
            self.update_gate_selectors()
            self.base_population.value = 'All_Cells'

            numeric_cols = self.df.select_dtypes(include=[np.number]).columns.tolist()
            if '_orig_index' in numeric_cols: numeric_cols.remove('_orig_index')

            self.feature_x.options = numeric_cols
            self.feature_y.options = ['None'] + numeric_cols
            self.feature_z.options = ['None'] + numeric_cols

            if len(numeric_cols) > 0: self.feature_x.value = numeric_cols[0]

            self.update_stats()
            self.update_3d_plot()
        except Exception as e:
            self.status_text.object = f"❌ **Error:** {str(e)}"

    def load_data(self, event):
        self._load_selection(event.new)

    def _workspace_state(self, prefix):
        plots = []
        for record in self.plot_records:
            plot_state = {
                'x_col': record['x_col'],
                'y_col': record['y_col'],
                'z_col': record['z_col'],
                'x_axis_scale': record['x_axis_scale'],
                'y_axis_scale': record['y_axis_scale'],
                'base_gate': record['base_gate'],
                'highlight_subgroups': record['highlight_subgroups'],
                'x_threshold': float(record['x_threshold'].value),
                'y_threshold': None,
            }
            if record['y_threshold'] is not None:
                plot_state['y_threshold'] = float(record['y_threshold'].value)
            source = record['source']
            if source is not None:
                # Store original row IDs, not positions in a log-filtered plot.
                plot_state['selected_indices'] = [
                    int(source.data['_orig_index'][i])
                    for i in source.selected.indices
                ]
                plot_state['selection_polygon'] = {
                    axis: [list(map(float, vertices)) for vertices in values]
                    for axis, values in record['polygon_source'].data.items()
                }
            plots.append(plot_state)

        return {
            'format': 'FluoJo-v9',
            'prefix': prefix,
            'csv_filename': self.file_selector.value['csv'].name,
            'tif_filename': self.file_selector.value['tif'].name,
            'display_3d_limit': int(self.display_3d_limit.value or 0),
            'gates': {
                gate: np.flatnonzero(mask).astype(int).tolist()
                for gate, mask in self.gating_history.items()
                if gate != 'All_Cells'
            },
            'plots': plots,
        }

    @staticmethod
    def _embed_workspace_state(html_path, state):
        encoded_state = base64.b64encode(
            json.dumps(state, separators=(',', ':')).encode('utf-8')
        ).decode('ascii')
        state_tag = (
            '<script id="fluojo-workspace-state" type="application/json">'
            f'{encoded_state}</script>'
        )
        html_text = html_path.read_text(encoding='utf-8')
        # Inline JavaScript libraries can themselves contain "</body>" strings.
        # Insert at the document's closing tag, never inside a library script.
        before, closing_tag, after = html_text.rpartition('</body>')
        if not closing_tag:
            raise ValueError('Exported HTML is missing its closing body tag.')
        html_text = f'{before}{state_tag}\n{closing_tag}{after}'
        html_path.write_text(html_text, encoding='utf-8')

    @staticmethod
    def _read_workspace_state(html_path):
        marker = '<script id="fluojo-workspace-state" type="application/json">'
        html_text = html_path.read_text(encoding='utf-8')
        if marker not in html_text:
            return None
        encoded_state = html_text.split(marker, 1)[1].split('</script>', 1)[0]
        return json.loads(base64.b64decode(encoded_state).decode('utf-8'))

    def _matching_file_pair(self, state, prefix):
        pairs = self.get_file_pairs()
        if state is not None:
            csv_filename = state.get('csv_filename')
            tif_filename = state.get('tif_filename')
            for pair in pairs.values():
                if pair and pair['csv'].name == csv_filename and pair['tif'].name == tif_filename:
                    return pairs, pair

        if prefix in pairs:
            return pairs, pairs[prefix]
        for label, pair in pairs.items():
            if pair and label.rstrip('_') == prefix:
                return pairs, pair
        return pairs, None

    def _restore_gates_from_analysis_csv(self, prefix):
        analysis_path = self.output_dir / f"{prefix}_analysis_results.csv"
        analysis_df = pd.read_csv(analysis_path)
        if len(analysis_df) != len(self.df):
            raise ValueError(
                f"Saved analysis CSV has {len(analysis_df)} cells, but the source CSV has {len(self.df)}."
            )

        source_columns = set(self.df.columns) - {'_orig_index'}
        gate_columns = [
            column for column in analysis_df.columns
            if column not in source_columns
        ]
        for gate in gate_columns:
            self.gating_history[gate] = analysis_df[gate].to_numpy() == 1

    def _restore_gates_from_state(self, gate_state):
        for gate, indices in gate_state.items():
            mask = np.zeros(len(self.df), dtype=bool)
            mask[np.asarray(indices, dtype=int)] = True
            self.gating_history[gate] = mask

    def _restore_workspace_plots(self, plot_states):
        for plot_state in plot_states:
            self.feature_x.value = plot_state['x_col']
            self.feature_y.value = plot_state['y_col']
            self.feature_z.value = plot_state['z_col']
            self.x_axis_scale.value = plot_state['x_axis_scale']
            self.y_axis_scale.value = plot_state['y_axis_scale']
            self.base_population.value = plot_state['base_gate']
            self.highlight_subgroups.value = plot_state['highlight_subgroups']

            previous_count = len(self.plot_records)
            self.add_2d_plot()
            if len(self.plot_records) == previous_count:
                continue

            record = self.plot_records[-1]
            record['x_threshold'].value = plot_state['x_threshold']
            if record['y_threshold'] is not None:
                record['y_threshold'].value = plot_state['y_threshold']
            source = record['source']
            if source is not None:
                # v6/v7 states have no polygon or per-plot selection fields.
                polygon = plot_state.get('selection_polygon', {'xs': [], 'ys': []})
                record['polygon_source'].data = {
                    'xs': [list(vertices) for vertices in polygon['xs']],
                    'ys': [list(vertices) for vertices in polygon['ys']],
                }
                selected = set(plot_state.get('selected_indices', []))
                source.selected.indices = [
                    i for i, original_index in enumerate(source.data['_orig_index'])
                    if int(original_index) in selected
                ]

    def load_saved_workspace(self, event=None):
        html_path = self.saved_workspace_selector.value
        if not html_path:
            return

        try:
            state = self._read_workspace_state(html_path)
            suffix = '_workspace_plots.html'
            prefix = html_path.name[:-len(suffix)]
            if state is not None:
                prefix = state['prefix']

            pairs, pair = self._matching_file_pair(state, prefix)
            if pair is None:
                raise FileNotFoundError(
                    f"No matching corrected CSV and mask TIFF were found for {prefix}."
                )

            self.file_selector.options = pairs
            if self.file_selector.value == pair:
                self._load_selection(pair)
            else:
                self.file_selector.value = pair

            if state is None:
                self._restore_gates_from_analysis_csv(prefix)
            else:
                self._restore_gates_from_state(state['gates'])

            self.update_gate_selectors()
            self.update_stats()
            self.base_population.value = 'All_Cells'

            if state is None:
                self.status_text.object = (
                    f"✅ **Loaded legacy workspace data and gates for {prefix}.** "
                    "The v5 HTML does not contain editable plot definitions, so its plots must be recreated."
                )
                return

            self.display_3d_limit.value = state['display_3d_limit']
            self._restore_workspace_plots(state['plots'])
            self.status_text.object = (
                f"✅ **Loaded editable workspace: {html_path.name}** "
                f"({len(self.gating_history) - 1} gates, {len(self.plot_records)} plots)."
            )
        except Exception as e:
            self.status_text.object = f"❌ **Workspace load error:** {str(e)}"

    def update_gate_selectors(self):
        opts = list(self.gating_history.keys())
        named_gates = [gate for gate in opts if gate != 'All_Cells']
        self.base_population.options = opts
        self.highlight_subgroups.options = named_gates
        self.remove_gate_select.options = named_gates

    def _set_current_selection(self, indices, base_mask=None, parent_name='All_Cells'):
        """Update the active selection and its 3D highlight together."""
        self.current_global_selection = [int(index) for index in indices]
        self.update_3d_plot(
            base_mask=base_mask,
            parent_name=parent_name,
            highlight_global_indices=self.current_global_selection,
        )

    def _store_gate(self, name, mask):
        """Register a gate and refresh the shared gate controls."""
        self.gating_history[name] = mask
        self.gate_name_input.value = ''
        self.update_gate_selectors()
        self.update_stats()

    def recall_saved_gate(self, event):
        if self.df is None or not event.new:
            return

        selection = list(event.new)
        row_index = selection[-1]
        table = self.stats_table.value
        if table is None or table.empty:
            return

        if row_index in table.index:
            gate_name = table.loc[row_index, 'Gate']
        elif isinstance(row_index, (int, np.integer)) and 0 <= row_index < len(table):
            gate_name = table.iloc[int(row_index)]['Gate']
        else:
            return

        if gate_name not in self.gating_history:
            return

        if gate_name == 'All_Cells':
            self._set_current_selection([])
            self.status_text.object = "Showing all cells in the 3D centroid plot."
            return

        selected_indices = np.flatnonzero(
            self.gating_history[gate_name]
        ).astype(int).tolist()
        self._set_current_selection(
            selected_indices,
            base_mask=self.gating_history['All_Cells'],
            parent_name='All_Cells',
        )
        self.status_text.object = (
            f"Re-highlighted saved gate: {gate_name} "
            f"({len(selected_indices)} cells) in the 3D centroid plot."
        )

    def clear_workspace(self, event):
        self.plots_workspace[:] = []
        self.plot_records = []
        self._set_current_selection([])
        self.status_text.object = "🧹 **Workspace cleared.**"

    def remove_plot(self, plot_card):
        self.plots_workspace.remove(plot_card)
        self.plot_records = [
            record for record in self.plot_records
            if record['card'] is not plot_card
        ]

    def remove_gate(self, event):
        gate_name = self.remove_gate_select.value
        if gate_name and gate_name in self.gating_history:
            del self.gating_history[gate_name]
            self.update_gate_selectors()
            self.update_stats()
            self.status_text.object = f"🗑️ **Removed gate: {gate_name}**"

    def _calculated_gate_inputs(self, action_label):
        if self.df is None:
            self.status_text.object = "⚠️ **Load a sample before calculating a gate.**"
            return None, None, None

        name = self.gate_name_input.value.strip()
        if not name:
            self.status_text.object = f"⚠️ **Enter a gate name before calculating {action_label}.**"
            return None, None, None

        base_gate = self.base_population.value
        subgroups = list(self.highlight_subgroups.value or [])
        if not subgroups:
            self.status_text.object = f"⚠️ **Select at least one highlighted subgroup before calculating {action_label}.**"
            return None, None, None

        return name, base_gate, subgroups

    def _save_calculated_gate(self, name, mask, base_gate, action_label, subgroups):
        self._store_gate(name, mask)
        selected_indices = np.flatnonzero(mask).astype(int).tolist()
        self._set_current_selection(
            selected_indices,
            base_mask=self.gating_history[base_gate],
            parent_name=base_gate,
        )

        cell_count = int(mask.sum())
        subgroup_text = ", ".join(subgroups)
        self.status_text.object = (
            f"✅ **Saved {action_label}: {name} "
            f"({cell_count} cells; from {subgroup_text})**"
        )

    def calculate_copositive(self, event):
        name, base_gate, subgroups = self._calculated_gate_inputs("intersection")
        if name is None:
            return

        combined_mask = self.gating_history[base_gate].copy()
        for sg in subgroups:
            combined_mask = combined_mask & self.gating_history[sg]

        self._save_calculated_gate(name, combined_mask, base_gate, "intersection", subgroups)

    def calculate_union(self, event):
        name, base_gate, subgroups = self._calculated_gate_inputs("union")
        if name is None:
            return

        combined_mask = np.zeros(len(self.df), dtype=bool)
        for sg in subgroups:
            combined_mask = combined_mask | self.gating_history[sg]
        combined_mask = combined_mask & self.gating_history[base_gate]

        self._save_calculated_gate(name, combined_mask, base_gate, "union", subgroups)

    def calculate_set_difference(self, event):
        name, base_gate, subgroups = self._calculated_gate_inputs(
            "set difference"
        )
        if name is None:
            return
        if len(subgroups) != 1:
            self.status_text.object = (
                "⚠️ **Set Difference requires exactly one highlighted subgroup. "
                "The result is Base Population minus that subgroup.**"
            )
            return

        subtract_gate = subgroups[0]
        if subtract_gate == base_gate:
            self.status_text.object = (
                "⚠️ **The Base Population and subgroup must be different. "
                "Subtracting a gate from itself would produce an empty gate.**"
            )
            return

        combined_mask = (
            self.gating_history[base_gate]
            & ~self.gating_history[subtract_gate]
        )
        self._save_calculated_gate(
            name,
            combined_mask,
            base_gate,
            "set difference",
            [f"{base_gate} − {subtract_gate}"],
        )

    def _current_plot_settings(self):
        return {
            'x_col': self.feature_x.value,
            'y_col': self.feature_y.value,
            'z_col': self.feature_z.value,
            'x_axis_scale': self.x_axis_scale.value,
            'y_axis_scale': self.y_axis_scale.value,
            'base_gate': self.base_population.value,
            'highlight_subgroups': list(self.highlight_subgroups.value or []),
        }

    @staticmethod
    def _filter_plot_data(frame, settings):
        """Filter display rows for log axes without changing the parent population."""
        for axis in ('x', 'y'):
            column = settings[f'{axis}_col']
            if column != 'None' and settings[f'{axis}_axis_scale'] == 'log':
                frame = frame[pd.to_numeric(frame[column], errors='coerce') > 0]
        return frame

    @staticmethod
    def _new_plot(settings):
        histogram = settings['y_col'] == 'None'
        label = settings['x_col'] if histogram else f"{settings['x_col']} vs {settings['y_col']}"
        plot = figure(
            title=f"{'1D' if histogram else '2D'}: {label} ({settings['base_gate']})",
            tools='pan,wheel_zoom,reset', width=350, height=300,
            x_axis_type=settings['x_axis_scale'],
            y_axis_type=settings['y_axis_scale'],
            output_backend='canvas' if histogram else 'webgl',
        )
        plot.xaxis.axis_label = settings['x_col']
        plot.yaxis.axis_label = 'Frequency' if histogram else settings['y_col']
        return plot

    @staticmethod
    def _threshold_input(plot, name, value, color, dimension='height', width=110):
        line = Span(
            location=value, dimension=dimension, line_color=color,
            line_dash='dashed', line_width=2,
        )
        plot.add_layout(line)
        widget = pn.widgets.FloatInput(name=name, value=value, width=width)
        # Python restores saved values; JavaScript also works in standalone HTML.
        widget.param.watch(lambda event: setattr(line, 'location', event.new), 'value')
        widget.jslink(line, value='location')
        return widget

    def _create_histogram(self, plot, settings, subset_df, plot_df, base_mask):
        x_col = settings['x_col']
        log_x = settings['x_axis_scale'] == 'log'
        log_y = settings['y_axis_scale'] == 'log'
        data = pd.to_numeric(plot_df[x_col], errors='coerce').dropna().to_numpy()
        default = float(np.nanmean(data)) if len(data) else 0.0
        if len(data):
            if log_x:
                low, high = float(data.min()), float(data.max())
                if low == high:
                    low, high = low / np.sqrt(10), high * np.sqrt(10)
                bins = np.geomspace(low, high, 51)
            else:
                bins = 50
            hist, edges = np.histogram(data, bins=bins)
            visible = hist > 0 if log_y else np.ones(len(hist), dtype=bool)
            plot.quad(
                top=hist[visible], bottom=0.5 if log_y else 0,
                left=edges[:-1][visible], right=edges[1:][visible],
                fill_color='skyblue', line_color='white',
            )
            try:
                otsu = threshold_otsu(hist=(hist, (edges[:-1] + edges[1:]) / 2))
                plot.line(
                    [otsu, otsu], [0.5 if log_y else 0, max(hist)],
                    color='orange', line_width=2, legend_label=f'Otsu: {otsu:.2f}',
                )
                default = float(otsu)
            except Exception:
                pass  # Keep the arithmetic-mean fallback when Otsu cannot be calculated.

        threshold = self._threshold_input(plot, f'{x_col} Thresh', default, 'red', width=120)
        confirm = pn.widgets.Button(name='Confirm Threshold', button_type='success', width=140)

        def confirm_threshold(event):
            value = threshold.value
            if value is None:
                self.status_text.object = '⚠️ **Enter a threshold before confirming.**'
                return
            if log_x and value <= 0:
                self.status_text.object = '⚠️ **Log-axis thresholds must be greater than 0.**'
                return
            values = pd.to_numeric(subset_df[x_col], errors='coerce')
            selected = subset_df.loc[values > value, '_orig_index'].astype(int).tolist()
            self._set_current_selection(selected, base_mask, settings['base_gate'])
            percent = round(len(selected) / len(subset_df) * 100.0, 3)
            self.status_text.object = (
                f"✅ **Confirmed threshold:** {x_col} > {value:.4g} "
                f"selected {len(selected)} cells ({percent}% of {settings['base_gate']})."
            )

        confirm.on_click(confirm_threshold)
        return {
            'x_threshold': threshold, 'y_threshold': None,
            'source': None, 'polygon_source': None, 'confirm_button': confirm,
        }

    def _add_subgroup_highlights(self, plot, settings, base_mask):
        colors = ['green', 'yellow', 'magenta', 'cyan', 'orange']
        for i, subgroup in enumerate(settings['highlight_subgroups']):
            frame = self._filter_plot_data(
                self.df[base_mask & self.gating_history[subgroup]], settings,
            )
            if not frame.empty:
                source = self._column_data_source(frame, [settings['x_col'], settings['y_col']])
                plot.scatter(
                    x=settings['x_col'], y=settings['y_col'], source=source,
                    size=5, alpha=0.5, color=colors[i % len(colors)], legend_label=subgroup,
                )
        if plot.legend:
            plot.legend.click_policy = 'hide'
            plot.legend.label_text_font_size = '8pt'

    @staticmethod
    def _add_polygon_tools(plot, renderer):
        """Draw a permanent copy of the latest polygon/lasso tool outline."""
        polygon_source = ColumnDataSource(data={'xs': [], 'ys': []})
        plot.patches(
            xs='xs', ys='ys', source=polygon_source,
            fill_alpha=0, line_color='#1259a7', line_width=2, level='overlay',
        )
        plot.add_tools(
            PolySelectTool(renderers=[renderer]),
            LassoSelectTool(renderers=[renderer], continuous=False),
        )
        plot.js_on_event('selectiongeometry', CustomJS(
            args={'polygon_source': polygon_source},
            code="""
            if (!cb_obj.final || cb_obj.geometry.type !== 'poly') return;
            const xs = Array.from(cb_obj.geometry.x);
            const ys = Array.from(cb_obj.geometry.y);
            if (xs.length < 3 || xs.length !== ys.length ||
                !xs.every(Number.isFinite) || !ys.every(Number.isFinite)) return;
            polygon_source.data = {xs: [xs], ys: [ys]};
            """,
        ))
        return polygon_source

    def _create_scatter(self, plot, settings, plot_df, base_mask):
        x_col, y_col, z_col = (settings[key] for key in ('x_col', 'y_col', 'z_col'))
        columns = [x_col, y_col, '_orig_index'] + ([z_col] if z_col != 'None' else [])
        source = self._column_data_source(plot_df, columns)

        def selection_callback(attr, old, new):
            selected = [int(source.data['_orig_index'][i]) for i in new]
            self._set_current_selection(selected, base_mask, settings['base_gate'])

        source.selected.on_change('indices', selection_callback)
        color, alpha = 'gray', 0.3
        if z_col != 'None':
            values = plot_df[z_col]
            low, high = (0.0, 1.0) if values.isna().all() else (float(values.min()), float(values.max()))
            if low == high:
                high += 0.1
            color = linear_cmap(field_name=z_col, palette=Turbo256, low=low, high=high)
            alpha = 0.6
            plot.add_layout(ColorBar(color_mapper=color['transform'], width=8, location=(0, 0), title=z_col), 'right')
        renderer = plot.scatter(
            x=x_col, y=y_col, source=source, size=4, alpha=alpha,
            color=color, nonselection_alpha=0.1, selection_color='red',
        )
        self._add_subgroup_highlights(plot, settings, base_mask)
        polygon_source = self._add_polygon_tools(plot, renderer)
        return {
            'source': source, 'polygon_source': polygon_source,
            'x_threshold': self._threshold_input(plot, 'X Thresh', float(plot_df[x_col].mean()), 'red'),
            'y_threshold': self._threshold_input(plot, 'Y Thresh', float(plot_df[y_col].mean()), 'green', 'width'),
        }

    def _plot_actions(self, plot, settings, source, polygon_source):
        sample = self.file_selector.value['csv'].stem if self.file_selector.value else 'FluoJo'
        label = settings['x_col']
        if settings['y_col'] != 'None':
            label += f"_vs_{settings['y_col']}"
        filename = re.sub(r'[^\w.-]+', '_', f"{sample}_{settings['base_gate']}_{label}")
        save_tool = SaveTool(filename=f'{filename}.png', description='Save PNG')
        plot.add_tools(save_tool)
        save = pn.widgets.Button(name='Save PNG', button_type='primary', width=100)
        # Bokeh exports its canvas and polygon overlay entirely in the browser.
        save.jscallback(args={'save_tool': save_tool}, clicks='save_tool.do.emit()')
        actions = pn.Row(save)
        if source is not None:
            clear = pn.widgets.Button(name='Clear Selection', width=120)
            clear.jscallback(
                args={'source': source, 'polygon_source': polygon_source},
                clicks="""
                source.selected.indices = [];
                polygon_source.data = {xs: [], ys: []};
                """,
            )
            actions.append(clear)
        return actions

    def _build_plot_card(self, record, confirm_button=None, standalone=False):
        """Omit Python-only controls from the standalone HTML view."""
        thresholds = pn.Row(record['x_threshold'])
        if record['y_threshold'] is not None:
            thresholds.append(record['y_threshold'])
        if confirm_button is not None and not standalone:
            thresholds.append(confirm_button)
        if standalone:
            header = thresholds
            actions, pane = record['actions'].clone(), record['pane'].clone()
        else:
            remove = pn.widgets.Button(name='✖ Remove Plot', button_type='danger', width=100)
            header = pn.Row(thresholds, pn.Spacer(), remove)
            actions, pane = record['actions'], record['pane']
        card = pn.Column(header, actions, pane, styles={'background': '#f5f5f5', 'padding': '10px'})
        if not standalone:
            remove.on_click(lambda event: self.remove_plot(card))
        return card

    def add_2d_plot(self, event=None):
        """Add a histogram or scatter plot using the current workspace controls."""
        if self.df is None or not self.feature_x.value:
            return
        settings = self._current_plot_settings()
        try:
            base_mask = self.gating_history[settings['base_gate']]
            subset_df = self.df[base_mask]
            plot_df = self._filter_plot_data(subset_df, settings)
            if plot_df.empty:
                log_axis = settings['x_axis_scale'] == 'log' or (
                    settings['y_col'] != 'None' and settings['y_axis_scale'] == 'log'
                )
                self.status_text.object = (
                    '⚠️ **No positive values are available for the selected log axis plot.**'
                    if log_axis else '⚠️ **No cells are available in the selected base population.**'
                )
                return

            plot = self._new_plot(settings)
            if settings['y_col'] == 'None':
                parts = self._create_histogram(plot, settings, subset_df, plot_df, base_mask)
            else:
                parts = self._create_scatter(plot, settings, plot_df, base_mask)
            confirm = parts.pop('confirm_button', None)
            record = {**settings, **parts, 'pane': pn.pane.Bokeh(plot)}
            record['actions'] = self._plot_actions(plot, settings, record['source'], record['polygon_source'])
            record['card'] = self._build_plot_card(record, confirm_button=confirm)
            self.plots_workspace.append(record['card'])
            self.plot_records.append(record)
            dropped = len(subset_df) - len(plot_df)
            if dropped:
                self.status_text.object = f'Added plot. Filtered {dropped} non-positive points for log axis display.'
        except Exception as error:
            self.status_text.object = f'❌ **Error:** {error}'


    def update_3d_plot(self, base_mask=None, parent_name="All_Cells", highlight_global_indices=None):
        if self.df is None:
            return
        if base_mask is None:
            base_mask = np.ones(len(self.df), dtype=bool)
        else:
            base_mask = np.asarray(base_mask, dtype=bool)

        self._last_3d_base_mask = base_mask.copy()
        self._last_3d_parent_name = parent_name

        centroid_xyz = self._get_centroid_xyz()
        context_indices, parent_indices = self._display_indices(base_mask)
        traces = []

        if len(context_indices):
            context_xyz = centroid_xyz[context_indices]
            traces.append(go.Scatter3d(
                x=context_xyz[:, 0],
                y=context_xyz[:, 1],
                z=context_xyz[:, 2],
                mode='markers',
                marker=dict(size=2, color='gray', opacity=0.2),
                name='Context',
                hoverinfo='skip',
            ))

        parent_xyz = centroid_xyz[parent_indices]
        traces.append(go.Scatter3d(
            x=parent_xyz[:, 0],
            y=parent_xyz[:, 1],
            z=parent_xyz[:, 2],
            mode='markers',
            marker=dict(size=3, color='steelblue', opacity=0.5),
            name=parent_name,
        ))

        if highlight_global_indices:
            highlight_indices = np.asarray(
                highlight_global_indices,
                dtype=int,
            )
            highlight_indices = highlight_indices[
                (highlight_indices >= 0) & (highlight_indices < len(self.df))
            ]
            if len(highlight_indices):
                highlight_xyz = centroid_xyz[highlight_indices]
                traces.append(go.Scatter3d(
                    x=highlight_xyz[:, 0],
                    y=highlight_xyz[:, 1],
                    z=highlight_xyz[:, 2],
                    mode='markers',
                    marker=dict(size=4, color='red', opacity=1.0),
                    name='Selection',
                ))

        displayed_count = len(context_indices) + len(parent_indices)
        if displayed_count < len(self.df):
            detail = (
                f" — showing {displayed_count:,}/{len(self.df):,} "
                "base/context points"
            )
        else:
            detail = ""

        fig = go.Figure(data=traces)
        fig.update_layout(
            title=f"3D Map (Parent: {parent_name}){detail}",
            scene=dict(
                aspectmode='cube',
                aspectratio=dict(x=1, y=1, z=1),
            ),
            width=500,
            height=450,
            margin=dict(l=0, r=0, b=0, t=30),
            uirevision='constant',
        )
        self.plot_3d_pane.object = fig

    def save_current_gate(self, event):
        name = self.gate_name_input.value.strip()
        if not name or not self.current_global_selection: return
        mask = np.zeros(len(self.df), dtype=bool)
        mask[self.current_global_selection] = True
        self._store_gate(name, mask)
        self.status_text.object = f"✅ **Saved: {name}**"

    def update_stats(self):
        stats = [{"Gate": k, "Cell_Count": v.sum()} for k, v in self.gating_history.items()]
        self.stats_table.selection = []
        self.stats_table.value = pd.DataFrame(stats)

    def export_data(self, event):
        if self.df is None or not self.file_selector.value: return
        
        out_df = self.df.drop(columns=['_orig_index'], errors='ignore').copy()
        for gate, mask in self.gating_history.items():
            if gate != 'All_Cells': out_df[gate] = mask.astype(int)
            
        # Extract the prefix of the currently selected file
        prefix = self.file_selector.value['csv'].name.replace(self.csv_suffix, "")
        
        # Clean up any trailing underscore if present to avoid names like 'Sample1__analysis_results.csv'
        if prefix.endswith('_'):
            prefix = prefix[:-1]
            
        out_filename = f"{prefix}_analysis_results.csv"
        out_path = self.output_dir / out_filename
        
        out_df.to_csv(out_path, index=False)
        self.status_text.object = f"💾 **Saved to: {out_path.name}**"
        status_msg = self.status_text.object

        # Export a standalone view with browser-side controls only.
        if len(self.plots_workspace) > 0 or self.plot_3d_pane.object is not None:
            try:
                html_filename = f"{prefix}_v9_workspace_plots.html"
                html_path = self.output_dir / html_filename
                
                export_plots = self.plots_workspace.clone(objects=[
                    self._build_plot_card(record, standalone=True)
                    for record in self.plot_records
                ])
                export_layout = pn.Column(
                    f"## Spatial Gating Analysis Plots: {prefix}",
                    "Save PNG works here without FluoJo running. Each 2D plot keeps its latest "
                    "completed polygon/lasso and selected cells. Use FluoJo to save named gates "
                    "or export an updated workspace; browser changes do not rewrite this HTML file.",
                    pn.Row(export_plots, self.plot_3d_pane.clone())
                )
                
                # Save as interactive HTML
                export_layout.save(str(html_path), title=f"{prefix} Gating Plots", resources='inline')
                self._embed_workspace_state(
                    html_path,
                    self._workspace_state(prefix),
                )
                self.refresh_saved_workspaces()
                status_msg = f"💾 **Saved CSV:** {out_filename} <br> **Saved Plots:** {html_filename}"
            except Exception as e:
                status_msg = f"💾 **Saved CSV:** {out_filename} <br> ⚠️ Plot export failed: {str(e)}"
                
        self.status_text.object = status_msg

    def view(self):
        controls = pn.Column(
            "### Spatial Gating Tool — FluoJo v9", self.file_selector,
            self.saved_workspace_selector,
            pn.Row(self.load_workspace_btn, self.refresh_workspaces_btn),
            self.status_text, pn.layout.Divider(),
            self.base_population, self.highlight_subgroups,
            self.gate_name_input, self.save_gate_btn,
            pn.Row(self.calc_copos_btn, self.calc_union_btn),
            self.calc_difference_btn,
            pn.layout.Divider(),
            pn.Row(self.feature_x, self.feature_y), self.feature_z,
            pn.Row(self.x_axis_scale, self.y_axis_scale),
            pn.Row(self.add_plot_btn, self.clear_plots_btn),
            pn.pane.Markdown(
                "**Save PNG** exports an individual plot, including its visible outline. "
                "Each 2D plot retains its latest completed polygon/lasso and selection "
                "when you export or reload the workspace."
            ),
            pn.layout.Divider(), "**3D Performance**",
            self.display_3d_limit,
            pn.pane.Markdown(
                "This limits only blue/grey 3D rendering. "
                "Gates, selections, statistics, and exports still use all cells."
            ),
            pn.layout.Divider(), "**Manage Gates**", self.remove_gate_select, self.remove_gate_btn,
            pn.pane.Markdown("Click a gate row to re-highlight it in the 3D centroid plot."),
            self.stats_table, self.export_csv_btn, width=350
        )
        return pn.Row(controls, self.plots_workspace, self.plot_3d_pane)

if __name__ == '__main__':
    tool = FluoJo()
    tool.view().show()
