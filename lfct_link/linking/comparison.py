import logging
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.lines import Line2D
import pandas as pd

from ..common import gap_dir

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

ARCH_LABEL = {'cnn': 'CNN', 'cnn_lstm': 'CNN_LSTM', 'cnn_transformer': 'CNN_Transformer'}
APPROACHES = ['ground_truth', 'model_based', 'density_based', 'kalman_filter']


class SimplifiedLineageComparison:
    
    def __init__(self, gap, model_label):
        self.gap = gap
        self.model_label = model_label
        self.gt_connections = set()
        self.lap_connections = set()
        self.lap_cnn_connections = set()
        self.gap_df = None
        self.normal_cell_ids = set()
        
    def load_ground_truth_from_lap_data(self, lap_data_csv_path):
        logger.info("Loading ground truth from lap_data.csv...")
        
        data = pd.read_csv(lap_data_csv_path)
        original_count = len(data)

        frame_future_col = f'frame_t_plus_{self.gap}'
        px_col = f'position_x_t_plus_{self.gap}'
        py_col = f'position_y_t_plus_{self.gap}'
        
        if 'cell_lifecycle' in data.columns:
            data = data[data['cell_lifecycle'].isin(['normal'])].copy()
            logger.info(f"Filtered by cell_lifecycle='normal': {len(data)}/{original_count} rows")
        
        data = data[(data['target_spot_id'].notna()) & (data['target_spot_id'] != -1)].copy()
        logger.info(f"Filtered out invalid targets: {len(data)} rows remaining")
        
        data = data[
            (data['position_x_t'].notna()) & 
            (data['position_y_t'].notna()) &
            (data[px_col].notna()) & 
            (data[py_col].notna())
        ].copy()
        logger.info(f"Filtered out empty positions: {len(data)} rows remaining")
        
        self.normal_cell_ids = set(data['cell_id'].unique()) | set(data['target_spot_id'].unique())
        logger.info(f"Normal cell IDs collected: {len(self.normal_cell_ids)}")
        
        self.gt_connections = set()
        for _, row in data.iterrows():
            frame_t = int(row['frame_t'])
            frame_t_plus = int(row[frame_future_col])
            cell_id = int(row['cell_id'])
            target_id = int(row['target_spot_id'])
            self.gt_connections.add((frame_t, frame_t_plus, cell_id, target_id))
        
        logger.info(f"Ground truth connections loaded: {len(self.gt_connections)}")
        return self.gt_connections
    
    def load_lineage_tree_for_visualization(self, gt_csv_path):
        logger.info("Loading lineage tree for visualization...")
        self.gap_df = pd.read_csv(gt_csv_path)
        logger.info(f"Loaded lineage tree with {len(self.gap_df)} rows")
        return self.gap_df
    
    def load_lap_results(self, lap_csv_path, method='lap'):
        logger.info(f"Loading {method.upper()} results...")
        df = pd.read_csv(lap_csv_path)
        connections = set()
        
        for _, row in df.iterrows():
            if pd.notna(row['source_cell_id']) and pd.notna(row['target_spot_id']):
                source_id = int(row['source_cell_id'])
                target_id = int(row['target_spot_id'])
                frame_start = int(row['frame_start'])
                frame_end = int(row['frame_end'])
                
                connections.add((frame_start, frame_end, source_id, target_id))
        
        if method == 'lap':
            self.lap_connections = connections
        else:
            self.lap_cnn_connections = connections
            
        logger.info(f"Loaded {len(connections)} {method.upper()} connections")
        return connections
    
    def calculate_metrics(self):
        results = {}
        
        lap_tp = self.lap_connections & self.gt_connections
        lap_fp = self.lap_connections - self.gt_connections
        
        lap_precision = len(lap_tp) / len(self.lap_connections) if len(self.lap_connections) > 0 else 0
        lap_recall = len(lap_tp) / len(self.gt_connections) if len(self.gt_connections) > 0 else 0
        lap_f1 = 2 * (lap_precision * lap_recall) / (lap_precision + lap_recall) if (lap_precision + lap_recall) > 0 else 0
        
        results['LAP'] = {
            'Total_GT': len(self.gt_connections),
            'Total_Predictions': len(self.lap_connections),
            'True_Positives': len(lap_tp),
            'False_Positives': len(lap_fp),
            'Precision': lap_precision,
            'Recall': lap_recall,
            'F1_Score': lap_f1
        }
        
        lap_cnn_tp = self.lap_cnn_connections & self.gt_connections
        lap_cnn_fp = self.lap_cnn_connections - self.gt_connections
        
        lap_cnn_precision = len(lap_cnn_tp) / len(self.lap_cnn_connections) if len(self.lap_cnn_connections) > 0 else 0
        lap_cnn_recall = len(lap_cnn_tp) / len(self.gt_connections) if len(self.gt_connections) > 0 else 0
        lap_cnn_f1 = 2 * (lap_cnn_precision * lap_cnn_recall) / (lap_cnn_precision + lap_cnn_recall) if (lap_cnn_precision + lap_cnn_recall) > 0 else 0
        
        results['LAP_CNN'] = {
            'Total_GT': len(self.gt_connections),
            'Total_Predictions': len(self.lap_cnn_connections),
            'True_Positives': len(lap_cnn_tp),
            'False_Positives': len(lap_cnn_fp),
            'Precision': lap_cnn_precision,
            'Recall': lap_cnn_recall,
            'F1_Score': lap_cnn_f1
        }
        
        self.lap_tp = lap_tp
        self.lap_fp = lap_fp
        self.lap_cnn_tp = lap_cnn_tp
        self.lap_cnn_fp = lap_cnn_fp
        
        return results
    
    def create_visualization(self, output_dir, method='lap'):
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        
        logger.info(f"Creating visualization for {method.upper()}...")
        
        df = self.gap_df
        
        if df is None:
            logger.error("Lineage tree not loaded. Call load_lineage_tree_for_visualization() first.")
            return None
        
        if method == 'lap':
            tp_connections = self.lap_tp
            fp_connections = self.lap_fp
            title = f'Comparison between LAP and Ground Truth Lineage Tree (Normal Cells Only)'
            filename = f'comparison_lap_gap_{self.gap}.png'
        else:
            tp_connections = self.lap_cnn_tp
            fp_connections = self.lap_cnn_fp
            title = f'Comparison between LAP+{self.model_label} and Ground Truth Lineage Tree (Normal Cells Only)'
            filename = f'comparison_lap_{self.model_label.lower()}_gap_{self.gap}.png'
        
        y_scale_factor = 2.0
        node_size = 0.28
        gap_spacing = 1.2
        buffer_spacing = 2.0
        minimum_tree_height = 2.5
        
        lineage_positions = {}
        current_y_offset = 0
        
        for lineage_id in sorted(df['lineage_id'].unique()):
            lineage_df = df[df['lineage_id'] == lineage_id]
            
            y_positions = lineage_df['y_position'].values
            tree_height = max(y_positions) - min(y_positions)
            tree_height = (tree_height * y_scale_factor)
            tree_height = max(tree_height, minimum_tree_height)
            
            lineage_positions[lineage_id] = {
                'base_y': current_y_offset,
                'height': tree_height,
                'min_y_pos': min(y_positions)
            }
            
            current_y_offset -= (tree_height + buffer_spacing)
        
        total_height = abs(current_y_offset) + buffer_spacing
        num_gaps = df['gap_index'].nunique()
        
        fig_width = max(15, min(35, num_gaps * 2.0))
        fig_height = max(10, min(25, total_height * 0.8))
        
        fig, ax = plt.subplots(figsize=(fig_width, fig_height))
        
        positions = {}
        all_gap_indices = sorted(df['gap_index'].unique())
        gap_index_to_position = {gap_idx: i for i, gap_idx in enumerate(all_gap_indices)}
        
        for lineage_id in sorted(df['lineage_id'].unique()):
            lineage_df = df[df['lineage_id'] == lineage_id]
            pos_info = lineage_positions[lineage_id]
            base_y = pos_info['base_y']
            min_y_pos = pos_info['min_y_pos']
            
            for _, row in lineage_df.iterrows():
                relative_position = gap_index_to_position[row['gap_index']]
                x = relative_position * gap_spacing
                y = base_y - (row['y_position'] - min_y_pos) * y_scale_factor
                positions[(row['cell_id'], row['frame'])] = (x, y)
        
        tp_cells = set()
        fp_cells = set()
        
        for (parent_frame, child_frame, source_id, target_id) in tp_connections:
            if (source_id, parent_frame) in positions and (target_id, child_frame) in positions:
                tp_cells.add(source_id)
                tp_cells.add(target_id)
        
        for (parent_frame, child_frame, source_id, target_id) in fp_connections:
            if (source_id, parent_frame) in positions and (target_id, child_frame) in positions:
                fp_cells.add(source_id)
                fp_cells.add(target_id)
        
        for lineage_id in sorted(df['lineage_id'].unique()):
            lineage_df = df[df['lineage_id'] == lineage_id]
            
            for _, row in lineage_df.iterrows():
                if pd.notna(row['gap_parent_id']):
                    parent_id = int(row['gap_parent_id'])
                    child_id = int(row['cell_id'])
                    
                    parent_row = lineage_df[lineage_df['cell_id'] == parent_id]
                    if not parent_row.empty:
                        parent_frame = parent_row.iloc[0]['frame']
                        child_frame = row['frame']
                        
                        if (parent_id, parent_frame) in positions and (child_id, child_frame) in positions:
                            parent_pos = positions[(parent_id, parent_frame)]
                            child_pos = positions[(child_id, child_frame)]
                            
                            ax.plot([parent_pos[0], child_pos[0]], [parent_pos[1], child_pos[1]],
                                   color='#1976D2', linewidth=1.0, alpha=0.6, zorder=1)
        
        for (parent_frame, child_frame, parent_id, child_id) in tp_connections:
            if (parent_id, parent_frame) in positions and (child_id, child_frame) in positions:
                parent_pos = positions[(parent_id, parent_frame)]
                child_pos = positions[(child_id, child_frame)]
                
                ax.plot([parent_pos[0], child_pos[0]], [parent_pos[1], child_pos[1]],
                       color='#4CAF50', linewidth=1.2, alpha=0.95, zorder=2)
        
        for (parent_frame, child_frame, parent_id, child_id) in fp_connections:
            if (parent_id, parent_frame) in positions and (child_id, child_frame) in positions:
                parent_pos = positions[(parent_id, parent_frame)]
                child_pos = positions[(child_id, child_frame)]
                
                ax.plot([parent_pos[0], child_pos[0]], [parent_pos[1], child_pos[1]],
                       color='#FF5252', linewidth=0.8, linestyle='--', alpha=0.85, zorder=3)
        
        for lineage_id in sorted(df['lineage_id'].unique()):
            lineage_df = df[df['lineage_id'] == lineage_id]
            
            for _, row in lineage_df.iterrows():
                cell_id = row['cell_id']
                frame = row['frame']
                pos_key = (cell_id, frame)
                
                if pos_key in positions:
                    x, y = positions[pos_key]
                    
                    if cell_id in tp_cells:
                        facecolor = '#4CAF50'
                        edgecolor = '#2E7D32'
                        linewidth = 1.0
                        zorder = 5
                    elif cell_id in fp_cells:
                        facecolor = '#FF5252'
                        edgecolor = '#C62828'
                        linewidth = 1.0
                        zorder = 5
                    else:
                        facecolor = '#90CAF9'
                        edgecolor = '#1976D2'
                        linewidth = 0.5
                        zorder = 4
                    
                    circle = patches.Circle((x, y), node_size, facecolor=facecolor,
                                          edgecolor=edgecolor, linewidth=linewidth, zorder=zorder)
                    ax.add_patch(circle)
        
        gap_frames = sorted(df.groupby('gap_index')['frame'].first().values)
        axis_y = current_y_offset - buffer_spacing
        
        ax.text(-0.4, axis_y + 0.15, 'Frame', fontsize=11, fontweight='bold',
               color='#333333', ha='right', va='center')
        
        for i, frame in enumerate(gap_frames):
            x_pos = i * gap_spacing
            
            ax.plot([x_pos, x_pos], [axis_y - 0.15, axis_y + 0.15],
                   color='#666666', linewidth=1.0)
            ax.text(x_pos, axis_y - 0.35, str(frame), fontsize=7,
                   ha='center', va='top', color='#333333', fontweight='bold')
        
        ax.plot([0, (len(gap_frames) - 1) * gap_spacing], [axis_y, axis_y],
               color='#666666', linewidth=1.5)
        
        num_lineages = df['lineage_id'].nunique()
        title_full = f'{title}\nGap-{self.gap} | {num_lineages} lineages'
        
        ax.set_title(title_full, fontsize=15, fontweight='bold', pad=20)
        
        metrics = self.calculate_metrics()[method.upper() if method == 'lap' else 'LAP_CNN']
        legend_elements = [
            Line2D([0], [0], marker='o', color='w', markerfacecolor='#4CAF50', 
                   markersize=8, markeredgecolor='#2E7D32', markeredgewidth=1.5,
                   label=f'True Positive: {metrics["True_Positives"]} connections', linewidth=0),
            Line2D([0], [0], marker='o', color='w', markerfacecolor='#FF5252', 
                   markersize=8, markeredgecolor='#C62828', markeredgewidth=1.5,
                   label=f'False Positive: {metrics["False_Positives"]} connections', linewidth=0),
            Line2D([0], [0], color='#CCCCCC', lw=2, 
                   label='Ground Truth (not predicted)', alpha=0.7)
        ]
        ax.legend(handles=legend_elements, loc='lower left', fontsize=10, 
                 framealpha=0.95, edgecolor='#CCCCCC')
        
        ax.set_xlim(-0.8, num_gaps * gap_spacing + 0.3)
        ax.set_ylim(axis_y - 2.5, 2.5)
        ax.axis('off')
        
        output_path = output_dir / filename
        plt.savefig(output_path, dpi=300, bbox_inches='tight', facecolor='white', edgecolor='none')
        plt.close()
        
        logger.info(f"Saved visualization: {output_path}")
        return output_path
    
    def save_metrics_csv(self, output_dir):
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        
        results = self.calculate_metrics()
        
        data = []
        for method in ['LAP', 'LAP_CNN']:
            display_method = 'LAP' if method == 'LAP' else f'LAP_{self.model_label}'
            data.append({
                'Method': display_method,
                'Total_Ground_Truth': results[method]['Total_GT'],
                'Total_Predictions': results[method]['Total_Predictions'],
                'True_Positives': results[method]['True_Positives'],
                'False_Positives': results[method]['False_Positives'],
                'Precision': round(results[method]['Precision'], 3),
                'Recall': round(results[method]['Recall'], 3),
                'F1_Score': round(results[method]['F1_Score'], 3)
            })
        
        df = pd.DataFrame(data)
        csv_path = output_dir / f'comparison_metrics_gap_{self.gap}.csv'
        df.to_csv(csv_path, index=False)
        
        logger.info(f"Saved metrics: {csv_path}")
        return df
    
    def print_results(self):
        results = self.calculate_metrics()
        
        print("\n" + "="*80)
        print("LINEAGE TRACKING COMPARISON RESULTS (NORMAL CELLS ONLY)")
        print("="*80)
        print(f"Dataset: Gap-{self.gap}")
        print(f"Total Ground Truth Connections (from lap_data.csv): {len(self.gt_connections)}")
        print(f"Normal Cell IDs in filter: {len(self.normal_cell_ids)}")
        print("-"*80)
        
        print("\nMETHOD COMPARISON:")
        print("-"*80)
        print(f"{'Method':<22} {'Predictions':<12} {'TP':<8} {'FP':<8} {'Precision':<12} {'Recall':<12} {'F1':<12}")
        print("-"*80)
        
        for method in ['LAP', 'LAP_CNN']:
            r = results[method]
            display_method = 'LAP' if method == 'LAP' else f'LAP+{self.model_label}'
            print(f"{display_method:<22} {r['Total_Predictions']:<12} {r['True_Positives']:<8} "
                  f"{r['False_Positives']:<8} {r['Precision']:<12.3f} {r['Recall']:<12.3f} {r['F1_Score']:<12.3f}")
        
        print("-"*80)
        
        print("\nMETRIC DEFINITIONS:")
        print("  • Precision = TP / (TP + FP)  → What % of predictions are correct")
        print("  • Recall = TP / Total_GT      → What % of ground truth was found")
        print("  • F1 Score = Harmonic mean of Precision and Recall")
        print("="*80)


def process_sequence(gt_csv, lap_data_csv, lap_csv, approach_csvs, output_dir, cell_line, dataset,
                     fold_name, gap, architecture, plots=True):
    print("\n" + "="*80)
    print(f"LINEAGE COMPARISON - {architecture} / {cell_line} / {dataset}  (gap {gap}, {fold_name})")
    print("="*80)
    print(f"  GT lineage tree: {gt_csv}")
    print(f"  lap_data.csv:    {lap_data_csv}")
    print(f"  LAP results:     {lap_csv}")
    print(f"  Output:          {output_dir}")
    print("="*80)

    rows = []
    for approach, approach_csv in approach_csvs.items():
        if not Path(approach_csv).exists():
            print(f"missing {approach_csv}")
            continue
        model_label = f"{ARCH_LABEL.get(architecture, architecture)}_{approach}"
        comparator = SimplifiedLineageComparison(gap=gap, model_label=model_label)

        comparator.load_ground_truth_from_lap_data(lap_data_csv)
        comparator.load_lineage_tree_for_visualization(gt_csv)
        comparator.load_lap_results(lap_csv, method='lap')
        comparator.load_lap_results(approach_csv, method='lap_cnn')

        comparator.print_results()

        out = Path(output_dir) / approach
        metrics = comparator.save_metrics_csv(out)
        if plots:
            if not rows:
                comparator.create_visualization(output_dir, method='lap')
            comparator.create_visualization(out, method='lap_cnn')

        if not rows:
            rows.append(metrics.iloc[0].to_dict())
        rows.append({**metrics.iloc[1].to_dict(), 'Method': f'LAP+{approach}'})

    if not rows:
        return None
    table = pd.DataFrame(rows)
    table.to_csv(Path(output_dir) / f'comparison_metrics_gap_{gap}.csv', index=False)
    return {'architecture': architecture, 'gap': gap, 'cell_line': cell_line, 'sequence': dataset,
            **{r['Method']: r['F1_Score'] for r in rows}}


def run(cfg, overwrite=False):
    root = Path(cfg['training']['results_dir'])
    inp = cfg['linking']['input']
    plots = cfg['linking'].get('plots', True)
    all_results = []

    for gap in cfg['gaps']:
        for output in cfg['training']['outputs']:
            for architecture in cfg['training']['architectures']:
                for cell_line in cfg['cell_lines']:
                    cell_dir = root / cfg['gap_folder'][gap] / output / architecture / cell_line
                    for fold_dir in sorted(cell_dir.glob('fold_*_test_FLD_*')):
                        dataset = 'FLD_' + fold_dir.name.split('_FLD_')[1]
                        linking = fold_dir / inp / 'linking'
                        output_dir = linking / 'comparison'
                        if (output_dir / f'comparison_metrics_gap_{gap}.csv').exists() and not overwrite:
                            continue
                        gt_csv = gap_dir(cfg, cell_line, dataset, gap) / 'ete_result' / f'gap_{gap}_lineage_tree.csv'
                        lap_data_csv = fold_dir / inp / 'lap_data.csv'
                        lap_csv = linking / 'distance' / f'lap_assignments_{dataset}.csv'
                        if not (gt_csv.exists() and lap_data_csv.exists() and lap_csv.exists()):
                            print(f'missing input for {output}/{architecture}/{cell_line}/{fold_dir.name}')
                            continue
                        approach_csvs = {a: linking / a / 'tracking_links.csv' for a in APPROACHES}
                        try:
                            result = process_sequence(gt_csv, lap_data_csv, lap_csv, approach_csvs, output_dir,
                                                      cell_line, dataset, fold_dir.name, gap,
                                                      architecture, plots)
                            if result:
                                result['output'] = output
                                all_results.append(result)
                        except Exception as e:
                            print(f"ERROR for {output}/{architecture} / {cell_line} / {dataset} (gap {gap}): {e}")
                            import traceback
                            traceback.print_exc()
                            continue

    if all_results:
        summary = pd.DataFrame(all_results)
        summary.to_csv(root / 'linking_summary.csv', index=False)
        print("\n" + "="*100)
        print("SUMMARY - F1 PER APPROACH")
        print("="*100)
        print(summary.to_string(index=False, float_format='%.3f'))
        print("="*100)
    return all_results
