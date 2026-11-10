import os
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment


class CellTracker:
    def __init__(self, gap):
        self.gap = gap

    def build_cost_matrix(self, positions_t, positions_t_plus):
        n_cells_t = len(positions_t)
        n_cells_t_plus = len(positions_t_plus)

        cost_matrix = np.zeros((n_cells_t, n_cells_t_plus))

        for i, pos_t in enumerate(positions_t):
            for j, pos_t_plus in enumerate(positions_t_plus):
                distance = np.sqrt((pos_t[0] - pos_t_plus[0])**2 +
                                 (pos_t[1] - pos_t_plus[1])**2)
                cost_matrix[i, j] = distance

        return cost_matrix

    def solve_frame_pair(self, frame_pair_data, frame_t, frame_t_plus):
        if len(frame_pair_data) == 0:
            return []

        px_col = f'position_x_t_plus_{self.gap}'
        py_col = f'position_y_t_plus_{self.gap}'

        sources = {}
        for _, row in frame_pair_data.iterrows():
            cell_id = row['cell_id']
            if cell_id not in sources:
                sources[cell_id] = {
                    'x': row['position_x_t'],
                    'y': row['position_y_t'],
                    'track_id': row.get('track_id', None)
                }

        targets = {}
        for _, row in frame_pair_data.iterrows():
            cell_id = row['target_spot_id']
            if cell_id not in targets:
                targets[cell_id] = {
                    'x': row[px_col],
                    'y': row[py_col],
                    'track_id': row.get('track_id', None)
                }

        source_ids = sorted(sources.keys())
        target_ids = sorted(targets.keys())

        source_positions = [(sources[sid]['x'], sources[sid]['y']) for sid in source_ids]
        target_positions = [(targets[tid]['x'], targets[tid]['y']) for tid in target_ids]

        cost_matrix = self.build_cost_matrix(source_positions, target_positions)

        row_indices, col_indices = linear_sum_assignment(cost_matrix)

        links = []
        for row_idx, col_idx in zip(row_indices, col_indices):
            src_id = source_ids[row_idx]
            tgt_id = target_ids[col_idx]

            links.append({
                'frame_start': frame_t,
                'frame_end': frame_t_plus,
                'source_cell_id': src_id,
                'target_spot_id': tgt_id,
                'source_det_id': row_idx,
                'target_det_id': col_idx,
                'source_track_id': sources[src_id]['track_id'],
                'target_track_id': targets[tgt_id]['track_id'],
                'source_x': sources[src_id]['x'],
                'source_y': sources[src_id]['y'],
                'target_x': targets[tgt_id]['x'],
                'target_y': targets[tgt_id]['y'],
                'distance': cost_matrix[row_idx, col_idx],
                'method': 'Standard_LAP'
            })

        return links

    def track_all_frames(self, data, sequence):
        frame_future_col = f'frame_t_plus_{self.gap}'
        px_col = f'position_x_t_plus_{self.gap}'
        py_col = f'position_y_t_plus_{self.gap}'

        original_count = len(data)

        if 'cell_lifecycle' in data.columns:
            data = data[data['cell_lifecycle'].isin(['normal'])].copy()
            print(f"Filtered by cell_lifecycle='normal': {len(data)}/{original_count} cells")

        data = data[(data['target_spot_id'].notna()) & (data['target_spot_id'] != -1)].copy()
        print(f"Filtered out invalid targets: {len(data)}/{original_count} cells remaining")

        before_position_filter = len(data)
        data = data[
            (data['position_x_t'].notna()) &
            (data['position_y_t'].notna()) &
            (data[px_col].notna()) &
            (data[py_col].notna())
        ].copy()
        print(f"Filtered out empty positions: {len(data)}/{before_position_filter} cells remaining")

        all_links = []

        frame_pairs = data.groupby(['frame_t', frame_future_col])

        print(f"\nProcessing {len(frame_pairs)} frame pairs for sequence {sequence}...")
        print(f"Frame gap: {self.gap}\n")

        for (frame_t, frame_t_plus), frame_pair_data in frame_pairs:
            frame_t = int(frame_t)
            frame_t_plus = int(frame_t_plus)

            n_sources = frame_pair_data['cell_id'].nunique()
            n_targets = frame_pair_data['target_spot_id'].nunique()

            links = self.solve_frame_pair(frame_pair_data, frame_t, frame_t_plus)
            all_links.extend(links)

            print(f"  Frame {frame_t} → {frame_t_plus}: "
                  f"{n_sources} sources, {n_targets} targets → {len(links)} links")

        return pd.DataFrame(all_links)

    def evaluate_tracking(self, lap_results, ground_truth):
        frame_future_col = f'frame_t_plus_{self.gap}'

        if len(lap_results) == 0:
            metrics = {
                'total_links': [0],
                'correct_links': [0],
                'accuracy': [0],
                'avg_linking_distance': [0],
                'max_linking_distance': [0],
                'min_linking_distance': [0],
                'timestamp': [datetime.now().strftime('%Y-%m-%d %H:%M:%S')]
            }
            return pd.DataFrame(metrics)

        correct_links = 0
        total_links = len(lap_results)

        for _, lap_row in lap_results.iterrows():
            gt_connection = ground_truth[
                (ground_truth['cell_id'] == lap_row['source_cell_id']) &
                (ground_truth['frame_t'] == lap_row['frame_start']) &
                (ground_truth['target_spot_id'] == lap_row['target_spot_id']) &
                (ground_truth[frame_future_col] == lap_row['frame_end'])
            ]

            if len(gt_connection) > 0:
                correct_links += 1

        accuracy = correct_links / total_links if total_links > 0 else 0

        metrics = {
            'total_links': [total_links],
            'correct_links': [correct_links],
            'accuracy': [accuracy * 100],
            'avg_linking_distance': [lap_results['distance'].mean()],
            'max_linking_distance': [lap_results['distance'].max()],
            'min_linking_distance': [lap_results['distance'].min()],
            'timestamp': [datetime.now().strftime('%Y-%m-%d %H:%M:%S')]
        }

        return pd.DataFrame(metrics)


def process_sequence(csv_path, output_dir, cell_line, dataset, fold_name, gap, architecture):
    sequence = dataset

    os.makedirs(output_dir, exist_ok=True)

    print("="*80)
    print(f"STANDARD LAP TRACKER - {architecture} / {cell_line} / {dataset}  (gap {gap}, {fold_name})")
    print("="*80)
    print(f"Loading data from: {csv_path}")
    print(f"Output dir:        {output_dir}")

    frame_future_col = f'frame_t_plus_{gap}'
    px_col = f'position_x_t_plus_{gap}'
    py_col = f'position_y_t_plus_{gap}'

    try:
        data = pd.read_csv(csv_path)
        print(f"Loaded {len(data)} ground truth connections")

        required_columns = ['frame_t', frame_future_col, 'position_x_t', 'position_y_t',
                          px_col, py_col, 'cell_id', 'target_spot_id']
        missing_columns = [col for col in required_columns if col not in data.columns]

        if missing_columns:
            print(f"Error: Missing columns: {missing_columns}")
            return None

    except Exception as e:
        print(f"Error loading data: {e}")
        return None

    tracker = CellTracker(gap=gap)

    print(f"\nRunning Standard LAP...")
    lap_results = tracker.track_all_frames(data, sequence)

    print(f"\n{'='*80}")
    print(f"RESULTS - {cell_line} / {dataset}")
    print("="*80)
    print(f"Ground truth connections: {len(data)}")
    print(f"LAP links created: {len(lap_results)}")
    print(f"Difference: {abs(len(lap_results) - len(data))}")

    if len(lap_results) == len(data):
        print("Perfect match - same number of links")

    duplicates = lap_results.groupby(['frame_start', 'source_cell_id']).size()
    duplicates = duplicates[duplicates > 1]

    if len(duplicates) > 0:
        print(f"Found {len(duplicates)} cells linked multiple times")
    else:
        print("No duplicates - each cell links to exactly one target")

    lap_results_path = os.path.join(output_dir, f'lap_assignments_{sequence}.csv')
    lap_results.to_csv(lap_results_path, index=False)
    print(f"\nSaved: {lap_results_path}")

    metrics_df = tracker.evaluate_tracking(lap_results, data)

    metrics_path = os.path.join(output_dir, f'lap_metrics_{sequence}.csv')
    metrics_df.to_csv(metrics_path, index=False)

    print("\nLAP Performance:")
    print(f"  Total links: {metrics_df['total_links'].iloc[0]}")
    print(f"  Correct links: {metrics_df['correct_links'].iloc[0]}")
    print(f"  Accuracy: {metrics_df['accuracy'].iloc[0]:.2f}%")
    print(f"  Avg distance: {metrics_df['avg_linking_distance'].iloc[0]:.2f} px")
    print(f"  Max distance: {metrics_df['max_linking_distance'].iloc[0]:.2f} px")

    return {
        'architecture': architecture,
        'gap': gap,
        'cell_line': cell_line,
        'sequence': dataset,
        'total_links': int(metrics_df['total_links'].iloc[0]),
        'correct_links': int(metrics_df['correct_links'].iloc[0]),
        'accuracy': float(metrics_df['accuracy'].iloc[0])
    }


def run(cfg, overwrite=False):
    root = Path(cfg['training']['results_dir'])
    inp = cfg['linking']['input']
    all_results = []

    for gap in cfg['gaps']:
        for output in cfg['training']['outputs']:
            for architecture in cfg['training']['architectures']:
                for cell_line in cfg['cell_lines']:
                    cell_dir = root / cfg['gap_folder'][gap] / output / architecture / cell_line
                    for fold_dir in sorted(cell_dir.glob('fold_*_test_FLD_*')):
                        dataset = 'FLD_' + fold_dir.name.split('_FLD_')[1]
                        csv_path = fold_dir / inp / 'lap_data.csv'
                        output_dir = fold_dir / inp / 'linking' / 'distance'
                        if not csv_path.exists():
                            print(f'missing {csv_path}')
                            continue
                        if (output_dir / f'lap_metrics_{dataset}.csv').exists() and not overwrite:
                            continue
                        try:
                            result = process_sequence(csv_path, output_dir, cell_line, dataset,
                                                      fold_dir.name, gap, f'{output}/{architecture}')
                            if result:
                                all_results.append(result)
                        except Exception as e:
                            print(f"\nERROR for {architecture} / {cell_line} / {dataset} (gap {gap}): {e}")
                            import traceback
                            traceback.print_exc()
                            continue

    print("\n" + "="*100)
    print("SUMMARY - STANDARD LAP")
    print("="*100)
    print(f"{'Architecture':<32} {'Gap':<5} {'Cell/Seq':<22} {'Total':<8} {'Correct':<9} {'Accuracy':<10}")
    print("-"*100)
    for r in all_results:
        label = f"{r['cell_line']}/{r['sequence']}"
        print(f"{r['architecture']:<32} {r['gap']:<5} {label:<22} {r['total_links']:<8} "
              f"{r['correct_links']:<9} {r['accuracy']:<10.2f}")
    print("-"*100)

    return all_results
