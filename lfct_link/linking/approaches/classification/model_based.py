import logging
import os
from collections import defaultdict
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


PREDICTED_ANGLE_COL = 'predicted_angle_deg'
PREDICTED_DIR_COL = 'predicted_direction_name'
GROUND_TRUTH_ANGLE_COL = 'ground_truth_angle_deg'
GROUND_TRUTH_DIR_COL = 'ground_truth_direction_name'
HAS_PREDICTION_COL = 'has_prediction'
NO_PREDICTION_VALUE = -1
PREDICTED_DISPLACEMENT_COLS = ['predicted_displacement_px', 'predicted_displacement']

DEFAULT_DISPLACEMENT = 0.0

def angle_to_direction_vector(angle_deg):
    if pd.isna(angle_deg) or angle_deg == NO_PREDICTION_VALUE:
        return (0.0, 0.0)
    
    angle_rad = np.radians(angle_deg)
    dx = np.cos(angle_rad)
    dy = -np.sin(angle_rad)
    
    return (dx, dy)

def normalize_angle(angle_deg):
    if pd.isna(angle_deg) or angle_deg == NO_PREDICTION_VALUE:
        return 0.0
    return angle_deg % 360.0

def predict_position(cell):
    x, y = cell['x'], cell['y']
    movement_type = cell.get('movement_type', 'fast')
    has_cnn_prediction = cell.get('has_cnn_prediction', False)
    
    if movement_type == 'slow' or not has_cnn_prediction:
        return x, y
    
    displacement = cell.get('displacement', DEFAULT_DISPLACEMENT)
    dx = cell.get('direction_x', 0.0)
    dy = cell.get('direction_y', 0.0)
    
    pred_x = x + dx * displacement
    pred_y = y + dy * displacement
    
    return pred_x, pred_y

def extract_source_cells_mixed_angles(df, valid_sources, frame_gap):
    cells_by_frame = defaultdict(dict)
    
    fast_with_cnn_angle = 0
    fast_no_cnn = 0
    slow_count = 0
    
    for _, row in df.iterrows():
        frame = row['frame_t']
        if pd.isna(frame):
            continue
        
        frame = int(frame)
        cell_id = int(row['cell_id'])
        
        if (cell_id, frame) not in valid_sources:
            continue
        
        x = float(row['position_x_t'])
        y = float(row['position_y_t'])
        
        if np.isnan(x) or np.isnan(y):
            continue
        
        original_movement_type = row.get('movement_type', 'fast')
        
        has_prediction = row.get(HAS_PREDICTION_COL, False)
        if pd.isna(has_prediction):
            has_prediction = False
        elif isinstance(has_prediction, str):
            has_prediction = has_prediction.upper() == 'TRUE'
        
        predicted_angle = row.get(PREDICTED_ANGLE_COL, NO_PREDICTION_VALUE)
        predicted_dir = row.get(PREDICTED_DIR_COL, 'NO_PREDICTION')
        
        gt_dir = row.get(GROUND_TRUTH_DIR_COL, 'NO_DIRECTION')
        
        has_valid_prediction = (not pd.isna(predicted_angle) and 
                               predicted_angle != NO_PREDICTION_VALUE and 
                               has_prediction and
                               predicted_dir != 'NO_PREDICTION')
        
        if original_movement_type == 'slow':
            slow_count += 1
            cell_data = {
                'x': x,
                'y': y,
                'displacement': 0.0,
                'direction_x': 0.0,
                'direction_y': 0.0,
                'angle_deg': 0.0,
                'movement_type': 'slow',
                'has_cnn_prediction': False,
                'cell_id': cell_id,
                'original_movement_type': 'slow',
                'angle_source': 'none'
            }
        elif has_valid_prediction:
            fast_with_cnn_angle += 1
            angle_to_use = float(predicted_angle)
            angle_source = 'cnn_prediction'
            
            angle_to_use = normalize_angle(angle_to_use)
            dir_x, dir_y = angle_to_direction_vector(angle_to_use)
            
            displacement = DEFAULT_DISPLACEMENT
            for _col in PREDICTED_DISPLACEMENT_COLS:
                if _col in row.index and not pd.isna(row[_col]) and row[_col] != NO_PREDICTION_VALUE:
                    displacement = float(row[_col])
                    break
            
            cell_data = {
                'x': x,
                'y': y,
                'displacement': displacement,
                'direction_x': dir_x,
                'direction_y': dir_y,
                'angle_deg': angle_to_use,
                'movement_type': 'fast',
                'has_cnn_prediction': True,
                'cell_id': cell_id,
                'original_movement_type': 'fast',
                'angle_source': angle_source,
                'predicted_dir': predicted_dir,
                'ground_truth_dir': gt_dir
            }
        else:
            fast_no_cnn += 1
            cell_data = {
                'x': x,
                'y': y,
                'displacement': 0.0,
                'direction_x': 0.0,
                'direction_y': 0.0,
                'angle_deg': 0.0,
                'movement_type': 'slow',
                'has_cnn_prediction': False,
                'cell_id': cell_id,
                'original_movement_type': 'fast',
                'angle_source': 'none'
            }
        
        cells_by_frame[frame][cell_id] = cell_data
    
    logger.info(f"\nCNN-ONLY ANGLE STRATEGY STATISTICS:")
    logger.info(f"  Fast cells using CNN PREDICTED angle (always): {fast_with_cnn_angle}")
    logger.info(f"  Fast cells WITHOUT predictions (treated as slow): {fast_no_cnn}")
    logger.info(f"  Originally slow cells: {slow_count}")
    logger.info(f"  Total using CNN angles: {fast_with_cnn_angle}")
    logger.info(f"  Total treated as slow: {fast_no_cnn + slow_count}")
    
    return dict(cells_by_frame)

def extract_valid_cells_from_ground_truth(df, frame_gap):
    frame_t_col = 'frame_t'
    frame_t_plus_col = f'frame_t_plus_{frame_gap}'
    
    original_count = len(df)
    
    if 'cell_lifecycle' in df.columns:
        df = df[df['cell_lifecycle'].isin(['normal'])].copy()
        logger.info(f"Filtered by cell_lifecycle='normal': {len(df)}/{original_count} cells")
    
    df = df[(df['target_spot_id'].notna()) & (df['target_spot_id'] != -1)].copy()
    logger.info(f"Filtered out invalid targets: {len(df)}/{original_count} cells remaining")
    
    valid_sources = set()
    valid_targets = set()
    
    for _, row in df.iterrows():
        if pd.notna(row[frame_t_col]) and pd.notna(row[frame_t_plus_col]):
            if pd.notna(row['cell_id']) and pd.notna(row['target_spot_id']):
                frame_t = int(row[frame_t_col])
                frame_t_plus = int(row[frame_t_plus_col])
                source_id = int(row['cell_id'])
                target_id = int(row['target_spot_id'])
                
                valid_sources.add((source_id, frame_t))
                valid_targets.add((target_id, frame_t_plus))
    
    return valid_sources, valid_targets, df

def extract_target_cells_minimal(df, valid_targets, frame_gap):
    cells_by_frame = defaultdict(dict)
    
    frame_t_plus_col = f'frame_t_plus_{frame_gap}'
    x_col = f'position_x_t_plus_{frame_gap}'
    y_col = f'position_y_t_plus_{frame_gap}'
    
    for _, row in df.iterrows():
        if pd.isna(row.get('target_spot_id')):
            continue
            
        frame = row[frame_t_plus_col]
        if pd.isna(frame):
            continue
        
        frame = int(frame)
        cell_id = int(row['target_spot_id'])
        
        if (cell_id, frame) not in valid_targets:
            continue
        
        x = float(row[x_col])
        y = float(row[y_col])
        
        if np.isnan(x) or np.isnan(y):
            continue
        
        cells_by_frame[frame][cell_id] = {
            'x': x,
            'y': y,
            'cell_id': cell_id
        }
    
    return dict(cells_by_frame)

def solve_lap_mixed(source_cells, target_cells):
    if not source_cells or not target_cells:
        return []
    
    source_ids = sorted(source_cells.keys())
    target_ids = sorted(target_cells.keys())
    
    cost_matrix = np.zeros((len(source_ids), len(target_ids)))
    
    for i, src_id in enumerate(source_ids):
        src_cell = source_cells[src_id]
        pred_x, pred_y = predict_position(src_cell)
        
        for j, tgt_id in enumerate(target_ids):
            tgt_cell = target_cells[tgt_id]
            distance = np.sqrt((tgt_cell['x'] - pred_x)**2 + (tgt_cell['y'] - pred_y)**2)
            cost_matrix[i, j] = distance
    
    row_indices, col_indices = linear_sum_assignment(cost_matrix)
    
    matches = []
    for row_idx, col_idx in zip(row_indices, col_indices):
        src_id = source_ids[row_idx]
        tgt_id = target_ids[col_idx]
        cost = cost_matrix[row_idx, col_idx]
        src_cell = source_cells[src_id]
        matches.append((src_id, tgt_id, cost, src_cell))
    
    return matches

def create_output_links(matches, source_cells, target_cells, frame_t, frame_t_plus):
    links = []
    
    for src_id, tgt_id, cost, src_cell in matches:
        tgt_cell = target_cells[tgt_id]
        
        actual_distance = np.sqrt(
            (tgt_cell['x'] - src_cell['x'])**2 + 
            (tgt_cell['y'] - src_cell['y'])**2
        )
        
        angle_source = src_cell.get('angle_source', 'none')
        
        if angle_source == 'cnn_prediction':
            method = 'LAP_CNN_angle'
        elif src_cell.get('original_movement_type') == 'fast':
            method = 'LAP_no_CNN_treated_slow'
        else:
            method = 'LAP_originally_slow'
        
        link_data = {
            'frame_start': frame_t,
            'frame_end': frame_t_plus,
            'source_cell_id': src_id,
            'target_spot_id': tgt_id,
            'source_x': src_cell['x'],
            'source_y': src_cell['y'],
            'target_x': tgt_cell['x'],
            'target_y': tgt_cell['y'],
            'distance': actual_distance,
            'predicted_distance': cost,
            'method': method,
            'angle_source': angle_source,
            'displacement_used': src_cell.get('displacement', 0.0),
            'angle_deg_used': src_cell.get('angle_deg', 0.0),
            'predicted_dir': src_cell.get('predicted_dir', ''),
            'ground_truth_dir': src_cell.get('ground_truth_dir', '')
        }
        
        links.append(link_data)
    
    return links

def evaluate_accuracy(all_links, ground_truth_df, frame_gap):
    correct_matches = 0
    total_predictions = len(all_links)
    
    if total_predictions == 0:
        return 0, 0, 0, []
    
    mismatches = []
    
    for link in all_links:
        gt_match = ground_truth_df[
            (ground_truth_df['frame_t'] == link['frame_start']) &
            (ground_truth_df['cell_id'] == link['source_cell_id']) &
            (ground_truth_df['target_spot_id'] == link['target_spot_id']) &
            (ground_truth_df[f'frame_t_plus_{frame_gap}'] == link['frame_end'])
        ]
        
        if len(gt_match) > 0:
            correct_matches += 1
        else:
            gt_for_cell = ground_truth_df[
                (ground_truth_df['frame_t'] == link['frame_start']) &
                (ground_truth_df['cell_id'] == link['source_cell_id'])
            ]
            if len(gt_for_cell) > 0:
                mismatches.append({
                    'frame': link['frame_start'],
                    'cell_id': link['source_cell_id'],
                    'predicted': link['target_spot_id'],
                    'ground_truth': gt_for_cell.iloc[0]['target_spot_id']
                })
    
    precision = correct_matches / total_predictions if total_predictions > 0 else 0
    
    total_gt_matches = len(ground_truth_df[
        ground_truth_df['target_spot_id'].notna() & 
        ground_truth_df[f'frame_t_plus_{frame_gap}'].notna()
    ])
    
    recall = correct_matches / total_gt_matches if total_gt_matches > 0 else 0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0
    
    return precision, recall, f1, mismatches


def process_sequence(input_file, output_dir, cell_line, dataset, fold_name, gap, architecture):
    sequence = dataset
    output_file = os.path.join(output_dir, "tracking_links.csv")

    os.makedirs(output_dir, exist_ok=True)

    logger.info("="*80)
    logger.info(f"LAP TRACKING WITH CNN-ONLY ANGLE STRATEGY - {architecture} / {cell_line} / {sequence}  (gap {gap}, {fold_name})")
    logger.info("Fast + prediction → ALWAYS use CNN predicted angle")
    logger.info("No prediction → Treat as slow cell")
    logger.info("="*80)
    logger.info(f"Input: {input_file}")
    logger.info(f"Output: {output_file}")
    logger.info("="*80)
    
    df = pd.read_csv(input_file)
    logger.info(f"Loaded {len(df)} records")

    if not any(c in df.columns for c in PREDICTED_DISPLACEMENT_COLS):
        logger.error(f"No predicted displacement column found in {input_file} — fast cells would get displacement 0")
        return None
    
    valid_sources, valid_targets, filtered_df = extract_valid_cells_from_ground_truth(df, gap)
    
    source_cells_by_frame = extract_source_cells_mixed_angles(filtered_df, valid_sources, gap)
    target_cells_by_frame = extract_target_cells_minimal(filtered_df, valid_targets, gap)
    
    logger.info(f"\nProcessing {len(source_cells_by_frame)} frames")
    
    frame_pairs = sorted(set(
        (int(row['frame_t']), int(row[f'frame_t_plus_{gap}']))
        for _, row in filtered_df.iterrows()
        if pd.notna(row['frame_t']) and pd.notna(row[f'frame_t_plus_{gap}'])
    ))
    
    all_links = []
    
    for frame_t, frame_t_plus in frame_pairs:
        source_cells = source_cells_by_frame.get(frame_t, {})
        target_cells = target_cells_by_frame.get(frame_t_plus, {})
        
        if not source_cells or not target_cells:
            continue
        
        matches = solve_lap_mixed(source_cells, target_cells)
        links = create_output_links(matches, source_cells, target_cells, frame_t, frame_t_plus)
        all_links.extend(links)
        
        cnn_count = sum(1 for c in source_cells.values() if c.get('angle_source') == 'cnn_prediction')
        none_count = sum(1 for c in source_cells.values() if c.get('angle_source') == 'none')
        
        logger.info(f"Frame {frame_t}→{frame_t_plus}: {len(matches)} matches "
                   f"(CNN:{cnn_count}, None:{none_count})")
    
    if all_links:
        tracking_df = pd.DataFrame(all_links)
        tracking_df.to_csv(output_file, index=False)
        
        cnn_angle_links = sum(1 for l in all_links if l['method'] == 'LAP_CNN_angle')
        no_cnn_links = sum(1 for l in all_links if l['method'] == 'LAP_no_CNN_treated_slow')
        slow_links = sum(1 for l in all_links if l['method'] == 'LAP_originally_slow')
        
        precision, recall, f1, mismatches = evaluate_accuracy(all_links, filtered_df, gap)
        
        logger.info(f"\n{'='*80}")
        logger.info(f"RESULTS - {cell_line} / {sequence}")
        logger.info("="*80)
        logger.info(f"Total links: {len(all_links)}")
        logger.info(f"  Using CNN angle (always): {cnn_angle_links}")
        logger.info(f"  No CNN prediction: {no_cnn_links}")
        logger.info(f"  Originally slow: {slow_links}")
        logger.info(f"\nAccuracy:")
        logger.info(f"  Precision: {precision:.6f}")
        logger.info(f"  Recall: {recall:.6f}")
        logger.info(f"  F1 Score: {f1:.6f}")
        
        logger.info(f"\nSaved to: {output_file}")
        logger.info("="*80 + "\n")

        return {
            'architecture': architecture,
            'gap': gap,
            'cell_line': cell_line,
            'sequence': sequence,
            'total_links': len(all_links),
            'cnn_angle': cnn_angle_links,
            'no_cnn': no_cnn_links,
            'slow': slow_links,
            'precision': precision,
            'recall': recall,
            'f1': f1
        }

    return None


def run(cfg, overwrite=False):
    root = Path(cfg['training']['results_dir'])
    inp = cfg['linking']['input']
    all_results = []

    for gap in cfg['gaps']:
        for architecture in cfg['training']['architectures']:
            for cell_line in cfg['cell_lines']:
                cell_dir = root / cfg['gap_folder'][gap] / 'class' / architecture / cell_line
                for fold_dir in sorted(cell_dir.glob('fold_*_test_FLD_*')):
                    dataset = 'FLD_' + fold_dir.name.split('_FLD_')[1]
                    input_file = fold_dir / inp / 'lap_data.csv'
                    output_dir = fold_dir / inp / 'linking' / 'model_based'
                    if not input_file.exists():
                        print(f'missing {input_file}')
                        continue
                    if (output_dir / 'tracking_links.csv').exists() and not overwrite:
                        continue
                    try:
                        result = process_sequence(input_file, output_dir, cell_line, dataset,
                                                  fold_dir.name, gap, architecture)
                        if result:
                            all_results.append(result)
                    except Exception as e:
                        print(f"\nERROR for {architecture} / {cell_line} / {dataset} (gap {gap}): {e}")
                        import traceback
                        traceback.print_exc()
                        continue

    print("\n" + "="*108)
    print("SUMMARY - ALL GAPS, ALL ARCHITECTURES, ALL CELL LINES (LAP CNN-ONLY)")
    print("="*108)
    print(f"{'Architecture':<32} {'Gap':<5} {'Cell/Seq':<22} {'Total':<8} {'CNN':<8} {'NoCNN':<8} {'Precision':<11} {'Recall':<11} {'F1':<11}")
    print("-"*108)
    for r in all_results:
        label = f"{r['cell_line']}/{r['sequence']}"
        print(f"{r['architecture']:<32} {r['gap']:<5} {label:<22} {r['total_links']:<8} {r['cnn_angle']:<8} "
              f"{r['no_cnn']:<8} {r['precision']:<11.4f} {r['recall']:<11.4f} {r['f1']:<11.4f}")
    print("-"*108)
    print(f"\nEnd time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("="*108)

    return all_results
