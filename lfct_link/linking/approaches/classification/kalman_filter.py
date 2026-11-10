import pandas as pd
import numpy as np
from scipy.optimize import linear_sum_assignment
from collections import defaultdict
import logging
import sys
import os
from pathlib import Path
from datetime import datetime

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


CELL_DIAMETER = None
FAST_THRESHOLD_MULT_BY_GAP = {}

KALMAN_PARAMS_JSON = "kalman_params.json"

RUN_MODE = "calibration"

D0_BY_CELL_LINE_GAP = {}

def _load_kalman_params():
    import json
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                        KALMAN_PARAMS_JSON)
    if RUN_MODE == "calibration":
        logger.info("RUN_MODE='calibration': JSON ignored, heuristic "
                    "parameters only (this run defines R's reference "
                    "tracker).")
        return
    if not os.path.exists(path):
        logger.warning(f"RUN_MODE='final' but {KALMAN_PARAMS_JSON} not "
                       f"found -- ALL folds fall back to the heuristic. "
                       f"Run the calibration pass and estimate_QR.py "
                       f"first.")
        return
    with open(path) as f:
        entries = json.load(f)
    for e in entries:
        key = (e["cell_line"], int(e["gap"]), int(e["fold"]))
        D0_BY_CELL_LINE_GAP[key] = float(e["d0"])
        KALMAN_QR_BY_CELL_LINE_GAP[key] = (float(e["Q"]), float(e["R"]))
    logger.info(f"Loaded {len(entries)} leave-one-out parameter sets "
                f"from {path}")
KALMAN_QR_BY_CELL_LINE_GAP = {}
def kalman_qr(cell_line, gap, fold_idx=None):
    qr = KALMAN_QR_BY_CELL_LINE_GAP.get((cell_line, gap, fold_idx))
    if qr is None:
        qr = KALMAN_QR_BY_CELL_LINE_GAP.get((cell_line, gap))
    if qr is None:
        d0 = displacement_cold_start(gap, cell_line, fold_idx)
        R = (0.3 * d0) ** 2
        qr = (R / 10.0, R)
    return qr
KALMAN_P0_MULT = 4.0
GATE_MULT = 3.0

PREDICTED_ANGLE_COL = 'predicted_angle_deg'
PREDICTED_DIR_COL = 'predicted_direction_name'
GROUND_TRUTH_ANGLE_COL = 'ground_truth_angle_deg'
GROUND_TRUTH_DIR_COL = 'ground_truth_direction_name'
HAS_PREDICTION_COL = 'has_prediction'
NO_PREDICTION_VALUE = -1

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

def displacement_cold_start(gap, cell_line, fold_idx=None):
    d0 = D0_BY_CELL_LINE_GAP.get((cell_line, gap, fold_idx))
    if d0 is None:
        d0 = D0_BY_CELL_LINE_GAP.get((cell_line, gap))
    if d0 is None:
        d0 = FAST_THRESHOLD_MULT_BY_GAP.get(gap, 1.0) * CELL_DIAMETER
    return d0

def kalman_update_displacement(state_by_track, links, gap, cell_line,
                               Q, R, fold_idx=None):
    d0 = displacement_cold_start(gap, cell_line, fold_idx)
    gate = GATE_MULT * d0
    P0 = KALMAN_P0_MULT * R
    for link in links:
        src_cell = link['_src_cell']
        if (src_cell.get('movement_type') != 'fast'
                or not src_cell.get('has_cnn_prediction', False)):
            continue
        z = link['distance']
        d_hat, P = state_by_track.get(link['source_cell_id'], (d0, P0))
        P_minus = P + Q
        if z > gate:
            new_state = (d_hat, P_minus)
        else:
            K = P_minus / (P_minus + R)
            new_state = (d_hat + K * (z - d_hat), (1.0 - K) * P_minus)
        state_by_track[link['target_spot_id']] = new_state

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

    with_prediction = 0
    without_prediction = 0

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

        gt_movement_type = row.get('movement_type', '')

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

        if has_valid_prediction:
            with_prediction += 1
            angle_to_use = normalize_angle(float(predicted_angle))
            dir_x, dir_y = angle_to_direction_vector(angle_to_use)
        else:
            without_prediction += 1
            angle_to_use = 0.0
            dir_x, dir_y = 0.0, 0.0

        cells_by_frame[frame][cell_id] = {
            'x': x,
            'y': y,
            'displacement': 0.0,
            'direction_x': dir_x,
            'direction_y': dir_y,
            'angle_deg': angle_to_use,
            'movement_type': 'slow',
            'has_cnn_prediction': has_valid_prediction,
            'cell_id': cell_id,
            'gt_movement_type': gt_movement_type,
            'angle_source': ('cnn_prediction' if has_valid_prediction
                             else 'none'),
            'predicted_dir': (predicted_dir if has_valid_prediction else ''),
            'ground_truth_dir': gt_dir,
        }

    logger.info(f"\nCNN ANGLE STATISTICS:")
    logger.info(f"  Cells with a valid CNN prediction: {with_prediction}")
    logger.info(f"  Cells without a prediction:        {without_prediction}")
    logger.info(f"  (fast/slow from movement_type in lap_data.csv)")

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
        online_class = src_cell.get('movement_type', 'slow')

        if online_class == 'fast' and angle_source == 'cnn_prediction':
            method = 'LAP_CNN_angle'
        elif online_class == 'fast':
            method = 'LAP_fast_no_CNN'
        else:
            method = 'LAP_online_slow'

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
            'movement_class_online': src_cell.get('movement_type', ''),
            'gt_movement_type': src_cell.get('gt_movement_type', ''),
            'prev_observed_z': src_cell.get('prev_observed_z', float('nan')),
            'displacement_used': src_cell.get('displacement', 0.0),
            'displacement_P': src_cell.get('displacement_P', float('nan')),
            'displacement_source': src_cell.get('displacement_source', 'none'),
            'angle_deg_used': src_cell.get('angle_deg', 0.0),
            'predicted_dir': src_cell.get('predicted_dir', ''),
            'ground_truth_dir': src_cell.get('ground_truth_dir', ''),
            '_src_cell': src_cell,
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

def process_sequence(input_file, output_file, cell_line, dataset, fold_name, fold_idx, gap, architecture):
    sequence = dataset

    os.makedirs(os.path.dirname(output_file), exist_ok=True)

    logger.info("="*80)
    logger.info(f"LAP TRACKING - CNN ANGLE + ONLINE DISPLACEMENT - {architecture} / {cell_line} / {sequence}  (gap {gap}, {fold_name})")
    logger.info("Fast + prediction → CNN angle + Kalman-estimated arrow length")
    logger.info("No prediction / slow → plain LAP (untouched)")
    _Q, _R = kalman_qr(cell_line, gap, fold_idx)
    _d0 = displacement_cold_start(gap, cell_line, fold_idx)
    if (cell_line, gap, fold_idx) in KALMAN_QR_BY_CELL_LINE_GAP:
        _src = 'trained, leave-one-out'
    elif (cell_line, gap) in KALMAN_QR_BY_CELL_LINE_GAP:
        _src = 'trained, pooled'
    else:
        _src = 'heuristic'
    logger.info(f"Cold start d0 = {_d0:.1f} px, "
                f"Q = {_Q:.1f}, R = {_R:.1f} ({_src}), "
                f"P0 = {KALMAN_P0_MULT * _R:.1f}, "
                f"gate = {GATE_MULT * _d0:.0f} px")
    logger.info("="*80)
    logger.info(f"Input: {input_file}")
    logger.info(f"Output: {output_file}")
    logger.info("="*80)

    df = pd.read_csv(input_file)
    logger.info(f"Loaded {len(df)} records")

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
    state_by_track = {}
    last_z_by_track = {}
    d0 = displacement_cold_start(gap, cell_line, fold_idx)
    Q, R = kalman_qr(cell_line, gap, fold_idx)
    P0 = KALMAN_P0_MULT * R

    for frame_t, frame_t_plus in frame_pairs:
        source_cells = source_cells_by_frame.get(frame_t, {})
        target_cells = target_cells_by_frame.get(frame_t_plus, {})

        if not source_cells or not target_cells:
            continue

        for cid, cell in source_cells.items():
            last_z = last_z_by_track.get(cid)
            is_fast = cell.get('gt_movement_type') == 'fast'
            cell['movement_type'] = 'fast' if is_fast else 'slow'
            cell['prev_observed_z'] = (last_z if last_z is not None
                                       else float('nan'))
            if is_fast and cell['has_cnn_prediction']:
                d_hat, P = state_by_track.get(cid, (d0, P0))
                cell['displacement'] = d_hat
                cell['displacement_P'] = P
                cell['displacement_source'] = (
                    'kalman_online' if cid in state_by_track else 'cold_start')

        matches = solve_lap_mixed(source_cells, target_cells)
        links = create_output_links(matches, source_cells, target_cells, frame_t, frame_t_plus)

        for link in links:
            last_z_by_track[link['target_spot_id']] = link['distance']
        kalman_update_displacement(state_by_track, links, gap,
                                   cell_line, Q, R, fold_idx)

        all_links.extend(links)

        n_fast = sum(1 for c in source_cells.values()
                     if c.get('movement_type') == 'fast')
        n_arrow = sum(1 for c in source_cells.values()
                      if c.get('movement_type') == 'fast'
                      and c.get('has_cnn_prediction'))
        warm = sum(1 for c in source_cells.values()
                   if c.get('displacement_source') == 'kalman_online')

        logger.info(f"Frame {frame_t}→{frame_t_plus}: {len(matches)} matches "
                   f"(online-fast:{n_fast}, arrows:{n_arrow}, "
                   f"warm-started:{warm})")

    if all_links:
        for link in all_links:
            link.pop('_src_cell', None)
        tracking_df = pd.DataFrame(all_links)
        tracking_df.to_csv(output_file, index=False)

        cnn_angle_links = sum(1 for l in all_links if l['method'] == 'LAP_CNN_angle')
        no_cnn_links = sum(1 for l in all_links if l['method'] == 'LAP_fast_no_CNN')
        slow_links = sum(1 for l in all_links if l['method'] == 'LAP_online_slow')

        precision, recall, f1, mismatches = evaluate_accuracy(all_links, filtered_df, gap)

        logger.info(f"\n{'='*80}")
        logger.info(f"RESULTS - {cell_line} / {sequence}")
        logger.info("="*80)
        logger.info(f"Total links: {len(all_links)}")
        logger.info(f"  Arrow used (online-fast + CNN): {cnn_angle_links}")
        logger.info(f"  Online-fast without CNN:        {no_cnn_links}")
        logger.info(f"  Online-slow (plain LAP):        {slow_links}")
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
    global CELL_DIAMETER, FAST_THRESHOLD_MULT_BY_GAP
    CELL_DIAMETER = cfg['cell_diameter']
    FAST_THRESHOLD_MULT_BY_GAP = cfg['fast_threshold_mult']
    _load_kalman_params()
    root = Path(cfg['training']['results_dir'])
    inp = cfg['linking']['input']
    print(f"  RUN_MODE: {RUN_MODE}")
    all_results = []

    for gap in cfg['gaps']:
        for architecture in cfg['training']['architectures']:
            for cell_line in cfg['cell_lines']:
                cell_dir = root / cfg['gap_folder'][gap] / 'class' / architecture / cell_line
                for fold_dir in sorted(cell_dir.glob('fold_*_test_FLD_*')):
                    dataset = 'FLD_' + fold_dir.name.split('_FLD_')[1]
                    fold_idx = int(fold_dir.name.split('_')[1])
                    input_file = fold_dir / inp / 'lap_data.csv'
                    output_file = fold_dir / inp / 'linking' / 'kalman_filter' / 'tracking_links.csv'
                    if not input_file.exists():
                        print(f'missing {input_file}')
                        continue
                    if output_file.exists() and not overwrite:
                        continue
                    os.makedirs(output_file.parent, exist_ok=True)
                    try:
                        result = process_sequence(input_file, output_file, cell_line, dataset,
                                                  fold_dir.name, fold_idx, gap, architecture)
                        if result:
                            all_results.append(result)
                    except Exception as e:
                        print(f"\nERROR for {architecture} / {cell_line} / {dataset} (gap {gap}): {e}")
                        import traceback
                        traceback.print_exc()
                        continue

    print("\n" + "="*108)
    print("SUMMARY - LAP CNN-ANGLE + ONLINE DISPLACEMENT")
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
