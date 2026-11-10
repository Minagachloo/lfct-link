import pandas as pd
import numpy as np
from scipy.optimize import linear_sum_assignment
from sklearn.neighbors import NearestNeighbors
from collections import defaultdict
import logging
import os
from pathlib import Path
import sys
import json
from datetime import datetime

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


NEIGHBORHOOD_RADIUS = 200
DEFAULT_DISPLACEMENT = 0.0

CELL_DIAMETER = None
FAST_THRESHOLD_MULT_BY_GAP = {}

KALMAN_PARAMS_JSON = "kalman_params.json"
RUN_MODE = "calibration"

D0_BY_CELL_LINE_GAP = {}
KALMAN_QR_BY_CELL_LINE_GAP = {}
KALMAN_P0_MULT = 4.0
GATE_MULT = 3.0

PREDICTED_ANGLE_COL = 'predicted_angle_deg'
GROUND_TRUTH_ANGLE_COL = 'ground_truth_angle_deg'
HAS_PREDICTION_COL = 'has_prediction'
NO_PREDICTION_VALUE = -1


def _load_kalman_params():
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                        KALMAN_PARAMS_JSON)
    if RUN_MODE == "calibration":
        logger.info("RUN_MODE='calibration': JSON ignored, heuristic "
                    "parameters only.")
        return
    if not os.path.exists(path):
        logger.warning(f"RUN_MODE='final' but {KALMAN_PARAMS_JSON} not "
                       f"found -- ALL folds fall back to the heuristic.")
        return
    with open(path) as f:
        entries = json.load(f)
    for e in entries:
        key = (e["cell_line"], int(e["gap"]), int(e["fold"]))
        D0_BY_CELL_LINE_GAP[key] = float(e["d0"])
        KALMAN_QR_BY_CELL_LINE_GAP[key] = (float(e["Q"]), float(e["R"]))
    logger.info(f"Loaded {len(entries)} leave-one-out parameter sets from {path}")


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

def calculate_density_categories(cells_by_frame, radius=200):
    density_by_frame = {}

    for frame, cells in cells_by_frame.items():
        if len(cells) < 2:
            density_by_frame[frame] = {cid: 'few' for cid in cells}
            continue

        cell_ids = list(cells.keys())
        positions = np.array([[cells[cid]['x'], cells[cid]['y']] for cid in cell_ids])

        nn = NearestNeighbors(radius=radius)
        nn.fit(positions)
        neighbors_list = nn.radius_neighbors(positions, return_distance=False)

        frame_densities = {}
        for cid, neighbors in zip(cell_ids, neighbors_list):
            n_neighbors = len(neighbors) - 1

            if n_neighbors <= 3:
                category = 'few'
            elif n_neighbors <= 7:
                category = 'medium'
            else:
                category = 'many'

            frame_densities[cid] = category

        density_by_frame[frame] = frame_densities

    return density_by_frame

def displacement_cold_start(gap, cell_line, fold_idx=None):
    d0 = D0_BY_CELL_LINE_GAP.get((cell_line, gap, fold_idx))
    if d0 is None:
        d0 = FAST_THRESHOLD_MULT_BY_GAP.get(gap, 1.0) * CELL_DIAMETER
    return d0

def kalman_qr(cell_line, gap, fold_idx=None):
    qr = KALMAN_QR_BY_CELL_LINE_GAP.get((cell_line, gap, fold_idx))
    if qr is None:
        d0 = displacement_cold_start(gap, cell_line, fold_idx)
        R = (0.3 * d0) ** 2
        qr = (R / 10.0, R)
    return qr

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

def extract_source_cells_with_mixed_angles_and_density(df, valid_sources, frame_gap):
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
        gt_angle = row.get(GROUND_TRUTH_ANGLE_COL, np.nan)

        has_valid_prediction = (not pd.isna(predicted_angle) and
                               predicted_angle != NO_PREDICTION_VALUE and
                               has_prediction)

        if original_movement_type == 'slow':
            slow_count += 1
            cell_data = {
                'x': x,
                'y': y,
                'direction_x': 0.0,
                'direction_y': 0.0,
                'angle_deg': 0.0,
                'movement_type': 'slow',
                'has_cnn_prediction': False,
                'cell_id': cell_id,
                'original_movement_type': 'slow',
                'angle_source': 'none',
                'displacement': 0.0,
            }
        elif has_valid_prediction:
            fast_with_cnn_angle += 1
            angle_to_use = normalize_angle(float(predicted_angle))
            dir_x, dir_y = angle_to_direction_vector(angle_to_use)

            cell_data = {
                'x': x,
                'y': y,
                'direction_x': dir_x,
                'direction_y': dir_y,
                'angle_deg': angle_to_use,
                'movement_type': 'fast',
                'has_cnn_prediction': True,
                'cell_id': cell_id,
                'original_movement_type': 'fast',
                'angle_source': 'cnn_prediction',
                'predicted_angle': angle_to_use,
                'ground_truth_angle': gt_angle,
                'displacement': 0.0,
            }
        else:
            fast_no_cnn += 1
            cell_data = {
                'x': x,
                'y': y,
                'direction_x': 0.0,
                'direction_y': 0.0,
                'angle_deg': 0.0,
                'movement_type': 'slow',
                'has_cnn_prediction': False,
                'cell_id': cell_id,
                'original_movement_type': 'fast',
                'angle_source': 'none',
                'displacement': 0.0,
            }

        cells_by_frame[frame][cell_id] = cell_data

    cells_by_frame_dict = dict(cells_by_frame)
    density_by_frame = calculate_density_categories(cells_by_frame_dict, radius=NEIGHBORHOOD_RADIUS)

    for frame, cells in cells_by_frame_dict.items():
        frame_densities = density_by_frame.get(frame, {})
        for cell_id, cell_data in cells.items():
            cell_data['density_category'] = frame_densities.get(cell_id, 'few')

    logger.info(f"\nCNN-ONLY ANGLE + DENSITY STATISTICS:")
    logger.info(f"  Fast cells using CNN angle (always): {fast_with_cnn_angle}")
    logger.info(f"  Fast cells without predictions (treated as slow): {fast_no_cnn}")
    logger.info(f"  Originally slow cells: {slow_count}")

    return cells_by_frame_dict

def extract_target_cells(df, valid_targets, frame_gap):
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

def solve_lap_final(source_cells, target_cells):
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
        density = src_cell.get('density_category', 'few')
        movement_type = src_cell.get('movement_type', 'slow')

        if angle_source == 'ground_truth':
            method = f'LAP_GT_angle_{density}_density'
        elif angle_source == 'cnn_prediction':
            method = f'LAP_CNN_angle_{density}_density'
        elif src_cell.get('original_movement_type') == 'fast':
            method = 'LAP_no_CNN_treated_slow'
        else:
            method = 'LAP_originally_slow'

        if movement_type == 'fast' and src_cell.get('has_cnn_prediction'):
            displacement_used = src_cell.get('displacement', DEFAULT_DISPLACEMENT)
        else:
            displacement_used = 0.0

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
            'density_category': density,
            'displacement_used': displacement_used,
            'angle_deg_used': src_cell.get('angle_deg', 0.0),
            'predicted_angle_deg': src_cell.get('predicted_angle', np.nan),
            'ground_truth_angle_deg': src_cell.get('ground_truth_angle', np.nan),
            '_src_cell': src_cell,
        }

        links.append(link_data)

    return links

def evaluate_accuracy(all_links, ground_truth_df, frame_gap):
    correct_matches = 0
    total_predictions = len(all_links)

    if total_predictions == 0:
        return 0, 0, 0, []

    for link in all_links:
        gt_match = ground_truth_df[
            (ground_truth_df['frame_t'] == link['frame_start']) &
            (ground_truth_df['cell_id'] == link['source_cell_id']) &
            (ground_truth_df['target_spot_id'] == link['target_spot_id']) &
            (ground_truth_df[f'frame_t_plus_{frame_gap}'] == link['frame_end'])
        ]

        if len(gt_match) > 0:
            correct_matches += 1

    precision = correct_matches / total_predictions if total_predictions > 0 else 0

    total_gt_matches = len(ground_truth_df[
        ground_truth_df['target_spot_id'].notna() &
        ground_truth_df[f'frame_t_plus_{frame_gap}'].notna()
    ])

    recall = correct_matches / total_gt_matches if total_gt_matches > 0 else 0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0

    return precision, recall, f1, correct_matches

def process_sequence(input_file, output_file, cell_line, dataset, fold_name, fold_idx, gap, architecture):
    sequence = dataset

    Q, R = kalman_qr(cell_line, gap, fold_idx)
    d0 = displacement_cold_start(gap, cell_line, fold_idx)
    P0 = KALMAN_P0_MULT * R
    param_src = ('trained, leave-one-out'
                 if (cell_line, gap, fold_idx) in KALMAN_QR_BY_CELL_LINE_GAP
                 else 'heuristic')

    logger.info("="*80)
    logger.info(f"FINAL LAP TRACKING: CNN-ONLY ANGLES + KALMAN DISPLACEMENT")
    logger.info(f"  {architecture} / {cell_line} / {dataset}  (gap {gap}, {fold_name})")
    logger.info("Angles: ALWAYS CNN predicted angle (no GT substitution)")
    logger.info("Displacement: online 1-D Kalman filter (no GT grid search)")
    logger.info(f"Cold start d0 = {d0:.1f} px, Q = {Q:.1f}, R = {R:.1f} ({param_src}), "
                f"P0 = {P0:.1f}, gate = {GATE_MULT * d0:.0f} px")
    logger.info("="*80)
    logger.info(f"Input:  {input_file}")
    logger.info(f"Output: {output_file}")
    logger.info(f"Neighborhood radius: {NEIGHBORHOOD_RADIUS} px (density saved only)")
    logger.info("="*80)

    if not os.path.exists(input_file):
        logger.error(f"Input not found: {input_file}")
        return None

    df = pd.read_csv(input_file)
    logger.info(f"Loaded {len(df)} records")

    valid_sources, valid_targets, filtered_df = extract_valid_cells_from_ground_truth(df, gap)

    source_cells_by_frame = extract_source_cells_with_mixed_angles_and_density(
        filtered_df, valid_sources, gap
    )
    target_cells_by_frame = extract_target_cells(filtered_df, valid_targets, gap)

    logger.info(f"\nExtracted source cells from {len(source_cells_by_frame)} frames")
    logger.info(f"Extracted target cells from {len(target_cells_by_frame)} frames")

    frame_pairs = sorted(set(
        (int(row['frame_t']), int(row[f'frame_t_plus_{gap}']))
        for _, row in filtered_df.iterrows()
        if pd.notna(row['frame_t']) and pd.notna(row[f'frame_t_plus_{gap}'])
    ))

    logger.info(f"\n{'='*80}")
    logger.info("GENERATING TRACKING LINKS")
    logger.info("="*80)

    all_links = []
    state_by_track = {}

    for frame_t, frame_t_plus in frame_pairs:
        source_cells = source_cells_by_frame.get(frame_t, {})
        target_cells = target_cells_by_frame.get(frame_t_plus, {})

        if not source_cells or not target_cells:
            continue

        warm = 0
        for cid, cell in source_cells.items():
            if cell.get('movement_type') == 'fast' and cell.get('has_cnn_prediction'):
                d_hat, P = state_by_track.get(cid, (d0, P0))
                cell['displacement'] = d_hat
                if cid in state_by_track:
                    warm += 1

        matches = solve_lap_final(source_cells, target_cells)
        links = create_output_links(matches, source_cells, target_cells,
                                    frame_t, frame_t_plus)

        kalman_update_displacement(state_by_track, links, gap,
                                   cell_line, Q, R, fold_idx)

        all_links.extend(links)

        cnn_count = sum(1 for c in source_cells.values()
                        if c.get('angle_source') == 'cnn_prediction')
        none_count = sum(1 for c in source_cells.values()
                         if c.get('angle_source') == 'none')

        logger.info(f"  Frame {frame_t}→{frame_t_plus}: {len(matches)} matches "
                    f"(CNN angle:{cnn_count}, No pred/slow:{none_count}, "
                    f"warm-started:{warm})")

    if all_links:
        for link in all_links:
            link.pop('_src_cell', None)
        tracking_df = pd.DataFrame(all_links)
        tracking_df.to_csv(output_file, index=False)

        total_links = len(all_links)
        method_counts = tracking_df['method'].value_counts()

        precision, recall, f1, correct = evaluate_accuracy(all_links, filtered_df, gap)

        logger.info(f"\n{'='*80}")
        logger.info(f"FINAL RESULTS - {cell_line} / {dataset}")
        logger.info("="*80)
        logger.info(f"Total tracking links: {total_links}")

        logger.info(f"\nMethod breakdown:")
        for method, count in method_counts.items():
            logger.info(f"  {method}: {count}")

        logger.info(f"\nStatistics by angle source:")
        gt_links = [l for l in all_links if l['angle_source'] == 'ground_truth']
        cnn_links = [l for l in all_links if l['angle_source'] == 'cnn_prediction']

        if cnn_links:
            logger.info(f"  CNN angle: {len(cnn_links)} links")
            logger.info(f"    Avg distance: {np.mean([l['distance'] for l in cnn_links]):.2f} px")
            logger.info(f"    Avg displacement used: {np.mean([l['displacement_used'] for l in cnn_links]):.2f} px")
            logger.info(f"    Avg error: {np.mean([l['predicted_distance'] for l in cnn_links]):.2f} px")

        logger.info(f"\nStatistics by density category:")
        for density in ['few', 'medium', 'many']:
            density_links = [l for l in all_links
                             if l.get('density_category') == density and
                             l['angle_source'] in ['ground_truth', 'cnn_prediction']]
            if density_links:
                avg_disp = np.mean([l['displacement_used'] for l in density_links])
                avg_dist = np.mean([l['distance'] for l in density_links])
                logger.info(f"  {density.upper():6s}: {len(density_links):4d} links, "
                            f"avg disp: {avg_disp:.1f} px, avg dist: {avg_dist:.1f} px")

        logger.info(f"\n{'='*80}")
        logger.info("TRACKING ACCURACY")
        logger.info("="*80)
        logger.info(f"Precision: {precision:.6f}")
        logger.info(f"Recall: {recall:.6f}")
        logger.info(f"F1 Score: {f1:.6f}")
        logger.info(f"Correct matches: {correct}/{total_links}")

        logger.info(f"\nResults saved to: {output_file}")
        logger.info("="*80)

        return {
            'architecture': architecture,
            'gap': gap,
            'cell_line': cell_line,
            'sequence': dataset,
            'total_links': total_links,
            'gt_angle_links': len(gt_links),
            'cnn_angle_links': len(cnn_links),
            'correct': correct,
            'precision': precision,
            'recall': recall,
            'f1': f1
        }
    else:
        logger.warning("No tracking links generated!")
        pd.DataFrame().to_csv(output_file, index=False)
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
                cell_dir = root / cfg['gap_folder'][gap] / 'angle' / architecture / cell_line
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
    print("SUMMARY - ALL GAPS, ALL ARCHITECTURES, ALL CELL LINES (CNN-ONLY ANGLES + KALMAN LAP)")
    print("="*108)
    print(f"{'Architecture':<32} {'Gap':<5} {'Cell/Seq':<22} {'Total':<8} {'GT':<8} {'CNN':<8} {'Precision':<11} {'Recall':<11} {'F1':<11}")
    print("-"*108)
    for r in all_results:
        label = f"{r['cell_line']}/{r['sequence']}"
        print(f"{r['architecture']:<32} {r['gap']:<5} {label:<22} {r['total_links']:<8} {r['gt_angle_links']:<8} {r['cnn_angle_links']:<8} "
              f"{r['precision']:<11.4f} {r['recall']:<11.4f} {r['f1']:<11.4f}")
    print("-"*108)
    print(f"\nEnd time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("="*108)

    return all_results
