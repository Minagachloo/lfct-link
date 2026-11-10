from pathlib import Path

import numpy as np
import pandas as pd

from ..common import fast_threshold, gap_dir

PREDICTION_FILE = {'class': 'predictions_comprehensive', 'angle': 'predictions_angle_regression'}


def gap_links(tree):
    links = tree[tree['gap_parent_id'].notna()].copy()
    links['source_id'] = links['gap_parent_id'].astype(int)
    return links.rename(columns={'cell_id': 'target_id'})[['source_id', 'target_id', 'x', 'y', 'node_type']]


def lifecycle(df, links, gap):
    sources, targets = set(links['source_id']), set(links['target_id'])
    first_child = links.groupby('source_id')['target_id'].first()
    cells_by_frame = df.groupby('frame_t')['cell_id'].apply(set).to_dict()
    first_frame = df['frame_t'].min()
    states = []
    for cid, f, f_next in zip(df['cell_id'], df['frame_t'], df[f'frame_t_plus_{gap}']):
        state = 'normal'
        if cid not in sources:
            state = 'death'
        elif pd.notna(f_next) and f_next in cells_by_frame and first_child[cid] not in cells_by_frame[f_next]:
            state = 'move_out'
        if f > first_frame and cid not in targets:
            state = 'move_in'
        states.append(state)
    return states


def match(df, links):
    children = {s: g for s, g in links.groupby('source_id')}
    target, conn, state = [], [], list(df['cell_lifecycle'])
    for i, (cid, x, y) in enumerate(zip(df['cell_id'], df['position_x_t'], df['position_y_t'])):
        kids = children.get(cid)
        if state[i] in ('death', 'move_out'):
            target.append(-1)
            conn.append(state[i])
        elif kids is None:
            target.append(-1)
            conn.append('terminal')
            state[i] = 'death'
        else:
            best = kids.iloc[int(np.argmin(np.hypot(kids['x'] - x, kids['y'] - y)))]
            target.append(int(best['target_id']))
            conn.append('move_in' if state[i] == 'move_in' else best['node_type'])
    df['target_spot_id'], df['connection_type'], df['cell_lifecycle'] = target, conn, state

    division = df['connection_type'].isin(['division_parent', 'daughter_cell'])
    df.loc[division, 'cell_lifecycle'] = df.loc[division, 'connection_type']
    return df


def rebuild_future(df, gap, threshold):
    pos = dict(zip(df['cell_id'], zip(df['position_x_t'], df['position_y_t'])))
    px, py = f'position_x_t_plus_{gap}', f'position_y_t_plus_{gap}'
    fx = [pos.get(t, (np.nan, np.nan))[0] if t != -1 else np.nan for t in df['target_spot_id']]
    fy = [pos.get(t, (np.nan, np.nan))[1] if t != -1 else np.nan for t in df['target_spot_id']]
    df[px], df[py] = fx, fy

    found = df[px].notna()
    dx = df.loc[found, px] - df.loc[found, 'position_x_t']
    dy = df.loc[found, py] - df.loc[found, 'position_y_t']
    df.loc[found, 'displacement'] = np.hypot(dx, dy)
    df.loc[found, 'ground_truth_angle_deg'] = np.degrees(np.arctan2(-dy, dx)) % 360
    df['movement_type'] = np.where(df['displacement'] >= threshold, 'fast', 'slow')
    return df


def build(pred, tree, gap, threshold):
    df = pred.copy()
    links = gap_links(tree)
    df['cell_lifecycle'] = lifecycle(df, links, gap)
    df = match(df, links)
    return rebuild_future(df, gap, threshold)


def run(cfg, overwrite=False):
    root = Path(cfg['training']['results_dir'])
    inp = cfg['linking']['input']
    for gap in cfg['gaps']:
        threshold = fast_threshold(cfg, gap)
        for output in cfg['training']['outputs']:
            for arch in cfg['training']['architectures']:
                for cell_line in cfg['cell_lines']:
                    cell_dir = root / cfg['gap_folder'][gap] / output / arch / cell_line
                    for fold_dir in sorted(cell_dir.glob('fold_*_test_FLD_*')):
                        run_dir = fold_dir / inp
                        pred_path = run_dir / f'{inp}_{PREDICTION_FILE[output]}.csv'
                        out_path = run_dir / 'lap_data.csv'
                        if not pred_path.exists():
                            print(f'missing {pred_path}')
                            continue
                        if out_path.exists() and not overwrite:
                            continue
                        fld = 'FLD_' + fold_dir.name.split('_FLD_')[1]
                        tree_path = gap_dir(cfg, cell_line, fld, gap) / 'ete_result' / f'gap_{gap}_lineage_tree.csv'
                        df = build(pd.read_csv(pred_path), pd.read_csv(tree_path), gap, threshold)
                        df.to_csv(out_path, index=False)
                        n = df['cell_lifecycle'].value_counts().to_dict()
                        fast = int(((df['cell_lifecycle'] == 'normal') & (df['movement_type'] == 'fast')).sum())
                        print(f'gap {gap} {output} {arch} {cell_line} {fold_dir.name}: {n}, normal fast {fast}')
