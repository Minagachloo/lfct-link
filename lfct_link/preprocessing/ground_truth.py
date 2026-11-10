from collections import defaultdict

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from ..common import (DIRECTION_NAMES, direction_encoding, fast_threshold, full_gt_path,
                     gap_dir, gap_frames, list_sequences)

REQUIRED_GT_COLUMNS = ['FRAME', 'Cell_ID', 'Track_ID', 'PARENT_ID', 'POSITION_X', 'POSITION_Y']


def check_direction_encoding():
    tests = [(10, 0, 0), (10, -4, 1), (10, -10, 2), (4, -10, 3), (0, -10, 4), (-4, -10, 5),
             (-10, -10, 6), (-10, -4, 7), (-10, 0, 8), (-10, 4, 9), (-10, 10, 10), (-4, 10, 11),
             (0, 10, 12), (4, 10, 13), (10, 10, 14), (10, 4, 15)]
    ok = all(direction_encoding(dx, dy)[0] == c for dx, dy, c in tests)
    return ok and direction_encoding(0, 0)[0] == -1


def build_children_index(full_gt):
    children = defaultdict(list)
    for cid, pid in zip(full_gt['Cell_ID'].values, full_gt['PARENT_ID'].values):
        if pid != -1 and not pd.isna(pid):
            children[int(pid)].append(int(cid))
    for pid in children:
        children[pid].sort()
    return children


def resolve_future_cells(cell_id, target_frame, children, frame_of):
    frontier, landed = [cell_id], []
    while frontier:
        nxt = []
        for cid in frontier:
            for child in children.get(cid, ()):
                f = frame_of[child]
                if f == target_frame:
                    landed.append(child)
                elif f < target_frame:
                    nxt.append(child)
        frontier = nxt
    return landed


def compute_movements(full_gt, frames, gap, diameter, threshold):
    children = build_children_index(full_gt)
    frame_of = dict(zip(full_gt['Cell_ID'].values, full_gt['FRAME'].values))
    pos_x = dict(zip(full_gt['Cell_ID'].values, full_gt['POSITION_X'].values))
    pos_y = dict(zip(full_gt['Cell_ID'].values, full_gt['POSITION_Y'].values))

    source = full_gt[full_gt['FRAME'].isin(set(frames))]
    source = source.sort_values(['FRAME', 'Cell_ID']).reset_index(drop=True)

    records, counts = [], defaultdict(int)
    for row in source.itertuples(index=False):
        future_frame = row.FRAME + gap
        rec = {'FRAME': row.FRAME, 'Cell_ID': row.Cell_ID, 'Track_ID': row.Track_ID,
               'PARENT_ID': row.PARENT_ID, 'POSITION_X': row.POSITION_X,
               'POSITION_Y': row.POSITION_Y, 'FUTURE_FRAME': future_frame}

        landed = resolve_future_cells(row.Cell_ID, future_frame, children, frame_of)
        if len(landed) == 0:
            status = 'no_future'
        elif len(landed) > 1:
            status = 'divided'
        else:
            fut_id = landed[0]
            dx = pos_x[fut_id] - row.POSITION_X
            dy = pos_y[fut_id] - row.POSITION_Y
            status = 'stationary' if dx == 0 and dy == 0 else 'ok'

        counts[status] += 1
        rec['FUTURE_STATUS'] = status
        rec['HAS_FUTURE'] = len(landed) == 1

        if status == 'ok':
            displacement = float(np.sqrt(dx ** 2 + dy ** 2))
            direction, angle = direction_encoding(dx, dy)
            rec.update({'FUTURE_CELL_ID': fut_id, 'FUTURE_X': pos_x[fut_id],
                        'FUTURE_Y': pos_y[fut_id], 'DELTA_X': dx, 'DELTA_Y': dy,
                        'DISPLACEMENT': displacement, 'DIRECTION_16': direction,
                        'ANGLE_DEG': angle, 'IS_FAST_MOVEMENT': bool(displacement >= threshold),
                        'VELOCITY': displacement / gap,
                        'RELATIVE_DISPLACEMENT': displacement / diameter,
                        'READY_FOR_CNN': True})
        else:
            rec.update({'FUTURE_CELL_ID': -1, 'FUTURE_X': np.nan, 'FUTURE_Y': np.nan,
                        'DELTA_X': np.nan, 'DELTA_Y': np.nan, 'DISPLACEMENT': np.nan,
                        'DIRECTION_16': -1, 'ANGLE_DEG': np.nan, 'IS_FAST_MOVEMENT': False,
                        'VELOCITY': np.nan, 'RELATIVE_DISPLACEMENT': np.nan,
                        'READY_FOR_CNN': False})
        records.append(rec)

    n = len(records)
    if n:
        print('   ' + '  '.join(f'{k}: {counts[k]} ({counts[k] / n * 100:.1f}%)'
                                for k in ['ok', 'divided', 'no_future', 'stationary']))
    return pd.DataFrame(records), dict(counts)


def sanity_check(movement):
    ready = movement[movement['READY_FOR_CNN']]
    assert ready['DIRECTION_16'].between(0, 15).all(), 'direction class outside 0-15'
    assert ready['FUTURE_CELL_ID'].is_unique, 'two cells share the same future cell'
    assert not ready['DISPLACEMENT'].isna().any(), 'missing displacement'
    if len(ready):
        recomputed = [direction_encoding(dx, dy)[0] for dx, dy in zip(ready['DELTA_X'], ready['DELTA_Y'])]
        assert (np.asarray(recomputed) == ready['DIRECTION_16'].values).all(), 'labels do not match DELTA_X/Y'


def plot_movements(movement, title, out_png, threshold, counts):
    ready = movement[movement['READY_FOR_CNN']]
    if len(ready) == 0:
        return

    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    fig.suptitle(title, fontsize=16)

    ax = axes[0, 0]
    ax.hist(ready['DISPLACEMENT'], bins=50, edgecolor='black', alpha=0.7)
    ax.axvline(threshold, color='r', linestyle='--', label=f'fast threshold ({threshold:.1f})')
    ax.set_xlabel('Displacement (px)')
    ax.set_ylabel('Count')
    ax.legend()

    ax = axes[0, 1]
    present = [(k, counts[k]) for k in ['ok', 'divided', 'no_future', 'stationary'] if counts.get(k)]
    ax.pie([v for _, v in present], labels=[f'{k}\n{v}' for k, v in present],
           colors=['#4A90E2', '#D32F2F', '#B4B2A9', '#FFD700'][:len(present)],
           autopct='%1.1f%%', startangle=90)
    ax.set_title('Cells kept and excluded')

    axes[1, 0].remove()
    ax = fig.add_subplot(2, 2, 3, projection='polar')
    dir_counts = ready['DIRECTION_16'].value_counts()
    theta = np.arange(16) * np.pi / 8
    radii = np.array([dir_counts.get(i, 0) for i in range(16)])
    ax.bar(theta, radii, width=np.pi / 8, alpha=0.7)
    ax.set_theta_zero_location('E')
    for a, name in zip(theta, DIRECTION_NAMES):
        ax.text(a, max(radii.max(), 1) * 1.1, name, ha='center', va='center', fontsize=8)
    ax.set_title('Direction classes', pad=20)

    ax = axes[1, 1]
    ax.hist(ready['VELOCITY'], bins=30, edgecolor='black', alpha=0.7)
    ax.set_xlabel('Displacement per frame (px)')
    ax.set_ylabel('Count')

    plt.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_png, dpi=300, bbox_inches='tight')
    plt.close()


def load_full_gt(cfg, cell_line, fld):
    path = full_gt_path(cfg, cell_line, fld)
    if not path.exists():
        raise FileNotFoundError(f'{path} not found, run the lineage step first')
    df = pd.read_csv(path)
    missing = [c for c in REQUIRED_GT_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f'{path} is missing {missing}, run the lineage step again')
    return df


def process_gap(cfg, cell_line, fld, gap, full_gt):
    diameter = cfg['cell_diameter']
    threshold = fast_threshold(cfg, gap)
    out_dir = gap_dir(cfg, cell_line, fld, gap)
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f'\n{cell_line}/{fld} gap {gap} (fast threshold {threshold} px)')

    frames = gap_frames(full_gt['FRAME'].unique(), gap)
    full_gt[full_gt['FRAME'].isin(frames)].reset_index(drop=True) \
        .to_csv(out_dir / f'GT_{fld}_gap{gap}_simple.csv', index=False)

    movement, counts = compute_movements(full_gt, frames, gap, diameter, threshold)
    if len(movement) == 0:
        return None
    sanity_check(movement)

    if cfg['ground_truth']['plots']:
        plot_movements(movement, f'{cell_line} {fld} gap {gap}',
                       cfg['data_root'] / 'movement_plots' / f'{cell_line}_{fld}_gap{gap}.png',
                       threshold, counts)

    training = movement[movement['READY_FOR_CNN']].reset_index(drop=True)
    training_fast = training[training['IS_FAST_MOVEMENT']].reset_index(drop=True)

    movement.to_csv(out_dir / f'GT_{fld}_gap{gap}_all.csv', index=False)
    training.to_csv(out_dir / f'GT_{fld}_gap{gap}_training.csv', index=False)
    training_fast.to_csv(out_dir / f'GT_{fld}_gap{gap}_training_fast.csv', index=False)
    print(f'   {len(training)} training, {len(training_fast)} fast')

    return {'cell_line': cell_line, 'sequence': fld, 'gap': gap,
            'training': len(training), 'fast': len(training_fast),
            'divided': counts.get('divided', 0), 'no_future': counts.get('no_future', 0),
            'stationary': counts.get('stationary', 0)}


def run(cfg, overwrite=False):
    if not check_direction_encoding():
        raise RuntimeError('direction encoding test failed')

    results, failures = [], []
    for cell_line in cfg['cell_lines']:
        for fld in list_sequences(cfg, cell_line):
            gaps = [g for g in cfg['gaps'] if overwrite or not
                    (gap_dir(cfg, cell_line, fld, g) / f'GT_{fld}_gap{g}_training.csv').exists()]
            if not gaps:
                print(f'{cell_line}/{fld}: done, skipping')
                continue
            try:
                full_gt = load_full_gt(cfg, cell_line, fld)
            except (FileNotFoundError, ValueError) as e:
                print(f'{cell_line}/{fld}: {e}')
                failures.append((cell_line, fld, 'all', str(e)))
                continue
            for gap in gaps:
                try:
                    r = process_gap(cfg, cell_line, fld, gap, full_gt)
                    if r:
                        results.append(r)
                except Exception as e:
                    print(f'   failed: {e}')
                    failures.append((cell_line, fld, gap, str(e)))

    if results:
        print('\nSummary')
        print(pd.DataFrame(results).groupby('gap')[['training', 'fast', 'divided', 'no_future']].sum())
    for cl, fld, gap, err in failures:
        print(f'   failed {cl}/{fld} gap {gap}: {err}')
