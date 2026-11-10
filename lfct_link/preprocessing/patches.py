import re
from collections import Counter

import cv2
import numpy as np
import pandas as pd
from tqdm import tqdm

from ..common import (direction_targets, fast_threshold, full_gt_path, gap_dir, image_dir,
                     list_sequences, patch_root)

ROLES = ['prev', 'curr', 'future']
REQUIRED_TRAIN_COLS = ['FRAME', 'Cell_ID', 'Track_ID', 'FUTURE_FRAME', 'POSITION_X', 'POSITION_Y',
                       'FUTURE_X', 'FUTURE_Y', 'DELTA_X', 'DELTA_Y', 'DIRECTION_16']


def frame_index(folder):
    rx = re.compile(r'pc_(\d+)\.tif$')
    entries = sorted((int(m.group(1)), p) for p in folder.glob('pc_*.tif') if (m := rx.match(p.name)))
    if not entries:
        raise FileNotFoundError(f'no pc_*.tif files in {folder}')
    first = entries[0][0]
    return {n - first: p for n, p in entries}


def load_image(index, frame):
    if frame not in index:
        return None
    return cv2.imread(str(index[frame]), cv2.IMREAD_GRAYSCALE)


def crop(image, cx, cy, size):
    h, w = image.shape
    x1, y1 = int(cx - size // 2), int(cy - size // 2)

    img = image.astype(np.float32)
    if img.std() > 0:
        img = (img - img.mean()) / img.std()

    part = img[max(0, y1):min(h, y1 + size), max(0, x1):min(w, x1 + size)]
    patch = np.zeros((size, size), dtype=np.float32)
    sy, sx = max(0, -y1), max(0, -x1)
    patch[sy:sy + part.shape[0], sx:sx + part.shape[1]] = part

    if patch.max() > patch.min():
        patch = (patch - patch.min()) / (patch.max() - patch.min())
    return patch


def previous_cell(cell_id, frame, gap, parent_of, frame_of):
    if frame < gap:
        return -1, 'frame_too_early'
    target, cid = frame - gap, int(cell_id)
    while True:
        pid = parent_of.get(cid, -1)
        if pid == -1:
            return -1, 'lineage_root'
        if frame_of[pid] == target:
            return pid, 'found'
        if frame_of[pid] < target:
            return -1, 'frame_skipped'
        cid = pid


def process_sequence(cfg, cell_line, fld, gap, out_dir):
    size = cfg['patches']['size']
    marker_radius = int(cfg['cell_diameter'] * 0.3)
    seq_key = f"{cell_line}_{cfg['magnification']}x_{fld}"

    train = pd.read_csv(gap_dir(cfg, cell_line, fld, gap) / f'GT_{fld}_gap{gap}_training.csv')
    missing = [c for c in REQUIRED_TRAIN_COLS if c not in train.columns]
    if missing:
        raise ValueError(f'training file is missing {missing}, run the ground_truth step again')
    if cfg['patches']['fast_only']:
        train = train[train['IS_FAST_MOVEMENT'] == True]
    if len(train) == 0:
        return 0

    full = pd.read_csv(full_gt_path(cfg, cell_line, fld))
    parent_of = dict(zip(full['Cell_ID'].astype(int), full['PARENT_ID'].astype(int)))
    frame_of = dict(zip(full['Cell_ID'].astype(int), full['FRAME'].astype(int)))
    pos = {int(c): (float(x), float(y)) for c, x, y in
           zip(full['Cell_ID'], full['POSITION_X'], full['POSITION_Y'])}

    index = frame_index(image_dir(cfg, cell_line, fld))
    patches_dir = out_dir / 'patches'
    patches_dir.mkdir(parents=True, exist_ok=True)
    dtype = np.dtype(cfg['patches']['dtype'])

    metadata, reasons = [], Counter()
    for _, row in tqdm(train.iterrows(), total=len(train), desc=f'{seq_key} gap {gap}'):
        cell_id, frame, future_frame = int(row['Cell_ID']), int(row['FRAME']), int(row['FUTURE_FRAME'])
        cx, cy = float(row['POSITION_X']), float(row['POSITION_Y'])
        fx, fy = float(row['FUTURE_X']), float(row['FUTURE_Y'])
        dx, dy = float(row['DELTA_X']), float(row['DELTA_Y'])

        direction, angle_deg, angle_rad, vx, vy, magnitude = direction_targets(dx, dy)
        assert direction == int(row['DIRECTION_16']), f'{seq_key} cell {cell_id}: label mismatch'

        curr_img = load_image(index, frame)
        if curr_img is None:
            reasons['curr image missing'] += 1
            continue
        crops = {'curr': crop(curr_img, cx, cy, size)}

        prev_id, why = previous_cell(cell_id, frame, gap, parent_of, frame_of)
        reasons[f'prev: {why}'] += 1
        has_prev = prev_id != -1
        prev_frame = frame - gap if has_prev else -1
        if has_prev:
            prev_img = load_image(index, prev_frame)
            if prev_img is None:
                has_prev = False
                reasons['prev image missing'] += 1
            else:
                crops['prev'] = crop(prev_img, cx, cy, size)

        future_img = load_image(index, future_frame)
        has_future = future_img is not None
        if has_future:
            crops['future'] = crop(future_img, cx, cy, size)

        roles = [r for r in ROLES if r in crops]
        filename = f'cell_{cell_id}_frame_{frame}.npy'
        np.save(patches_dir / filename, np.stack([crops[r] for r in roles], axis=-1).astype(dtype))

        px, py = pos[prev_id] if has_prev else (np.nan, np.nan)
        metadata.append({
            'filename': filename, 'roles': ','.join(roles),
            'has_prev': has_prev, 'has_future': has_future,
            'marker_radius': marker_radius, 'patch_size': size, 'frame_gap': gap,
            'cell_id': cell_id, 'track_id': int(row['Track_ID']),
            'prev_cell_id': prev_id if has_prev else -1,
            'frame': frame, 'future_frame': future_frame, 'previous_frame': prev_frame,
            'position_x': cx, 'position_y': cy, 'previous_x': px, 'previous_y': py,
            'future_x': fx, 'future_y': fy,
            'shown_delta_x': cx - px, 'shown_delta_y': cy - py,
            'shown_displacement': np.hypot(cx - px, cy - py),
            'future_delta_x': dx, 'future_delta_y': dy, 'future_displacement': magnitude,
            'future_direction': direction, 'future_angle_deg': angle_deg,
            'future_angle_rad': angle_rad, 'future_vec_x': vx, 'future_vec_y': vy,
            'future_magnitude': magnitude,
            'cell_in_patch_future': (cx - size // 2 <= fx < cx + size // 2) and
                                    (cy - size // 2 <= fy < cy + size // 2),
            'lineage_correct': True,
        })

    if not metadata:
        return 0
    df = pd.DataFrame(metadata)
    assert df['filename'].is_unique
    df.to_csv(out_dir / f'patch_metadata_{seq_key}.csv', index=False)

    print(f"   {len(df)} patches ({int(df['has_prev'].sum())} with prev, "
          f"{int(df['has_future'].sum())} with future)")
    for reason, n in reasons.items():
        if reason != 'prev: found':
            print(f'      {reason}: {n}')
    return len(df)


def run(cfg, overwrite=False):
    totals, failures = Counter(), []
    for gap in cfg['gaps']:
        print(f'\nGAP {gap} (fast threshold {fast_threshold(cfg, gap)} px)')
        for cell_line in cfg['cell_lines']:
            for fld in list_sequences(cfg, cell_line):
                if not (gap_dir(cfg, cell_line, fld, gap) / f'GT_{fld}_gap{gap}_training.csv').exists():
                    continue
                seq_key = f"{cell_line}_{cfg['magnification']}x_{fld}"
                out_dir = patch_root(cfg, gap) / 'unified' / seq_key
                if not overwrite and (out_dir / f'patch_metadata_{seq_key}.csv').exists():
                    print(f'{seq_key}: done, skipping')
                    continue
                try:
                    totals[gap] += process_sequence(cfg, cell_line, fld, gap, out_dir)
                except Exception as e:
                    print(f'{seq_key} gap {gap}: failed, {e}')
                    failures.append((seq_key, gap, str(e)))

    print('\n' + '  '.join(f'gap {g}: {n} patches' for g, n in totals.items()))
    for seq_key, gap, err in failures:
        print(f'   failed {seq_key} gap {gap}: {err}')
