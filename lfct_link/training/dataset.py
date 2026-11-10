import math
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

from ..common import direction_encoding

MODEL_ID = {'model1': 1, 'model2': 2, 'model3': 3, 'model4': 4}

FRAME_ROLES = {1: ['curr'], 2: ['prev', 'curr'], 3: ['curr', 'future'], 4: ['prev', 'curr', 'future']}

IMAGE_CHANNELS = {1: [0], 2: [0, 2], 3: [0, 2], 4: [0, 2, 4]}
MARKER_CHANNELS = {1: [(1, 'curr')], 2: [(1, 'prev'), (3, 'curr')],
                   3: [(1, 'curr')], 4: [(1, 'prev'), (3, 'curr')]}


def gaussian_marker(size, cx, cy, radius):
    y, x = np.ogrid[:size, :size]
    cx, cy = np.clip(cx, 0, size - 1), np.clip(cy, 0, size - 1)
    return np.exp(-((x - cx) ** 2 + (y - cy) ** 2) / (2 * radius ** 2)).astype(np.float32)


def build_input(images, s, model_id, mode):
    size, radius, half = s['patch_size'], s['marker_radius'], s['patch_size'] // 2
    markers = {'curr': gaussian_marker(size, half, half, radius),
               'future': np.zeros((size, size), dtype=np.float32)}
    if model_id in (2, 4):
        markers['prev'] = gaussian_marker(size, half + s['previous_x'] - s['position_x'],
                                          half + s['previous_y'] - s['position_y'], radius)

    if mode == 'sequence':
        return np.stack([np.stack([images[r], markers[r]], axis=-1) for r in FRAME_ROLES[model_id]])

    channels = []
    for r in FRAME_ROLES[model_id]:
        channels.append(images[r])
        if r != 'future':
            channels.append(markers[r])
    return np.stack(channels, axis=-1)


def rotate_images(img, theta_deg, padding='reflection'):
    if abs(theta_deg) < 1e-9:
        return img
    c, s = math.cos(math.radians(theta_deg)), math.sin(math.radians(theta_deg))
    r_inv = torch.tensor([[c, -s, 0.0], [s, c, 0.0]], dtype=img.dtype, device=img.device)
    grid = F.affine_grid(r_inv.unsqueeze(0).expand(img.shape[0], 2, 3), list(img.shape), align_corners=True)
    return F.grid_sample(img, grid, mode='bilinear', padding_mode=padding, align_corners=True)


def rotate_delta(dx, dy, theta_deg):
    c, s = math.cos(math.radians(theta_deg)), math.sin(math.radians(theta_deg))
    return dx * c + dy * s, -dx * s + dy * c


def center_crop(t, size):
    h, w = t.shape[-2:]
    if size >= min(h, w):
        return t
    top, left = (h - size) // 2, (w - size) // 2
    return t[..., top:top + size, left:left + size]


def as_bool(v):
    if isinstance(v, str):
        return v.strip().lower() in ('true', '1', '1.0')
    try:
        if pd.isna(v):
            return False
    except (TypeError, ValueError):
        pass
    return bool(v)


def targets_from_delta(dx, dy):
    cls, angle = direction_encoding(dx, dy)
    d = math.hypot(dx, dy)
    return cls, angle, dx / d, -dy / d


def discover_sequences(patch_dir, cell_lines, magnification):
    pattern = re.compile(r'^(?P<cell>[A-Za-z0-9-]+)_(?P<mag>\d+)x_FLD_(?P<fld>\d+)$')
    lookup = {c.lower(): c for c in cell_lines}
    found = defaultdict(list)
    root = Path(patch_dir) / 'unified'
    for d in root.iterdir() if root.exists() else []:
        m = pattern.match(d.name)
        if (m and d.is_dir() and m['mag'] == str(magnification) and m['cell'].lower() in lookup
                and (d / f'patch_metadata_{d.name}.csv').exists()):
            found[lookup[m['cell'].lower()]].append((int(m['fld']), d.name))
    return {c: [name for _, name in sorted(v)] for c, v in found.items()}


def fold_plan(sequences):
    val = sequences[len(sequences) // 2]
    rest = [s for s in sequences if s != val]
    test_rotation, extra_train = rest[:3], rest[3:]
    plan = []
    for i, test in enumerate(test_rotation):
        train = [s for s in test_rotation if s != test] + extra_train
        plan.append({'name': f"fold_{i + 1}_test_FLD_{test.split('_FLD_')[1]}",
                     'train': train, 'val': [val], 'test': [test]})
    return plan


class CellMovementDataset(Dataset):
    def __init__(self, patch_dir, model_type, sequences, max_displacement, fast_threshold,
                 augment=False, return_mode='stack', rotation_mode='d4', rotation_padding='reflection',
                 valid_crop=None, require_cell_in_patch=False, patch_size=512, cell_diameter=35.0):
        self.patch_dir = Path(patch_dir)
        self.model_type = model_type
        self.model_id = MODEL_ID[model_type]
        self.augment = augment
        self.return_mode = return_mode
        self.rotation_mode = rotation_mode
        self.rotation_padding = rotation_padding
        self.valid_crop = valid_crop
        self.require_cell_in_patch = require_cell_in_patch
        self.patch_size = patch_size
        self.cell_diameter = cell_diameter
        self.max_displacement = float(max_displacement)
        self.fast_threshold = float(fast_threshold)

        self.samples = []
        self.direction_counts = np.zeros(16, dtype=np.int64)
        self.drop_reasons = Counter()
        self._load(sequences)
        self.sample_weights = self._sample_weights()

        print(f'   {model_type} {"train" if augment else "eval"}: {len(self.samples)} samples from '
              f'{len(sequences)} sequences, dropped {dict(self.drop_reasons)}')

    def _check(self, row):
        for col in ['future_delta_x', 'future_delta_y', 'future_displacement', 'filename']:
            if col not in row or pd.isna(row[col]):
                return f'missing {col}'
        if self.model_id in (2, 4) and not as_bool(row.get('has_prev', False)):
            return 'no previous frame'
        if self.model_id in (3, 4) and not as_bool(row.get('has_future', False)):
            return 'no future frame'
        if self.require_cell_in_patch and 'cell_in_patch_future' in row and not as_bool(row['cell_in_patch_future']):
            return 'future cell outside patch'
        d = float(row['future_displacement'])
        if d < 0 or d > self.max_displacement:
            return 'displacement above maximum'
        if d < self.fast_threshold:
            return 'slow movement'
        if direction_encoding(float(row['future_delta_x']), float(row['future_delta_y']))[0] < 0:
            return 'zero displacement'
        if self.model_id in (2, 4) and (pd.isna(row.get('previous_x', np.nan)) or pd.isna(row.get('previous_y', np.nan))):
            return 'missing previous position'
        return None

    def _load(self, sequences):
        for seq in sequences:
            seq_dir = self.patch_dir / 'unified' / seq
            meta = seq_dir / f'patch_metadata_{seq}.csv'
            if not meta.exists():
                print(f'   [skip] {seq}: no metadata')
                continue
            for _, row in pd.read_csv(meta).iterrows():
                reason = self._check(row)
                path = seq_dir / 'patches' / row['filename'] if reason is None else None
                if reason is None and not path.exists():
                    reason = 'patch file missing'
                if reason:
                    self.drop_reasons[reason] += 1
                    continue

                dx, dy = float(row['future_delta_x']), float(row['future_delta_y'])
                cls, angle, ux, uy = targets_from_delta(dx, dy)
                self.samples.append({
                    'path': path, 'dx': dx, 'dy': dy, 'class': cls, 'angle': angle, 'ux': ux, 'uy': uy,
                    'displacement': float(row['future_displacement']),
                    'sequence': seq, 'cell_line': seq.split('_')[0],
                    'cell_id': int(row.get('cell_id', row['track_id'])), 'track_id': int(row['track_id']),
                    'frame': int(row['frame']), 'roles': str(row['roles']),
                    'position_x': float(row['position_x']), 'position_y': float(row['position_y']),
                    'previous_x': float(row.get('previous_x', np.nan)),
                    'previous_y': float(row.get('previous_y', np.nan)),
                    'marker_radius': float(row.get('marker_radius', int(self.cell_diameter * 0.3))),
                    'patch_size': int(row.get('patch_size', self.patch_size)),
                })
                self.direction_counts[cls] += 1

    def _sample_weights(self):
        n = len(self.samples)
        if n == 0:
            return np.array([])
        w = np.array([np.clip(n / (16 * c), 0.5, 3.0) if c > 0 else 3.0 for c in self.direction_counts])
        w = w / w.mean()
        return np.array([w[s['class']] for s in self.samples])

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        s = self.samples[idx]
        try:
            arr = np.load(s['path'], mmap_mode='r').astype(np.float32)
            images = {r: arr[:, :, k] for k, r in enumerate(s['roles'].split(','))}
            data = build_input(images, s, self.model_id, self.return_mode)
        except Exception as e:
            raise RuntimeError(f"could not load {s['path']} (cell {s['cell_id']}, frame {s['frame']}): {e}") from e

        patch = torch.from_numpy(data)
        patch = patch.permute(0, 3, 1, 2) if self.return_mode == 'sequence' else patch.permute(2, 0, 1)

        cls, angle, ux, uy = s['class'], s['angle'], s['ux'], s['uy']
        if self.augment:
            patch, cls, angle, ux, uy = self._augment(patch, s)
        if self.valid_crop:
            patch = center_crop(patch, self.valid_crop)

        return {
            'patch': patch,
            'direction_class': torch.tensor(cls, dtype=torch.long),
            'direction_vector': torch.tensor([ux, uy], dtype=torch.float32),
            'angle_deg': torch.tensor(angle, dtype=torch.float32),
            'displacement': torch.tensor(s['displacement'], dtype=torch.float32),
            'cell_id': torch.tensor(s['cell_id'], dtype=torch.long),
            'track_id': torch.tensor(s['track_id'], dtype=torch.long),
            'frame': torch.tensor(s['frame'], dtype=torch.long),
            'sequence': s['sequence'],
        }

    def _augment(self, patch, s):
        patch = patch.clone()
        is_seq = patch.ndim == 4
        h_dim, w_dim = (2, 3) if is_seq else (1, 2)
        dx, dy = s['dx'], s['dy']
        prev = ((s['previous_x'] - s['position_x'], s['previous_y'] - s['position_y'])
                if self.model_id in (2, 4) else (0.0, 0.0))

        if self.rotation_mode == 'd4':
            if random.random() < 0.6:
                k = random.choice([1, 2, 3])
                patch = torch.rot90(patch, k, dims=[h_dim, w_dim])
                for _ in range(k):
                    dx, dy = dy, -dx
            if random.random() < 0.5:
                if random.random() < 0.5:
                    patch, dx = torch.flip(patch, dims=[w_dim]), -dx
                else:
                    patch, dy = torch.flip(patch, dims=[h_dim]), -dy
        else:
            if random.random() < 0.5:
                if random.random() < 0.5:
                    patch, dx, prev = torch.flip(patch, dims=[w_dim]), -dx, (-prev[0], prev[1])
                else:
                    patch, dy, prev = torch.flip(patch, dims=[h_dim]), -dy, (prev[0], -prev[1])
            theta = random.uniform(0.0, 360.0)
            if is_seq:
                patch[:, 0:1] = rotate_images(patch[:, 0:1], theta, self.rotation_padding)
            else:
                idx = IMAGE_CHANNELS[self.model_id]
                rotated = rotate_images(patch[idx].unsqueeze(1), theta, self.rotation_padding)
                for j, ch in enumerate(idx):
                    patch[ch] = rotated[j, 0]
            dx, dy = rotate_delta(dx, dy, theta)
            prev = rotate_delta(prev[0], prev[1], theta)
            self._redraw_markers(patch, prev, s['marker_radius'])

        patch = patch.contiguous()
        image_slices = [(slice(None), 0)] if is_seq else [ch for ch in IMAGE_CHANNELS[self.model_id]]
        if random.random() < 0.4:
            factor = random.uniform(0.8, 1.2)
            for ch in image_slices:
                patch[ch] = torch.clamp(patch[ch] * factor, 0, 1)
        if random.random() < 0.3:
            for ch in image_slices:
                patch[ch] = torch.clamp(patch[ch] + torch.randn_like(patch[ch]) * 0.02, 0, 1)

        cls, angle, ux, uy = targets_from_delta(dx, dy)
        return patch, cls, angle, ux, uy

    def _redraw_markers(self, patch, prev, radius):
        size = patch.shape[-1]
        half = size // 2
        offsets = {'curr': (0.0, 0.0), 'prev': prev}
        if patch.ndim == 4:
            for t, role in enumerate(FRAME_ROLES[self.model_id]):
                if role == 'future':
                    patch[t, 1].zero_()
                else:
                    o = offsets[role]
                    patch[t, 1] = torch.from_numpy(gaussian_marker(size, half + o[0], half + o[1], radius))
        else:
            for ch, role in MARKER_CHANNELS[self.model_id]:
                o = offsets[role]
                patch[ch] = torch.from_numpy(gaussian_marker(size, half + o[0], half + o[1], radius))


def create_loaders(patch_dir, model_type, plan, tcfg, gap, fast_threshold, return_mode, seed=None):
    common = dict(patch_dir=patch_dir, model_type=model_type, return_mode=return_mode,
                  max_displacement=tcfg['max_displacement'][gap], fast_threshold=fast_threshold,
                  valid_crop=tcfg.get('valid_crop'), require_cell_in_patch=tcfg.get('require_cell_in_patch', False))
    train = CellMovementDataset(sequences=plan['train'], augment=True, rotation_mode=tcfg.get('rotation_mode', 'd4'),
                                **common)
    val = CellMovementDataset(sequences=plan['val'], **common)
    test = CellMovementDataset(sequences=plan['test'], **common)
    for name, ds in [('train', train), ('validation', val), ('test', test)]:
        if len(ds) == 0:
            raise ValueError(f'no {name} samples for {plan["name"]}')

    generator = torch.Generator().manual_seed(seed) if seed is not None else None
    sampler = WeightedRandomSampler(torch.as_tensor(train.sample_weights, dtype=torch.double),
                                    num_samples=len(train), replacement=True, generator=generator)
    kw = dict(batch_size=tcfg['batch_size'], num_workers=tcfg['num_workers'], pin_memory=True)
    return (DataLoader(train, sampler=sampler, drop_last=True, generator=generator, **kw),
            DataLoader(val, shuffle=False, **kw),
            DataLoader(test, shuffle=False, **kw))
