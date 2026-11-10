import re
from pathlib import Path

import numpy as np
import yaml

DIRECTION_NAMES = ['E', 'ENE', 'NE', 'NNE', 'N', 'NNW', 'NW', 'WNW',
                   'W', 'WSW', 'SW', 'SSW', 'S', 'SSE', 'SE', 'ESE']


def load_config(path):
    with open(path) as f:
        cfg = yaml.safe_load(f)
    cfg['data_root'] = Path(cfg['data_root'])
    cfg['gap_folder'] = {int(k): v for k, v in cfg['gap_folder'].items()}
    cfg['fast_threshold_mult'] = {int(k): float(v) for k, v in cfg['fast_threshold_mult'].items()}
    return cfg


def gt_root(cfg):
    return cfg['data_root'] / 'Ground_Truth'


def fld_dir(cfg, cell_line, fld):
    return gt_root(cfg) / cell_line / fld


def full_gt_path(cfg, cell_line, fld):
    return fld_dir(cfg, cell_line, fld) / 'ete_result' / f'GT_{fld}.csv'


def gap_dir(cfg, cell_line, fld, gap):
    return fld_dir(cfg, cell_line, fld) / cfg['gap_folder'][gap]


def image_dir(cfg, cell_line, fld):
    return cfg['data_root'] / 'Seque' / cell_line / cfg['magnification'] / fld


def patch_root(cfg, gap):
    return cfg['data_root'] / cfg['gap_folder'][gap] / 'patches_512_unified'


def fld_number(name):
    m = re.search(r'FLD_(\d+)', name)
    return int(m.group(1)) if m else -1


def find_xml(cfg, cell_line, fld):
    cell_dir = gt_root(cfg) / cell_line
    for p in (cell_dir / f'{fld}.xml', cell_dir / fld / f'{fld}.xml'):
        if p.exists():
            return p
    xmls = sorted((cell_dir / fld).glob('*.xml')) if (cell_dir / fld).exists() else []
    return xmls[0] if xmls else None


def list_sequences(cfg, cell_line):
    cell_dir = gt_root(cfg) / cell_line
    if not cell_dir.exists():
        return []
    names = set()
    for p in cell_dir.iterdir():
        if p.is_dir() and re.match(r'FLD_\d+$', p.name):
            names.add(p.name)
        elif p.is_file() and re.match(r'FLD_\d+\.xml$', p.name):
            names.add(p.stem)
    return sorted(names, key=fld_number)


def gap_frames(frames, gap):
    frames = sorted(set(frames))
    if not frames:
        return []
    frame_set = set(frames)
    out, f = [], frames[0]
    while f <= frames[-1]:
        if f in frame_set:
            out.append(f)
        f += gap
    return out


def fast_threshold(cfg, gap):
    return cfg['fast_threshold_mult'][gap] * cfg['cell_diameter']


def direction_encoding(dx, dy):
    if dx == 0 and dy == 0:
        return -1, np.nan
    dy_up = -dy
    angle = np.degrees(np.arctan2(dy_up, dx))
    if angle < 0:
        angle += 360
    return int((angle + 11.25) / 22.5) % 16, angle


def direction_targets(dx, dy):
    cls, angle = direction_encoding(dx, dy)
    if cls < 0:
        return -1, np.nan, np.nan, np.nan, np.nan, 0.0
    mag = float(np.hypot(dx, dy))
    return cls, float(angle), float(np.radians(angle)), dx / mag, -dy / mag, mag
