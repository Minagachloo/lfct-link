import logging
import xml.etree.ElementTree as ET
from collections import defaultdict, deque
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional

import matplotlib
matplotlib.use('Agg')
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import pandas as pd

from ..common import find_xml, full_gt_path, gap_dir, gap_frames, list_sequences

logger = logging.getLogger(__name__)

COLORS = {'normal': '#4A90E2', 'division_parent': '#8B4513', 'daughter_cell': '#FFD700'}


@dataclass
class TreeNode:
    cell_id: int
    frame: int
    x: float
    y: float
    z: float
    parent: Optional['TreeNode'] = None
    children: List['TreeNode'] = None
    depth: int = 0
    y_position: float = 0.0

    def __post_init__(self):
        if self.children is None:
            self.children = []


class LineageTree:
    def __init__(self, root_id):
        self.root_id = root_id
        self.nodes: Dict[int, TreeNode] = {}
        self.root: Optional[TreeNode] = None

    def add_node(self, node):
        self.nodes[node.cell_id] = node
        if node.parent is None:
            self.root = node

    def calculate_positions(self, y_spacing=1.0):
        if self.root:
            self._assign_depths(self.root, 0)
            self._assign_y_positions(self.root, 0, y_spacing)

    def _assign_depths(self, node, depth):
        node.depth = depth
        for child in node.children:
            self._assign_depths(child, depth + 1)

    def _assign_y_positions(self, node, current_y, y_spacing):
        if not node.children:
            node.y_position = current_y
            return current_y + y_spacing
        for child in node.children:
            current_y = self._assign_y_positions(child, current_y, y_spacing)
        ys = [c.y_position for c in node.children]
        node.y_position = (min(ys) + max(ys)) / 2
        return current_y


class Lineage:
    def __init__(self, xml_path):
        self.xml_path = Path(xml_path)
        self.fld = self.xml_path.stem
        self.spots: Dict[int, dict] = {}
        self.parent_child: Dict[int, List[int]] = defaultdict(list)
        self.child_parent: Dict[int, int] = {}
        self.trees: List[LineageTree] = []
        self.spatial_units = self.time_units = 'unknown'

        self._parse_xml()
        self._build_trees()
        self.integrity = self._check_integrity()

    def _parse_xml(self):
        model = ET.parse(self.xml_path).getroot().find('Model')
        if model is None:
            raise RuntimeError(f'no Model element in {self.xml_path}')
        self.spatial_units = model.get('spatialunits', 'unspecified')
        self.time_units = model.get('timeunits', 'unspecified')

        all_spots = model.find('AllSpots')
        if all_spots is None:
            raise RuntimeError(f'no AllSpots in {self.xml_path}')

        for spots_in_frame in all_spots.findall('SpotsInFrame'):
            sif_frame = spots_in_frame.get('frame')
            for spot in spots_in_frame.findall('Spot'):
                try:
                    spot_id = int(spot.get('ID'))
                    if spot.get('FRAME') is not None:
                        frame = int(float(spot.get('FRAME')))
                    elif sif_frame is not None:
                        frame = int(float(sif_frame))
                    else:
                        frame = int(float(spot.get('POSITION_T', 0)))
                    self.spots[spot_id] = {'frame': frame,
                                           'x': float(spot.get('POSITION_X', 0)),
                                           'y': float(spot.get('POSITION_Y', 0)),
                                           'z': float(spot.get('POSITION_Z', 0))}
                except (ValueError, TypeError) as e:
                    logger.warning(f'skipping spot: {e}')

        all_tracks = model.find('AllTracks')
        for track in (all_tracks.findall('Track') if all_tracks is not None else []):
            for edge in track.findall('Edge'):
                try:
                    source = int(edge.get('SPOT_SOURCE_ID', edge.get('source')))
                    target = int(edge.get('SPOT_TARGET_ID', edge.get('target')))
                except (ValueError, TypeError):
                    continue
                if source not in self.spots or target not in self.spots:
                    continue
                fs, ft = self.spots[source]['frame'], self.spots[target]['frame']
                if fs > ft:
                    source, target = target, source
                elif fs == ft:
                    logger.warning(f'edge inside one frame ({source}, {target}) skipped')
                    continue
                if target in self.child_parent:
                    logger.warning(f'spot {target} has two parents, kept {self.child_parent[target]}')
                    continue
                self.parent_child[source].append(target)
                self.child_parent[target] = source

        for pid in self.parent_child:
            self.parent_child[pid].sort()

    def _build_trees(self):
        for root_id in sorted(c for c in self.spots if c not in self.child_parent):
            self.trees.append(self._build_tree(root_id))
        self.trees.sort(key=lambda t: (self.spots[t.root_id]['frame'], t.root_id))

    def _build_tree(self, root_id):
        tree = LineageTree(root_id)
        s = self.spots[root_id]
        root = TreeNode(root_id, s['frame'], s['x'], s['y'], s['z'])
        tree.add_node(root)
        queue, visited = deque([root]), {root_id}
        while queue:
            current = queue.popleft()
            for child_id in self.parent_child.get(current.cell_id, []):
                if child_id in visited:
                    logger.warning(f'cycle at spot {child_id} skipped')
                    continue
                visited.add(child_id)
                cs = self.spots[child_id]
                node = TreeNode(child_id, cs['frame'], cs['x'], cs['y'], cs['z'], parent=current)
                current.children.append(node)
                tree.add_node(node)
                queue.append(node)
        return tree

    def _check_integrity(self):
        n_spots = len(self.spots)
        covered = set().union(*(t.nodes.keys() for t in self.trees)) if self.trees else set()
        bad_time = sum(1 for c, p in self.child_parent.items()
                       if self.spots[p]['frame'] >= self.spots[c]['frame'])
        per_key = defaultdict(int)
        for track_id, t in enumerate(self.trees):
            for node in t.nodes.values():
                per_key[(track_id, node.frame)] += 1
        ambiguous_rows = sum(v for v in per_key.values() if v > 1)
        max_children = max((len(k) for k in self.parent_child.values()), default=0)

        if n_spots - len(covered):
            logger.error(f'{n_spots - len(covered)} spots are in no tree')
        if bad_time:
            logger.error(f'{bad_time} edges run backwards in time')
        if max_children > 2:
            logger.warning(f'a cell has {max_children} children')

        return {'spots': n_spots, 'trees': len(self.trees),
                'division_events': sum(1 for k in self.parent_child.values() if len(k) > 1),
                'ambiguous_rows': ambiguous_rows,
                'ambiguous_pct': ambiguous_rows / n_spots * 100 if n_spots else 0.0,
                'orphaned_spots': n_spots - len(covered),
                'edges_backwards_in_time': bad_time,
                'spatial_units': self.spatial_units, 'time_units': self.time_units}

    def export_gt_csv(self, path):
        rows = []
        for track_id, tree in enumerate(self.trees):
            for cell_id, node in tree.nodes.items():
                kids = sorted(c.cell_id for c in node.children)
                rows.append({'FRAME': node.frame, 'Cell_ID': cell_id, 'Track_ID': track_id,
                             'PARENT_ID': node.parent.cell_id if node.parent else -1,
                             'CHILD_IDS': ';'.join(map(str, kids)), 'N_CHILDREN': len(kids),
                             'IS_DIVISION': len(kids) > 1,
                             'POSITION_X': node.x, 'POSITION_Y': node.y})
        df = pd.DataFrame(rows).sort_values(['FRAME', 'Cell_ID']).reset_index(drop=True)
        assert df['Cell_ID'].is_unique and len(df) == len(self.spots)
        path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(path, index=False)

    def complete_lineage_table(self):
        rows = []
        for tree_idx, tree in enumerate(self.trees):
            tree.calculate_positions()
            for cell_id, node in tree.nodes.items():
                is_daughter = node.parent is not None and len(node.parent.children) > 1
                node_type = ('division_parent' if len(node.children) > 1
                             else 'daughter_cell' if is_daughter else 'normal')
                rows.append({'lineage_id': tree_idx, 'cell_id': cell_id, 'frame': node.frame,
                             'x': node.x, 'y': node.y, 'z': node.z,
                             'parent_id': node.parent.cell_id if node.parent else None,
                             'children_ids': ','.join(str(c.cell_id) for c in node.children),
                             'node_type': node_type, 'y_position': node.y_position,
                             'depth': node.depth})
        return pd.DataFrame(rows)

    def gap_lineage_table(self, gap):
        frames = gap_frames([s['frame'] for s in self.spots.values()], gap)
        frame_set = set(frames)
        rows = []
        for tree_idx, tree in enumerate(self.trees):
            nodes = {cid: n for cid, n in tree.nodes.items() if n.frame in frame_set}
            if not nodes:
                continue

            gap_parent = {}
            for cid, node in nodes.items():
                p = node.parent
                while p and p.frame not in frame_set:
                    p = p.parent
                gap_parent[cid] = p.cell_id if p else None

            gap_children = defaultdict(list)
            for cid, gp in gap_parent.items():
                if gp is not None:
                    gap_children[gp].append(cid)
            for k in gap_children:
                gap_children[k].sort()

            for cid, node in nodes.items():
                gp, kids = gap_parent[cid], gap_children.get(cid, [])
                is_daughter = gp is not None and len(gap_children.get(gp, [])) > 1
                node_type = ('division_parent' if len(kids) > 1
                             else 'daughter_cell' if is_daughter else 'normal')
                rows.append({'lineage_id': tree_idx, 'cell_id': cid, 'frame': node.frame,
                             'gap_index': frames.index(node.frame),
                             'x': node.x, 'y': node.y, 'z': node.z,
                             'gap_parent_id': gp, 'gap_children_ids': ','.join(map(str, kids)),
                             'node_type': node_type, 'y_position': node.y_position})
        return pd.DataFrame(rows)


def _layout(df, buffer=2.0, min_height=2.5):
    positions, offset = {}, 0.0
    for lid in sorted(df['lineage_id'].unique()):
        yp = df.loc[df['lineage_id'] == lid, 'y_position'].values
        height = max(yp.max() - yp.min(), min_height)
        positions[lid] = (offset, yp.min())
        offset -= height + buffer
    return positions, offset


def plot_lineage(df, out_png, x_col, parent_col, children_col, x_spacing, title, frame_labels):
    buffer = 2.0
    layout, offset = _layout(df, buffer)
    n_x = df[x_col].max() - df[x_col].min() + 1
    width = max(15, min(30, n_x * 0.15)) if x_col == 'frame' else max(12, min(24, n_x * 1.5))
    fig, ax = plt.subplots(figsize=(width, max(8, min(25, (abs(offset) + buffer) * 0.8))))
    x0 = df[x_col].min()

    for lid, sub in df.groupby('lineage_id'):
        base_y, min_y = layout[lid]
        pos = {r.cell_id: ((getattr(r, x_col) - x0) * x_spacing, base_y - (r.y_position - min_y))
               for r in sub.itertuples()}
        n_kids = {r.cell_id: len(str(getattr(r, children_col)).split(','))
                  if pd.notna(getattr(r, children_col)) and str(getattr(r, children_col)) else 0
                  for r in sub.itertuples()}
        for r in sub.itertuples():
            pid = getattr(r, parent_col)
            if pd.notna(pid) and pid in pos:
                color = '#D32F2F' if n_kids.get(pid, 0) > 1 else '#666666'
                ax.plot(*zip(pos[pid], pos[r.cell_id]), color=color, linewidth=0.4, zorder=1)
        for r in sub.itertuples():
            ax.add_patch(patches.Circle(pos[r.cell_id], 0.28, facecolor=COLORS.get(r.node_type),
                                        edgecolor='white', linewidth=0.8, zorder=2))

    axis_y = offset - buffer
    ax.plot([0, (n_x - 1) * x_spacing], [axis_y, axis_y], color='#333333', linewidth=1)
    ax.text(-0.5, axis_y + 0.1, 'Frame', fontsize=10, fontweight='bold', ha='right', va='center')
    for i, label in frame_labels:
        ax.plot([i * x_spacing] * 2, [axis_y - 0.1, axis_y + 0.1], color='#333333', linewidth=1.2)
        ax.text(i * x_spacing, axis_y - 0.25, str(label), fontsize=8, ha='center', va='top')

    n_div = int((df['node_type'] == 'division_parent').sum())
    ax.set_title(f"{title}\n{df['lineage_id'].nunique()} lineages, {n_div} divisions",
                 fontsize=14, fontweight='bold')
    ax.set_xlim(-1, n_x * x_spacing + 1)
    ax.set_ylim(axis_y - 2, 2)
    ax.axis('off')
    ax.legend(handles=[patches.Patch(facecolor=COLORS['normal'], label='Normal cell'),
                       patches.Patch(facecolor=COLORS['division_parent'], label='Dividing parent'),
                       patches.Patch(facecolor=COLORS['daughter_cell'], label='Daughter cell')],
              loc='upper right', frameon=False, fontsize=9)
    plt.savefig(out_png, dpi=300, bbox_inches='tight', facecolor='white')
    plt.close()


def process_sequence(cfg, cell_line, fld, gaps):
    lin = Lineage(find_xml(cfg, cell_line, fld))
    lin.export_gt_csv(full_gt_path(cfg, cell_line, fld))

    complete = lin.complete_lineage_table()
    for gap in gaps:
        out_dir = gap_dir(cfg, cell_line, fld, gap) / 'ete_result'
        out_dir.mkdir(parents=True, exist_ok=True)
        gap_table = lin.gap_lineage_table(gap)
        complete.to_csv(out_dir / 'complete_lineage_tree.csv', index=False)
        gap_table.to_csv(out_dir / f'gap_{gap}_lineage_tree.csv', index=False)

        if cfg['lineage']['plots']:
            f0, f1 = int(complete['frame'].min()), int(complete['frame'].max())
            plot_lineage(complete, out_dir / 'complete_lineage_tree.png', 'frame', 'parent_id',
                         'children_ids', 0.3, 'Complete lineage tree',
                         [(f - f0, f) for f in range(f0, f1 + 1) if f % 10 == 0])
            kept = sorted(gap_table.groupby('gap_index')['frame'].first().items())
            plot_lineage(gap_table, out_dir / f'gap_{gap}_lineage_tree.png', 'gap_index',
                         'gap_parent_id', 'gap_children_ids', 1.2, f'GAP {gap} lineage tree', kept)

    i = lin.integrity
    print(f"{cell_line}/{fld}: {i['spots']} cells, {i['trees']} lineages, "
          f"{i['division_events']} divisions")
    return {'cell_line': cell_line, 'fld': fld, **i}


def run(cfg, overwrite=False):
    rows, failures = [], []
    for cell_line in cfg['cell_lines']:
        for fld in list_sequences(cfg, cell_line):
            if find_xml(cfg, cell_line, fld) is None:
                continue
            gaps = [g for g in cfg['gaps'] if overwrite or not
                    (gap_dir(cfg, cell_line, fld, g) / 'ete_result' / f'gap_{g}_lineage_tree.csv').exists()]
            if not gaps and full_gt_path(cfg, cell_line, fld).exists():
                print(f'{cell_line}/{fld}: done, skipping')
                continue
            try:
                rows.append(process_sequence(cfg, cell_line, fld, gaps))
            except Exception as e:
                print(f'{cell_line}/{fld}: failed, {e}')
                failures.append((cell_line, fld, str(e)))

    if rows:
        df = pd.DataFrame(rows)
        print(f"\n{int(df['division_events'].sum())} divisions, "
              f"{int(df['ambiguous_rows'].sum())} of {int(df['spots'].sum())} cells share "
              f"a (Track_ID, FRAME) with another cell")
        units = set(df['spatial_units']) - {'pixel', 'pixels'}
        if units:
            print(f'warning: spatial units are {sorted(units)}, cell_diameter is in pixels')
    for cl, fld, err in failures:
        print(f'   failed {cl}/{fld}: {err}')
