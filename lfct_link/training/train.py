import json
import random
import warnings
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.optim.lr_scheduler import OneCycleLR
from tqdm import tqdm

from ..common import direction_encoding, fast_threshold, gap_dir, patch_root
from .dataset import create_loaders, discover_sequences, fold_plan
from .losses import AngleLoss, ClassLoss
from .metrics import (DIRECTION_NAMES, angle_metrics, circular_error, class_metrics,
                      displacement_metrics, logits_to_angle, vector_to_angle)
from .models.cnn import CNN
from .models.cnn_lstm import CNNLSTM
from .models.cnn_transformer import CNNTransformer

warnings.filterwarnings('ignore', message='Detected call of `lr_scheduler.step\\(\\)` before `optimizer.step\\(\\)`')

ARCHITECTURES = {'cnn': ('stack', CNN), 'cnn_lstm': ('sequence', CNNLSTM),
                 'cnn_transformer': ('sequence', CNNTransformer)}

LR_SCALE = {'model3': (0.5, 3.0), 'model4': (0.7, 2.0)}

INPUTS = ['model1', 'model2', 'model3', 'model4']


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


class Trainer:
    def __init__(self, architecture, output, input_config, tcfg, device):
        self.output = output
        self.device = device
        self.use_amp = device.type == 'cuda'

        model_cls = ARCHITECTURES[architecture][1]
        self.model = model_cls(input_config, output=output, pool_size=tcfg['pool_size']).to(device)
        if output == 'class':
            self.loss_fn = ClassLoss(magnitude_weight=tcfg['magnitude_weight'],
                                     soft_weight=tcfg.get('soft_weight', 0.735),
                                     entropy_target=tcfg.get('entropy_target', 0.8)).to(device)
        else:
            self.loss_fn = AngleLoss(magnitude_weight=tcfg['magnitude_weight']).to(device)

        lr_mult, wd_mult = LR_SCALE.get(input_config, (1.0, 1.0))
        lr = tcfg['learning_rate'] * lr_mult
        encoder = [p for n, p in self.model.named_parameters() if n.startswith('encoder.')]
        rest = [p for n, p in self.model.named_parameters() if not n.startswith('encoder.')]
        groups = ([{'params': encoder, 'lr': lr * tcfg.get('backbone_lr_scale', 0.1)}] if encoder else []) \
            + [{'params': rest, 'lr': lr}]
        self.max_lr = [g['lr'] for g in groups]
        self.optimizer = torch.optim.AdamW(groups, lr=lr, weight_decay=tcfg['weight_decay'] * wd_mult, amsgrad=True)
        self.scaler = torch.amp.GradScaler('cuda', enabled=self.use_amp)

    def _step(self, batch):
        patches = batch['patch'].to(self.device, non_blocking=True)
        disp = batch['displacement'].to(self.device, non_blocking=True)
        with torch.amp.autocast('cuda', enabled=self.use_amp):
            out = self.model(patches)
            if self.output == 'class':
                losses = self.loss_fn(out, batch['direction_class'].to(self.device), target_displacement=disp)
            else:
                losses = self.loss_fn(out, batch['direction_vector'].to(self.device), target_displacement=disp)
        return out, losses

    def train_epoch(self, loader, scheduler):
        self.model.train()
        losses, skipped = [], Counter()
        for batch in tqdm(loader, desc='train', leave=False):
            _, loss = self._step(batch)
            total = loss['total']
            if not torch.isfinite(total):
                skipped['nan/inf loss'] += 1
                continue
            self.optimizer.zero_grad()
            self.scaler.scale(total).backward()
            self.scaler.unscale_(self.optimizer)
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
            self.scaler.step(self.optimizer)
            self.scaler.update()
            scheduler.step()
            losses.append(total.item())
        if sum(skipped.values()) > 0.05 * len(loader):
            raise RuntimeError(f'more than 5% of batches skipped: {dict(skipped)}')
        return float(np.mean(losses)) if losses else float('inf')

    @torch.no_grad()
    def evaluate(self, loader):
        self.model.eval()
        losses, rows = [], []
        for batch in tqdm(loader, desc='eval', leave=False):
            out, loss = self._step(batch)
            if torch.isfinite(loss['total']):
                losses.append(loss['total'].item())

            if self.output == 'class':
                pred_class = out['direction'].argmax(dim=1).cpu().numpy()
                pred_angle = logits_to_angle(out['direction']).cpu().numpy()
            else:
                pred_class = np.full(len(batch['frame']), -1)
                pred_angle = vector_to_angle(out['direction'].float().cpu()).numpy()
            true_angle = vector_to_angle(batch['direction_vector']).numpy()
            pred_disp = out['displacement'].float().cpu().numpy()

            for i in range(len(pred_angle)):
                rows.append({'cell_id': int(batch['cell_id'][i]), 'frame': int(batch['frame'][i]),
                             'sequence': batch['sequence'][i],
                             'true_class': int(batch['direction_class'][i]), 'pred_class': int(pred_class[i]),
                             'true_angle': float(true_angle[i]), 'pred_angle': float(pred_angle[i]),
                             'true_disp': float(batch['displacement'][i]), 'pred_disp': float(pred_disp[i])})

        df = pd.DataFrame(rows)
        errors = circular_error(df['pred_angle'], df['true_angle'])
        if self.output == 'class':
            metrics = class_metrics(df['pred_class'], df['true_class'], errors)
        else:
            metrics = angle_metrics(errors)
        metrics.update(displacement_metrics(df['pred_disp'], df['true_disp']))
        metrics['loss'] = float(np.mean(losses)) if losses else 0.0
        return metrics, df

    def is_better(self, metrics, best):
        if best is None:
            return True
        if self.output == 'class':
            return metrics['exact'] > best['exact']
        return metrics['mean_error'] < best['mean_error']

    def fit(self, train_loader, val_loader, epochs, save_dir):
        scheduler = OneCycleLR(self.optimizer, max_lr=self.max_lr, total_steps=len(train_loader) * epochs,
                               pct_start=0.2, anneal_strategy='cos')
        history, best, best_epoch = [], None, 0
        for epoch in range(1, epochs + 1):
            train_loss = self.train_epoch(train_loader, scheduler)
            val, _ = self.evaluate(val_loader)
            history.append({'epoch': epoch, 'train_loss': train_loss, **{f'val_{k}': v for k, v in val.items()}})
            print(f"   epoch {epoch:2d}  train loss {train_loss:.4f}  val exact {val['exact']:.1f}%  "
                  f"val mean error {val['mean_error']:.1f} deg  val disp MAE {val['disp_mae']:.1f} px")

            if self.is_better(val, best):
                best, best_epoch = val, epoch
                torch.save({'epoch': epoch, 'model_state_dict': self.model.state_dict(), 'val_metrics': val},
                           save_dir / 'best_model.pth')

        with open(save_dir / 'history.json', 'w') as f:
            json.dump(history, f, indent=2)
        return best, best_epoch


def prediction_csv(cfg, gap, test_sequences, preds, output, path):
    gt = []
    for seq in test_sequences:
        cell_line, _, fld = seq.split('_', 2)
        gt_path = gap_dir(cfg, cell_line, fld, gap) / f'GT_{fld}_gap{gap}_training.csv'
        if gt_path.exists():
            df = pd.read_csv(gt_path)
            df['sequence'] = seq
            gt.append(df)
    gt = pd.concat(gt, ignore_index=True)
    if 'READY_FOR_CNN' in gt:
        gt = gt[gt['READY_FOR_CNN'].astype(bool)]

    enc = [direction_encoding(dx, dy) for dx, dy in zip(gt['DELTA_X'], gt['DELTA_Y'])]
    gt['gt_class'] = [c for c, _ in enc]
    gt['gt_angle'] = [a for _, a in enc]

    gt['Cell_ID'], gt['FRAME'] = gt['Cell_ID'].astype(int), gt['FRAME'].astype(int)
    p = preds.rename(columns={'cell_id': 'Cell_ID', 'frame': 'FRAME'})
    gt = gt.merge(p[['Cell_ID', 'FRAME', 'sequence', 'pred_class', 'pred_angle', 'pred_disp']],
                  on=['Cell_ID', 'FRAME', 'sequence'], how='left').reset_index(drop=True)
    fast = gt['IS_FAST_MOVEMENT'].astype(bool) if 'IS_FAST_MOVEMENT' in gt else True
    found = (gt['pred_angle'].notna() & fast).values
    pred_class = np.where(found, gt['pred_class'].fillna(-1), -1).astype(int)
    pred_angle = np.where(found, gt['pred_angle'].fillna(-1.0), -1.0)
    pred_disp = np.where(found, gt['pred_disp'].fillna(-1.0), -1.0)

    err = np.where(found, circular_error(pred_angle, gt['gt_angle']), -1.0)
    disp_err = np.where(found, np.abs(pred_disp - gt['DISPLACEMENT']), -1.0)
    s = f't_plus_{gap}'
    common = {
        'position_x_t': gt['POSITION_X'], 'position_y_t': gt['POSITION_Y'],
        f'position_x_{s}': gt['FUTURE_X'], f'position_y_{s}': gt['FUTURE_Y'],
        'cell_id': gt['Cell_ID'], 'track_id': gt['Track_ID'], 'sequence': gt['sequence'], 'has_prediction': found,
    }

    if output == 'class':
        d = np.abs(pred_class - gt['gt_class'].values)
        d = np.minimum(d, 16 - d)
        status = np.where(~found, 'NO_PREDICTION', np.where(d == 0, 'EXACT_MATCH', np.where(d <= 1, 'ACCEPTABLE', 'WRONG')))
        name = lambda c: DIRECTION_NAMES[c] if 0 <= c <= 15 else 'NO_PREDICTION'
        out = pd.DataFrame({
            'frame_t': gt['FRAME'], f'frame_{s}': gt['FUTURE_FRAME'],
            'predicted_direction_numeric': pred_class,
            'predicted_direction_name': [name(c) for c in pred_class],
            'predicted_angle_deg': pred_angle, 'predicted_displacement_px': pred_disp,
            'ground_truth_direction_numeric': gt['gt_class'],
            'ground_truth_direction_name': [name(c) for c in gt['gt_class']],
            'ground_truth_angle_deg': gt['gt_angle'],
            'angular_error_circular_deg': err, 'displacement_error_px': disp_err,
            'prediction_status': status, 'is_exact_match': status == 'EXACT_MATCH',
            'is_acceptable': np.isin(status, ['EXACT_MATCH', 'ACCEPTABLE']),
            'displacement': gt['DISPLACEMENT'], **common})
    else:
        cat = np.select([~found, err <= 15, err <= 22.5, err <= 45, np.abs(err - 180) <= 15],
                        ['NO_PREDICTION', 'EXACT', 'ACCEPTABLE', 'GEOMETRIC', 'BIOLOGICAL'], 'NOT_ACCEPTABLE')
        out = pd.DataFrame({
            'frame_t': gt['FRAME'], f'frame_{s}': gt['FUTURE_FRAME'],
            'predicted_angle_deg': pred_angle, 'ground_truth_angle_deg': gt['gt_angle'],
            'angular_error_deg': err, 'category': cat,
            'is_exact': cat == 'EXACT', 'is_acceptable': np.isin(cat, ['EXACT', 'ACCEPTABLE']),
            'is_geometric': np.isin(cat, ['EXACT', 'ACCEPTABLE', 'GEOMETRIC']),
            'is_biological': np.isin(cat, ['EXACT', 'BIOLOGICAL']),
            'displacement': gt['DISPLACEMENT'], 'predicted_displacement': pred_disp,
            'displacement_error_px': disp_err, **common})

    out.sort_values(['sequence', 'track_id', 'frame_t']).to_csv(path, index=False)


def settings(cfg, architecture, output):
    tcfg = {k: v for k, v in cfg['training'].items() if k != 'architecture_settings'}
    tcfg.update(cfg['training'].get('architecture_settings', {}).get(architecture, {}))
    if isinstance(tcfg['pool_size'], dict):
        tcfg['pool_size'] = tcfg['pool_size'][output]
    return tcfg


def train_one(cfg, gap, architecture, output, input_config, plan, save_dir):
    tcfg = settings(cfg, architecture, output)
    set_seed(tcfg['seed'])
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    layout = ARCHITECTURES[architecture][0]

    train_loader, val_loader, test_loader = create_loaders(
        patch_root(cfg, gap), input_config, plan, tcfg, gap, fast_threshold(cfg, gap), layout, seed=tcfg['seed'])
    trainer = Trainer(architecture, output, input_config, tcfg, device)
    best_val, best_epoch = trainer.fit(train_loader, val_loader, tcfg['epochs'], save_dir)

    best = torch.load(save_dir / 'best_model.pth', map_location=device, weights_only=True)
    trainer.model.load_state_dict(best['model_state_dict'])
    test, preds = trainer.evaluate(test_loader)
    name = 'predictions_comprehensive' if output == 'class' else 'predictions_angle_regression'
    prediction_csv(cfg, gap, plan['test'], preds, output, save_dir / f'{input_config}_{name}.csv')

    results = {'architecture': architecture, 'output': output, 'input': input_config, 'gap': gap,
               'fold': plan['name'], 'best_epoch': best_epoch,
               'val': best_val, 'test': test}
    with open(save_dir / 'results.json', 'w') as f:
        json.dump(results, f, indent=2)
    print(f"   test exact {test['exact']:.1f}%  within 22.5 {test['within22']:.1f}%  "
          f"mean error {test['mean_error']:.1f} deg  disp MAE {test['disp_mae']:.1f} px")
    return results


def summarize(results, path):
    summary = {}
    for inp in sorted({r['input'] for r in results}):
        tests = [r['test'] for r in results if r['input'] == inp]
        summary[inp] = {k: {'mean': float(np.mean([t[k] for t in tests])), 'std': float(np.std([t[k] for t in tests]))}
                        for k in tests[0]}
    with open(path, 'w') as f:
        json.dump({'folds': len({r['fold'] for r in results}), 'summary': summary}, f, indent=2)
    for inp, s in summary.items():
        print(f"   {inp}: exact {s['exact']['mean']:.1f} +/- {s['exact']['std']:.1f}%  "
              f"mean error {s['mean_error']['mean']:.1f} deg")


def run(cfg, overwrite=False):
    tcfg = cfg['training']
    results_root = Path(tcfg['results_dir'])
    for gap in tcfg.get('gaps', cfg['gaps']):
        sequences = discover_sequences(patch_root(cfg, gap), cfg['cell_lines'], cfg['magnification'])
        for architecture in tcfg['architectures']:
            for output in tcfg['outputs']:
                for cell_line in tcfg.get('cell_lines', cfg['cell_lines']):
                    seqs = sequences.get(cell_line, [])
                    if len(seqs) < 4:
                        print(f'gap {gap} {cell_line}: {len(seqs)} sequences, need at least 4, skipping')
                        continue
                    cell_dir = results_root / cfg['gap_folder'][gap] / output / architecture / cell_line
                    results = []
                    for plan in fold_plan(seqs)[:tcfg.get('max_folds', 3)]:
                        for inp in tcfg.get('inputs', INPUTS):
                            save_dir = cell_dir / plan['name'] / inp
                            print(f"\ngap {gap} | {architecture} {output} | {cell_line} {plan['name']} | {inp}")
                            if (save_dir / 'results.json').exists() and not overwrite:
                                print('   done, skipping')
                                results.append(json.loads((save_dir / 'results.json').read_text()))
                                continue
                            save_dir.mkdir(parents=True, exist_ok=True)
                            results.append(train_one(cfg, gap, architecture, output, inp, plan, save_dir))
                    summarize(results, cell_dir / 'kfold_summary.json')
