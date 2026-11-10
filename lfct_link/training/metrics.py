import numpy as np
import torch
import torch.nn.functional as F

DIRECTION_NAMES = ['E', 'ENE', 'NE', 'NNE', 'N', 'NNW', 'NW', 'WNW',
                   'W', 'WSW', 'SW', 'SSW', 'S', 'SSE', 'SE', 'ESE']


def logits_to_angle(logits):
    probs = F.softmax(logits.float(), dim=-1)
    angles = torch.arange(probs.shape[-1], device=logits.device) * (2 * np.pi / probs.shape[-1])
    x = (probs * torch.cos(angles)).sum(dim=-1)
    y = (probs * torch.sin(angles)).sum(dim=-1)
    return (torch.rad2deg(torch.atan2(y, x)) + 360) % 360


def vector_to_angle(vec):
    vec = torch.as_tensor(vec, dtype=torch.float32)
    return (torch.rad2deg(torch.atan2(vec[..., 1], vec[..., 0])) + 360) % 360


def circular_error(pred_deg, true_deg):
    d = np.abs(np.asarray(pred_deg, dtype=float) - np.asarray(true_deg, dtype=float))
    return np.minimum(d, 360.0 - d)


def class_metrics(pred_class, true_class, angle_errors, num_classes=16):
    pred, true = np.asarray(pred_class), np.asarray(true_class)
    if len(pred) == 0:
        return {'exact': 0.0, 'within22': 0.0, 'within45': 0.0, 'same_axis': 0.0,
                'mean_error': -1.0, 'median_error': -1.0}
    d = np.abs(pred - true)
    d = np.minimum(d, num_classes - d)
    errors = np.asarray(angle_errors, dtype=float)
    return {'exact': float(100.0 * np.mean(d == 0)),
            'within22': float(100.0 * np.mean(d <= 1)),
            'within45': float(100.0 * np.mean(d <= 2)),
            'same_axis': float(100.0 * np.mean((d == 0) | (d == num_classes // 2))),
            'mean_error': float(errors.mean()) if len(errors) else -1.0,
            'median_error': float(np.median(errors)) if len(errors) else -1.0}


def angle_metrics(angle_errors):
    e = np.asarray(angle_errors, dtype=float)
    if len(e) == 0:
        return {'mean_error': -1.0, 'median_error': -1.0, 'exact': 0.0, 'within22': 0.0,
                'within45': 0.0, 'same_axis': 0.0}
    return {'mean_error': float(e.mean()), 'median_error': float(np.median(e)),
            'exact': float(100.0 * np.mean(e <= 15.0)),
            'within22': float(100.0 * np.mean(e <= 22.5)),
            'within45': float(100.0 * np.mean(e <= 45.0)),
            'same_axis': float(100.0 * np.mean((e <= 15.0) | (np.abs(e - 180.0) <= 15.0)))}


def displacement_metrics(pred_px, true_px):
    ae = np.abs(np.asarray(pred_px, dtype=float) - np.asarray(true_px, dtype=float))
    if len(ae) == 0:
        return {'disp_mae': -1.0, 'disp_median_ae': -1.0}
    return {'disp_mae': float(ae.mean()), 'disp_median_ae': float(np.median(ae))}
