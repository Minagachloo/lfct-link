import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def displacement_loss(predictions, target_displacement):
    pred = predictions['magnitude'].float()
    true = torch.log(target_displacement.float().clamp_min(1e-3))
    return F.smooth_l1_loss(pred, true)


class ClassLoss(nn.Module):

    def __init__(self, num_classes=16, temperature=1.0, ce_weight=0.6, soft_weight=0.735,
                 angular_weight=0.0, magnitude_weight=0.0, entropy_target=0.8, entropy_scale=0.25,
                 per_sample_entropy=True):
        super().__init__()
        self.num_classes = num_classes
        self.temperature = temperature
        self.ce_weight = ce_weight
        self.soft_weight = soft_weight
        self.angular_weight = angular_weight
        self.magnitude_weight = magnitude_weight
        self.entropy_target = entropy_target
        self.entropy_scale = entropy_scale
        self.per_sample_entropy = per_sample_entropy
        self.register_buffer('soft_labels', self._soft_labels(num_classes))
        self.register_buffer('class_angles', torch.arange(num_classes, dtype=torch.float32) * 2 * math.pi / num_classes)

    @staticmethod
    def _soft_labels(n):
        w = torch.zeros(n, n)
        for i in range(n):
            for j in range(n):
                d = min(abs(i - j), n - abs(i - j))
                w[i, j] = {0: 1.0, 1: 0.5, 2: 0.2}.get(d, 0.0)
        return w / w.sum(dim=1, keepdim=True)

    def forward(self, predictions, targets, target_displacement=None):
        logits = predictions['direction'] / self.temperature
        targets = targets.long()

        ce = F.cross_entropy(logits, targets)
        log_probs = F.log_softmax(logits, dim=1)
        soft = -(self.soft_labels[targets] * log_probs).sum(dim=1).mean()
        probs = F.softmax(logits, dim=1)

        px = (probs * torch.cos(self.class_angles)).sum(dim=1)
        py = (probs * torch.sin(self.class_angles)).sum(dim=1)
        angular = (1.0 - (px * torch.cos(self.class_angles[targets]) + py * torch.sin(self.class_angles[targets]))).mean()

        if self.per_sample_entropy:
            entropy = -(probs * torch.log(probs + 1e-8)).sum(dim=1).mean()
        else:
            mean = probs.mean(dim=0)
            entropy = -(mean * torch.log(mean + 1e-8)).sum()
        entropy_penalty = torch.relu(self.entropy_target - entropy / math.log(self.num_classes)) * self.entropy_scale

        magnitude = (displacement_loss(predictions, target_displacement)
                     if target_displacement is not None else torch.zeros((), device=logits.device))

        total = (self.ce_weight * ce + self.soft_weight * soft + self.angular_weight * angular
                 + self.magnitude_weight * magnitude + entropy_penalty)
        return {'total': total, 'ce': ce, 'soft': soft, 'entropy': entropy_penalty, 'magnitude': magnitude}


class AngleLoss(nn.Module):

    def __init__(self, magnitude_weight=0.0):
        super().__init__()
        self.magnitude_weight = magnitude_weight

    def forward(self, predictions, target_vectors, target_displacement=None):
        target = F.normalize(target_vectors.float(), dim=1)
        cosine = (1.0 - (predictions['direction'] * target).sum(dim=1)).mean()

        if self.magnitude_weight > 0 and target_displacement is not None:
            magnitude = displacement_loss(predictions, target_displacement)
        else:
            magnitude = torch.zeros((), device=cosine.device)

        return {'total': cosine + self.magnitude_weight * magnitude, 'cosine': cosine, 'magnitude': magnitude}
