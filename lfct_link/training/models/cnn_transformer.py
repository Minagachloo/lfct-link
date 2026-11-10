import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import ResNet18_Weights, resnet18

SEQ_LEN = {'model1': 1, 'model2': 2, 'model3': 2, 'model4': 3}
READOUT_FRAME = {'model1': 0, 'model2': 1, 'model3': 0, 'model4': 1}


def group_norm(c):
    g = min(8, c)
    while c % g:
        g -= 1
    return nn.GroupNorm(g, c)


def sincos_1d(length, dim, device):
    pos = torch.arange(length, device=device, dtype=torch.float32).unsqueeze(1)
    div = torch.exp(torch.arange(0, dim, 2, device=device, dtype=torch.float32) * (-math.log(10000.0) / dim))
    pe = torch.zeros(length, dim, device=device)
    pe[:, 0::2], pe[:, 1::2] = torch.sin(pos * div), torch.cos(pos * div)
    return pe


def sincos_2d(h, w, dim, device):
    half = dim // 2
    pe = torch.zeros(h, w, dim, device=device)
    pe[:, :, :half] = sincos_1d(h, half, device).unsqueeze(1).expand(h, w, half)
    pe[:, :, half:] = sincos_1d(w, half, device).unsqueeze(0).expand(h, w, half)
    return pe.reshape(h * w, dim)


class SpaceTimeBlock(nn.Module):
    def __init__(self, dim, heads, mlp_ratio=4, attn_drop=0.0, drop=0.1):
        super().__init__()
        self.norm_t = nn.LayerNorm(dim)
        self.attn_t = nn.MultiheadAttention(dim, heads, dropout=attn_drop, batch_first=True)
        self.norm_s = nn.LayerNorm(dim)
        self.attn_s = nn.MultiheadAttention(dim, heads, dropout=attn_drop, batch_first=True)
        self.norm_m = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(nn.Linear(dim, dim * mlp_ratio), nn.GELU(), nn.Dropout(drop),
                                 nn.Linear(dim * mlp_ratio, dim), nn.Dropout(drop))

    @staticmethod
    def _attend(attn, z):
        with torch.autocast(device_type=z.device.type, enabled=False):
            z = z.float()
            return attn(z, z, z)[0]

    def forward(self, x):
        b, t, s, d = x.shape
        z = self.norm_t(x).permute(0, 2, 1, 3).reshape(b * s, t, d)
        x = x + self._attend(self.attn_t, z).reshape(b, s, t, d).permute(0, 2, 1, 3).to(x.dtype)
        z = self.norm_s(x).reshape(b * t, s, d)
        x = x + self._attend(self.attn_s, z).reshape(b, t, s, d).to(x.dtype)
        return x + self.mlp(self.norm_m(x))


class PerFrameEncoder(nn.Module):
    def __init__(self, in_channels=2, pretrained=True):
        super().__init__()
        net = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1 if pretrained else None)
        conv1 = nn.Conv2d(in_channels, 64, kernel_size=7, stride=2, padding=3, bias=False)
        with torch.no_grad():
            conv1.weight.copy_(net.conv1.weight.mean(dim=1, keepdim=True).repeat(1, in_channels, 1, 1))
        self.features = nn.Sequential(conv1, net.bn1, net.relu, net.maxpool,
                                      net.layer1, net.layer2, net.layer3, net.layer4)
        self.out_channels = 512

    def forward(self, x):
        return self.features(x)


class CNNTransformer(nn.Module):

    def __init__(self, input_config, output='class', pool_size=16, num_classes=16, d_model=128, depth=4,
                 heads=4, readout_channels=128, dropout=0.3, drop=0.1, pretrained=True, freeze_backbone_bn=True):
        super().__init__()
        self.input_config = input_config
        self.output = output
        self.d_model = d_model
        self.freeze_backbone_bn = freeze_backbone_bn

        self.encoder = PerFrameEncoder(2, pretrained)
        self.proj = nn.Sequential(nn.Conv2d(self.encoder.out_channels, d_model, 1), group_norm(d_model),
                                  nn.ReLU(inplace=True))
        self.pos_drop = nn.Dropout(drop)
        self.blocks = nn.ModuleList([SpaceTimeBlock(d_model, heads, drop=drop) for _ in range(depth)])
        self.final_norm = nn.LayerNorm(d_model)
        self.readout = nn.Sequential(nn.Conv2d(d_model, readout_channels, 3, padding=1), group_norm(readout_channels),
                                     nn.ReLU(inplace=True), nn.AdaptiveAvgPool2d((pool_size, pool_size)))
        feat = readout_channels * pool_size * pool_size

        self.direction_head = nn.Sequential(
            nn.Linear(feat, 256), nn.LayerNorm(256), nn.ReLU(inplace=True), nn.Dropout(dropout),
            nn.Linear(256, 128), nn.LayerNorm(128), nn.ReLU(inplace=True), nn.Dropout(dropout * 0.5),
            nn.Linear(128, num_classes if output == 'class' else 2))
        self.magnitude_head = nn.Sequential(nn.Linear(feat, 64), nn.ReLU(inplace=True), nn.Linear(64, 1))
        self._init_weights()

    def _init_weights(self):
        for module in [self.proj, self.readout, self.direction_head, self.magnitude_head]:
            for m in module.modules():
                if isinstance(m, nn.Conv2d):
                    nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                    nn.init.zeros_(m.bias)
                elif isinstance(m, nn.Linear):
                    nn.init.xavier_uniform_(m.weight)
                    nn.init.zeros_(m.bias)
                elif isinstance(m, (nn.LayerNorm, nn.GroupNorm)):
                    nn.init.ones_(m.weight)
                    nn.init.zeros_(m.bias)
        with torch.no_grad():
            self.magnitude_head[-1].weight.zero_()
            self.magnitude_head[-1].bias.fill_(math.log(60.0))

    def train(self, mode=True):
        super().train(mode)
        if mode and self.freeze_backbone_bn:
            for m in self.encoder.modules():
                if isinstance(m, nn.BatchNorm2d):
                    m.eval()
        return self

    def forward(self, x):
        b, t, c, h, w = x.shape
        if t != SEQ_LEN[self.input_config]:
            raise ValueError(f'{self.input_config} expects {SEQ_LEN[self.input_config]} frames, got {t}')

        img = x[:, :, 0:1]
        img = (img - img.mean(dim=(3, 4), keepdim=True)) / img.std(dim=(3, 4), keepdim=True).clamp_min(1e-5)
        x = torch.cat([img, x[:, :, 1:2]], dim=2)

        feats = self.proj(self.encoder(x.reshape(b * t, c, h, w)))
        d, fh, fw = self.d_model, feats.shape[-2], feats.shape[-1]
        tokens = feats.reshape(b, t, d, fh * fw).permute(0, 1, 3, 2)
        tokens = tokens + sincos_2d(fh, fw, d, x.device).to(tokens.dtype).view(1, 1, fh * fw, d) \
            + sincos_1d(t, d, x.device).to(tokens.dtype).view(1, t, 1, d)
        tokens = self.pos_drop(tokens)
        for block in self.blocks:
            tokens = block(tokens)
        tokens = self.final_norm(tokens)

        current = tokens[:, READOUT_FRAME[self.input_config]]
        pooled = self.readout(current.transpose(1, 2).reshape(b, d, fh, fw)).flatten(1)

        direction = self.direction_head(pooled)
        if self.output == 'angle':
            direction = F.normalize(direction, dim=1)
        magnitude = self.magnitude_head(pooled).squeeze(-1).clamp(-4.0, 8.0)
        return {'direction': direction, 'magnitude': magnitude, 'displacement': torch.exp(magnitude)}
