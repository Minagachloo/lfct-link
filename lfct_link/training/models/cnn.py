import math

import torch
import torch.nn as nn
import torch.nn.functional as F

IN_CHANNELS = {'model1': 2, 'model2': 4, 'model3': 3, 'model4': 5}
DROPOUT = {'model1': 0.3, 'model2': 0.25, 'model3': 0.4, 'model4': 0.35}


class CNN(nn.Module):

    def __init__(self, input_config, output='class', pool_size=16, num_classes=16,
                 dropout=None, use_groupnorm=False):
        super().__init__()
        self.output = output
        dropout = DROPOUT[input_config] if dropout is None else dropout

        def norm(c):
            if not use_groupnorm:
                return nn.BatchNorm2d(c)
            g = min(8, c)
            while c % g:
                g -= 1
            return nn.GroupNorm(g, c)

        self.initial = nn.Sequential(
            nn.Conv2d(IN_CHANNELS[input_config], 32, kernel_size=7, stride=1, padding=3),
            norm(32), nn.ReLU(inplace=True), nn.MaxPool2d(3, stride=2, padding=1))
        self.layer1 = self._block(32, 64, norm)
        self.layer2 = self._block(64, 128, norm)
        self.layer3 = self._block(128, 256, norm)
        self.avgpool = nn.AdaptiveAvgPool2d((pool_size, pool_size))
        feat = 256 * pool_size * pool_size

        self.direction_head = nn.Sequential(
            nn.Linear(feat, 256), nn.LayerNorm(256), nn.ReLU(inplace=True), nn.Dropout(dropout),
            nn.Linear(256, 128), nn.LayerNorm(128), nn.ReLU(inplace=True), nn.Dropout(dropout * 0.5),
            nn.Linear(128, num_classes if output == 'class' else 2))
        self.magnitude_head = nn.Sequential(nn.Linear(feat, 64), nn.ReLU(inplace=True), nn.Linear(64, 1))

        self._init_weights()
        if output == 'angle':
            with torch.no_grad():
                self.magnitude_head[-1].weight.zero_()
                self.magnitude_head[-1].bias.fill_(math.log(60.0))

    @staticmethod
    def _block(cin, cout, norm):
        return nn.Sequential(
            nn.Conv2d(cin, cout, 3, stride=2, padding=1), norm(cout), nn.ReLU(inplace=True),
            nn.Conv2d(cout, cout, 3, padding=1), norm(cout), nn.ReLU(inplace=True))

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, (nn.BatchNorm2d, nn.GroupNorm, nn.LayerNorm)):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)

    def forward(self, x):
        x = self.layer3(self.layer2(self.layer1(self.initial(x))))
        x = self.avgpool(x).flatten(1)

        direction = self.direction_head(x)
        magnitude = self.magnitude_head(x).squeeze(-1)
        if self.output == 'angle':
            direction = F.normalize(direction, dim=1)
            magnitude = magnitude.clamp(-4.0, 8.0)

        return {'direction': direction, 'magnitude': magnitude, 'displacement': torch.exp(magnitude)}
