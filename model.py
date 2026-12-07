"""Model architectures copied/adapted from the user's DLGenAI Kaggle notebook."""
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models


class ResNet34UNet(nn.Module):
    def __init__(self, out_channels=4, pretrained=False, with_cls=True):
        super().__init__()
        weights = models.ResNet34_Weights.DEFAULT if pretrained else None
        resnet = models.resnet34(weights=weights)
        self.input_conv = resnet.conv1
        self.bn1 = resnet.bn1
        self.relu = resnet.relu
        self.maxpool = resnet.maxpool
        self.encoder1 = resnet.layer1
        self.encoder2 = resnet.layer2
        self.encoder3 = resnet.layer3
        self.encoder4 = resnet.layer4
        self.decoder4 = self.decoder_block(512 + 256, 256)
        self.decoder3 = self.decoder_block(256 + 128, 128)
        self.decoder2 = self.decoder_block(128 + 64, 64)
        self.decoder1 = self.decoder_block(64 + 64, 64)
        self.final_decoder = self.decoder_block(64, 32)
        self.output_layer = nn.Conv2d(32, out_channels, kernel_size=1)
        self.with_cls = with_cls
        if with_cls:
            self.cls_head = nn.Sequential(nn.Dropout(0.2), nn.Linear(512 * 2, out_channels))
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    @staticmethod
    def decoder_block(in_channels, out_channels):
        return nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=1),
            nn.BatchNorm2d(out_channels), nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, 3, padding=1),
            nn.BatchNorm2d(out_channels), nn.ReLU(inplace=True),
        )

    def forward(self, x, return_cls=False):
        x = (x - self.mean) / self.std
        original_size = x.shape[2:]
        x0 = self.relu(self.bn1(self.input_conv(x)))
        x1 = self.encoder1(self.maxpool(x0))
        x2 = self.encoder2(x1)
        x3 = self.encoder3(x2)
        x4 = self.encoder4(x3)
        d4 = F.interpolate(x4, size=x3.shape[2:], mode="bilinear", align_corners=False)
        d4 = self.decoder4(torch.cat([d4, x3], dim=1))
        d3 = F.interpolate(d4, size=x2.shape[2:], mode="bilinear", align_corners=False)
        d3 = self.decoder3(torch.cat([d3, x2], dim=1))
        d2 = F.interpolate(d3, size=x1.shape[2:], mode="bilinear", align_corners=False)
        d2 = self.decoder2(torch.cat([d2, x1], dim=1))
        d1 = F.interpolate(d2, size=x0.shape[2:], mode="bilinear", align_corners=False)
        d1 = self.decoder1(torch.cat([d1, x0], dim=1))
        d0 = F.interpolate(d1, size=original_size, mode="bilinear", align_corners=False)
        seg = self.output_layer(self.final_decoder(d0))
        if return_cls:
            feats = torch.cat([x4.mean(dim=(2, 3)), x4.amax(dim=(2, 3))], dim=1)
            return seg, self.cls_head(feats)
        return seg


class EffNetB0UNet(nn.Module):
    def __init__(self, out_channels=4, pretrained=False, with_cls=True):
        super().__init__()
        weights = models.EfficientNet_B0_Weights.DEFAULT if pretrained else None
        feats = models.efficientnet_b0(weights=weights).features
        self.enc2 = feats[0:2]
        self.enc4 = feats[2]
        self.enc8 = feats[3]
        self.enc16 = feats[4:6]
        self.enc32 = feats[6:8]
        self.decoder4 = self.decoder_block(320 + 112, 256)
        self.decoder3 = self.decoder_block(256 + 40, 128)
        self.decoder2 = self.decoder_block(128 + 24, 64)
        self.decoder1 = self.decoder_block(64 + 16, 64)
        self.final_decoder = self.decoder_block(64, 32)
        self.output_layer = nn.Conv2d(32, out_channels, kernel_size=1)
        self.with_cls = with_cls
        if with_cls:
            self.cls_head = nn.Sequential(nn.Dropout(0.2), nn.Linear(320 * 2, out_channels))
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    @staticmethod
    def decoder_block(in_channels, out_channels):
        return nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=1),
            nn.BatchNorm2d(out_channels), nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, 3, padding=1),
            nn.BatchNorm2d(out_channels), nn.ReLU(inplace=True),
        )

    def forward(self, x, return_cls=False):
        x = (x - self.mean) / self.std
        size = x.shape[2:]
        e2 = self.enc2(x)
        e4 = self.enc4(e2)
        e8 = self.enc8(e4)
        e16 = self.enc16(e8)
        e32 = self.enc32(e16)
        d = F.interpolate(e32, size=e16.shape[2:], mode="bilinear", align_corners=False)
        d = self.decoder4(torch.cat([d, e16], dim=1))
        d = F.interpolate(d, size=e8.shape[2:], mode="bilinear", align_corners=False)
        d = self.decoder3(torch.cat([d, e8], dim=1))
        d = F.interpolate(d, size=e4.shape[2:], mode="bilinear", align_corners=False)
        d = self.decoder2(torch.cat([d, e4], dim=1))
        d = F.interpolate(d, size=e2.shape[2:], mode="bilinear", align_corners=False)
        d = self.decoder1(torch.cat([d, e2], dim=1))
        d = F.interpolate(d, size=size, mode="bilinear", align_corners=False)
        seg = self.output_layer(self.final_decoder(d))
        if return_cls:
            f = torch.cat([e32.mean(dim=(2, 3)), e32.amax(dim=(2, 3))], dim=1)
            return seg, self.cls_head(f)
        return seg
