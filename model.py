"""Architectures copied from the submitted notebook; no training runs on import."""
import torch
import torch.nn as nn
import torch.nn.functional as F
import segmentation_models_pytorch as smp

NUM_CLASSES = 4

class OptimizedSCSE(nn.Module):
    def __init__(self, channels):
        super().__init__()

        self.channel = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(channels, max(channels // 16, 1), 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(max(channels // 16, 1), channels, 1),
            nn.Sigmoid()
        )

        self.spatial = nn.Sequential(
            nn.Conv2d(channels, 1, 1),
            nn.Sigmoid()
        )

    def forward(self, x):
        channel_output = x * self.channel(x)
        spatial_output = x * self.spatial(x)

        return channel_output + spatial_output


class OptimizedResidualBlock(nn.Module):
    def __init__(self, incoming, outgoing, attention=False):
        super().__init__()

        self.main = nn.Sequential(
            nn.Conv2d(incoming, outgoing, 3, padding=1, bias=False),
            nn.GroupNorm(8, outgoing),
            nn.SiLU(inplace=True),

            nn.Conv2d(outgoing, outgoing, 3, padding=1, bias=False),
            nn.GroupNorm(8, outgoing)
        )

        # Match the number of channels for the residual connection.
        if incoming == outgoing:
            self.skip = nn.Identity()
        else:
            self.skip = nn.Conv2d(incoming, outgoing, 1, bias=False)

        if attention:
            self.attention = OptimizedSCSE(outgoing)
        else:
            self.attention = nn.Identity()

    def forward(self, x):
        output = self.main(x) + self.skip(x)
        output = F.silu(output)
        output = self.attention(output)

        return output

class ScratchUNet(nn.Module):
    def __init__(self, classes=NUM_CLASSES):
        super().__init__()

        channels = [32, 64, 128, 256, 512]

        self.encoder = nn.ModuleList()
        incoming = 1

        for outgoing in channels:
            block = OptimizedResidualBlock(incoming, outgoing)
            self.encoder.append(block)
            incoming = outgoing

        self.decoder = nn.ModuleList()

        for i in range(3, -1, -1):
            incoming = channels[i + 1] + channels[i]
            outgoing = channels[i]

            block = OptimizedResidualBlock(
                incoming,
                outgoing,
                attention=True
            )
            self.decoder.append(block)

        self.segmentation_head = nn.Conv2d(32, classes, 1)

    def forward(self, x):
        encoder_outputs = []

        for i, block in enumerate(self.encoder):
            if i > 0:
                x = F.max_pool2d(x, 2)

            x = block(x)
            encoder_outputs.append(x)

        skip_connections = encoder_outputs[:-1][::-1]

        for block, skip in zip(self.decoder, skip_connections):
            x = F.interpolate(
                x,
                size=skip.shape[-2:],
                mode='bilinear',
                align_corners=False
            )

            x = torch.cat([x, skip], dim=1)
            x = block(x)

        return self.segmentation_head(x)

class HorizontalStripContext(nn.Module):
    def __init__(self, channels=512):
        super().__init__()
        mid = channels // 4
        self.b1 = nn.Sequential(nn.Conv2d(channels, mid, 1, bias=False), nn.GroupNorm(8, mid), nn.SiLU(inplace=True))
        self.b2 = nn.Sequential(nn.Conv2d(channels, mid, 3, padding=(1, 2), dilation=(1, 2), bias=False), nn.GroupNorm(8, mid), nn.SiLU(inplace=True))
        self.b3 = nn.Sequential(nn.Conv2d(channels, mid, 3, padding=(1, 4), dilation=(1, 4), bias=False), nn.GroupNorm(8, mid), nn.SiLU(inplace=True))
        self.b4 = nn.Sequential(nn.Conv2d(channels, mid, 3, padding=1, bias=False), nn.GroupNorm(8, mid), nn.SiLU(inplace=True))
        self.proj = nn.Sequential(nn.Conv2d(channels, channels, 1, bias=False), nn.GroupNorm(8, channels))
        self.scse = OptimizedSCSE(channels)

    def forward(self, x):
        out = torch.cat([self.b1(x), self.b2(x), self.b3(x), self.b4(x)], dim=1)
        return self.scse(F.silu(x + self.proj(out)))


class FullResResNet34UNet(nn.Module):
    def __init__(self, classes=NUM_CLASSES, encoder_weights='imagenet'):
        super().__init__()
        base = smp.Unet(
            encoder_name='resnet34', encoder_weights=encoder_weights,
            in_channels=3, classes=classes, decoder_attention_type='scse',
        )
        enc = base.encoder
        enc.conv1.stride = (1, 1)
        self.conv1, self.bn1, self.relu, self.maxpool = enc.conv1, enc.bn1, enc.relu, enc.maxpool
        self.layer1, self.layer2, self.layer3, self.layer4 = enc.layer1, enc.layer2, enc.layer3, enc.layer4
        del base

        self.register_buffer('mean', torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer('std', torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))
        self.context = HorizontalStripContext(512)
        self.cls_head = nn.Sequential(
            nn.Dropout(0.3), nn.Linear(1024, 256), nn.SiLU(inplace=True),
            nn.Dropout(0.2), nn.Linear(256, classes),
        )
        self.dec3 = OptimizedResidualBlock(512 + 256, 256, attention=True)
        self.dec2 = OptimizedResidualBlock(256 + 128, 128, attention=True)
        self.dec1 = OptimizedResidualBlock(128 + 64, 64, attention=True)
        self.dec0 = OptimizedResidualBlock(64 + 64, 64, attention=True)
        self.seg_head = nn.Conv2d(64, classes, kernel_size=1)

    def forward(self, images):
        x = (images.repeat(1, 3, 1, 1) - self.mean) / self.std
        f0 = self.relu(self.bn1(self.conv1(x)))
        f1 = self.layer1(self.maxpool(f0))
        f2 = self.layer2(f1)
        f3 = self.layer3(f2)
        f4 = self.context(self.layer4(f3))

        gap = F.adaptive_avg_pool2d(f4, 1).flatten(1)
        gmp = F.adaptive_max_pool2d(f4, 1).flatten(1)
        cls_logits = self.cls_head(torch.cat([gap, gmp], dim=1))

        d3 = self.dec3(torch.cat([F.interpolate(f4, size=f3.shape[-2:], mode='bilinear', align_corners=False), f3], dim=1))
        d2 = self.dec2(torch.cat([F.interpolate(d3, size=f2.shape[-2:], mode='bilinear', align_corners=False), f2], dim=1))
        d1 = self.dec1(torch.cat([F.interpolate(d2, size=f1.shape[-2:], mode='bilinear', align_corners=False), f1], dim=1))
        d0 = self.dec0(torch.cat([F.interpolate(d1, size=f0.shape[-2:], mode='bilinear', align_corners=False), f0], dim=1))
        return self.seg_head(d0), cls_logits

class FullResMitB2UNet(nn.Module):
    def __init__(self, classes=NUM_CLASSES, encoder_weights='imagenet'):
        super().__init__()
        base = smp.Unet(
            encoder_name='mit_b2',
            encoder_weights=encoder_weights,
            in_channels=3,
            classes=classes,
        )
        self.encoder = base.encoder
        del base

        self.register_buffer('mean', torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer('std', torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

        # High-res stem skips (recover H and H/2 detail lost in mit_b2's stride-4 patch embed)
        self.stem0 = OptimizedResidualBlock(1, 32, attention=True)
        self.stem1 = OptimizedResidualBlock(32, 64, attention=True)

        self.context = HorizontalStripContext(512)
        self.cls_head = nn.Sequential(
            nn.Dropout(0.3), nn.Linear(1024, 256), nn.SiLU(inplace=True),
            nn.Dropout(0.2), nn.Linear(256, classes),
        )

        self.dec4 = OptimizedResidualBlock(512 + 320, 256, attention=True)
        self.dec3 = OptimizedResidualBlock(256 + 128, 128, attention=True)
        self.dec2 = OptimizedResidualBlock(128 + 64, 64, attention=True)
        self.dec1 = OptimizedResidualBlock(64 + 64, 64, attention=True)
        self.dec0 = OptimizedResidualBlock(64 + 32, 32, attention=True)
        self.seg_head = nn.Conv2d(32, classes, kernel_size=1)

    def forward(self, images):
        x = (images.repeat(1, 3, 1, 1) - self.mean) / self.std
        feats = self.encoder(x)
        f2, f3, f4, f5 = feats[2], feats[3], feats[4], self.context(feats[5])

        s0 = self.stem0((images - 0.5) / 0.25)
        s1 = self.stem1(F.max_pool2d(s0, 2))

        gap = F.adaptive_avg_pool2d(f5, 1).flatten(1)
        gmp = F.adaptive_max_pool2d(f5, 1).flatten(1)
        cls_logits = self.cls_head(torch.cat([gap, gmp], dim=1))

        d4 = self.dec4(torch.cat([F.interpolate(f5, size=f4.shape[-2:], mode='bilinear', align_corners=False), f4], dim=1))
        d3 = self.dec3(torch.cat([F.interpolate(d4, size=f3.shape[-2:], mode='bilinear', align_corners=False), f3], dim=1))
        d2 = self.dec2(torch.cat([F.interpolate(d3, size=f2.shape[-2:], mode='bilinear', align_corners=False), f2], dim=1))
        d1 = self.dec1(torch.cat([F.interpolate(d2, size=s1.shape[-2:], mode='bilinear', align_corners=False), s1], dim=1))
        d0 = self.dec0(torch.cat([F.interpolate(d1, size=s0.shape[-2:], mode='bilinear', align_corners=False), s0], dim=1))
        return self.seg_head(d0), cls_logits

def build_model(profile):
    factories = {
        'scratch': lambda: ScratchUNet(classes=4),
        'v2': lambda: FullResResNet34UNet(classes=4, encoder_weights=None),
        'mit_b2_fullres': lambda: FullResMitB2UNet(classes=4, encoder_weights=None),
    }
    if profile not in factories:
        raise ValueError(f'Unsupported deployment architecture: {profile}')
    return factories[profile]()
