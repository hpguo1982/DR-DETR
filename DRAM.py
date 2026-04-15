import torch
import torch.nn as nn
import torch.nn.functional as F


class AvgMaxPool(nn.Module):
    def __init__(self):
        super().__init__()
        self.avgpool = nn.AdaptiveAvgPool2d(1)
        self.maxpool = nn.AdaptiveMaxPool2d(1)

    def forward(self, x):
        return self.avgpool(x) + self.maxpool(x)


class ChannelPool(nn.Module):
    def forward(self, x):
        return torch.cat((torch.max(x, 1)[0].unsqueeze(1), torch.mean(x, 1).unsqueeze(1)), dim=1)


class BasicConv(nn.Module):
    def __init__(self, in_planes, out_planes, kernel_size, stride=1, padding=0, dilation=1, groups=1, relu=True,
                 bn=True, bias=False):
        super(BasicConv, self).__init__()
        self.out_channels = out_planes
        self.conv = nn.Conv2d(in_planes, out_planes, kernel_size=kernel_size, stride=stride, padding=padding,
                              dilation=dilation, groups=groups, bias=bias)
        self.bn = nn.BatchNorm2d(out_planes, eps=1e-5, momentum=0.01, affine=True) if bn else None
        self.relu = nn.ReLU() if relu else None

    def forward(self, x):
        x = self.conv(x)
        if self.bn is not None:
            x = self.bn(x)
        if self.relu is not None:
            x = self.relu(x)

        return x


class SpatialGate(nn.Module):
    def __init__(self):
        super(SpatialGate, self).__init__()
        kernel_size = 3
        self.compress = ChannelPool()
        self.spatial = BasicConv(2, 1, kernel_size, stride=1, padding=(kernel_size - 1) // 2, relu=False)

    def forward(self, x):
        x_compress = self.compress(x)
        x_out = self.spatial(x_compress)
        scale = F.sigmoid(x_out)  # broadcasting
        return x * scale


class DRAM(nn.Module):
    def __init__(self, c1, c2):
        super().__init__()
        self.conv1 = nn.Conv2d(c1, c2, kernel_size=3, stride=1, padding=1)
        self.conv2 = nn.Conv2d(c2, c2, kernel_size=3, stride=1, padding=1)
        self.conv3 = nn.Sequential(
            nn.Conv2d(c2, c2, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(c2),
            nn.ReLU(inplace=True)

        )
        self.conv4 = nn.Sequential(
            nn.Conv2d(c2, c2, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(c2),
            nn.ReLU(inplace=True)

        )
        self.bn1 = nn.BatchNorm2d(c2)
        self.bn2 = nn.BatchNorm2d(c2)
        self.sigmoid = nn.Sigmoid()

        self.gate_generator = nn.Sequential(
            AvgMaxPool(),
            nn.Conv2d(c2, c2, kernel_size=1, stride=1),
            nn.ReLU(inplace=True),
            nn.Softmax(dim=1),
        )
        self.avgmax = AvgMaxPool()
        self.linear = nn.Sequential(
            nn.Conv2d(c1 * 2, c2, kernel_size=1),
            nn.BatchNorm2d(c2),
            nn.ReLU(inplace=True)

        )
        self.norm1 = nn.BatchNorm2d(c2)
        self.norm2 = nn.BatchNorm2d(c2)
        self.norm_reweights = nn.BatchNorm2d(c2)
        self.spatial_attn = SpatialGate()

    def forward(self, flow, fhigh):
        flow_conv = self.conv1(flow)
        weight_1 = self.sigmoid(self.bn1(flow_conv))

        fhigh_conv = self.conv2(fhigh)
        weight_2 = self.sigmoid(self.bn2(fhigh_conv))

        X_GLOBAL = self.linear(torch.cat([flow_conv, fhigh_conv], dim=1))

        weight_x3 = self.avgmax(X_GLOBAL)
        reweights = self.sigmoid(weight_x3)

        # 归一化权重，避免不同尺度造成比较偏差
        weight_1_norm = self.norm1(weight_1)
        weight_2_norm = self.norm2(weight_2)
        reweights_norm = self.norm_reweights(reweights)

        x_up_1 = reweights_norm >= weight_1_norm
        x_up_2 = reweights_norm >= weight_2_norm
        x_low_1 = ~x_up_1
        x_low_2 = ~x_up_2

        x_up_mask = (x_up_1 | x_up_2).float()
        x_low_mask = (x_low_1 & x_low_2).float()

        x_up = X_GLOBAL * x_up_mask
        x_low = X_GLOBAL * x_low_mask

        # 低响应区域先经过空间注意力增强，再通道注意力
        x_low_attn = self.spatial_attn(x_low)
        x_so = self.gate_generator(x_low_attn)

        low_dwc = self.conv3(x_low) * x_so
        up_pw = self.conv4(x_up)

        xL = low_dwc + up_pw
        return xL




