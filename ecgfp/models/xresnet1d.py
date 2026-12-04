"""xresnet1d50 as in the PTB-XL benchmark (Strodthoff et al. 2021), in plain PyTorch.

The benchmark model is a 1D port of fastai's xresnet (He et al. 2019, "bag of tricks"):
- stem: three conv-BN-ReLU layers (12->32->32->64, the first with stride 2), then max-pool 3/2;
- four stages of bottleneck blocks [3, 4, 6, 3], expansion 4, kernel size 5 everywhere;
  the first block of stages 2-4 has stride 2 on its middle conv;
- shortcut (ResNet-D): avg-pool 2 (if strided) then 1x1 conv-BN (if channels change);
- the last BN of every residual branch is zero-initialised; conv/linear weights kaiming-normal;
- head: concat(adaptive max, adaptive avg) -> BN -> Dropout 0.25 -> Linear 128 -> ReLU
  -> BN -> Dropout 0.5 -> Linear n_classes  (benchmark: lin_ftrs_head=[128], ps_head=0.5,
  and fastai's create_head halves the dropout of all but the last layer).

Widths: the benchmark code (ecg_ptbxl_benchmarking, code/models/xresnet1d.py) uses bottleneck
width 64 in ALL four stages (block_szs = [64, 64, 64, 64]), i.e. 256 output channels per stage.
That is the default here. fastai's 2D widths (64, 128, 256, 512) are available via `widths`.

input_fs=250 or 100: the model always takes the stored 500 Hz signal. A frozen, depthwise,
linear-phase low-pass FIR followed by integer decimation by M = 2 or 5 (`AntiAlias(M)`) runs first,
inside the model, so gradients with respect to the 500 Hz input are exact.
"""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy import signal

FS = 500.0
FIR_ATTEN_DB = 70.0     # Kaiser design target (requirement: >= 60 dB in the stop band)
#: decimation factor M -> (pass band edge, stop band edge = the new Nyquist FS / (2 M)), in Hz
FIR_BANDS = {2: (100.0, 125.0),   # 500 -> 250 Hz
             5: (40.0, 50.0)}     # 500 -> 100 Hz
#: model input rate -> decimation factor of the stored 500 Hz signal (1 = no anti-alias stage)
DECIMATION = {500: 1, 250: 2, 100: 5}


def design_antialias_fir(m=2):
    """Kaiser-window low-pass for 500 -> 500/m Hz: odd length, symmetric (type-I linear phase).

    Cutoff (-6 dB) is the middle of the transition band FIR_BANDS[m]. With the 70 dB target:
    m=2: 89 taps, ripple 0.003 dB up to 100 Hz, <= -69 dB from 125 Hz;
    m=5: 219 taps, ripple 0.003 dB up to 40 Hz, <= -69 dB from 50 Hz.
    """
    f_pass, f_stop = FIR_BANDS[m]
    numtaps, beta = signal.kaiserord(FIR_ATTEN_DB, (f_stop - f_pass) / (FS / 2))
    numtaps += 1 - numtaps % 2  # force odd: integer group delay (numtaps - 1) / 2
    return signal.firwin(numtaps, (f_pass + f_stop) / 2, window=("kaiser", beta), fs=FS)


class AntiAlias(nn.Module):
    """Frozen anti-alias FIR + decimation by m (500 -> 500/m Hz), same filter for every lead.

    'Same' alignment: reflect-pad (numtaps - 1) / 2 samples on each side, so output sample n is
    the filtered input at sample m*n (no time shift); 5000 samples -> ceil(5000 / m).
    Runs in fp32 even under autocast. The taps are a buffer (state_dict key `taps`), not a parameter.
    """

    def __init__(self, m, n_leads=12):
        super().__init__()
        taps = torch.tensor(design_antialias_fir(m), dtype=torch.float32)
        self.m, self.pad = m, (len(taps) - 1) // 2
        self.register_buffer("taps", taps.view(1, 1, -1).repeat(n_leads, 1, 1))  # (leads, 1, K)

    def forward(self, x):
        with torch.autocast(device_type=x.device.type, enabled=False):
            x = F.pad(x.float(), (self.pad, self.pad), mode="reflect")
            return F.conv1d(x, self.taps, stride=self.m, groups=self.taps.shape[0])


def conv_bn(ni, nf, ks, stride=1, act=True, zero_bn=False):
    """Conv1d (no bias, 'same' padding) -> BatchNorm -> optional ReLU (fastai ConvLayer)."""
    bn = nn.BatchNorm1d(nf)
    if zero_bn:
        nn.init.zeros_(bn.weight)
    layers = [nn.Conv1d(ni, nf, ks, stride=stride, padding=ks // 2, bias=False), bn]
    if act:
        layers.append(nn.ReLU(inplace=True))
    return nn.Sequential(*layers)


class Bottleneck(nn.Module):
    """1x1 -> k (strided) -> 1x1 residual branch plus a ResNet-D shortcut."""

    def __init__(self, ni, nh, nf, stride, ks):
        super().__init__()
        self.convs = nn.Sequential(conv_bn(ni, nh, 1), conv_bn(nh, nh, ks, stride=stride),
                                   conv_bn(nh, nf, 1, act=False, zero_bn=True))
        shortcut = []
        if stride != 1:
            shortcut.append(nn.AvgPool1d(2, ceil_mode=True))
        if ni != nf:
            shortcut.append(conv_bn(ni, nf, 1, act=False))
        self.shortcut = nn.Sequential(*shortcut)

    def forward(self, x):
        return F.relu(self.convs(x) + self.shortcut(x))


class ConcatPool1d(nn.Module):
    """[adaptive max pool, adaptive avg pool] over time, flattened (max first, as in fastai)."""

    def forward(self, x):
        return torch.cat([x.amax(dim=-1), x.mean(dim=-1)], dim=1)


class XResNet1d(nn.Module):
    def __init__(self, n_classes, layers=(3, 4, 6, 3), widths=(64, 64, 64, 64), expansion=4,
                 kernel_size=5, in_channels=12, input_fs=500, stem=(32, 32, 64),
                 head_hidden=128, head_dropout=0.5):
        super().__init__()
        if input_fs not in DECIMATION:
            raise ValueError(f"input_fs must be one of {sorted(DECIMATION)}, got {input_fs}")
        self.input_fs = input_fs
        m = DECIMATION[input_fs]
        self.antialias = AntiAlias(m, in_channels) if m > 1 else nn.Identity()

        szs = [in_channels, *stem]
        self.stem = nn.Sequential(
            *[conv_bn(szs[i], szs[i + 1], kernel_size, stride=2 if i == 0 else 1) for i in range(3)],
            nn.MaxPool1d(kernel_size=3, stride=2, padding=1))

        stages, ni = [], stem[-1]
        for i, (n_blocks, nh) in enumerate(zip(layers, widths)):
            nf = nh * expansion
            blocks = [Bottleneck(ni if j == 0 else nf, nh, nf, stride=(1 if i == 0 or j > 0 else 2),
                                 ks=kernel_size) for j in range(n_blocks)]
            stages.append(nn.Sequential(*blocks))
            ni = nf
        self.stages = nn.Sequential(*stages)

        self.head = nn.Sequential(
            ConcatPool1d(),
            nn.BatchNorm1d(2 * ni), nn.Dropout(head_dropout / 2), nn.Linear(2 * ni, head_hidden),
            nn.ReLU(inplace=True),
            nn.BatchNorm1d(head_hidden), nn.Dropout(head_dropout), nn.Linear(head_hidden, n_classes))
        self._init_weights()

    def _init_weights(self):
        """fastai init_cnn: kaiming-normal conv/linear weights, zero biases (BN untouched)."""
        for m in self.modules():
            if isinstance(m, (nn.Conv1d, nn.Linear)):
                nn.init.kaiming_normal_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def features(self, x):
        """(B, 12, 5000) at 500 Hz -> (B, C, T') feature map before the head."""
        return self.stages(self.stem(self.antialias(x)))

    def forward(self, x):
        return self.head(self.features(x))


def xresnet1d50(n_classes, input_fs=500, widths=(64, 64, 64, 64), **kw):
    return XResNet1d(n_classes, layers=(3, 4, 6, 3), widths=widths, input_fs=input_fs, **kw)


def n_params(model, trainable_only=True):
    return sum(p.numel() for p in model.parameters() if p.requires_grad or not trainable_only)


def fir_response_db(taps, freqs, fs=FS):
    """|H(f)| in dB of an FIR, for tests and reports."""
    _, h = signal.freqz(np.asarray(taps, dtype=np.float64), worN=np.asarray(freqs, float), fs=fs)
    return 20 * np.log10(np.maximum(np.abs(h), 1e-300))
