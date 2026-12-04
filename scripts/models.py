import math
import torch
import torch.nn as nn


import os
NORM = os.environ.get('MODEL_NORM', 'gn')      # 'gn' (default, as in all earlier runs) or 'bn'


def gn(c):
    # GroupNorm normalises every sample separately and thereby removes the input amplitude;
    # BatchNorm (running statistics at inference) preserves it.
    if NORM == 'bn':
        return nn.BatchNorm1d(c)
    return nn.GroupNorm(min(8, c), c)


class ConvBlock(nn.Module):
    def __init__(self, cin, cout, k=7):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(cin, cout, k, padding=k // 2), gn(cout), nn.SiLU(),
            nn.Conv1d(cout, cout, k, padding=k // 2), gn(cout), nn.SiLU())

    def forward(self, x):
        return self.net(x)


class PosEnc(nn.Module):
    def __init__(self, d, maxlen=4096):
        super().__init__()
        pe = torch.zeros(maxlen, d)
        pos = torch.arange(maxlen).unsqueeze(1).float()
        div = torch.exp(torch.arange(0, d, 2).float() * (-math.log(10000.0) / d))
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer('pe', pe)

    def forward(self, x):  # x: B,T,D
        return x + self.pe[:x.size(1)].unsqueeze(0)


class UNet1D(nn.Module):
    """Temporal U-Net; optional transformer bottleneck (use_tr); optional multi-channel head."""

    def __init__(self, cin=3, chans=(32, 64, 128, 256), use_tr=False, nhead=8, nlayers=4,
                 dropout=0.1, k=7, out=1):
        super().__init__()
        self.out = out
        self.enc = nn.ModuleList()
        self.down = nn.ModuleList()
        c = cin
        for ch in chans:
            self.enc.append(ConvBlock(c, ch, k=k))
            self.down.append(nn.Conv1d(ch, ch, 4, stride=2, padding=1))
            c = ch
        self.use_tr = use_tr
        if use_tr:
            d = chans[-1]
            layer = nn.TransformerEncoderLayer(d, nhead, 4 * d, dropout=dropout,
                                               batch_first=True, norm_first=True, activation='gelu')
            self.tr = nn.TransformerEncoder(layer, nlayers)
            self.pos = PosEnc(d)
        self.mid = ConvBlock(chans[-1], chans[-1], k=k)
        self.up = nn.ModuleList()
        self.dec = nn.ModuleList()
        rev = list(reversed(chans))
        for i, ch in enumerate(rev):
            self.up.append(nn.ConvTranspose1d(ch, ch, 4, stride=2, padding=1))
            self.dec.append(ConvBlock(ch * 2, rev[i + 1] if i + 1 < len(rev) else rev[-1], k=k))
        self.head = nn.Conv1d(chans[0], out, 1)
        self.drop = nn.Dropout(dropout)

    def forward(self, x):
        skips = []
        for e, dn in zip(self.enc, self.down):
            x = e(x)
            skips.append(x)
            x = dn(x)
        if self.use_tr:
            t = x.transpose(1, 2)
            t = self.tr(self.pos(t))
            x = t.transpose(1, 2)
        x = self.mid(self.drop(x))
        for u, d, s in zip(self.up, self.dec, reversed(skips)):
            x = u(x)
            if x.size(-1) != s.size(-1):
                x = nn.functional.pad(x, (0, s.size(-1) - x.size(-1)))
            x = d(torch.cat([x, s], 1))
        h = self.head(x)
        return h.squeeze(1) if self.out == 1 else h

    def encode(self, x):
        for e, dn in zip(self.enc, self.down):
            x = dn(e(x))
        if self.use_tr:
            x = self.tr(self.pos(x.transpose(1, 2))).transpose(1, 2)
        return self.mid(x)


class LSTMReg(nn.Module):
    """biLSTM regressor on 8x-downsampled features (prior-art style)."""

    def __init__(self, cin=3, hidden=128, nlayers=2):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv1d(cin, 32, 7, stride=2, padding=3), gn(32), nn.SiLU(),
            nn.Conv1d(32, 64, 7, stride=2, padding=3), gn(64), nn.SiLU(),
            nn.Conv1d(64, 64, 7, stride=2, padding=3), gn(64), nn.SiLU())
        self.lstm = nn.LSTM(64, hidden, nlayers, batch_first=True, bidirectional=True)
        self.head = nn.Linear(2 * hidden, 8)  # 8 samples per downsampled step

    def forward(self, x):
        n = x.size(-1)
        z = self.stem(x).transpose(1, 2)
        z, _ = self.lstm(z)
        y = self.head(z)                      # B,T/8,8
        y = y.reshape(y.size(0), -1)
        return y[:, :n]


class Classifier(nn.Module):
    def __init__(self, cin=3, nclass=6, use_tr=True):
        super().__init__()
        self.backbone = UNet1D(cin=cin, use_tr=use_tr)
        self.fc = nn.Linear(256, nclass)

    def forward(self, x):
        z = self.backbone.encode(x)       # B,C,T'
        z = z.mean(-1)
        return self.fc(z)


def build(name, cin, k=7, width=1.0, out=1):
    chans = tuple(int(round(c * width)) for c in (32, 64, 128, 256))
    if name == 'unet':
        return UNet1D(cin=cin, chans=chans, use_tr=False, k=k, out=out)
    if name == 'unett':
        return UNet1D(cin=cin, chans=chans, use_tr=True, k=k, out=out)
    if name == 'lstm':
        return LSTMReg(cin=cin)
    raise ValueError(name)
