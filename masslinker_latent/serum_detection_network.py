"""A neural bottleneck for measured spectral signal and acquisition coverage."""
import numpy as np
from scipy.stats import rankdata
import torch
from torch import nn
from masslinker_latent.serum_denoising_encoder import descriptors


def peak_shape(wcb, present):
    """Absolute-magnitude chromatogram centroid and spread in normalized scan time."""
    times = (np.arange(96) + .5) * (1800 / 96)
    result = np.zeros((*present.shape, 2), np.float32)
    for i, mask in enumerate(present):
        if not mask.any():
            continue
        w, c, b = np.split(wcb[i,mask].astype(np.float64), 3, axis=1)
        functions = np.exp(-.5 * np.square((times-c[:,:,None])/np.where(b>0,b,1.)[:,:,None]))
        magnitude = np.abs(np.einsum("gc,gct->gt",w,functions))
        mass = magnitude.sum(1)
        weight = magnitude/mass[:,None].clip(1e-22)
        center = weight@times
        width = np.sqrt(np.sum(weight*np.square(times-center[:,None]),axis=1))
        result[i,mask,0] = np.where(mass>0, center/1800., .5)
        result[i,mask,1] = width/1800.
    return result


def membership_init(incidence):
    rng = np.random.default_rng(836)
    atoms = rng.standard_normal((incidence.shape[0],12)).astype(np.float32)
    membership = incidence.T.tocsr()
    scale = np.sqrt(np.asarray(membership.sum(axis=1)).ravel().clip(1))[:,None]
    return np.asarray((membership@atoms)/scale,dtype=np.float32)


def measure(curves, shape, band, channel_map, pretrained, center, scale):
    """Five molecule-level channels, independent blood embeddings and per-mass-bin coverage."""
    n,w = curves.shape[:2]
    x = np.zeros((n,5,w),np.float32)
    global_stats = np.zeros((n,10 + int(band.max()+1)),np.float32)
    for i in range(n):
        area, signal = curves[i].T
        mask = signal>0
        values = signal[mask]
        if not len(values):
            continue
        order = rankdata(values)/len(values)
        center_rt, width = shape[i,mask].T
        # Normalization only within the current specimen, before learned pooling.
        x[i,0,mask] = 2*order-1
        x[i,1,mask] = np.tanh((values-np.median(values))/2)
        x[i,2,mask] = np.tanh((area[mask]-values)/3)
        x[i,3,mask] = 2*center_rt-1
        x[i,4,mask] = 4*width
        # Scale preserves the average over detected windows without treating missing values as weak.
        x[i] /= len(values)
        global_stats[i,:10] = [np.log1p(len(values)),*np.quantile(values,[.1,.25,.5,.75,.9]),
                                *np.quantile(center_rt,[.25,.5,.75]),np.median(width)]
        global_stats[i,10:] = np.log1p(np.bincount(band[mask],minlength=int(band.max()+1)))
    base = torch.from_numpy(descriptors(curves,channel_map))
    with torch.inference_mode():
        code = pretrained(((base-center)/scale).clamp(-8,8))
    return torch.from_numpy(x), code, torch.from_numpy(global_stats)


def perturb(curves, shape, band, seeds, severity):
    """Thin weak detections, drop a short mass band and perturb measured gain/RT."""
    result = curves.copy()
    changed_shape = shape.copy()
    for i,seed in enumerate(seeds):
        rng = np.random.default_rng(int(seed))
        mask = curves[i,:,1]>0
        if not mask.any():
            continue
        values = curves[i,mask,1]
        ranks = rankdata(values)/len(values)
        idx = np.flatnonzero(mask)
        power = severity * rng.uniform(.5,1.)
        loss_prob = power*(.12+.63*np.square(1-ranks))
        remove = rng.random(len(idx))<loss_prob
        take_band = int(rng.integers(0,int(band.max()+1)))
        remove |= (band[idx]==take_band) & (rng.random(len(idx))<.5*power)
        # A sparse source sample always keeps one of its actually measured signals.
        remove[np.argmax(values)] = False
        result[i,idx[remove]] = 0
        kept = idx[~remove]
        gain = np.exp(rng.uniform(-.55,.55)*power)
        v = result[i,kept]
        result[i,kept] = np.sign(v)*np.log1p(gain*np.expm1(np.abs(v)))
        changed_shape[i,kept,0] = (changed_shape[i,kept,0]+rng.uniform(-.035,.035)*power).clip(0,1)
        changed_shape[i,kept,1] *= np.exp(rng.uniform(-.15,.15)*power)
    return result, changed_shape


class DetectionNetwork(nn.Module):
    """The classifier receives 24 signal and 8 acquisition coordinates."""
    def __init__(self, membership, signal_center, signal_scale, cov_center, cov_scale):
        super().__init__()
        self.windows = nn.Parameter(torch.as_tensor(membership).clone())
        self.register_buffer("signal_center",signal_center)
        self.register_buffer("signal_scale",signal_scale)
        self.register_buffer("cov_center",cov_center)
        self.register_buffer("cov_scale",cov_scale)
        self.signal = nn.Sequential(nn.Linear(5*membership.shape[1]+32,64),nn.LayerNorm(64),
                                    nn.GELU(),nn.Dropout(.15),nn.Linear(64,24),nn.LayerNorm(24))
        self.coverage = nn.Sequential(nn.Linear(len(cov_center),16),nn.GELU(),nn.Linear(16,8))
        self.head = nn.Sequential(nn.Linear(32,24),nn.GELU(),nn.Dropout(.12),nn.Linear(24,1))

    def forward(self, channels, code, stats):
        pooled = (channels@self.windows).flatten(1)
        signal = torch.cat((pooled,code),dim=1)
        biol = self.signal(((signal-self.signal_center)/self.signal_scale).clamp(-6,6))
        acq = self.coverage(((stats-self.cov_center)/self.cov_scale).clamp(-5,5))
        z = torch.cat((biol,acq),dim=1)
        return self.head(z)[:,0],z
