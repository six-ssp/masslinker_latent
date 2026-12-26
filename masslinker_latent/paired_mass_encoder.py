"""Joint representation of two MassLinker readings of the same blood spectrum."""
import torch
from torch import nn
from torch.nn import functional as F


class SpectrumBranch(nn.Module):
    def __init__(self, membership):
        super().__init__()
        pathways, windows = membership.shape
        self.register_buffer("members", membership.to_sparse().coalesce(), persistent=False)
        self.register_buffer("size", membership.sum(1).clamp_min(1), persistent=False)
        self.windows = nn.Sequential(nn.Linear(3 * windows, 80), nn.LayerNorm(80), nn.GELU())
        self.pathways = nn.Sequential(nn.Linear(3 * pathways, 64), nn.LayerNorm(64), nn.GELU())
        self.extract = nn.Sequential(nn.Linear(148, 96), nn.LayerNorm(96), nn.GELU(), nn.Linear(96, 64))

    def forward(self, curves, hidden=None):
        area, rms = curves.unbind(-1)
        seen = rms > 0
        if hidden is not None:
            seen = seen & ~hidden
        count = seen.sum(1, keepdim=True).clamp_min(1)
        average = (rms * seen).sum(1, keepdim=True) / count
        relative = (rms - average).clamp(-6, 6) * seen
        shape = (area.abs() - rms).clamp(-6, 6) * seen
        visible = seen.float()
        local = torch.cat((visible, relative / 2, shape / 2), 1) / count.sqrt()
        def aggregate(x):
            return torch.sparse.mm(self.members, x.T.contiguous()).T
        detected = aggregate(visible)
        paths = torch.cat((detected / self.size, aggregate(relative) / detected.clamp_min(1),
                           aggregate(shape) / detected.clamp_min(1)), 1)
        technical = torch.cat((count.log()/6, average/8, (relative.square().sum(1, keepdim=True)/count).sqrt()/3,
                               (seen & (area < 0)).sum(1, keepdim=True)/count), 1)
        x = self.extract(torch.cat((self.windows(local), self.pathways(paths), technical), 1))
        return x.chunk(2, dim=1)


class PairedMassEncoder(nn.Module):
    """Preserve signal shared across the two fits and allow separate encoding-specific evidence."""
    def __init__(self, membership):
        super().__init__()
        self.corrected = SpectrumBranch(membership)
        self.historical = SpectrumBranch(membership)
        self.shared = nn.Sequential(nn.Linear(64, 48), nn.GELU(), nn.Linear(48, 32))
        self.decoder = nn.Linear(96, 4 * membership.shape[1])

    def encode(self, new, old, hidden_new=None, hidden_old=None):
        nc, npvt = self.corrected(new, hidden_new)
        oc, opvt = self.historical(old, hidden_old)
        shared = self.shared(torch.cat((nc, oc), 1))
        return torch.cat((shared, npvt, opvt), 1), nc, oc

    def forward(self, new, old):
        return self.encode(new, old)[0]

    def losses(self, new, old, studies, groups, generator):
        from masslinker_latent.serum_study_contrast import contrast_loss
        observed = [x[:, :, 1] > 0 for x in (new, old)]
        hidden = [torch.rand(mask.shape, generator=generator) < .30 for mask in observed]
        for mask, x in zip(hidden, (new, old)):
            # Sparse spectra retain their largest actually measured window as context.
            mask.scatter_(1, x[:, :, 1].argmax(1,keepdim=True), False)
        z, new_shared, old_shared = self.encode(new, old, *hidden)
        alignment = contrast_loss(new_shared, old_shared, studies, groups)
        predicted = self.decoder(z).reshape(len(new), 2, 2, -1)
        signal_losses, detection_losses = [], []
        for view, x in enumerate((new, old)):
            seen, mask = observed[view], hidden[view]
            rms = x[:, :, 1]
            reference = (rms*seen).sum(1,keepdim=True) / seen.sum(1,keepdim=True).clamp_min(1)
            target = (rms-reference).clamp(-6,6)
            use = mask & seen
            signal_error = F.smooth_l1_loss(predicted[:,view,0], target, reduction="none")
            signal_losses.append((signal_error*use).sum(1)/use.sum(1).clamp_min(1))
            detect_error = F.binary_cross_entropy_with_logits(predicted[:,view,1],seen.float(),reduction="none")
            absent = mask & ~seen
            detection_losses.append(.5*((detect_error*use).sum(1)/use.sum(1).clamp_min(1)
                                      +(detect_error*absent).sum(1)/absent.sum(1).clamp_min(1)))
        return torch.stack((alignment, torch.stack(signal_losses).mean(0), torch.stack(detection_losses).mean(0)))
