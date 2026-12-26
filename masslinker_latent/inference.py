"""Small downstream interface, independent of training manifests and labels."""
import numpy as np
import torch
from torch import nn

from .data import read_encoded, transform_rbf
from .model import ModelConfig, PathwayLatentModel
from .train import device_and_amp, load_checkpoint


class LatentEncoder:
    def __init__(self, checkpoint, device="auto"):
        ckpt = load_checkpoint(checkpoint)
        self.schema, self.norm, self.classes = ckpt['schema'], ckpt['normalizer'], ckpt['classes']
        self.device, self.amp, _, _ = device_and_amp({**ckpt['train_config'], 'device':device})
        self.model = PathwayLatentModel(self.schema, ModelConfig(**ckpt['model_config'])).to(self.device).eval()
        self.model.load_state_dict(ckpt['model'])
        self.head = None
        if ckpt['head'] is not None:
            self.head = nn.Linear(self.model.config.dim,len(self.classes)).to(self.device).eval()
            self.head.load_state_dict(ckpt['head'])

    @torch.no_grad()
    def encode_file(self, path, polarity):
        if polarity not in {'positive','negative'}:
            raise ValueError('Explicit positive/negative polarity required')
        x, valid = read_encoded(path,self.schema)
        x = ((transform_rbf(x)-self.norm['mean'])/self.norm['std']).astype(np.float32)
        x[~valid]=0
        with self.amp():
            out=self.model(torch.from_numpy(x)[None].to(self.device),
                           torch.from_numpy(valid)[None].to(self.device),
                           torch.tensor([int(polarity=='positive')],device=self.device),reconstruct=False)
            result={'latents':out['latents'][0].float().cpu().numpy(),
                    'pooled':out['pooled'][0].float().cpu().numpy()}
            if self.head is not None:
                probabilities=self.head(out['pooled']).float().softmax(-1)[0].cpu().tolist()
                result['class_probabilities']={name:probabilities[i] for name,i in self.classes.items()}
        return result
