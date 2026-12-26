"""Sample-conditioned query residuals for curve->pathway->latent aggregation.

Distinct windows have learned signed feature projections. Their pathway sums
seed local queries; a learned signed pathway-axis projection seeds latent
queries. All routes sanitize hidden windows before normalization. The decoder
still receives latent tokens and window IDs only. This is a candidate to test,
not a claim of learned biological utility or guaranteed information retention.
"""
import math
import torch
from torch import nn
from .curve_pathway_difference import CurvePathwayModel


class SeededCurvePathwayModel(CurvePathwayModel):
    def __init__(self,schema,mean,scale,config=None,seed_projection_seed=7301):
        super().__init__(schema,mean,scale,config)
        d=self.config.dim;p=len(schema['pathways']);t=self.config.latent_tokens
        if t>p:raise ValueError('Seeded latent projection requires tokens<=pathways')
        generator=torch.Generator(device='cpu').manual_seed(seed_projection_seed)
        self.window_seed_projection=nn.Parameter(torch.randn(self.n_signals,2,d,generator=generator)/math.sqrt(2))
        # Orthonormal rows avoid initializing all latent queries as the same
        # pathway average. These coefficients remain trainable.
        q,_=torch.linalg.qr(torch.randn(p,t,generator=generator),mode='reduced')
        self.latent_seed_projection=nn.Parameter(q.T.contiguous())

    def encode_pathways(self,x,valid,polarity,masked=None):
        if x.ndim!=3 or x.shape[1:]!=(self.n_signals,2):raise ValueError('Schema-ordered window curves required')
        if valid.shape!=x.shape[:2] or valid.dtype!=torch.bool:raise ValueError('Boolean observation mask required')
        if masked is None:masked=torch.zeros_like(valid)
        if masked.shape!=valid.shape or masked.dtype!=torch.bool:raise ValueError('Boolean whole-window mask required')
        b=len(x);d=self.config.dim;hidden=masked|~valid
        visible=x.masked_fill(hidden[...,None],0)
        normalized=self.normalize(visible,polarity).masked_fill(hidden[...,None],0)
        signed=torch.einsum('bnf,nfd->bnd',normalized,self.window_seed_projection)
        h=self.input_net(normalized)
        h=torch.where(hidden[...,None],self.mask_token,h)
        h=h+self.signal_id+self.polarity(polarity)[:,None,:]
        local=h[:,self.pathway_indices]
        allow=valid[:,self.pathway_indices]&self.pathway_present[None]
        observed=(~hidden)[:,self.pathway_indices]&self.pathway_present[None]
        projected=signed[:,self.pathway_indices]*observed[...,None]
        # Normalize by fixed pathway degree. Masking cannot expose hidden values
        # through a magnitude-dependent denominator.
        degree=self.pathway_present.sum(-1).clamp_min(1).to(normalized.dtype)
        seed=projected.sum(2)/degree.sqrt()[None,:,None]
        p,length=self.pathway_indices.shape
        local=local.reshape(b*p,length,d);allow=allow.reshape(b*p,length)
        local=torch.cat([local,self.null_token.expand(b*p,1,d)],dim=1)
        allow=torch.cat([allow,~allow.any(-1,keepdim=True)],dim=1)
        query=(self.pathway_query[None]+seed).reshape(b*p,1,d)
        hpath=self.local(query,local,allow).reshape(b,p,d)
        for layer in self.pathway_blocks:hpath=layer(hpath,hpath)
        return hpath

    def encode_pathway_latents(self,hpath):
        seed=torch.einsum('tp,bpd->btd',self.latent_seed_projection,hpath)
        z=self.latent_cross(self.latent_query[None]+seed,hpath)
        for layer in self.latent_blocks:z=layer(z,z)
        return self.norm(z)
