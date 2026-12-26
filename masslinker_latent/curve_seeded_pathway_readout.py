"""Frozen curve/pathway representations for common source-grouped linear probes."""
import numpy as np
import torch
from .curve_seeded_pathway import SeededCurvePathwayModel as CurvePathwayModel
from .model import ModelConfig
from .train import load_checkpoint
from .weighted_curve_pca import project

BASELINES=['raw_RBF','full_curves','normalized_full_curves','PCA256','PCA1024']
ENCODERS=['random_initial','reconstruction_control','sample_difference']
METHODS=BASELINES+[f'{name}_{readout}' for name in ENCODERS for readout in ['flat','pooled']]


def normalization_control(curves,polarity,mean,scale):
    x=np.asarray(curves,dtype=np.float32);p=np.asarray(polarity)
    if x.ndim!=3 or x.shape[2]!=2 or p.shape!=(len(x),) or p.dtype!=np.int64 or not np.isin(p,[0,1]).all():
        raise ValueError('Schema-ordered curves with explicit integer polarity required')
    if mean.shape!=(2,*x.shape[1:]) or scale.shape!=mean.shape or (scale<1).any():raise ValueError('Frozen normalizer shape/scale mismatch')
    if not all(np.isfinite(v).all() for v in [x,mean,scale]):raise ValueError('Finite curves and normalizer required')
    return ((x-mean[p])/scale[p]).reshape(len(x),-1).astype(np.float32)


def encoder_from(path,schema,mean,scale):
    saved=load_checkpoint(path)
    if saved['format'] not in {'curve_seeded_pathway_encoder_v1','curve_seeded_pathway_training_v1'} or saved['stage']!='pretrain' or saved['classes']!={} or saved['schema_id']!=schema['schema_id']:
        raise ValueError('Unsupervised matching-schema curve encoder required')
    model=CurvePathwayModel(schema,mean,scale,ModelConfig(**saved['model_config']))
    model.load_state_dict(saved['model']);model.eval()
    np.testing.assert_array_equal(model.mean.numpy(),mean.astype(np.float32))
    np.testing.assert_array_equal(model.scale.numpy(),scale.astype(np.float32))
    if not all(torch.isfinite(v).all() for v in model.state_dict().values()):raise ValueError('Nonfinite encoder')
    return model


@torch.inference_mode()
def encode_frozen(model,curves,polarity,batch_size=4):
    if model.training or any(p.device.type!='cpu' for p in model.parameters()):raise ValueError('Frozen CPU eval model required')
    x=np.asarray(curves,dtype=np.float32);p=np.asarray(polarity,dtype=np.int64)
    if x.shape!=(len(x),model.n_signals,2) or p.shape!=(len(x),) or not len(x) or not np.isfinite(x).all() or not np.isin(p,[0,1]).all():
        raise ValueError('Aligned finite clinical curves and polarity required')
    if type(batch_size)is not int or batch_size<1:raise ValueError('Positive batch size required')
    flat=[];pooled=[]
    for start in range(0,len(x),batch_size):
        values=torch.from_numpy(x[start:start+batch_size]);pole=torch.from_numpy(p[start:start+batch_size])
        valid=torch.ones(values.shape[:2],dtype=torch.bool)
        latent=model.encode(values,valid,pole)
        assert latent.shape==(len(values),model.config.latent_tokens,model.config.dim) and torch.isfinite(latent).all()
        flat.append(latent.flatten(1).numpy().copy());pooled.append(latent.mean(1).numpy().copy())
    return {'flat':np.concatenate(flat),'pooled':np.concatenate(pooled)}


def nonneural_controls(raw,curves,polarity,mean,scale,pca):
    normalized=normalization_control(curves,polarity,mean,scale)
    np.testing.assert_array_equal(pca['mean'],mean);np.testing.assert_array_equal(pca['scale'],scale)
    values={'raw_RBF':raw,'full_curves':curves.reshape(len(curves),-1),'normalized_full_curves':normalized,
            'PCA256':project(normalized,pca,256),'PCA1024':project(normalized,pca,1024)}
    if any(a.ndim!=2 or len(a)!=len(curves) or not np.isfinite(a).all() for a in values.values()):raise ValueError('Invalid control features')
    return values
