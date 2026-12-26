"""FP32 export of training-fitted PCA coordinates for relative curve inputs."""
import numpy as np
import torch


@torch.no_grad()
def encode_relative_pca(relative, polarity, state, batch_size=32):
    x=np.asarray(relative);p=np.asarray(polarity)
    mean,scale,center,components=[torch.as_tensor(state[k],dtype=torch.float32) for k in ['mean','scale','center','components']]
    if x.ndim!=3 or x.shape[1:]!=tuple(mean.shape[1:]) or p.shape!=(len(x),) or not np.isin(p,[0,1]).all():
        raise ValueError('Compatible curve rows and explicit polarity0/1 required')
    if not np.isfinite(x).all() or any(not torch.isfinite(v).all() for v in [mean,scale,center,components]) or (scale<1).any():
        raise ValueError('Finite PCA inputs and training-only scale>=1 required')
    if type(batch_size)!=int or batch_size<1:raise ValueError('Positive batch size required')
    result=[]
    for start in range(0,len(x),batch_size):
        values=torch.tensor(np.array(x[start:start+batch_size]),dtype=torch.float32)
        pol=torch.tensor(p[start:start+batch_size],dtype=torch.long)
        z=(((values-mean[pol])/scale[pol]).flatten(1)-center)@components.T
        result.append(z.numpy().astype(np.float64))
    return np.concatenate(result)
