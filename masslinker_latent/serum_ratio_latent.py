"""Source-trained latent made of reproducible within-serum abundance contrasts."""
import numpy as np


def nodes(curves, membership):
    signal = np.asarray(curves[...,1],dtype=np.float32)
    seen = signal>0
    counts = (membership @ seen.T.astype(np.float32)).T
    path_mean = (membership @ signal.T).T / np.maximum(counts,1)
    global_mean = signal.sum(axis=1)/np.maximum(seen.sum(axis=1),1)
    return np.column_stack([signal,path_mean,global_mean]).astype(np.float32)


def encode_ratios(values,y,train,held):
    """Learn ordered ratios with consistent sign across independent source halves.

    Entries use log(1+RMS), so differences approximate log ratios at higher intensities.
    A pathway node is the average over detected members. A pair needs both nodes detected.
    """
    if set(train)&set(held) or set(y[train])!={0,1}:
        raise ValueError("Disjoint source and prediction samples with binary source labels required")
    fit = values[train]
    seen = fit>0
    prevalence = seen.mean(0)
    mean = fit.sum(0)/seen.sum(0).clip(1)
    spread = np.sqrt(np.maximum((fit**2).sum(0)/seen.sum(0).clip(1)-mean**2,0))
    # Choose candidates by reproducibility and variability in source samples, independent of labels.
    available = (prevalence>=.45) & (spread>.02)
    quality = np.minimum(spread,3)*np.sqrt(prevalence)
    groups = []
    for start,stop in [(0,1828),(1828,values.shape[1]-1)]:
        ids = np.flatnonzero(available[start:stop])+start
        groups.extend(sorted(ids,key=lambda j:(-quality[j],j))[:48])
    groups.append(values.shape[1]-1)
    left,right = np.triu_indices(len(groups),1)
    if not len(left):
        return [np.zeros((len(i),1)) for i in (train,held)], [np.zeros((len(i),1)) for i in (train,held)], []
    left,right = np.array(groups)[left],np.array(groups)[right]
    def measured(ids):
        a,b = values[ids][:,left],values[ids][:,right]
        mask = (a>0)&(b>0)
        return a-b,mask
    x,m = measured(train)
    t,mt = measured(held)
    count = m.sum(0)
    mean = (x*m).sum(0)/count.clip(1)
    sd = np.sqrt(np.maximum((np.square(x-mean)*m).sum(0)/count.clip(1),0)).clip(.20)
    x = (np.clip((x-mean)/sd,-4,4)*m).astype(np.float32)
    t = (np.clip((t-mean)/sd,-4,4)*mt).astype(np.float32)
    labels = y[train]
    generator = np.random.default_rng(42)
    effects = []
    for _ in range(4):
        halves = [np.array_split(generator.permutation(np.flatnonzero(labels==v)),2) for v in (0,1)]
        for i in range(2):
            normal,case = halves[0][i],halves[1][i]
            effects.append(x[case].mean(0)-x[normal].mean(0))
    effects = np.array(effects)
    sign = np.sign(effects.mean(0))
    quality = np.maximum(0,np.quantile(sign*effects,.125,axis=0))*np.sqrt(count/len(train))
    # Limit repeated use of a single analyte or pathway in the learned coordinates.
    use = np.zeros(values.shape[1],dtype=int)
    keep = []
    for i in np.argsort(-quality,kind="stable"):
        if quality[i]<=0 or len(keep)==32:
            break
        if use[left[i]]<3 and use[right[i]]<3:
            keep.append(i)
            use[[left[i],right[i]]] += 1
    if not keep:
        return (x,t), (np.zeros((len(x),1)),np.zeros((len(t),1))), []
    # A continuous signed coordinate can be computed one patient at a time with the source references.
    specs = [dict(left=int(left[i]),right=int(right[i]),center=mean[i].item(),
                  scale=sd[i].item(),orientation=sign[i].item(),stability=quality[i].item()) for i in keep]
    return (x,t), (x[:,keep]*sign[keep],t[:,keep]*sign[keep]), specs
