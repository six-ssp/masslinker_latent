"""Training-subject-only repeat reliability with within-batch variance estimates.

Descriptive reliability weights, not calibrated uncertainty or biological
absence probabilities. Unknown components never become numerical zero data.
"""
import numpy as np

INTENSITY_COMPONENTS=tuple(range(5))+tuple(range(8,24))


def fit_repeat_reliability(values,known,batches,*,minimum_subjects=4,shrink_dof=20.,floor=.25):
    """Fit on S subjects × 3 repeats × W windows × 32 component packets.

    For each component and batch, use subjects observed in all three repeats.
    Subject-mean variability is centered separately within batch, then pooled.
    Both variance terms use identical batch (eligible subjects minus one)
    weights, including unequal complete-repeat counts caused by missingness.
    Var(subject means) minus Var(within subject)/3 estimates stable variance.
    Reliability is shrunk toward weight 1; even estimated zero reliability
    retains the declared positive floor. Caller must pass training subjects only.
    """
    x=np.asarray(values,dtype=np.float64);k=np.asarray(known);b=np.asarray(batches)
    if (x.ndim!=4 or x.shape[1]!=3 or x.shape[-1]!=32 or k.shape!=x.shape or k.dtype!=bool
            or b.shape!=(len(x),) or len(x)<1):raise ValueError('Aligned subject/three-repeat/window/32 components required')
    if minimum_subjects<2 or shrink_dof<=0 or not 0<floor<=1:raise ValueError('Invalid declared shrinkage settings')
    if not np.isfinite(x[k]).all():raise ValueError('Known intensities must be finite')
    clean=np.where(k,x,0.);complete=k.all(1)
    mean=clean.mean(1);within=((clean-mean[:,None])**2).sum(1)/2.
    shape=x.shape[2:];within_sum=np.zeros(shape);between_ss=np.zeros(shape);subjects=np.zeros(shape,np.int64);dof=np.zeros(shape,np.int64)
    group_counts={}
    for batch in sorted(set(b.tolist())):
        selected=b==batch;good=complete[selected];n=good.sum(0);eligible=n>=minimum_subjects
        center=(mean[selected]*good).sum(0)/np.maximum(n,1)
        centered=np.where(good,mean[selected]-center,0.)
        between_ss+=np.where(eligible,(centered**2).sum(0),0.)
        within_sum+=np.where(eligible,(within[selected]*good).sum(0)*(n-1)/np.maximum(n,1),0.)
        subjects+=np.where(eligible,n,0);dof+=np.where(eligible,n-1,0)
        group_counts[str(batch)]=int(selected.sum())
    within_variance=within_sum/np.maximum(dof,1)
    subject_mean_variance=between_ss/np.maximum(dof,1)
    stable_variance=np.maximum(subject_mean_variance-within_variance/3.,0.)
    total=stable_variance+within_variance
    intensity=np.zeros(shape,bool);intensity[:,INTENSITY_COMPONENTS]=True
    fitted=(dof>0)&(total>0)&intensity
    rho=np.divide(stable_variance,total,out=np.zeros(shape),where=total>0)
    strength=dof/(dof+shrink_dof)
    weights=np.where(fitted,1-strength+strength*(floor+(1-floor)*rho),1.)
    if not np.isfinite(weights).all() or (weights<floor-1e-12).any() or (weights>1+1e-12).any():raise FloatingPointError('Invalid reliability weights')
    return dict(weights=weights.astype(np.float32),fitted=fitted,pooled_subjects=subjects,between_dof=dof,
                stable_variance=stable_variance,within_variance=within_variance,reliability=rho),dict(
        format='within_batch_repeat_reliability_v2',within_pooling='same batch n_minus_one weights as subject-mean variance',training_subjects=len(x),batch_subject_counts=group_counts,
        minimum_subjects=minimum_subjects,shrink_dof=shrink_dof,floor=floor,intensity_components=list(INTENSITY_COMPONENTS),
        fitted_components=int(fitted.sum()),unfitted_weight=1.,
        limitations='Complete-repeat selection can depend on signal. Within-batch centering does not remove within-batch acquisition-order effects. Descriptive variance components, not a calibrated precision or causal biological reliability estimate. No component is dropped.')


def pairwise_component_distance(query,query_known,target,target_known,weights,*,minimum_common=16):
    """Weighted RMS on jointly known coordinates; invalid pairs remain infinite.

    The same observed intersection is used for weighted and unweighted controls.
    Different pairs can have different support; report counts rather than claim
    that this is a fixed Euclidean metric. Unknown values are never imputed.
    """
    q=np.asarray(query,np.float64);t=np.asarray(target,np.float64);qk=np.asarray(query_known);tk=np.asarray(target_known);w=np.asarray(weights,np.float64)
    if (q.ndim!=2 or t.ndim!=2 or q.shape[1]!=t.shape[1] or qk.shape!=q.shape or tk.shape!=t.shape
            or qk.dtype!=bool or tk.dtype!=bool or w.shape!=(q.shape[1],) or minimum_common<1):raise ValueError('Invalid pairwise input shapes')
    if not np.isfinite(q[qk]).all() or not np.isfinite(t[tk]).all() or not np.isfinite(w).all() or not (w>0).all():raise ValueError('Finite known values and positive weights required')
    common=qk[:,None,:]&tk[None,:,:];count=common.sum(-1)
    cleanq=np.where(qk,q,0.);cleant=np.where(tk,t,0.)
    difference=np.where(common,cleanq[:,None,:]-cleant[None,:,:],0.)
    denominator=(common*w).sum(-1)
    square=(difference**2*w).sum(-1)/np.maximum(denominator,np.finfo(float).tiny)
    distance=np.where(count>=minimum_common,np.sqrt(square),np.inf)
    return distance,count


def retrieval_scores(distance):
    """Diagonal is the correct identity; failures count as zero, not exclusions."""
    d=np.asarray(distance,np.float64)
    if d.ndim!=2 or d.shape[0]!=d.shape[1] or len(d)<2 or np.isnan(d).any() or (d<0).any():raise ValueError('Square nonnegative distances with at least two candidates required')
    result=[]
    for i in range(len(d)):
        finite=np.isfinite(d[i]);true_valid=bool(finite[i]);credit=0.;rank=float(len(d));ties=0
        if finite.any():
            minimum=d[i,finite].min();near=finite&np.isclose(d[i],minimum,rtol=1e-10,atol=1e-12);ties=int(near.sum())
            credit=float(near[i])/ties
            if true_valid:
                equal=finite&np.isclose(d[i],d[i,i],rtol=1e-10,atol=1e-12)
                rank=float(((d[i]<d[i,i])&~equal).sum()+.5*(equal.sum()+1))
        result.append(dict(top1_credit=credit,true_rank=rank,true_pair_valid=true_valid,valid_candidates=int(finite.sum()),nearest_ties=ties))
    return result
