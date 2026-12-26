"""Class-conditional Student energy from all twenty W/C/B triples in a single spectrum."""
import torch
from torch import nn
from torch.nn import functional as F


def coordinates(raw):
    if raw.ndim!=3 or raw.shape[1:]!=(1828,60) or not torch.isfinite(raw).all():
        raise ValueError("A finite batch of 1828-by-60 spectra is required")
    w,c,b=raw.split(20,-1)
    return torch.stack([w.sign()*w.abs().log1p(),c/1800.,b.sign()*b.abs().log1p()],-1)


def routing(pathways):
    weights=torch.zeros(1828,32)
    for i,members in enumerate(pathways):
        weights[list(set(members)),i%32]+=1
    assert torch.all(weights.sum(1)>0)
    # A shared window contributes one total unit across all its pathway memberships.
    weights/=weights.sum(1,keepdim=True)
    return weights/weights.sum(0).clamp_min(1)


def source_statistics(x,y,route):
    store={k:[] for k in ("center","sd","loc","class_scale","seen","detect","route")}
    for j in range(0,1828,128):
        v=x[:,j:j+128]
        obs=v[:,:,:,0].ne(0).any(-1)
        m=obs.float()[:,:,None,None]
        cnt=m.sum(0)
        center=(v*m).sum(0)/cnt.clamp_min(1)
        var=((v-center).square()*m).sum(0)/cnt.clamp_min(1)
        sd=var.sqrt().maximum(v.new_tensor([.25,.025,.08]))
        norm=((v-center)/sd).clamp(-12,12)
        class_loc=[];class_scale=[];detect=[]
        pop=(norm.square()*m).sum(0)/cnt.clamp_min(1)
        for c in (0,1):
            k=m*(y==c)[:,None,None,None]
            nc=k.sum(0)
            loc=(norm*k).sum(0)/(nc+6)
            var=((norm-loc).square()*k).sum(0)
            dev=((var+6*(pop+loc.square()))/(nc+6)).sqrt().clamp(.35,3.5)
            class_loc.append(loc);class_scale.append(dev)
            detect.append((nc[:,0,0]+1)/((y==c).sum()+2))
        values=(center,sd,torch.stack(class_loc,1),torch.stack(class_scale,1),
                obs.float().mean(0),torch.stack(detect,1),route[j:j+128])
        for k,val in zip(store,values):
            store[k].append(val)
    return {k:torch.cat(v) for k,v in store.items()}


class StudentWindows(nn.Module):
    def __init__(self,reference,individual_scales):
        super().__init__()
        self.individual_scales=individual_scales
        for k,v in reference.items():
            self.register_buffer(k,v)
        self.location_offset=nn.Parameter(torch.zeros(2,20,3))
        self.log_scale=nn.Parameter(torch.zeros(2,20,3))
        self.correlation=nn.Parameter(torch.zeros(20,3))
        self.kernel_weight=nn.Parameter(torch.zeros(20))
        self.gain=nn.Parameter(torch.zeros(1828))
        self.detect_weight=nn.Parameter(torch.tensor(0.))
        self.head=nn.Sequential(nn.Linear(32,24),nn.GELU(),nn.Linear(24,1))
        # GELU(t) - GELU(-t) = t. Initialize a direct class-evidence path within the MLP.
        with torch.no_grad():
            self.head[0].weight[0].fill_(1/32.)
            self.head[0].weight[1].fill_(-1/32.)
            self.head[0].bias[:2].zero_()
            self.head[2].weight.mul_(.05);self.head[2].bias.zero_()
            self.head[2].weight[0,:2]=torch.tensor([1.,-1.])

    def window_contribution(self,values,ids):
        obs=values[:,:,:,0].ne(0).any(-1)
        x=((values-self.center[ids])/self.sd[ids]).clamp(-12,12)
        loc=self.loc[ids]+.5*self.location_offset.tanh()
        if self.individual_scales:
            signs=values.new_tensor([-1.,1.])[:,None,None]
            logs=self.class_scale[ids].log()+.5*(self.log_scale[0].tanh()+signs*self.log_scale[1].tanh())
        else:
            # Pooled scaling is already in x; the remaining multiplier is identical for both classes.
            shared=self.log_scale[0].tanh()+2*(self.seen[ids,None,None]-.5)*self.log_scale[1].tanh()
            logs=.5*shared[:,None,:,:]
        u=(x[:,:,None]-loc)*(-logs).exp()
        u1,u2,u3=u.unbind(-1)
        l21,l31,l32=(.35*self.correlation.tanh()).unbind(-1)
        distance=u1.square()+(u2+l21*u1).square()+(u3+l31*u1+l32*u2).square()
        energy=logs.sum(-1)+3.5*torch.log1p(distance/4.)
        evidence=((energy[:,:,0]-energy[:,:,1])*self.kernel_weight.softmax(0)).sum(-1)
        pr=self.detect[ids].clamp(.001,.999)
        sign_det=torch.where(obs,(pr[:,1]/pr[:,0]).log(),((1-pr[:,1])/(1-pr[:,0])).log())
        score=torch.where(obs,evidence,0.)+torch.sigmoid(self.detect_weight)*sign_det
        return (score*(1+.75*self.gain[ids].tanh()))@self.route[ids]

    def forward(self,x,ids=None):
        if ids is not None:
            z=self.window_contribution(x,ids)*(1828/len(ids))
        else:
            z=x.new_zeros(len(x),32)
            for subset in torch.arange(1828).split(160):
                z+=self.window_contribution(x[:,subset],subset)
        return self.head(z).flatten(),z

    @classmethod
    def restore(cls,path):
        packet=torch.load(path,weights_only=True,map_location="cpu")
        state=packet["state"]
        ref={k:state[k] for k in ("center","sd","loc","class_scale","seen","detect","route")}
        model=cls(ref,packet["individual"])
        model.load_state_dict(state)
        return model.eval(),packet
