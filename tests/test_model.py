import torch

from masslinker_latent.model import ModelConfig, PathwayLatentModel, masked_loss, sample_mask


def test_hidden_values_cannot_reach_latents(schema):
    torch.manual_seed(3)
    m=PathwayLatentModel(schema,ModelConfig(dim=32,heads=4,latent_tokens=4,pathway_layers=1,latent_layers=1,dropout=0)).eval()
    x=torch.randn(2,8,60)
    valid=torch.ones(2,8,dtype=torch.bool)
    masked=torch.zeros_like(valid)
    masked[:,0]=True
    changed=x.clone()
    changed[:,0]=123456
    a=m.encode(x,valid,torch.ones(2,dtype=torch.long),masked)
    b=m.encode(changed,valid,torch.ones(2,dtype=torch.long),masked)
    torch.testing.assert_close(a,b,rtol=0,atol=0)
    assert a.shape==(2,4,32)


def test_sparse_observation_and_mask_gradients(schema):
    m=PathwayLatentModel(schema,ModelConfig(dim=32,heads=4,latent_tokens=4,pathway_layers=1,latent_layers=1,dropout=0))
    x=torch.randn(2,8,60)
    valid=torch.zeros(2,8,dtype=torch.bool)
    valid[:,:2]=True
    mask=sample_mask(valid,.3)
    assert mask.sum().item()==2 and not (mask & ~valid).any()
    out=m(x,valid,torch.zeros(2,dtype=torch.long),mask)
    loss,*_=masked_loss(out['reconstruction'],x,mask)
    loss.backward()
    assert torch.isfinite(out['latents']).all()
    assert m.input_net[0].weight.grad is not None
    assert m.input_net[0].weight.grad.abs().sum()>0


def test_masked_reconstruction_can_overfit_small_batch(schema):
    torch.manual_seed(6)
    m=PathwayLatentModel(schema,ModelConfig(dim=32,heads=4,latent_tokens=4,pathway_layers=1,latent_layers=0,dropout=0))
    x=torch.randn(4,8,60)*.2
    valid=torch.ones(4,8,dtype=torch.bool)
    mask=sample_mask(valid,.3)
    polarity=torch.zeros(4,dtype=torch.long)
    optimizer=torch.optim.Adam(m.parameters(),lr=.005)
    losses=[]
    for _ in range(45):
        loss,*_=masked_loss(m(x,valid,polarity,mask)['reconstruction'],x,mask)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        losses.append(loss.item())
    assert losses[-1]<losses[0]*.3

