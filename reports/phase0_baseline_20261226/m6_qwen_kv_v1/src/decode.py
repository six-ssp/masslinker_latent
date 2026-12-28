"""Greedy decoding with native causal prefill of optional continuous slots."""
import torch
from masslinker_latent.llm.greedy import GreedyQwen3
from .base import check


class PrefixDecoder(GreedyQwen3):
    @torch.inference_mode()
    def run(self, prompts, prefix, limit, classes=None):
        self.prefix, self.classes, self.odds = prefix, classes, []
        check(max(map(len,prompts)) + limit + (0 if prefix is None else 32)
              <= self.capacity, 'prefix context')
        rows = self.generate(prompts, max_new_tokens=limit)
        odds = torch.cat(self.odds).cpu().tolist() if self.odds else None
        self.prefix, self.odds = None, []
        return rows, odds

    def _prefill(self, sequences):
        self.pos.zero_()
        self.token.zero_()
        for j in range(0,len(sequences),self.prefill):
            chunk = sequences[j:j+self.prefill]
            width = max(map(len,chunk))
            ids = torch.tensor([p + [0]*(width-len(p)) for p in chunk], device=self.device)
            lens = torch.tensor(list(map(len,chunk)),device=self.device)
            x = self.model.model.embed_tokens(ids)
            region = slice(j,j+len(chunk))
            if self.prefix is not None:
                x = torch.cat([self.prefix[region].to(x.dtype),x],dim=1)
                lens += self.prefix.shape[1]
            out = self.model.model(inputs_embeds=x, use_cache=True, return_dict=True)
            last = out.last_hidden_state[torch.arange(len(chunk),device=self.device),lens-1]
            logits = self.model.lm_head(last)
            self.token[region,0] = logits.argmax(-1)
            if self.classes is not None:
                # Two single-token words with identical context. Softmax terms cancel.
                selected = self.model.lm_head.weight[list(self.classes)].float()
                scores = last.float() @ selected.T
                self.odds.append(scores[:,0]-scores[:,1])
            self.pos[region,0] = lens
            for i,layer in enumerate(out.past_key_values.layers):
                self.cache[i,0,region,:,:x.shape[1]].copy_(layer.keys)
                self.cache[i,1,region,:,:x.shape[1]].copy_(layer.values)
            del out


@torch.inference_mode()
def synthetic(engine):
    prompts = [[45,12,456],[67,22,27,224,22]]
    prefix = torch.zeros((2,32,4096), device=engine.device, dtype=torch.bfloat16)
    prefix[1] = .01
    r, delta = engine.run(prompts,prefix,5,(31289,25869))
    for i,p in enumerate(prompts):
        x = engine.model.model.embed_tokens(torch.tensor([p],device=engine.device))
        out = engine.model.model(inputs_embeds=torch.cat([prefix[i:i+1],x],dim=1),
                                 use_cache=False).last_hidden_state[0,-1]
        logits = engine.model.lm_head(out)
        z = engine.model.lm_head.weight[[31289,25869]].float() @ out.float()
        check(abs(delta[i]-float(z[0]-z[1])) < .7, 'log odds check')
        check(len(r[i][0]) and float(logits.max()-logits[r[i][0][0]]) < .75, 'greedy check')
