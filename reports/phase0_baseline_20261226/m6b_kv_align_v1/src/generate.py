"""Matched B2 arms. Always prefill 4 × 712, then decode 40 lanes greedily."""
import hashlib
import time

import torch

from masslinker_latent.llm.greedy import GreedyQwen3
from reports.phase0_baseline_20261226.m6_qwen_kv_v1.src.base import (
    check, encode, read, store)
from .align import pad
from .bcards import ARMS

WIDTH, SIZE, PREFILL, CAPACITY, LIMIT = 712, 40, 4, 1152, 384


def digest(pairs, tasks):
    return hashlib.sha256(encode([pairs, tasks]).encode()).hexdigest()


def right_pad(sequences, soft, width=WIDTH):
    lens = list(map(len, sequences))
    check(soft in (0, 8) and min(lens) > 0 and max(lens)+soft <= width, 'fixed width')
    return [p + [0]*(width-soft-len(p)) for p in sequences], [n+soft for n in lens]


class Fixed(GreedyQwen3):
    def _prefill(self, sequences):
        check(len(sequences) == self.batch_size and self.batch_size % self.prefill == 0,
              'incomplete fixed batch')
        self.pos.zero_()
        self.token.zero_()
        m = self.model.model
        soft = self.prefix.shape[1]
        for start in range(0, self.batch_size, self.prefill):
            s = slice(start, start+self.prefill)
            ids, lengths = right_pad(sequences[s], soft)
            lens = torch.tensor(lengths, device=self.device)
            emb = m.embed_tokens(torch.tensor(ids, device=self.device))
            z = torch.cat([self.prefix[s].to(emb.dtype), emb], dim=1)
            check(z.shape[:2] == (self.prefill, WIDTH), 'prefill geometry')
            out = m(inputs_embeds=z, use_cache=True, return_dict=True)
            final = out.last_hidden_state[torch.arange(self.prefill, device=self.device), lens-1]
            self.token[s, 0] = self.model.lm_head(final).argmax(-1)
            self.pos[s, 0] = lens
            for i, layer in enumerate(out.past_key_values.layers):
                self.cache[i, 0, s, :, :WIDTH].copy_(layer.keys)
                self.cache[i, 1, s, :, :WIDTH].copy_(layer.values)
            del out

    def verify(self, width):
        # A synthetic prompt, no empirical answers. Test cached decoding against
        # full causal forwards, allowing BF16 ties near the top logit.
        row = [15, 47, 370, 51]
        self.prefix = torch.zeros((SIZE, width, 4096), device=self.device)
        if width:
            self.prefix[:, 0, 7] = .01
        out = self.generate([row]*SIZE, max_new_tokens=4)
        check(len(set(tuple(ids) for ids, _ in out)) == 1, 'synthetic batch discrepancy')
        generated = out[0][0]
        check(len(generated) > 0, 'synthetic prompt')
        for j, token in enumerate(generated):
            ids = torch.tensor([row+generated[:j]], device=self.device)
            x = self.model.model.embed_tokens(ids)
            x = torch.cat([self.prefix[:1].to(x.dtype), x], dim=1)
            h = self.model.model(inputs_embeds=x, use_cache=False).last_hidden_state[0, -1]
            s = self.model.lm_head(h)
            check(float(s.max()-s[token]) < .8, 'cache discrepancy')


@torch.inference_mode()
def run(model, tok, project, data, tasks, out, lock, weights):
    from .fit import event, prefix
    tag = out.name
    bank = torch.from_numpy(data['real']).cuda()
    engine = Fixed(model, SIZE, CAPACITY, PREFILL)
    engine.capture()
    engine.verify(0 if project is None else 8)
    rows = []
    for arm in ARMS:
        group = [t for t in tasks if t[1] == arm]
        check([t[0] for t in group] == data['test'].tolist(), 'held order')
        elapsed = 0.
        for start in range(0, len(group), SIZE):
            part = group[start:start+SIZE]
            path = out/f'{arm}_{start:04}.json'
            if not path.exists():
                torch.cuda.synchronize()
                before = time.monotonic()
                batch = pad(part, SIZE)
                engine.prefix = prefix(project, bank, [i for _, _, i, _ in batch])
                generated = engine.generate([t[3] for t in batch], max_new_tokens=LIMIT)
                torch.cuda.synchronize()
                dt = time.monotonic()-before
                results = []
                for (i, a, _, _), (ids, ended) in zip(part, generated[:len(part)], strict=True):
                    text = tok.decode(ids, skip_special_tokens=False, clean_up_tokenization_spaces=False)
                    results.append([i, a, text, ended])
                store(path, dict(lock=lock, weights=weights, rows=results, seconds=dt))
            batch_info = read(path)
            check(batch_info['lock'] == lock and batch_info['weights'] == weights, 'resume')
            check([r[:2] for r in batch_info['rows']] == [[i,a] for i,a,_,_ in part], 'order')
            rows.extend(batch_info['rows'])
            elapsed += batch_info['seconds']
        event('arm', tag=tag, arm=arm, n=len(group), seconds=elapsed)
    check(len(rows) == 1086, 'six arms')
    if project is None:
        by_arm = {a:[row[2:] for row in rows if row[1] == a] for a in ARMS}
        check(by_arm['B1'] == by_arm['B2'] == by_arm['B3'], 'text control discrepancy')
    return store(out/'predictions.json', rows), len(rows)
