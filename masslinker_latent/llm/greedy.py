"""Greedy Qwen3 decoding. No output grammar, forced keys or evidence copying.

Prefill uses native causal attention with right padding. Only cache slots up to
the current sequence length can be read. During one-token decoding, the group
of queries sharing a KV head becomes the query axis of a non-causal SDPA call.
"""
import torch
import torch.nn.functional as F
from transformers.models.qwen3.modeling_qwen3 import apply_rotary_pos_emb


class GreedyQwen3:
    def __init__(self, model, batch_size=112, capacity=1312, prefill=8):
        cfg = model.config
        if (cfg.model_type != "qwen3" or cfg.use_sliding_window or model.training
                or cfg.num_attention_heads % cfg.num_key_value_heads):
            raise ValueError("expected an eval-mode full-attention Qwen3 model")
        self.device = model.lm_head.weight.device
        self.model = model
        self.batch_size = batch_size
        self.prefill = prefill
        self.capacity = capacity
        self.heads, self.kv = cfg.num_attention_heads, cfg.num_key_value_heads
        self.width = cfg.head_dim
        self.group = self.heads // self.kv
        self.positions = torch.arange(capacity, device=self.device)
        self.cache = torch.zeros(
            len(model.model.layers), 2, batch_size, self.kv, capacity, self.width,
            device=self.device, dtype=model.lm_head.weight.dtype)
        self.token = torch.zeros(batch_size, 1, device=self.device, dtype=torch.long)
        self.pos = torch.zeros_like(self.token)
        self.graph = None

    def _step(self):
        m = self.model.model
        x = m.embed_tokens(self.token)
        cos, sin = m.rotary_emb(x, self.pos)
        bs = self.batch_size
        valid = self.positions[None, :] <= self.pos
        mask = x.new_zeros(valid.shape).masked_fill_(~valid, float("-inf"))[:, None, None]
        slot = self.pos[:, None, :, None].expand(bs, self.kv, 1, self.width)
        for layer, (keys, values) in zip(m.layers, self.cache.unbind(0)):
            att = layer.self_attn
            norm = layer.input_layernorm(x)
            q = att.q_norm(att.q_proj(norm).view(bs, self.heads, 1, self.width))
            k = att.k_norm(att.k_proj(norm).view(bs, self.kv, 1, self.width))
            v = att.v_proj(norm).view(bs, self.kv, 1, self.width)
            q, k = apply_rotary_pos_emb(q, k, cos, sin)
            keys.scatter_(2, slot, k)
            values.scatter_(2, slot, v)
            result = F.scaled_dot_product_attention(
                q.view(bs, self.kv, self.group, self.width), keys, values,
                attn_mask=mask, dropout_p=0., scale=att.scaling)
            x = x + att.o_proj(result.reshape(bs, 1, -1))
            x = x + layer.mlp(layer.post_attention_layernorm(x))
        self.token.copy_(self.model.lm_head(m.norm(x)).argmax(-1))
        self.pos.add_(1)

    @torch.inference_mode()
    def capture(self):
        if self.device.type != "cuda" or self.graph is not None:
            raise ValueError("capture requires a fresh CUDA decoder")
        stream = torch.cuda.Stream(device=self.device)
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(3):
                self._step()
        torch.cuda.current_stream().wait_stream(stream)
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph, stream=stream):
            self._step()

    def _prefill(self, sequences):
        # Native causal prefill. Right pads never precede any real prompt token.
        self.pos.zero_()
        self.token.zero_()
        for j in range(0, len(sequences), self.prefill):
            chunk = sequences[j:j+self.prefill]
            width = max(map(len, chunk))
            padded = [p + [0]*(width-len(p)) for p in chunk]
            lens = torch.tensor([len(p) for p in chunk], device=self.device)
            ids = torch.tensor(padded, device=self.device)
            out = self.model.model(input_ids=ids, use_cache=True, return_dict=True)
            final = out.last_hidden_state[torch.arange(len(chunk), device=self.device), lens-1]
            region = slice(j, j+len(chunk))
            self.token[region, 0] = self.model.lm_head(final).argmax(-1)
            self.pos[region, 0] = lens
            for i, layer in enumerate(out.past_key_values.layers):
                self.cache[i, 0, region, :, :width].copy_(layer.keys)
                self.cache[i, 1, region, :, :width].copy_(layer.values)
            del out

    @torch.inference_mode()
    def generate(self, sequences, *, max_new_tokens=384, eos=(151645, 151643)):
        if (not 0 < len(sequences) <= self.batch_size or not all(sequences)
                or max_new_tokens < 1 or max(map(len, sequences)) + max_new_tokens > self.capacity):
            raise ValueError("batch or token limit")
        self._prefill(sequences)
        size = len(sequences)
        gen = torch.empty(max_new_tokens, self.batch_size, device=self.device, dtype=torch.long)
        done = torch.zeros(size, device=self.device, dtype=torch.bool)
        for j in range(max_new_tokens):
            if j:
                if self.graph is None:
                    self._step()
                else:
                    self.graph.replay()
            gen[j].copy_(self.token[:, 0])
            for end in eos:
                done |= gen[j, :size].eq(end)
            if j % 8 == 7 and done.all().item():
                break
        outputs = []
        for row in gen[:j+1, :size].T.tolist():
            n = next((i for i, t in enumerate(row) if t in eos), len(row))
            outputs.append((row[:n], n < len(row)))
        return outputs
