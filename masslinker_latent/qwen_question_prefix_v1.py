"""Question-conditioned cross-attention in front of the existing metabolic Qwen decoder."""

import torch
from torch import nn

from .qwen_generation_v1 import MetabolicQwen


class QuestionConditionedMetabolicQwen(MetabolicQwen):
    """Read spectral K/V with queries formed from question tokens alone."""

    def __init__(self, llm, mean, scale, hidden=1024, heads=8):
        super().__init__(llm, mean, scale, hidden=hidden)
        self.question_projection = nn.Linear(llm.config.hidden_size, 256)
        self.query_positions = nn.Parameter(torch.empty(32, 256))
        nn.init.normal_(self.query_positions, std=.02)
        self.read_spectrum = nn.MultiheadAttention(256, heads, batch_first=True, dropout=0.)
        self.normalize_spectrum = nn.LayerNorm(256)

    def trainable_parameters(self):
        return [*super().trainable_parameters(), self.query_positions,
                *self.question_projection.parameters(), *self.read_spectrum.parameters(),
                *self.normalize_spectrum.parameters()]

    def prepare_inputs(self, latent, batch, with_labels=True):
        input_ids = batch['input_ids']
        visible = batch['attention_mask'].bool()
        if with_labels and 'prompt_mask' not in batch:
            raise ValueError('Teacher-forced examples require an explicit question mask')
        question = batch.get('prompt_mask', visible).bool()
        if question.shape != input_ids.shape or visible.shape != input_ids.shape or latent.shape != (len(input_ids), 32, 256):
            raise ValueError('Aligned text masks and a 32×256 spectrum are required for every example')
        if (question & ~visible).any() or not question.any(dim=1).all():
            raise ValueError('Every question must contain a visible token, with no padding included')
        if with_labels and (question & (batch['labels'] != -100)).any():
            raise ValueError('Answer tokens must never contribute to the spectral query')

        # Replace excluded IDs before embedding. The adapter is therefore also
        # unaffected by arbitrary answer and padding values during teacher forcing.
        question_ids = input_ids.masked_fill(~question, 0)
        token_embedding = self.llm.get_input_embeddings()
        language = token_embedding(question_ids)
        full_text = token_embedding(input_ids)
        with torch.autocast(device_type=latent.device.type, enabled=False):
            question_means = language.float().masked_fill(~question[..., None], 0.).sum(1) / question.sum(1, keepdim=True)
            q = self.question_projection(question_means)[:, None] + self.query_positions[None, :]
            spectrum = self.normalize_spectrum((latent.float() - self.latent_mean) / self.latent_scale)
            grounded = self.read_spectrum(q, spectrum, spectrum, need_weights=False)[0]
            prefix = self.projector(grounded).to(full_text.dtype)

        mask = torch.cat((torch.ones_like(batch['attention_mask'][:, :1]).expand(-1, 32), batch['attention_mask']), dim=1)
        result = dict(inputs_embeds=torch.cat((prefix, full_text), dim=1), attention_mask=mask,
                      position_ids=(mask.cumsum(1) - 1).masked_fill(mask == 0, 0))
        if with_labels:
            ignored = batch['labels'].new_full(prefix.shape[:2], -100)
            result['labels'] = torch.cat((ignored, batch['labels']), dim=1)
        return result
