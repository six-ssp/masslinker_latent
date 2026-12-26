"""Trainable metabolic soft prefix for a frozen/LoRA causal language model."""
import math
import torch
from torch import nn


def tokenize_record(tokenizer,row,max_length=512,prefix_tokens=32):
    messages=[{'role':'system','content':'你是质谱研究助手。输出有记录依据的简短样本描述，不编造病史或治疗建议。'}, {'role':'user','content':row['prompt']}]
    prompt=tokenizer.apply_chat_template(messages,tokenize=True,add_generation_prompt=True,enable_thinking=False)
    target=tokenizer.encode(row['target'],add_special_tokens=False)+[tokenizer.eos_token_id]
    if len(prompt)+len(target)+prefix_tokens>max_length:
        raise ValueError('Example exceeds declared length; no silent target truncation')
    return dict(input_ids=prompt+target,labels=[-100]*len(prompt)+target,prompt_ids=prompt,target_tokens=len(target))


def collate_tokens(examples,pad_token_id,device='cpu'):
    width=max(len(r['input_ids']) for r in examples);n=len(examples)
    ids=torch.full((n,width),pad_token_id,dtype=torch.long);labels=torch.full_like(ids,-100);mask=torch.zeros_like(ids)
    for i,r in enumerate(examples):
        length=len(r['input_ids']);ids[i,:length]=torch.tensor(r['input_ids']);labels[i,:length]=torch.tensor(r['labels']);mask[i,:length]=1
    return {k:v.to(device) for k,v in dict(input_ids=ids,labels=labels,attention_mask=mask).items()}


class MetabolicQwen(nn.Module):
    def __init__(self,llm,mean,scale,latent_dim=256,hidden=1024):
        super().__init__();self.llm=llm
        self.register_buffer('latent_mean',torch.as_tensor(mean,dtype=torch.float32).reshape(1,32,latent_dim))
        self.register_buffer('latent_scale',torch.as_tensor(scale,dtype=torch.float32).reshape(1,32,latent_dim))
        if not torch.isfinite(self.latent_mean).all() or not torch.isfinite(self.latent_scale).all() or (self.latent_scale<=0).any():raise ValueError('Finite training-only normalization required')
        self.projector=nn.Sequential(nn.Linear(latent_dim,hidden),nn.GELU(),nn.Linear(hidden,llm.config.hidden_size))
        nn.init.normal_(self.projector[-1].weight,std=.02/math.sqrt(hidden));nn.init.zeros_(self.projector[-1].bias)

    def prefix(self,latent):
        if latent.ndim!=3 or latent.shape[1:]!=(32,256):raise ValueError('Expected 32x256 metabolic latent tokens')
        with torch.autocast(device_type=latent.device.type,enabled=False):
            z=(latent.float()-self.latent_mean)/self.latent_scale
            return self.projector(z)

    def set_lora_trainable(self,enabled):
        for name,p in self.llm.named_parameters():p.requires_grad_(bool(enabled and 'lora_' in name))

    def trainable_parameters(self):
        # Includes temporarily frozen LoRA tensors so optimizer layout never changes.
        return [*self.projector.parameters(),*[p for name,p in self.llm.named_parameters() if 'lora_' in name]]

    def prepare_inputs(self,latent,batch,with_labels=True):
        tokens=self.llm.get_input_embeddings()(batch['input_ids'])
        prefix=self.prefix(latent).to(tokens.dtype)
        mask=torch.cat([torch.ones(prefix.shape[:2],device=tokens.device,dtype=batch['attention_mask'].dtype),batch['attention_mask']],1)
        values=dict(inputs_embeds=torch.cat([prefix,tokens],1),attention_mask=mask,
                    position_ids=(mask.cumsum(1)-1).masked_fill(mask==0,0))
        if with_labels:
            values['labels']=torch.cat([torch.full(prefix.shape[:2],-100,device=tokens.device,dtype=torch.long),batch['labels']],1)
        return values

    def forward(self,latent,batch):return self.llm(**self.prepare_inputs(latent,batch),use_cache=False)

    @torch.inference_mode()
    def generate_text(self,latent,prompt_ids,tokenizer,max_new_tokens=160):
        if self.training:raise ValueError('Generation requires eval mode')
        ids=torch.tensor(prompt_ids,device=latent.device,dtype=torch.long).expand(len(latent),-1)
        batch=dict(input_ids=ids,attention_mask=torch.ones_like(ids))
        values=self.prepare_inputs(latent,batch,with_labels=False)
        # generate derives its own position_ids as the sequence/cache grows.
        values.pop('position_ids')
        ids=self.llm.generate(**values,max_new_tokens=max_new_tokens,do_sample=False,use_cache=True,
            pad_token_id=tokenizer.pad_token_id,eos_token_id=tokenizer.eos_token_id)
        return tokenizer.batch_decode(ids,skip_special_tokens=True)


def load_decoder_export(directory,device='cpu'):
    """Load the trained text decoder from its verified local export, without network."""
    import json,hashlib
    from pathlib import Path
    from transformers import AutoTokenizer,AutoModelForCausalLM
    from peft import PeftModel
    root=Path(directory);meta=json.loads((root/'decoder.json').read_text())
    if meta['format']!='metabolic_qwen3_8b_decoder_v1' or meta['latent_shape']!=[32,256]:
        raise ValueError('A metabolic Qwen8B decoder export is required')
    if device not in ('cpu','cuda','cuda:0'):raise ValueError('Only CPU or one bound CUDA device is supported')
    if device!='cpu' and torch.cuda.device_count()!=1:raise ValueError('Bind exactly one physical GPU before loading')
    def digest(path):
        h=hashlib.sha256()
        with Path(path).open('rb') as f:
            for b in iter(lambda:f.read(1048576),b''):h.update(b)
        return h.hexdigest()
    for name,expected in meta['output_sha256'].items():
        path=(root/name).resolve();path.relative_to(root.resolve())
        if digest(path)!=expected:raise ValueError('Decoder artifact changed: '+name)
    base=Path(meta['base_model_path']).resolve()
    for p,h in meta['source_pins'].items():
        if Path(p).resolve().parent==base and digest(p)!=h:raise ValueError('Base model changed: '+p)
    tokenizer=AutoTokenizer.from_pretrained(base,local_files_only=True,trust_remote_code=False)
    if tokenizer.pad_token_id is None:tokenizer.pad_token_id=tokenizer.eos_token_id
    lm=AutoModelForCausalLM.from_pretrained(base,local_files_only=True,trust_remote_code=False,torch_dtype=torch.float32 if device=='cpu' else torch.bfloat16,device_map={'':device},attn_implementation='sdpa')
    lm=PeftModel.from_pretrained(lm,root/meta['adapter'],is_trainable=False,device_map={'':device})
    saved=torch.load(root/meta['projector'],map_location='cpu',weights_only=False)
    model=MetabolicQwen(lm,saved['mean'],saved['scale'],hidden=meta['projector_hidden']).to(device)
    model.projector.load_state_dict(saved['state']);model.requires_grad_(False).eval()
    prompt_ids=tokenizer.apply_chat_template([{'role':'system','content':'你是质谱研究助手。输出有记录依据的简短样本描述，不编造病史或治疗建议。'}, {'role':'user','content':meta['prompt']}],tokenize=True,add_generation_prompt=True,enable_thinking=False)
    return model,tokenizer,prompt_ids
