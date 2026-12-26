"""Reuse the causal prefix while generating one spectrum-conditioned response."""

import torch


@torch.inference_mode()
def generate(model, spectrum, question, stop_ids, *, conditioning=None, max_blocks=4, steps=16, generator=None,
             guidance_scale=1., prompt_tail=None, trim_first=0, use_spectrum=True):
    """Prefill the prior with spectrum and text, and the VAE with text alone."""
    if max_blocks<1 or steps<1 or question.ndim!=2 or len(question)%model.block_size:
        raise ValueError('The text prefix must use complete blocks and positive integration limits')
    dit,vae = model.dit,model.vae
    device = spectrum.device
    size = model.block_size
    spectral = model.spectral_blocks(spectrum.unsqueeze(0))[0]
    if conditioning is not None and (conditioning.ndim != 2 or conditioning.shape[1] != question.shape[1]
                                     or len(conditioning) % size):
        raise ValueError('Additional prior conditions must use complete text latent blocks')
    if guidance_scale < 1 or (prompt_tail is None and trim_first):
        raise ValueError('Invalid guided first-block settings')
    if prompt_tail is not None and (prompt_tail.ndim != 2 or prompt_tail.shape[1] != question.shape[1]
                                   or not 0 < len(prompt_tail) < size
                                   or not 0 < trim_first <= len(prompt_tail)*vae.patch_size):
        raise ValueError('The real prompt tail must occupy part of one generation block')
    inputs = [spectral] if use_spectrum else []
    if conditioning is not None:
        inputs.append(conditioning)
    inputs.append(question)
    prefix = torch.cat(inputs)

    def shape(length):
        return torch.tensor([[length]],device=device,dtype=torch.long)

    def velocity(block,total,current,time,commit=False,use_cache=True):
        time = time if torch.is_tensor(time) else block.new_full((len(block),),time)
        return dit(txt=block.to(dit.dtype),txt_shape=total,txt_q_shape=current,
                   timestep=time,update_kv=commit,use_kv_cache=use_cache).txt_sample.float()

    prior, text, query = shape(len(prefix)), shape(len(question)), shape(size)
    for layer in dit.blocks:
        layer.set_kv_cache(True)
    vae.set_kv_cache(True)
    try:
        if len(prefix):
            velocity(prefix,prior,prior,0.,commit=True)
        if len(question):
            vae.decode(z=question.to(vae.dtype),txt_shape=text,txt_q_shape=text,update_kv=True)
        result = []
        for i in range(max_blocks):
            guided = guidance_scale != 1. and bool(len(prefix) or i)
            prior += size
            text += size
            generated = torch.randn(spectral.shape,device=device,generator=generator)
            tail = prompt_tail if i == 0 else None
            if tail is not None:
                generated[:len(tail)] = tail
            for t in range(steps,0,-1):
                time = generated.new_full((size,),1000.*t/steps)
                if tail is not None:
                    time[:len(tail)] = 0
                drift = velocity(generated, prior, query, time)
                if guided:
                    baseline = velocity(generated, query, query, time, use_cache=False)
                    drift = baseline + guidance_scale*(drift-baseline)
                generated = generated - drift/steps
                if tail is not None:
                    generated[:len(tail)] = tail
            logits = vae.decode(z=generated.to(vae.dtype),txt_shape=text,txt_q_shape=query,update_kv=True)
            offset = trim_first if i == 0 else 0
            for token in logits[0,offset:].argmax(-1).tolist():
                if token in stop_ids:
                    return result
                result.append(token)
            if i+1<max_blocks:
                velocity(generated,prior,query,0.,commit=True)
        return result
    finally:
        for layer in dit.blocks:
            layer.set_kv_cache(False)
        vae.set_kv_cache(False)


@torch.inference_mode()
def generate_repainting(model, spectrum, prompt_ids, stop_ids, *, pad_id=100277, guidance_scale=7.,
                        repaint=True, **options):
    """Carry the actual final prompt tokens into the first denoised block, as in Cola-DLM."""
    question = model.text_latents([prompt_ids], pad_id)[0]
    chunk = model.block_size * model.vae.patch_size
    trim = len(prompt_ids) % chunk
    tail_length = (trim + model.vae.patch_size - 1) // model.vae.patch_size
    if repaint and 0 < tail_length < model.block_size:
        prefix, tail = question[:-model.block_size], question[-model.block_size:][:tail_length]
        return generate(model, spectrum, prefix, stop_ids, prompt_tail=tail, trim_first=trim,
                        guidance_scale=guidance_scale, **options)
    return generate(model, spectrum, question, stop_ids, guidance_scale=guidance_scale, **options)
