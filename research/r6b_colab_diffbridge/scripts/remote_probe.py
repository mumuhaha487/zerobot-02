"""Probe a frozen real model on training-like inputs before starting the grid."""
import json
import subprocess
import sys
from pathlib import Path

program = """
import json, time, torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from pathlib import Path
env = json.loads(Path('/content/r6b/environment.json').read_text())
model = AutoModelForCausalLM.from_pretrained(env['location'],dtype=torch.float16,attn_implementation='sdpa').cuda()
model.requires_grad_(False)
model.train()
model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False})
tok = AutoTokenizer.from_pretrained(env['location'])
ids = tok('Cavioni shelter dispatch: your current liner protects you for 4 of eight watches. The storm berth only unlocks on a full suit charge.',return_tensors='pt',add_special_tokens=False).input_ids.to('cuda').repeat(32, 1)
x = model.get_input_embeddings()(ids).detach().requires_grad_(True)
torch.cuda.synchronize()
t = time.perf_counter()
h = model.model(inputs_embeds=x,use_cache=False).last_hidden_state[:,-1,:]
loss = h.float().mean()
loss.backward()
torch.cuda.synchronize()
out = dict(tokens=list(ids.shape), seconds=time.perf_counter()-t, input_grad_abs_max=x.grad.float().abs().max().item(), peak_allocated_bytes=torch.cuda.max_memory_allocated(), layers=model.config.num_hidden_layers, frozen=all(p.grad is None and not p.requires_grad for p in model.parameters()))
assert out['frozen'] and 0 < out['input_grad_abs_max'] < float('inf')
Path('/content/r6b/probe.json').write_text(json.dumps(out,indent=2))
print(json.dumps(out),flush=True)
"""
subprocess.run([sys.executable, "-c", program], check=True)
