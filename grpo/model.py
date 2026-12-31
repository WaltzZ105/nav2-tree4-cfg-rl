"""Inference from exported NAV2 adapters using the ms-swift Qwen3.5 visual template."""

import argparse
import socket
from types import SimpleNamespace
from unittest.mock import patch
from pathlib import Path

import torch
from torch import nn

from rgb_transport import respond
from settings import SCHEMA
from base_receipt import checked as model_id
from visual_tokens import pool, levels, grid_for
from training.cfg import null_messages, guided, POLICY as CFG_POLICY, GUIDANCE
from training.tree4_head import Head, joint
from training.tree4_labels import POLICY, IDS, GRID_SHA, CODES


class WithLoRA(nn.Module):
    def __init__(self, base, a, b):
        super().__init__()
        if a.shape != (8, base.in_features) or b.shape != (base.out_features, 8):
            raise ValueError("Exported LoRA shape mismatch")
        self.base = base
        self.a=nn.Parameter(a.float().clone())
        self.b=nn.Parameter(b.float().clone())

    def forward(self, x):
        y = self.base(x)
        return y + (nn.functional.linear(nn.functional.linear(x.float(), self.a), self.b) * 2).to(y.dtype)


def decode(hm, ac):
    q = int(hm[0].argmax())
    lp = joint(ac[0, q])
    if not (torch.isfinite(hm).all() and torch.isfinite(lp).all()):
        raise FloatingPointError("Invalid model prediction")
    j = int(lp.argmax())
    w = CODES[j]
    return dict(
        chosen=w,
        class_id=j,
        chunk=["SFLR".index(c) for c in w],
        query=q,
        peak=int(IDS[q]),
        peak_score=float(hm[0, q].sigmoid()),
        stop_score=float(lp.softmax(-1)[-1]),
    )


def compress_online(inputs, z):
    # Megatron's template allocates fewer placeholders at encode time. Here we
    # instead remove the surplus placeholders before native HF mRoPE indexing.
    plan = levels("recent4", len(z) - 1)
    ids = inputs["input_ids"]
    image_ids = (ids[0] == 248056).nonzero().view(len(z), 300)
    keep = torch.ones_like(ids[0], dtype=torch.bool)
    parts = []
    for i, k in enumerate(plan):
        keep[image_ids[i, k:]] = False
        parts.append(pool(z[i : i + 1], k)[0])
    inputs = {k: v[:, keep] if v.shape == ids.shape else v for k, v in inputs.items()}
    inputs["image_grid_thw"] = grid_for(plan).to(ids.device)
    return inputs, torch.cat(parts + [z[-1]])


def load(path, model_path, device):
    ck = torch.load(path, mmap=True, map_location="cpu", weights_only=True)
    if (ck["signature"].get("cfg_policy"), ck["signature"].get("guidance")) != (CFG_POLICY, GUIDANCE):
        raise ValueError("This evaluator is for the heatmap-only CFG checkpoint")
    projection = nn.Linear(2560, 2560, bias=False)
    projection.load_state_dict(ck["input_projection"])
    head = Head()
    head.load_state_dict(ck["head"])
    head.to(device).eval()
    projection.to(device).eval()
    print("Projection and navigation head loaded", flush=True)
    from transformers import AutoModel
    from swift.model import get_model_processor
    from swift.template.register import TEMPLATE_MAPPING
    from swift.template.templates.qwen import Qwen3_5Template

    class Template(Qwen3_5Template):
        def _get_position_ids(self, inputs):
            return {}  # HF AutoModel computes native multimodal position IDs.

    if ck["signature"]["schema"] != SCHEMA or ck["signature"]["model"] != model_id(model_path):
        raise ValueError("Mismatched cache schema or base model")
    if (
        ck["policy"] != POLICY
        or ck["mapping"] != GRID_SHA
        or tuple(ck["codes"]) != CODES
        or ck["history_actions"]
        or ck["max_history_images"] != 8
        or ck["action_head"] != "4x4"
        or len(set(ck["targets"])) != 40
        or (ck["lora_rank"], ck["lora_alpha"]) != (8, 16)
    ):
        raise ValueError("Use a Tree4 SimpleVLN checkpoint")
    backbone = AutoModel.from_pretrained(model_path, dtype=torch.bfloat16, local_files_only=True)
    backbone.requires_grad_(False)
    for name in ck["targets"]:
        parent, attr = name.rsplit(".", 1)
        setattr(
            backbone.get_submodule(parent),
            attr,
            WithLoRA(
                backbone.get_submodule(name),
                ck["adapter"][name + ".lora_A"],
                ck["adapter"][name + ".lora_B"],
            ),
        )
    backbone.to(device).eval()
    _, processor = get_model_processor(str(model_path), load_model=False, use_hf=True, model_type="qwen3_5")
    template = Template(
        processor,
        TEMPLATE_MAPPING["qwen3_5"],
        max_length=40960,
        max_pixels=1003520,
        padding_free=False,
        enable_thinking=False,
    )
    template.set_mode("transformers")


    @torch.no_grad()
    def encode(example, z=None):
        batch = template.data_collator([template.encode(example)])
        allowed = {"input_ids","attention_mask","mm_token_type_ids","pixel_values","image_grid_thw"}
        inputs={k:v.to(device) for k,v in batch.items() if k in allowed}
        grid=inputs["image_grid_thw"]
        assert grid.tolist()==[[1,30,40]]*len(example["images"])
        if z is None:
            visual=backbone.visual
            z=visual(inputs['pixel_values'].to(visual.dtype),grid_thw=grid).pooler_output
        inputs, features=compress_online(inputs,z.reshape(len(grid),300,2560))
        inputs.pop('pixel_values')
        return inputs,features,z
    def run(inputs,features):
        inputs={k:v.to(device) for k,v in inputs.items()}
        inputs['pixel_values']=torch.zeros(1,dtype=features.dtype,device=device)
        with patch.object(backbone.visual,'forward',lambda *a,**kw:SimpleNamespace(pooler_output=features.to(device))):
            mem=backbone(**inputs,use_cache=False).last_hidden_state
        return head(projection(mem.float()),inputs.get('attention_mask'))
    params={k:val for layer in ck['targets'] for k,val in [(layer+'.lora_A',backbone.get_submodule(layer).a),(layer+'.lora_B',backbone.get_submodule(layer).b)]}
    params.update({'head.'+k:v for k,v in head.named_parameters()})
    params.update({'proj.'+k:v for k,v in projection.named_parameters()})
    def export(n):
        from common import rd,expected
        out=dict(ck)
        out.update(adapter={k:v.detach().cpu() for k,v in params.items() if k in ck['adapter']},
                   head={k:v.detach().cpu() for k,v in head.state_dict().items()},
                   input_projection={k:v.detach().cpu() for k,v in projection.state_dict().items()},
                   rl_update=n,rl_round=rd,rl_total=160*(rd-1)+n,rl_parent_sha=expected,rl_initial_step=7200,rl_version='SJTU-CFG-GRPO-formal04')
        assert set(out['adapter'])==set(ck['adapter'])
        return out
    return SimpleNamespace(run=run,encode=encode,params=params,export=export,ck=ck)

def joint_policy(hc,hu,ac,w,i=None,j=None,generator=None,greedy=False):
    gh=(hc[0].float()+(w-1)*(hc[0].float()-hu[0].float()))/.25
    grid=gh.log_softmax(-1)
    def select(d):
        return int(d.argmax()) if greedy else int(torch.multinomial(d.double().softmax(-1),1,generator=generator))
    if i is None:i=select(grid)
    cmd=(joint(ac[0,i])/.25).log_softmax(-1)
    if j is None:j=select(cmd)
    return i,j,grid[i]+cmd[j],grid,cmd
