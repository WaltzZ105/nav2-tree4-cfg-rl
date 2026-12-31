"""Frozen PGSA inputs. HF checkpoints must already be available locally."""
import json
from pathlib import Path
from saca_rules import PAPER, require

def parse_landmarks(txt):
    items=json.loads(txt.strip())
    require(isinstance(items,list) and items and
            all(isinstance(v,str) and v.strip() for v in items), 'invalid Qwen landmark sequence')
    return [s.strip() for s in items]

def text_prompt(tokenizer,instruction):
    prompt=('Extract visible physical objects and locations in encounter order from a navigation instruction. '
            'Use only short English noun phrases copied from the instruction, no verbs, no directions. '
            'Return only a JSON array of strings.')
    return tokenizer.apply_chat_template([{'role':'system','content':prompt},
            {'role':'user','content':instruction}],tokenize=False,add_generation_prompt=True,
            enable_thinking=False)

MOTION=frozenset('go walk turn take stop wait stand move exit enter continue through past towards toward straight left right forward backwards around there here then and on at in to the first second third'.split())

def landmarks_from_text(txt):
    import re
    # Decode the model's own string list; recover complete string items from a truncated array.
    try:
        items=parse_landmarks(txt)
    except ValueError:
        items=[]
        for x in re.findall(r'"(?:[^"\\]|\\.)*"',txt):
            try:items.append(json.loads(x))
            except ValueError:pass
    terms=[x.strip() for x in items if x.strip() and any(c.isalpha() for c in x)
            and x.lower().strip(' .,!') not in MOTION]
    require(terms,'no usable landmarks')
    return terms

class Perception:
    def __init__(self,folders,device):
        import torch
        from transformers import (AutoModelForCausalLM,AutoTokenizer,CLIPModel,CLIPProcessor,
            AutoProcessor,AutoModelForZeroShotObjectDetection,Sam3TrackerModel,Sam3TrackerProcessor)
        self.device=device
        def load(cls,key,**kw):
            p=Path(folders[key])
            require(p.is_dir(),'missing local '+key)
            return cls.from_pretrained(str(p),local_files_only=True,**kw)
        def freeze(cls,key,**kw):
            return load(cls,key,**kw).eval().requires_grad_(False).to(device)
        self.tokenizer=load(AutoTokenizer,'qwen')
        self.qwen=freeze(AutoModelForCausalLM,'qwen',dtype=torch.bfloat16)
        self.clip=freeze(CLIPModel,'clip')
        self.cp=load(CLIPProcessor,'clip')
        self.det=freeze(AutoModelForZeroShotObjectDetection,'dino')
        self.dp=load(AutoProcessor,'dino')
        self.seg=freeze(Sam3TrackerModel,'sam3')
        self.sp=load(Sam3TrackerProcessor,'sam3')

    def landmarks(self,instruction):
        import torch
        self.raw_outputs=[]
        for user in [instruction,'List the names of visible objects and places only. Instruction: '+instruction]:
            text=text_prompt(self.tokenizer,user)+'["'
            args=self.tokenizer(text,return_tensors='pt',add_special_tokens=False).to(self.device)
            with torch.inference_mode():
                ids=self.qwen.generate(**args,do_sample=False,max_new_tokens=512,
                             stop_strings=[']'],tokenizer=self.tokenizer)
            raw='["'+self.tokenizer.decode(ids[0,args['input_ids'].shape[1]:],skip_special_tokens=True)
            self.raw_outputs.append(raw)
            try:return landmarks_from_text(raw)
            except ValueError:pass
        raise ValueError('No observable landmarks from two parses. Raw outputs: '+repr(self.raw_outputs)[:512])

    def cosine(self,image,text):
        import torch
        inputs=self.cp(images=image,text=[text],padding=True,truncation=True,max_length=self.clip.config.text_config.max_position_embeddings,return_tensors='pt').to(self.device)
        output=self.clip(**inputs)
        return torch.nn.functional.cosine_similarity(output.image_embeds.float(),
                output.text_embeds.float(),dim=-1).clamp(-1,1).item()

    def observe(self,image,landmark):
        import torch
        from PIL import Image
        with torch.inference_mode():
            global_sim=self.cosine(image,landmark)
            args=self.dp(images=image,text='A photo of a '+landmark+'.',
                         return_tensors='pt').to(self.device)
            pred=self.dp.post_process_grounded_object_detection(self.det(**args),
                args['input_ids'],threshold=0.,target_sizes=[image.size[::-1]])[0]
            if pred['scores'].numel()==0:
                return global_sim,0.,0.,0.
            best=int(pred['scores'].argmax())
            score=float(pred['scores'][best])
            if score<PAPER['detection']:
                return global_sim,score,0.,0.
            box=pred['boxes'][best].detach().cpu().tolist()
            inp=self.sp(images=image,input_boxes=[[box]],return_tensors='pt').to(self.device)
            out=self.seg(**inp)
            masks=self.sp.post_process_masks(out.pred_masks.cpu(),inp['original_sizes'].cpu())[0]
            best=int(out.iou_scores.flatten().argmax())
            iou=float(out.iou_scores.flatten()[best].clamp(0,1))
            binary=masks.reshape(-1,image.height,image.width)[best].bool()
            mask=Image.fromarray((binary.byte()*255).numpy())
            isolated=Image.composite(image,Image.new('RGB',image.size),mask)
            return global_sim,score,iou,self.cosine(isolated,landmark)
