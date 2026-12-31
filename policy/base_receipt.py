"""Share a CPU-side base verification across processes for one evaluation host."""
import json
import os
from pathlib import Path
from settings import model_id

KEY = 'NAV2_EVAL_BASE_RECEIPT'

def fingerprint(model):
    model = Path(model).resolve(strict=True)
    idx = model / 'model.safetensors.index.json'
    names = ['config.json', 'preprocessor_config.json', 'tokenizer.json', 'tokenizer_config.json']
    if idx.exists():
        names += [idx.name] + sorted(set(json.loads(idx.read_bytes())['weight_map'].values()))
    else:
        names.append('model.safetensors')
    result = []
    for name in names:
        f = model / name
        st = f.stat()
        result.append([name, str(f.resolve()), st.st_dev, st.st_ino, st.st_size,
                       st.st_mtime_ns, st.st_ctime_ns])
    return result

def prepare(model):
    before = fingerprint(model)
    digest = model_id(model)
    if fingerprint(model) != before:
        raise ValueError('Base files changed during verification')
    return json.dumps([digest,before],separators=(',',':'))

def checked(model):
    receipt = os.environ.get(KEY)
    if not receipt:
        return model_id(model)
    digest, expected = json.loads(receipt)
    if fingerprint(model) != expected:
        raise ValueError('Base files changed since CPU verification')
    # The caller also requires this digest to match the checkpoint signature.
    return digest
