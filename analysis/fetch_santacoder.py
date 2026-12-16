"""Download only SantaCoder embeddings, first LN and first attention projection."""
import hashlib
import json
import struct
from pathlib import Path
import requests

OUT = Path(__file__).resolve().parents[1]/'results/activations/source'
REV = '291931872cae83498cf984b16319f47f5e9e7a07'
URL = f'https://huggingface.co/bigcode/gpt_bigcode-santacoder/resolve/{REV}/'
TENSORS = ('transformer.wpe.weight','transformer.h.0.ln_1.bias','transformer.h.0.ln_1.weight',
           'transformer.h.0.attn.c_attn.weight','transformer.h.0.attn.c_attn.bias','transformer.wte.weight')


def fetch(lo,hi):
    # Exclusive high end. Do not accidentally download a full checkpoint.
    with requests.get(URL+'model.safetensors',headers={'Range':f'bytes={lo}-{hi-1}'},
                      stream=True,timeout=90) as r:
        if r.status_code!=206 or r.headers.get('Content-Range','').split('/')[0]!=f'bytes {lo}-{hi-1}':
            raise ValueError((r.status_code, r.headers.get('Content-Range')))
        data=r.content
        assert len(data)==hi-lo
        return data


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    for name in ('config.json','tokenizer.json'):
        r=requests.get(URL+name,timeout=30)
        r.raise_for_status()
        json.loads(r.content)
        (OUT/name).write_bytes(r.content)
    data=fetch(0,65536)
    offset=struct.unpack('<Q',data[:8])[0]+8
    header=json.loads(data[8:offset])
    (OUT/'header.bin').write_bytes(data[:offset])
    for name in TENSORS:
        spec=header[name]
        assert spec['dtype']=='F16'
        start,end=spec['data_offsets']
        path=OUT/(name+'.f16')
        if path.exists() and path.stat().st_size==end-start:
            continue
        tmp=path.with_suffix('.part')
        with tmp.open('wb') as f:
            for lo in range(start,end,8<<20):
                f.write(fetch(offset+lo,offset+min(end,lo+(8<<20))))
        assert tmp.stat().st_size==end-start
        tmp.replace(path)
        print(name,end-start,flush=True)
    manifest={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in OUT.iterdir()
              if p.suffix in ('.json','.f16','.bin')}
    (OUT.parent/'inputs.json').write_text(json.dumps(dict(source=URL,sha256=manifest),indent=2))


if __name__=='__main__':
    main()
