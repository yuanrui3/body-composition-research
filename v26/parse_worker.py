"""Local-only SegFormer worker. Fixed-size RGB in, semantic and confidence maps out."""
import os,sys
from pathlib import Path
os.environ.update(HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1')
import numpy as np
import torch
from transformers import SegformerForSemanticSegmentation

def main():
    torch.set_num_threads(3)
    folder=Path(os.environ['BODY_PARSE_CACHE'])
    paths=[p.parent for p in folder.glob('*/model.safetensors')]
    if len(paths)!=1: raise RuntimeError('Expected one local clothing model')
    net=SegformerForSemanticSegmentation.from_pretrained(paths[0],local_files_only=True,use_safetensors=True).eval()
    assert net.config.id2label[14]=='Left-arm' and net.config.id2label[6]=='Pants'
    mu=torch.tensor([.485,.456,.406])[:,None,None]
    sd=torch.tensor([.229,.224,.225])[:,None,None]
    with torch.inference_mode():
        while True:
            buf=sys.stdin.buffer.read(384*256*3)
            if not buf:break
            x=torch.from_numpy(np.frombuffer(buf,np.uint8).reshape(384,256,3).copy()).permute(2,0,1)
            logits=net(((x/255-mu)/sd)[None]).logits
            conf,lab=torch.nn.functional.interpolate(logits,(384,256),mode='bilinear',align_corners=False)[0].softmax(0).max(0)
            sys.stdout.buffer.write(torch.stack((lab,conf*255)).byte().numpy().tobytes())
            sys.stdout.buffer.flush()

if __name__=='__main__':main()
