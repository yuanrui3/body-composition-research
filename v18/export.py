"""Export a local frozen Keypoint R-CNN ResNet-50 through layer3 to OpenCV."""
import hashlib
from pathlib import Path
import sys

import cv2
import numpy as np
import torch
from torchvision.models import resnet50

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'v6'))
from make_onnx import num, block, value, attr

SHA='fc266e953d2b302cdcbb9ae66f71f6b0d4649928bf02dc573961e361e4918926'
DEFAULT=Path('keypointrcnn_resnet50_fpn_coco-fc266e95.pth')


def export(path):
    if hashlib.sha256(path.read_bytes()).hexdigest()!=SHA:
        raise ValueError('Unexpected pretrained model')
    state=torch.load(path,map_location='cpu',weights_only=True)
    source={k[len('backbone.body.'):]:v for k,v in state.items() if k.startswith('backbone.body.')}
    net=resnet50(weights=None).eval()
    missing,extra=net.load_state_dict(source,strict=False)
    if extra or any(not k.startswith('fc.') for k in missing):
        raise ValueError('Incomplete backbone')
    # Torchvision's legacy detection checkpoint uses FrozenBatchNorm with eps=0.
    for m in net.modules():
        if isinstance(m,torch.nn.BatchNorm2d):
            m.eps=0.
    nodes=[]
    tensors=[]
    def const(a):
        name='v'+str(len(tensors))
        dims=b''.join(num(1,s) for s in a.shape)
        data=a.detach().numpy().astype('<f4').tobytes()
        tensors.append(block(5,dims+num(2,1)+block(8,name)+block(9,data)))
        return name
    def op(kind,*inputs,**attrs):
        name='r'+str(len(nodes))
        data=b''.join(block(1,s) for s in inputs)+block(2,name)+block(3,name)+block(4,kind)
        nodes.append(block(1,data+b''.join(block(5,attr(k,v)) for k,v in attrs.items())))
        return name
    def conv(x,m,bn):
        scale=bn.weight/torch.sqrt(bn.running_var+bn.eps)
        w=const(m.weight*scale[:,None,None,None])
        b=const(bn.bias-scale*bn.running_mean)
        return op('Conv',x,w,b,kernel_shape=m.kernel_size,pads=m.padding*2,strides=m.stride)
    z=op('Relu',conv('rgb',net.conv1,net.bn1))
    z=op('MaxPool',z,kernel_shape=[3,3],pads=[1]*4,strides=[2,2])
    for stage in [net.layer1,net.layer2,net.layer3]:
        for b in stage:
            skip=conv(z,*b.downsample) if b.downsample else z
            z=op('Relu',conv(z,b.conv1,b.bn1))
            z=op('Relu',conv(z,b.conv2,b.bn2))
            z=op('Relu',op('Add',skip,conv(z,b.conv3,b.bn3)))
    graph=b''.join(nodes)+block(2,'resnet')+b''.join(tensors)
    graph+=block(11,value('rgb',[1,3,224,224]))+block(12,value(z,[1,1024,14,14]))
    payload=num(1,7)+block(2,'body18')+block(7,graph)+block(8,num(2,12))
    dnn=cv2.dnn.readNetFromONNX(np.frombuffer(payload,np.uint8))
    x=np.random.default_rng(18).normal(size=(1,3,224,224)).astype(np.float32)
    dnn.setInput(x)
    with torch.no_grad():
        expected=torch.nn.Sequential(*list(net.children())[:7])(torch.from_numpy(x)).numpy()
    actual=dnn.forward()
    np.testing.assert_allclose(actual,expected,atol=2e-4,rtol=1e-3)
    print('Checked layer3',actual.shape,'max difference',abs(expected-actual).max())
    return payload


if __name__=='__main__':
    torch.set_num_threads(2)
    dst=ROOT/'rerun_v18'
    dst.mkdir(mode=0o700,exist_ok=True)
    (dst/'backbone.onnx').write_bytes(export(Path(sys.argv[1]) if len(sys.argv)>1 else DEFAULT))
