"""Offline conversion for one pinned MediaPipe detector. See pose_rebuild.md."""
import argparse
import hashlib
from pathlib import Path

import cv2
import numpy as np

from graph import load_detector

EXPECTED = "77424b41ab8a8bfbe624e659270410484a88b65d3306e41dc2a340c7a508fafc"


# Encode the small subset of ONNX IR v7 used here. Only positive varints and
# length-delimited fields are needed. Tensor values use little-endian raw bytes.
# Field numbers follow https://github.com/onnx/onnx/blob/v1.15.0/onnx/onnx.proto
def varint(n):
    n = int(n)
    if n < 0:
        raise ValueError("Unexpected negative field")
    out = bytearray()
    while n >= 128:
        out.append((n & 127) | 128)
        n >>= 7
    out.append(n)
    return bytes(out)


def num(key, n):
    return varint(key << 3) + varint(n)


def block(key, value):
    b = value.encode() if isinstance(value, str) else value
    return varint((key << 3) | 2) + varint(len(b)) + b


def value(name, shape):
    dims = b''.join(block(1, num(1, d)) for d in shape)
    tensor_type = num(1, 1) + block(2, dims)
    return block(1, name) + block(2, block(1, tensor_type))


def attr(name, v):
    if isinstance(v, str):
        desc = block(4, v) + num(20, 3)
    elif isinstance(v, (tuple, list)):
        desc = b''.join(num(8, i) for i in v) + num(20, 7)
    else:
        desc = num(3, v) + num(20, 2)
    return block(1, name) + desc


def convert():
    model, g, op_code = load_detector()
    nodes, constants = [], []
    const = {}

    def nm(i):
        return f'x{i}'

    def array(i):
        t = g.tensors[i]
        raw = model.buffers[t.buffer].data
        return raw.view({1: '<f2', 2: '<i4'}[t.type]).reshape(t.shape).astype(np.float32)

    def tensor(name, a):
        typ = 7 if a.dtype.kind == 'i' else 1
        b = a.astype('<i8' if typ == 7 else '<f4', copy=False).tobytes()
        shape = b''.join(num(1, i) for i in a.shape)
        constants.append(block(5, shape + num(2, typ) + block(8, name) + block(9, b)))
        return name

    def node(kind, inputs, name, **attrs):
        proto = b''.join(block(1, i) for i in inputs)
        proto += block(2, name) + block(3, name) + block(4, kind)
        proto += b''.join(block(5, attr(k, v)) for k, v in attrs.items())
        nodes.append(block(1, proto))
        return name

    for op in g.operators:
        code = op_code(op)
        j = op.outputs[0]
        out, o = nm(j), op.builtinOptions
        relu = getattr(o, 'fusedActivationFunction', 0) == 3
        y = out + '_pre' if relu else out
        a = nm(op.inputs[0])
        if code == 6:  # Dequantize constant FP16 weights once.
            const[j] = array(op.inputs[0])
            continue
        if code in (3, 4):  # Conv2D and DepthwiseConv2D
            order = (0, 3, 1, 2) if code == 3 else (3, 0, 1, 2)
            filt = const[op.inputs[1]].transpose(order)
            w = tensor(out + '_w', filt)
            b = tensor(out + '_b', const[op.inputs[2]])
            pad = 0 if o.padding else filt.shape[-1]//2
            node('Conv', [a, w, b], y, strides=[o.strideW]*2,
                 kernel_shape=list(filt.shape[-2:]), pads=[pad]*4,
                 group=1 if code == 3 else filt.shape[0])
        elif code == 0:
            node('Add', [a, nm(op.inputs[1])], y)
        elif code == 34:
            pad = array(op.inputs[1])[[0, 3, 1, 2], :].T.flatten().astype(np.int64)
            node('Pad', [a, tensor(out + '_p', pad)], y)
        elif code == 5:
            node('DepthToSpace', [a], y, blocksize=o.blockSize, mode='DCR')
        elif code == 23:
            roi = tensor(out + '_roi', np.array([], np.float32))
            scales = tensor(out + '_sc', np.array([1, 1, 2, 2], np.float32))
            node('Resize', [a, roi, scales], y, mode='linear', coordinate_transformation_mode='half_pixel')
        elif code == 22:
            tr = node('Transpose', [a], y + '_tr', perm=[0, 2, 3, 1])
            target = tensor(y + '_target', np.array(g.tensors[j].shape, np.int64))
            node('Reshape', [tr, target], y)
        elif code == 2:
            node('Concat', [nm(i) for i in op.inputs], y, axis=o.axis)
        else:
            raise ValueError(f'Unexpected operator {code}')
        if relu:
            lo = tensor(out + '_lo', np.array(0, np.float32))
            hi = tensor(out + '_hi', np.array(6, np.float32))
            node('Clip', [y, lo, hi], out)

    graph = b''.join(nodes) + block(2, 'pose_detector') + b''.join(constants)
    graph += block(11, value(nm(g.inputs[0]), [1, 3, 224, 224]))
    graph += b''.join(block(12, value(nm(j), g.tensors[j].shape)) for j in g.outputs)
    return num(1, 7) + block(2, 'pose_alt') + block(7, graph) + block(8, num(2, 12))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out', type=Path, default=Path(__file__).with_name('detector.onnx'))
    out = p.parse_args().out
    payload = convert()
    digest = hashlib.sha256(payload).hexdigest()
    if digest != EXPECTED:
        raise ValueError(f'Unexpected output SHA-256 {digest}')
    detector = cv2.dnn.readNetFromONNX(np.frombuffer(payload, np.uint8))
    detector.setInput(-np.ones((1, 3, 224, 224), np.float32))
    boxes, logits = detector.forward(['x441', 'x429'])
    if (boxes.shape != (1, 2254, 12) or logits.shape != (1, 2254, 1)
            or not np.isfinite(boxes).all() or not np.isfinite(logits).all() or logits.max() >= 0):
        raise ValueError("Invalid detector response to empty frame")
    if out.exists():
        if out.read_bytes() != payload:
            raise FileExistsError(f'Refusing to replace different file at {out}')
    else:
        with out.open('xb') as f:
            f.write(payload)
    print(f'Verified {out.name} ({len(payload)} bytes), SHA-256 {digest}. Blank-frame check passed.')


if __name__ == '__main__':
    main()
