"""Read the pinned local BlazePose detector and expand CSR-encoded FP16 tensors."""
import hashlib
from pathlib import Path
from importlib.util import find_spec

import numpy as np

DETECTOR_SHA = "9ba9dd3d42efaaba86b4ff0122b06f29c4122e756b329d89dca1e297fd8f866c"
LANDMARK_SHA = "e9a5c5cb17f736fafd4c2ec1da3b3d331d6edbe8a0d32395855aeb2cdfd64b9f"


def load_detector():
    spec = find_spec("mediapipe")
    if spec is None or not spec.origin:
        raise RuntimeError("Install mediapipe==0.10.21 including the bundled models")
    modules = Path(spec.origin).parent / "modules"

    def checked(name, digest):
        source = (modules / name).read_bytes()
        if hashlib.sha256(source).hexdigest() != digest:
            raise ValueError(f"Unrecognized MediaPipe asset {name}")
        return source

    checked("pose_landmark/pose_landmark_full.tflite", LANDMARK_SHA)
    raw_model = checked("pose_detection/pose_detection.tflite", DETECTOR_SHA)
    # Load only the installed FlatBuffers schema. Avoid GUI and font initialization.
    from importlib.util import module_from_spec, spec_from_file_location
    schema=modules.parent/'tasks/metadata/schema_py_generated.py'
    schema_spec=spec_from_file_location('mp_pose_schema',schema)
    sc=module_from_spec(schema_spec)
    schema_spec.loader.exec_module(sc)

    model = sc.ModelT.InitFromObj(sc.Model.GetRootAsModel(raw_model, 0))
    graph = model.subgraphs[0]

    def code(op):
        return model.operatorCodes[op.opcodeIndex].builtinCode

    # All sparse convolutions in this detector compress only the innermost axis.
    ops = []
    for op in graph.operators:
        if code(op) != sc.BuiltinOperator.DENSIFY:
            ops.append(op)
            continue
        tin = graph.tensors[op.inputs[0]]
        tout = graph.tensors[op.outputs[0]]
        s = tin.sparsity
        if (not np.array_equal(s.traversalOrder, np.arange(4)) or
                s.blockMap is not None or
                [m.format for m in s.dimMetadata] != [0, 0, 0, 1] or
                not tin.type == sc.TensorType.FLOAT16 == tout.type):
            raise ValueError("Unsupported sparse tensor")
        raw = model.buffers[tin.buffer].data.view('<f2')
        seg = s.dimMetadata[-1].arraySegments.values.astype(int)
        idx = s.dimMetadata[-1].arrayIndices.values.astype(int)
        if (seg[0] != 0 or len(idx) != len(raw) or len(raw) != seg[-1] or
                np.prod(tin.shape[:-1]) != len(seg) - 1):
            raise ValueError("Invalid sparse dimensions")
        dense = np.zeros((len(seg)-1, tin.shape[-1]), '<f2')
        rows = np.repeat(np.arange(len(seg)-1), np.diff(seg))
        dense[rows, idx] = raw
        if not np.array_equal(dense[rows, idx], raw):
            raise ValueError("Invalid sparse weights")
        buf = sc.BufferT()
        buf.data = dense.reshape(-1).view(np.uint8)
        tout.buffer = len(model.buffers)
        model.buffers.append(buf)
    graph.operators = ops
    return model, graph, code
