# Rebuilding the CPU pose detector

The pose path uses the detector and full landmark weights already supplied in the MediaPipe 0.10.21 wheel. The study archive omits both weights and the generated ONNX file. No API, camera connection, participant data or network access is needed for the rebuild once the packages are installed.

## Environment

The tested setup used CPython 3.12 on Apple silicon, mediapipe 0.10.21, opencv-contrib-python 4.11.0.86, NumPy 1.26.4, protobuf 4.25.9 and flatbuffers 25.12.19. Install dependencies in an isolated environment first. For a machine without internet access, use an existing wheel directory that also includes transitive dependencies.

```sh
python -m pip install --no-index --find-links /path/to/wheels mediapipe==0.10.21 opencv-contrib-python==4.11.0.86 numpy==1.26.4 protobuf==4.25.9 flatbuffers==25.12.19
```

## Build and check

From the directory containing the scripts, run

```sh
python make_onnx.py
```

The default output is detector.onnx beside make_onnx.py. Keep this file next to localpose.py. Use `--out /existing/directory/detector.onnx` to specify another location. A different existing file is never overwritten.

The converter verifies both bundled weights, expands sparse FP16 convolution filters, transposes the detector into channels-first format, and encodes an ONNX IR v7 graph at opset 12. It writes only the relevant wire fields, without bundling a schema or requiring the onnx package. It checks the exact generated SHA-256 and runs a blank-frame inference with OpenCV. The landmark model remains in the installed wheel. A successful offline test reproduced all 11,879,512 bytes of the detector used during development.

| Asset | SHA-256 |
|---|---|
| pose_detection.tflite | 9ba9dd3d42efaaba86b4ff0122b06f29c4122e756b329d89dca1e297fd8f866c |
| pose_landmark_full.tflite | e9a5c5cb17f736fafd4c2ec1da3b3d331d6edbe8a0d32395855aeb2cdfd64b9f |
| detector.onnx | 77424b41ab8a8bfbe624e659270410484a88b65d3306e41dc2a340c7a508fafc |

The script supports only these source assets. A mismatch may indicate a different package build. Check the wheel version and bundled files before proceeding. The original model terms continue to apply.

## Scope

The [detector](https://github.com/google-ai-edge/mediapipe/blob/v0.10.21/mediapipe/modules/pose_detection/pose_detection_cpu.pbtxt) and [ROI alignment](https://github.com/google-ai-edge/mediapipe/blob/v0.10.21/mediapipe/modules/pose_landmark/pose_detection_to_roi.pbtxt) follow MediaPipe's released graph settings. Graph field numbers follow the [ONNX format](https://github.com/onnx/onnx/blob/v1.15.0/onnx/onnx.proto). The local CPU implementation uses one selected detection, raw regressed landmarks and the soft segmentation output. It omits the official pipeline's heatmap refinement and temporal tracking. Rebuilding the same weights does not guarantee equivalent processing across runtimes. The blank-frame check is a software test only.
