import torch

dummy = torch.randn(
    1,
    3,
    256,
    256
).cuda()

torch.onnx.export(
    model,
    dummy,
    "midas_small.onnx",
    opset_version=11
)