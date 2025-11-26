import torch

print("torch version:", torch.__version__)
print("has xpu  :", hasattr(torch, "xpu"))
print("xpu avail:", torch.xpu.is_available() if hasattr(torch, "xpu") else None)

if torch.xpu.is_available():
    print("device count:", torch.xpu.device_count())
    print("device name :", torch.xpu.get_device_name(0))
