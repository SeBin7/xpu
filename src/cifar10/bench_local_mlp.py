# src/cifar10/bench_local_mlp.py

import time
import torch

from src.cifar10.model_local_mixer_cifar import LocalMixerBlock, HAS_CPP_LOCAL_MLP

device = torch.device("xpu" if torch.xpu.is_available() else "cpu")
print("[bench] device:", device)

B, C, H, W = 64, 64, 32, 32
ks = 3
hidden_dim = 16

x = torch.randn(B, C, H, W, device=device)

# 1) Python 경로 블록
block_py = LocalMixerBlock(
    channels=C,
    kernel_size=ks,
    hidden_dim=hidden_dim,
    use_cpp=False,
).to(device)
block_py.eval()

# 2) C++ 경로 블록
block_cpp = LocalMixerBlock(
    channels=C,
    kernel_size=ks,
    hidden_dim=hidden_dim,
    use_cpp=True,
).to(device)
block_cpp.eval()

# warmup
with torch.no_grad():
    for _ in range(5):
        y = block_py(x)
        y = block_cpp(x)

def bench(fn, name, iters=20):
    torch.xpu.synchronize() if device.type == "xpu" else None
    t0 = time.time()
    with torch.no_grad():
        for _ in range(iters):
            y = fn(x)
    torch.xpu.synchronize() if device.type == "xpu" else None
    dt = (time.time() - t0) * 1000 / iters
    print(f"[{name}] avg = {dt:.3f} ms")

bench(block_py, "python")
if HAS_CPP_LOCAL_MLP:
    bench(block_cpp, "cpp")
else:
    print("[cpp] extension not available")
