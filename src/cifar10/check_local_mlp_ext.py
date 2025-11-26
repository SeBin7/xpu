# src/cifar10/check_local_mlp_ext.py
import torch

# 프로젝트 루트 기준: src/cpp/__init__.py 에서 export 한 함수
from src.cpp import local_mlp_forward


def main():
    assert torch.xpu.is_available(), "XPU가 안 잡힙니다."

    device = torch.device("xpu")
    print("[Device]", device)

    N = 1024         # 패치 개수
    patch_dim = 9    # 3x3 패치
    hidden_dim = 16  # MLP hidden 크기

    # XPU 위에 랜덤 패치 생성
    patches_flat = torch.randn(N, patch_dim, device=device)

    # 동일 구조의 PyTorch Linear 두 개
    lin1 = torch.nn.Linear(patch_dim, hidden_dim, bias=True).to(device)
    lin2 = torch.nn.Linear(hidden_dim, 1, bias=True).to(device)

    # PyTorch 순수 경로
    with torch.no_grad():
        y_py = lin2(torch.nn.functional.gelu(lin1(patches_flat)))

    # C++ 확장 경로
    with torch.no_grad():
        y_cpp = local_mlp_forward(
            patches_flat,
            lin1.weight, lin1.bias,
            lin2.weight, lin2.bias,
        )

    print("y_py  shape:", y_py.shape, "device:", y_py.device)
    print("y_cpp shape:", y_cpp.shape, "device:", y_cpp.device)

    max_diff = (y_py - y_cpp).abs().max().item()
    print("max |y_py - y_cpp| =", max_diff)


if __name__ == "__main__":
    main()
