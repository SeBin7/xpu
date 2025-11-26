# src/cifar10/bench_local_mlp_aten.py
import time
import torch
import torch.nn as nn
import torch.nn.functional as F

def main():
    # XPU 우선, 안 되면 CPU
    device = torch.device("xpu" if torch.xpu.is_available() else "cpu")
    print("[bench] device:", device)

    # CIFAR10 스케일: (B, C, H, W)
    B, C, H, W = 64, 64, 32, 32
    ks = 3
    patch_dim = ks * ks      # 9
    hidden_dim = 16

    # 입력 텐서 (SYCL 코드랑 비슷하게 아무 랜덤 값)
    x = torch.randn(B, C, H, W, device=device)

    # MLP 가중치 (patch_dim -> hidden_dim -> 1)
    lin1 = nn.Linear(patch_dim, hidden_dim, bias=True).to(device)
    lin2 = nn.Linear(hidden_dim, 1, bias=True).to(device)

    # PyTorch의 GELU는 정확 버전, 우리는 근사 버전을 썼지만
    # 벤치마크 목적이므로 성능 비교에는 큰 영향 없음
    def local_mlp_pytorch(x: torch.Tensor) -> torch.Tensor:
        """
        SYCL 커널과 같은 의미의 연산을
        ATen(=PyTorch 연산) 조합으로 구현한 버전.

        흐름:
          1) unfold: (B, C*ks*ks, H*W)
          2) reshape: (B, C, ks*ks, H*W)
          3) (B*C*H*W, ks*ks)로 펼치기
          4) Linear1 + GELU + Linear2
          5) (B, C, H, W)로 다시 reshape
        """
        B, C, H, W = x.shape
        ks = 3
        patch_dim = ks * ks

        # (1) unfold: channel-wise로 3x3 패치 펼침
        patches = F.unfold(
            x,
            kernel_size=ks,
            padding=ks // 2,   # SYCL에서 경계 0패딩한 것과 동일
            stride=1,
        )  # (B, C*ks*ks, H*W)

        # (2) (B, C, ks*ks, H*W)
        patches = patches.view(B, C, patch_dim, H * W)

        # (3) (B, C, H*W, ks*ks) → (B*C*H*W, ks*ks)
        patches_flat = patches.permute(0, 1, 3, 2).contiguous()
        patches_flat = patches_flat.view(B * C * H * W, patch_dim)

        # (4) MLP: patch_dim -> hidden_dim -> 1, GELU 끼워넣기
        h = lin1(patches_flat)
        h = F.gelu(h)
        y_flat = lin2(h)  # (B*C*H*W, 1)

        # (5) (B, C, H, W)로 복원
        y = y_flat.view(B, C, H, W)
        return y

    # 워밍업 (JIT, 캐시 등 초기 비용 제거)
    with torch.no_grad():
        for _ in range(5):
            _ = local_mlp_pytorch(x)
    if device.type == "xpu":
        torch.xpu.synchronize()

    # 본 벤치마크
    iters = 10
    t0 = time.time()
    with torch.no_grad():
        for _ in range(iters):
            _ = local_mlp_pytorch(x)
    if device.type == "xpu":
        torch.xpu.synchronize()
    t1 = time.time()

    avg_ms = (t1 - t0) * 1000.0 / iters
    print(f"[ATen local MLP] avg = {avg_ms:.4f} ms over {iters} iters")


if __name__ == "__main__":
    main()
