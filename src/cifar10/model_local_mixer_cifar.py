import torch
import torch.nn as nn
import torch.nn.functional as F

LOGGED_CPP_GLOBAL = False
LOGGED_PY_GLOBAL = False
LOGGED_CPP_FUSED_CPU = False  
LOGGED_SYCL_GLOBAL = False

try:
    # 프로젝트 루트 기준 import 경로는 폴더 구조에 맞게 조절
    from src.cpp import local_mlp_forward, HAS_SYCL_LOCAL_MIXER, local_mixer_sycl_forward
    HAS_CPP_LOCAL_MLP = True
except ImportError:
    HAS_CPP_LOCAL_MLP = False

class LocalMixerBlock(nn.Module):
    """
    로컬 패치(예: 3x3) 단위로 MLP를 적용하는 블록.

    아이디어:
      - 입력 x: (B, C, H, W)
      - 각 위치마다 C개의 3x3 패치를 뽑아서 (B, C, 9, H*W)로 펼침
      - 각 (채널, 위치)의 9차원 벡터에 작은 MLP를 적용해 스칼라로 압축
      - 다시 (B, C, H, W)로 reshape
      - 채널 게이트(sigmoid)로 조절 후 residual 연결

    특징:
      - conv + BN + ReLU 같은 전형적인 패턴이 아니라
        unfold/reshape/einsum 스타일이라 자동 그래프 fusion이 어렵다.
    """

    def __init__(
        self,
        channels: int,
        kernel_size: int = 3,
        hidden_dim: int = 16,
        use_cpp: bool = True,  # C++ 커널 사용 여부
        use_sycl: bool = True
    ) -> None:
        super().__init__()
        self.channels = channels
        self.kernel_size = kernel_size
        self.hidden_dim = hidden_dim
        # C++ 확장 사용 여부(전역 HAS_CPP_LOCAL_MLP 와 함께 체크)
        self.use_cpp = use_cpp
        self.use_sycl = use_sycl

        patch_dim = kernel_size * kernel_size

        # 패치(예: 3x3=9차원)를 MLP로 스칼라 1개로 압축
        self.mlp = nn.Sequential(
            nn.Linear(patch_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 1),
        )

        # 출력 feature 정규화 + 게이트
        self.norm = nn.BatchNorm2d(channels)
        self.gate = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(channels, channels, kernel_size=1),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        global LOGGED_CPP_GLOBAL, LOGGED_PY_GLOBAL, LOGGED_CPP_FUSED_CPU, LOGGED_SYCL_GLOBAL

        # 입력 텐서 shape
        B, C, H, W = x.shape
        ks = self.kernel_size
        patch_dim = ks * ks

        # 1) SYCL fused 경로: XPU + SYCL 확장 사용 가능 + hidden_dim 범위 안
        use_sycl_now = (
            self.use_sycl
            and HAS_SYCL_LOCAL_MIXER
            and x.device.type == "xpu"
            and ks == 3
            and self.mlp[0].out_features <= 64  # MAX_HIDDEN 제한
        )

        if use_sycl_now:
            if not LOGGED_SYCL_GLOBAL:
                print(
                    f"[LocalMixerBlock] Using SYCL fused local_mixer_sycl_forward (device={x.device})",
                    flush=True,
                )
                LOGGED_SYCL_GLOBAL = True

            # Linear 레이어 가중치/바이어스를 그대로 SYCL 커널에 전달
            lin1 = self.mlp[0]  # Linear(9 -> hidden_dim)
            lin2 = self.mlp[2]  # Linear(hidden_dim -> 1)

            # 여기서 mixed: (B, C, H, W) 형식으로 바로 나와야 함
            mixed = local_mixer_sycl_forward(
                x,
                lin1.weight,
                lin1.bias,
                lin2.weight,
                lin2.bias,
            )

        else:
            # 2) 기존 unfold + (C++ ATen MLP or Python MLP) 경로
            patches = F.unfold(
                x, kernel_size=ks, padding=ks // 2, stride=1
            )  # (B, C*ks*ks, H*W)

            patches = patches.view(B, C, patch_dim, H * W)
            patches_flat = patches.permute(0, 1, 3, 2).contiguous()
            patches_flat = patches_flat.view(B * C * H * W, patch_dim)

            use_cpp_now = (
                self.use_cpp
                and HAS_CPP_LOCAL_MLP
                and patches_flat.device.type == "xpu"
            )

            if use_cpp_now:
                if not LOGGED_CPP_GLOBAL:
                    print(
                        f"[LocalMixerBlock] Using C++ local_mlp_forward (device={patches_flat.device})",
                        flush=True,
                    )
                    LOGGED_CPP_GLOBAL = True

                lin1 = self.mlp[0]
                lin2 = self.mlp[2]
                mixed_flat = local_mlp_forward(
                    patches_flat,
                    lin1.weight,
                    lin1.bias,
                    lin2.weight,
                    lin2.bias,
                )
            else:
                if not LOGGED_PY_GLOBAL:
                    print(
                        f"[LocalMixerBlock] Using Python MLP path (device={patches_flat.device})",
                        flush=True,
                    )
                    LOGGED_PY_GLOBAL = True
                mixed_flat = self.mlp(patches_flat)

            mixed = mixed_flat.view(B, C, H * W)
            mixed = mixed.view(B, C, H, W)

        # 3) 공통 tail: BN + 게이트 + residual (SYCL/CPP/Python 경로 모두 공통)
        mixed = self.norm(mixed)
        gate = self.gate(x)
        out = x + mixed * gate
        return out

    # def forward(self, x: torch.Tensor) -> torch.Tensor:
    #     """
    #     x: (B, C, H, W)
    #     """
    #     B, C, H, W = x.shape
    #     ks = self.kernel_size
    #     patch_dim = ks * ks

    #     # 1) unfold: 각 위치의 로컬 패치를 펼친다.
    #     #    결과: (B, C * ks * ks, H * W)
    #     patches = F.unfold(
    #         x, kernel_size=ks, padding=ks // 2, stride=1
    #     )

    #     # 2) (B, C, ks*ks, H*W)로 reshape
    #     patches = patches.view(B, C, patch_dim, H * W)

    #     # 3) (B * C * H * W, ks*ks)로 펼쳐서
    #     #    각 패치 벡터를 MLP에 통과시킨다.
    #     #    permute: (B, C, H*W, ks*ks) -> view
    #     patches_flat = patches.permute(0, 1, 3, 2).contiguous()  # (B, C, H*W, ks*ks)
    #     patches_flat = patches_flat.view(B * C * H * W, patch_dim)

    #     mixed_flat = self.mlp(patches_flat)  # (B*C*H*W, 1)

    #     # 4) 다시 (B, C, H, W)로 모양 복원
    #     mixed = mixed_flat.view(B, C, H * W)
    #     mixed = mixed.view(B, C, H, W)

    #     # 5) 정규화 + 게이트
    #     mixed = self.norm(mixed)           # (B, C, H, W)
    #     gate = self.gate(x)               # (B, C, 1, 1), 채널별 스케일
    #     out = x + mixed * gate            # residual + 게이팅

    #     return out


class LocalMixerStage(nn.Module):
    """
    해상도/채널을 조정하는 downsample conv + 여러 개의 LocalMixerBlock으로 구성된 stage.

    예:
      - 첫 블록에서 stride=2 conv로 해상도 반으로 줄이기
      - 이후 블록들은 동일 해상도 유지
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        num_blocks: int,
        kernel_size: int = 3,
        hidden_dim: int = 16,
        downsample: bool = True,
        use_cpp: bool = True,  # 추가: 이 stage에서 C++ 경로 사용할지
    ) -> None:
        super().__init__()

        # 1) 해상도/채널 변경용 conv (필요 시 stride=2)
        stride = 2 if downsample else 1
        self.proj = nn.Conv2d(
            in_channels,
            out_channels,
            kernel_size=3,
            stride=stride,
            padding=1,
            bias=False,
        )
        self.proj_bn = nn.BatchNorm2d(out_channels)
        self.proj_relu = nn.ReLU(inplace=True)

        # 2) LocalMixerBlock 여러 개
        blocks: list[nn.Module] = []
        for _ in range(num_blocks):
            blocks.append(
                LocalMixerBlock(
                    channels=out_channels,
                    kernel_size=kernel_size,
                    hidden_dim=hidden_dim,
                    use_cpp=use_cpp,  # 여기서 전달
                )
            )

        self.blocks = nn.Sequential(*blocks)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # 해상도/채널 조정 conv
        x = self.proj(x)
        x = self.proj_bn(x)
        x = self.proj_relu(x)

        # Local MLP mixer 블록들
        x = self.blocks(x)
        return x


class CIFARLocalMixerNet(nn.Module):
    """
    CIFAR10(32x32)용 Local MLP Mixer 기반 CNN.
    ...
    """

    def __init__(
        self,
        num_classes: int = 10,
        base_channels: int = 64,
        mixer_hidden: int = 16,
        mixer_kernel: int = 3,
        use_cpp_mlp: bool = True,  # 추가: 전체 네트워크에서 C++ Local MLP 사용 여부
    ) -> None:
        super().__init__()

        self.use_cpp_mlp = use_cpp_mlp

        self.stem = nn.Sequential(
            nn.Conv2d(
                3, base_channels, kernel_size=3, stride=1, padding=1, bias=False
            ),
            nn.BatchNorm2d(base_channels),
            nn.ReLU(inplace=True),
        )

        # stage 구성
        self.stage1 = LocalMixerStage(
            in_channels=base_channels,
            out_channels=base_channels,
            num_blocks=2,
            kernel_size=mixer_kernel,
            hidden_dim=mixer_hidden,
            downsample=False,  # 32x32 유지
            use_cpp=self.use_cpp_mlp,
        )

        self.stage2 = LocalMixerStage(
            in_channels=base_channels,
            out_channels=base_channels * 2,
            num_blocks=2,
            kernel_size=mixer_kernel,
            hidden_dim=mixer_hidden,
            downsample=True,   # 16x16
            use_cpp=self.use_cpp_mlp,
        )

        self.stage3 = LocalMixerStage(
            in_channels=base_channels * 2,
            out_channels=base_channels * 4,
            num_blocks=2,
            kernel_size=mixer_kernel,
            hidden_dim=mixer_hidden,
            downsample=True,   # 8x8
            use_cpp=self.use_cpp_mlp,
        )

        self.stage4 = LocalMixerStage(
            in_channels=base_channels * 4,
            out_channels=base_channels * 8,
            num_blocks=2,
            kernel_size=mixer_kernel,
            hidden_dim=mixer_hidden,
            downsample=True,   # 4x4
            use_cpp=self.use_cpp_mlp,
        )

        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(base_channels * 8, num_classes)

        self._init_weights()


    def _init_weights(self) -> None:
        """
        Conv / BN / Linear 가중치 초기화.
        """
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(
                    m.weight, mode="fan_out", nonlinearity="relu"
                )
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1.0)
                nn.init.constant_(m.bias, 0.0)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0.0, 0.01)
                nn.init.constant_(m.bias, 0.0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)     # (B, 64, 32, 32)
        x = self.stage1(x)   # (B, 64, 32, 32)
        x = self.stage2(x)   # (B, 128, 16, 16)
        x = self.stage3(x)   # (B, 256, 8, 8)
        x = self.stage4(x)   # (B, 512, 4, 4)

        x = self.avgpool(x)  # (B, 512, 1, 1)
        x = torch.flatten(x, 1)
        x = self.fc(x)
        return x


def create_cifar_local_mixer(
    num_classes: int = 10,
    base_channels: int = 32,
    mixer_hidden: int = 8,
    mixer_kernel: int = 3,
) -> CIFARLocalMixerNet:
    """
    CIFAR LocalMixerNet 생성용 팩토리 함수.
    """
    return CIFARLocalMixerNet(
        num_classes=num_classes,
        base_channels=base_channels,
        mixer_hidden=mixer_hidden,
        mixer_kernel=mixer_kernel,
    )


if __name__ == "__main__":
    # 간단 shape 테스트
    model = create_cifar_local_mixer(num_classes=10)
    x = torch.randn(4, 3, 32, 32)
    y = model(x)
    print("Input :", x.shape)
    print("Output:", y.shape)
