"""
CIFAR-10 + LocalMixerNet + XPU 학습 스크립트.

- 모델  : CIFARLocalMixerNet (Local MLP Mixer 블록 사용)
- 디바이스 : Intel XPU (torch.xpu)
- 데이터셋 : CIFAR-10 (32x32 컬러 이미지)
"""

import time
from pathlib import Path
from typing import Optional

import torch
import torch.nn as nn
import torch.optim as optim
import torch.utils.data as data
import torchvision
import torchvision.transforms as T

# ------------------------------------------------------------
# 모델 import
#   - 파일 구조에 따라 경로는 조정 필요
# ------------------------------------------------------------
from src.cifar10.model_local_mixer_cifar import create_cifar_local_mixer
# 예: src/cifar10/model_local_mixer_cifar.py 라면
# from src.cifar10.model_local_mixer_cifar import create_cifar_local_mixer


# ------------------------------------------------------------
# 하이퍼파라미터 설정
# ------------------------------------------------------------
BATCH_SIZE = 128
NUM_EPOCHS = 200

LR = 0.1
MOMENTUM = 0.9
WEIGHT_DECAY = 5e-4

NUM_WORKERS = 4          # DataLoader용 CPU 스레드 수
PREFETCH_FACTOR = 2
PIN_MEMORY = True

DATA_ROOT = "datasets/cifar10"  # CIFAR-10 다운로드 경로
LOG_INTERVAL = 10              # 학습 중 몇 step마다 로그 출력할지


# ------------------------------------------------------------
# 유틸 함수들
# ------------------------------------------------------------
def get_device() -> torch.device:
    """
    XPU 디바이스 객체를 얻는다.
    torch.xpu.is_available() 체크를 포함.
    """
    assert torch.xpu.is_available(), "XPU 사용 불가. oneAPI / 드라이버 설정을 확인하세요."
    return torch.device("xpu")


def get_dataloaders(batch_size: int) -> tuple[data.DataLoader, data.DataLoader]:
    """
    CIFAR-10 train / test DataLoader 생성.
    """
    # CIFAR-10에서 많이 사용하는 정규화 값
    cifar10_mean = (0.4914, 0.4822, 0.4465)
    cifar10_std = (0.2023, 0.1994, 0.2010)

    # 학습용 데이터 변환: 간단한 데이터 증강 포함
    train_transform = T.Compose([
        T.RandomCrop(32, padding=4),
        T.RandomHorizontalFlip(),
        T.ToTensor(),
        T.Normalize(cifar10_mean, cifar10_std),
    ])

    # 테스트용 데이터 변환: 증강 없이 정규화만 적용
    test_transform = T.Compose([
        T.ToTensor(),
        T.Normalize(cifar10_mean, cifar10_std),
    ])

    # train 데이터셋
    train_dataset = torchvision.datasets.CIFAR10(
        root=DATA_ROOT,
        train=True,
        transform=train_transform,
        download=True,
    )

    # test 데이터셋
    test_dataset = torchvision.datasets.CIFAR10(
        root=DATA_ROOT,
        train=False,
        transform=test_transform,
        download=True,
    )

    # train DataLoader
    train_loader = data.DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=NUM_WORKERS,
        pin_memory=PIN_MEMORY,
        prefetch_factor=PREFETCH_FACTOR,
        persistent_workers=NUM_WORKERS > 0,
    )

    # test DataLoader
    test_loader = data.DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=PIN_MEMORY,
        prefetch_factor=PREFETCH_FACTOR,
        persistent_workers=NUM_WORKERS > 0,
    )

    return train_loader, test_loader


def _enable_bn_batch_stats(model: nn.Module) -> list[dict[str, object]]:
    """
    BatchNorm2d가 eval 모드에서 엉뚱한 값을 내는 XPU 백엔드 문제를 회피하기 위해
    임시로 train 모드(batch 통계 사용)로 전환하고, 실행 후 원복할 수 있도록 상태를 저장한다.
    """
    bn_states: list[dict[str, object]] = []
    for module in model.modules():
        if isinstance(module, nn.BatchNorm2d):
            state = {
                "module": module,
                "training": module.training,
                "running_mean": module.running_mean.detach().clone()
                if module.track_running_stats
                else None,
                "running_var": module.running_var.detach().clone()
                if module.track_running_stats
                else None,
                "num_batches_tracked": module.num_batches_tracked.detach().clone()
                if module.track_running_stats
                else None,
            }
            module.train()
            bn_states.append(state)
    return bn_states


def _restore_bn_states(bn_states: list[dict[str, object]]) -> None:
    """
    _enable_bn_batch_stats 에서 저장한 상태로 BatchNorm2d 모듈을 되돌린다.
    """
    for state in bn_states:
        module: nn.BatchNorm2d = state["module"]  # type: ignore[assignment]
        if state["training"]:
            module.train()
        else:
            module.eval()

        if not module.track_running_stats:
            continue

        module.running_mean.copy_(state["running_mean"])  # type: ignore[arg-type]
        module.running_var.copy_(state["running_var"])  # type: ignore[arg-type]
        module.num_batches_tracked.copy_(state["num_batches_tracked"])  # type: ignore[arg-type]


def train_one_epoch(
    model: nn.Module,
    loader: data.DataLoader,
    criterion: nn.Module,
    optimizer: optim.Optimizer,
    device: torch.device,
    epoch: int,
) -> tuple[float, float]:
    """
    한 epoch 동안 학습 수행.

    반환:
        avg_loss : 전체 epoch 평균 loss
        avg_acc  : 전체 epoch 평균 정확도 (%)
    """
    model.train()

    running_loss = 0.0
    running_correct = 0
    running_samples = 0

    start_time = time.time()

    for step, (images, labels) in enumerate(loader, start=1):
        # 배치를 XPU로 전송
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        # 옵티마이저 기울기 초기화
        optimizer.zero_grad()

        # 순전파
        outputs = model(images)
        loss = criterion(outputs, labels)

        loss_value = loss.detach().to("cpu").item()

        # 역전파 + 가중치 업데이트
        loss.backward()
        optimizer.step()

        # 통계치 갱신
        batch_size = images.size(0)
        running_loss += loss_value * batch_size

        preds = outputs.argmax(dim=1)

        preds_cpu = preds.detach().to("cpu")
        labels_cpu = labels.detach().to("cpu")
        running_correct += (preds_cpu == labels_cpu).sum().item()
        running_samples += batch_size

        # 중간 로그 출력
        if step % LOG_INTERVAL == 0:
            elapsed = time.time() - start_time
            avg_loss = running_loss / running_samples
            avg_acc = 100.0 * running_correct / running_samples
            imgs_per_sec = running_samples / elapsed if elapsed > 0 else 0.0

            print(
                f"[Train] Epoch {epoch:02d} "
                f"Step {step:04d}/{len(loader):04d} "
                f"Loss={loss_value:.4f} "
                f"AvgLoss={avg_loss:.4f} "
                f"Acc={avg_acc:.2f}% "
                f"Samples={running_samples} "
                f"IPS={imgs_per_sec:.1f} img/s"
            )

    avg_loss = running_loss / running_samples
    avg_acc = 100.0 * running_correct / running_samples
    return avg_loss, avg_acc


def evaluate(
    model: nn.Module,
    loader: data.DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> tuple[float, float]:
    """
    검증(또는 테스트) 루프.

    반환:
        avg_loss : 평균 loss
        avg_acc  : 평균 정확도 (%)
    """
    prev_training = model.training
    model.eval()

    bn_states: Optional[list[dict[str, object]]] = None
    if device.type == "xpu":
        # XPU BatchNorm eval 문제가 있을 때 배치 통계를 사용하도록 강제
        bn_states = _enable_bn_batch_stats(model)

    running_loss = 0.0
    running_correct = 0
    running_samples = 0

    start_time = time.time()

    with torch.no_grad():
        for images, labels in loader:
            # ★★★ train과 똑같이 둘 다 device로 보냄
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

            outputs = model(images)
            loss = criterion(outputs, labels)

            batch_size = images.size(0)
            loss_value = loss.detach().to("cpu").item()

            # loss는 샘플 수 기준으로 누적 후 마지막에 평균
            running_loss += loss_value * batch_size

            preds = outputs.argmax(dim=1)
            # 일부 XPU 백엔드에서 bool 비교/합 연산을 직접 호출하면 오류가 발생하므로 CPU로 옮겨 처리
            preds_cpu = preds.detach().to("cpu")
            labels_cpu = labels.detach().to("cpu")
            running_correct += (preds_cpu == labels_cpu).sum().item()
            running_samples += batch_size

    if bn_states is not None:
        _restore_bn_states(bn_states)

    if prev_training:
        model.train()

    avg_loss = running_loss / running_samples
    avg_acc = 100.0 * running_correct / running_samples

    elapsed = time.time() - start_time
    ips = running_samples / elapsed if elapsed > 0 else 0.0

    print(
        f"[Eval] Loss={avg_loss:.4f} "
        f"Acc={avg_acc:.2f}% "
        f"Samples={running_samples} "
        f"IPS={ips:.1f} img/s"
    )

    return avg_loss, avg_acc



# ------------------------------------------------------------
# 메인 진입점
# ------------------------------------------------------------
def main() -> None:
    # XPU 디바이스 선택
    device = get_device()
    print(f"[Device] Using device: {device}")

    # DataLoader 생성
    train_loader, test_loader = get_dataloaders(BATCH_SIZE)

    # LocalMixerNet 모델 생성
    model = create_cifar_local_mixer(
        num_classes=10,
        base_channels=64,
        mixer_hidden=16,
        mixer_kernel=3,
    )
    model.to(device)

    # 손실 함수 (CrossEntropy)
    criterion = nn.CrossEntropyLoss()
    criterion.to(device)

    # 옵티마이저 (CIFAR-10에서 자주 쓰는 SGD + momentum)
    optimizer = optim.SGD(
        model.parameters(),
        lr=LR,
        momentum=MOMENTUM,
        weight_decay=WEIGHT_DECAY,
    )

    # 간단한 LR 스케줄러 (MultiStep) – epoch 수가 짧아도 문제 없음
    scheduler = optim.lr_scheduler.MultiStepLR(
        optimizer,
        milestones=[60, 120, 160],
        gamma=0.2,
    )

    best_acc = 0.0

    for epoch in range(1, NUM_EPOCHS + 1):
        print(f"\n===== Epoch {epoch}/{NUM_EPOCHS} =====")

        # 1) Train
        train_loss, train_acc = train_one_epoch(
            model, train_loader, criterion, optimizer, device, epoch
        )

        print(
            f"[Train Summary] Epoch {epoch:02d} "
            f"Loss={train_loss:.4f} Acc={train_acc:.2f}%"
        )

        # 2) Eval
        val_loss, val_acc = evaluate(model, test_loader, criterion, device)

        print(
            f"[Val Summary]   Epoch {epoch:02d} "
            f"Loss={val_loss:.4f} Acc={val_acc:.2f}% "
            f"LR={optimizer.param_groups[0]['lr']:.5f}"
        )

        # 최고 정확도 갱신 시 체크포인트 저장
        if val_acc > best_acc:
            best_acc = val_acc
            ckpt_path = Path("cifar_local_mixer_best.pth")
            torch.save(
                {
                    "epoch": epoch,
                    "model_state": model.state_dict(),
                    "optimizer_state": optimizer.state_dict(),
                    "best_acc": best_acc,
                },
                ckpt_path,
            )
            print(f"[Checkpoint] Best model updated (Acc={best_acc:.2f}%) -> {ckpt_path}")

        scheduler.step()

    print(f"\nTraining finished. Best test accuracy: {best_acc:.2f}%")

if __name__ == "__main__":
    main()
