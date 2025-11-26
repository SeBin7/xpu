# Intel GPU(XPU)용 PyTorch 가이드

이 리포지터리는 “순정 PyTorch + XPU 백엔드”를 기준으로 Intel GPU 실험을 진행한다.  
아래 순서를 그대로 따라 하면 XPU가 켜진 PyTorch 환경을 만들고, 성능을 튜닝할 수 있다.

## 1. PyTorch(XPU) 기본 설치

PyTorch 공식 문서에서 안내하는 Intel GPU 설치 방법은 사실상 아래 한 줄이다.

```bash
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/xpu
```

- 일반 CPU 휠이 아니라 `xpu` 백엔드가 내장된 휠이 내려온다.
- SYCL/oneAPI 런타임과 oneDNN이 함께 패키징되어 있어 `setvars.sh` 호출 없이 바로 쓸 수 있다.
- 요약하면 **드라이버만 맞다면, 별도 SDK 없이도 XPU까지 포함된 PyTorch**라는 뜻이다.

## 2. 설치 시 주의사항

- `source /opt/intel/oneapi/setvars.sh`로 기존 oneAPI 환경을 덮어쓰지 않는다.
- `LD_LIBRARY_PATH`에 oneAPI 2024/2025 경로를 무작위로 추가하지 않는다.
- Intel Extension for PyTorch(IPEX)의 XPU 빌드는 아직 성숙도가 낮으므로, **기본 PyTorch가 정상 동작하는지 확인한 뒤** 필요할 때만 설치한다.

## 3. XPU 인식 확인

```python
import torch

print("torch version:", torch.__version__)
print("has xpu      :", hasattr(torch, "xpu"))
print("xpu avail    :", torch.xpu.is_available() if hasattr(torch, "xpu") else None)

if torch.xpu.is_available():
    print("device count:", torch.xpu.device_count())
    print("device name :", torch.xpu.get_device_name(0))
```

## 4. IPEX / oneCCL 관련 메모

- Intel 공식 설치 가이드는 여전히 [pytorch-extension.intel.com](https://pytorch-extension.intel.com/installation?platform=gpu&version=v2.8.10%2Bxpu&os=linux%2Fwsl2&package=pip)에 정리돼 있다.
- pip 명령 예시는 아래와 같지만, 최신 PyTorch 2.8 이후 XPU 지원 공지 변경으로 인해 **일부 조합은 더 이상 휠이 배포되지 않는다.**

```bash
python -m pip install torch==2.8.0 torchvision==0.23.0 torchaudio==2.8.0 --index-url https://download.pytorch.org/whl/xpu
python -m pip install intel-extension-for-pytorch==2.8.10+xpu --extra-index-url https://pytorch-extension.intel.com/release-whl/stable/xpu/us/
python -m pip install oneccl_bind_pt==2.8.0+xpu --index-url https://pytorch-extension.intel.com/release-whl/stable/xpu/us/
```

- 해당 조합이 “지원 종료”라고 표시될 때가 많으니, 우선 순정 PyTorch로 기능을 확인하고 그 후에 IPEX를 얹는 전략을 추천한다.

## 5. 학습/추론 튜닝 팁

### 5-1. DataLoader 병목 제거

- CPU에서 데이터를 올리는 속도가 느리면 XPU가 쉬는 시간이 길어진다.
- `pin_memory=True`, `persistent_workers=True`, `prefetch_factor` 등을 켜고, 배치 크기와 워커 수를 넉넉히 잡는다.

```python
train_loader = torch.utils.data.DataLoader(
    train_dataset,
    batch_size=128,          # 메모리 허용 시 128~256까지 시도
    shuffle=True,
    num_workers=4,           # CPU 코어 수를 보고 4~8 사이로 조정
    pin_memory=True,
    persistent_workers=True,
    prefetch_factor=4,
)

for images, labels in train_loader:
    images = images.to(device, non_blocking=True)
    labels = labels.to(device, non_blocking=True)
```

### 5-2. `channels_last` 메모리 레이아웃

- ResNet 계열처럼 컨볼루션 비율이 높은 모델은 `channels_last`로 변환하면 메모리 접근 효율이 좋아질 수 있다.

```python
model = torchvision.models.resnet18(num_classes=10).to(device)
model = model.to(memory_format=torch.channels_last)

images = images.to(device, non_blocking=True)
images = images.to(memory_format=torch.channels_last)
```

### 5-3. AMP(BF16) 활용

- XPU는 BF16 속성을 전제로 설계되었다. `torch.amp.autocast(device_type="xpu", dtype=torch.bfloat16)`을 쓰면 연산량과 메모리를 아낄 수 있다.
- `torch.amp.GradScaler`는 아직 `device_type="xpu"`를 직접 지원하지 않으므로, 추후 지원되면 다시 시도한다.

```python
for images, labels in train_loader:
    images = images.to(device, non_blocking=True).to(memory_format=torch.channels_last)
    labels = labels.to(device, non_blocking=True)

    optimizer.zero_grad(set_to_none=True)

    with torch.amp.autocast(device_type="xpu", dtype=torch.bfloat16):
        outputs = model(images)
        loss = criterion(outputs, labels)

    loss.backward()
    optimizer.step()
```

### 5-4. `torch.compile`로 그래프 최적화

- PyTorch 2.8 이상에서는 XPU 대상 그래프 최적화도 활성화되어 있다.

```python
model = torch.compile(model)
```

- 첫 실행은 컴파일 때문에 느리지만, 이후 반복 처리 구간에서 fused kernel 덕분에 IPS가 올라갈 수 있다.  
  작은 모델/짧은 학습에서는 체감이 적을 수 있으니 상황에 따라 켜고 끈다.

---

위 과정을 거치면 순정 PyTorch만으로도 XPU 학습/추론을 검증할 수 있다.  
추가 최적화(IPEX, oneCCL 등)는 기본 동작을 확인한 뒤 단계적으로 시도하자.
