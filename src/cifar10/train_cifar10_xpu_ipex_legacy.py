import torch
import torchvision
import torchvision.transforms as T
import intel_extension_for_pytorch as ipex

import time

assert torch.xpu.is_available(), "XPU 사용 불가, 드라이버 체크 요망"

device = torch.device("xpu")

transform = T.Compose([
    T.Resize((32, 32)),
    T.ToTensor(),
    T.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
])

train_dataset = torchvision.datasets.CIFAR10(
    root="datasets/cifar10",
    train= True,
    transform=transform,
    download=True
)

train_loader = torch.utils.data.DataLoader(
    train_dataset,
    batch_size=64,
    shuffle=True,
    num_workers=2,
)

model = torchvision.models.resnet18(num_classes=10)
criterion = torch.nn.CrossEntropyLoss()
optimizer = torch.optim.SGD(model.parameters(), lr=0.01, momentum=0.9)

model.to(device)
criterion.to(device)

# IPEX optimize (FP32)
model, optimizer = ipex.optimize(
    model,
    optimizer=optimizer,
    dtype=torch.float32,   # first step: keep FP32
    inplace=True
)

num_epochs = 1  # 필요하면 10, 20 등으로 변경 가능
num_batches = len(train_loader)

for epoch in range(num_epochs):
    model.train()
    epoch_start = time.time()
    running_loss = 0.0
    running_samples = 0

    for step, (images, labels) in enumerate(train_loader):
        batch_size = images.size(0)

        images = images.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        # accumulate stats
        running_loss += loss.item() * batch_size
        running_samples += batch_size

        # print every 50 steps or at the end of epoch
        if (step + 1) % 50 == 0 or (step + 1) == num_batches:
            elapsed = time.time() - epoch_start
            avg_loss = running_loss / running_samples
            imgs_per_sec = running_samples / elapsed if elapsed > 0 else 0.0
            current_lr = optimizer.param_groups[0]["lr"]

            print(
                f"[epoch {epoch + 1:02d} | "
                f"batch {step + 1:04d}/{num_batches:04d}] "
                f"loss={loss.item():.4f} "
                f"avg_loss={avg_loss:.4f} "
                f"lr={current_lr:.5f} "
                f"samples={running_samples} "
                f"ips={imgs_per_sec:.1f} img/s"
            )
