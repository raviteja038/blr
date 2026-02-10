import os
from pathlib import Path
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, random_split
from torchvision.datasets import ImageFolder
from tqdm import tqdm

from model_utils import build_model, get_transforms

def compute_class_weights(dataset: ImageFolder, device: str):
    counts = torch.zeros(len(dataset.classes), dtype=torch.float)
    for _, y in dataset.samples:
        counts[y] += 1
    counts = torch.clamp(counts, min=1.0)
    weights = 1.0 / counts
    weights = weights / weights.sum() * len(dataset.classes)
    return weights.to(device)

def set_trainable(model, classifier_only: bool):
    if classifier_only:
        for p in model.parameters():
            p.requires_grad = False
        for p in model.classifier.parameters():
            p.requires_grad = True
    else:
        for p in model.parameters():
            p.requires_grad = True

def validate(model, val_loader, device):
    model.eval()
    correct, total = 0, 0
    with torch.no_grad():
        for x, y in val_loader:
            x, y = x.to(device), y.to(device)
            out = model(x)
            pred = out.argmax(1)
            correct += (pred == y).sum().item()
            total += y.size(0)
    return correct / max(1, total)

def main():
    data_dir = Path("../bloodcells_dataset")
    assert data_dir.exists(), f"Dataset not found: {data_dir}"

    # CPU friendly
    epochs_stage1 = 3
    epochs_stage2 = 5
    batch_size = 16
    lr1 = 1e-3
    lr2 = 2e-4
    val_split = 0.2

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("Device:", device)

    train_tfm, val_tfm = get_transforms(224)

    base_train = ImageFolder(str(data_dir), transform=train_tfm)
    class_names = base_train.classes
    print("Classes:", class_names)
    print("Total images:", len(base_train))

    n_total = len(base_train)
    n_val = int(n_total * val_split)
    n_train = n_total - n_val
    train_ds, val_idx = random_split(
        base_train, [n_train, n_val], generator=torch.Generator().manual_seed(42)
    )

    base_val = ImageFolder(str(data_dir), transform=val_tfm)
    val_ds = torch.utils.data.Subset(base_val, val_idx.indices)

    num_workers = 0  # windows safe
    pin = True if device == "cuda" else False

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=num_workers, pin_memory=pin)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=pin)

    model = build_model(len(class_names)).to(device)

    weights = compute_class_weights(base_train, device=device)
    loss_fn = nn.CrossEntropyLoss(weight=weights)

    os.makedirs("models", exist_ok=True)
    best_path = Path("models/hematovision.pth")
    best_acc = 0.0

    # Stage 1
    print("\nStage 1: Train classifier only")
    set_trainable(model, classifier_only=True)
    opt = torch.optim.Adam(filter(lambda p: p.requires_grad, model.parameters()), lr=lr1)

    for epoch in range(1, epochs_stage1 + 1):
        model.train()
        pbar = tqdm(train_loader, desc=f"S1 {epoch}/{epochs_stage1}")
        for x, y in pbar:
            x, y = x.to(device), y.to(device)
            opt.zero_grad()
            out = model(x)
            loss = loss_fn(out, y)
            loss.backward()
            opt.step()
            pbar.set_postfix(loss=float(loss.item()))

        acc = validate(model, val_loader, device)
        print(f"Stage1 Epoch {epoch}: val_acc={acc:.4f}")
        if acc > best_acc:
            best_acc = acc
            torch.save({"model": model.state_dict(), "classes": class_names}, best_path)
            print("✅ Saved best:", best_path)

    # Stage 2
    print("\nStage 2: Fine-tune entire model")
    set_trainable(model, classifier_only=False)
    opt = torch.optim.Adam(model.parameters(), lr=lr2)

    for epoch in range(1, epochs_stage2 + 1):
        model.train()
        pbar = tqdm(train_loader, desc=f"S2 {epoch}/{epochs_stage2}")
        for x, y in pbar:
            x, y = x.to(device), y.to(device)
            opt.zero_grad()
            out = model(x)
            loss = loss_fn(out, y)
            loss.backward()
            opt.step()
            pbar.set_postfix(loss=float(loss.item()))

        acc = validate(model, val_loader, device)
        print(f"Stage2 Epoch {epoch}: val_acc={acc:.4f}")
        if acc > best_acc:
            best_acc = acc
            torch.save({"model": model.state_dict(), "classes": class_names}, best_path)
            print("✅ Saved best:", best_path)

    print("\nDone. Best val accuracy:", best_acc)

if __name__ == "__main__":
    main()
