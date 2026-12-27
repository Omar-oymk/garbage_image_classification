"""Shared training code for the AttNet vs ResNet-50 comparison.

Every notebook imports this file, so the split, the preprocessing and the training steps
are the same on every computer. Only the model and the augmentation change.

The recipe is the one from Nour's notebook:
  stage 1: train only the new last layer      (Adam, lr 0.001,   up to 20 epochs)
  stage 2: also train the last block          (Adam, lr 0.00001, up to 10 epochs)
  both stages stop early after 4 epochs without a better validation loss
"""
import copy
import json
import os
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.model_selection import train_test_split
from torch import nn
from torch.utils.data import DataLoader, Subset
from torchvision import models, transforms
from torchvision.datasets import ImageFolder

PROJECT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT / "data" / "original"
MODELS_DIR = PROJECT / "models"
RESULTS_DIR = PROJECT / "results"
ATTNET_WEIGHTS = MODELS_DIR / "attnet_t1_reimplementation_imagenet.pt"

CLASSES = ["battery", "biological", "cardboard", "clothes", "glass",
           "metal", "paper", "plastic", "shoes", "trash"]
IMAGE_COUNT = 12259
SEED = 42
BATCH_SIZE = 32
PATIENCE = 4
STAGES = {1: dict(lr=1e-3, epochs=20), 2: dict(lr=1e-5, epochs=10)}

MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]
_to_tensor = [transforms.ToTensor(), transforms.Normalize(MEAN, STD)]

# Each augmentation has its own training transform, test transform and choice of class weights
AUGMENTATIONS = {
    # From nourH_test/model1_test_nourH.ipynb
    "nour": dict(
        train=transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.RandomHorizontalFlip(),
            transforms.RandomRotation(15),
            *_to_tensor,
        ]),
        test=transforms.Compose([transforms.Resize((224, 224)), *_to_tensor]),
        class_weights=False,
    ),
    # From preprocessing_abdullah.ipynb
    "abdullah": dict(
        train=transforms.Compose([
            transforms.RandomResizedCrop(224, scale=(0.7, 1.0)),
            transforms.RandomHorizontalFlip(),
            transforms.RandomRotation(15, interpolation=transforms.InterpolationMode.BILINEAR),
            transforms.ColorJitter(brightness=0.2, contrast=0.2),
            *_to_tensor,
        ]),
        test=transforms.Compose([transforms.Resize(256), transforms.CenterCrop(224), *_to_tensor]),
        class_weights=True,
    ),
}


# ---------------------------------------------------------------- data

def load_photos(transform=None):
    """All the photos. Stops if the folder is not the same as on the other computers."""
    if not DATA_DIR.is_dir():
        raise FileNotFoundError(f"Photos not found. Put the 10 class folders in {DATA_DIR}")
    photos = ImageFolder(DATA_DIR, transform=transform)
    if photos.classes != CLASSES or len(photos) != IMAGE_COUNT:
        raise ValueError(f"Expected {IMAGE_COUNT} photos in {len(CLASSES)} classes, but found "
                         f"{len(photos)} photos in {len(photos.classes)}. The split would be different.")
    return photos


def get_split(targets):
    """The same 8857 / 1563 / 1839 split as in both preprocessing notebooks."""
    targets = np.array(targets)
    train_val, test = train_test_split(
        np.arange(len(targets)), test_size=0.15, stratify=targets, random_state=SEED)
    train, val = train_test_split(
        train_val, test_size=0.15, stratify=targets[train_val], random_state=SEED)
    return {"train": train, "val": val, "test": test}


def make_loader(part, augmentation, workers=4, max_batches=None):
    """A loader for 'train', 'val' or 'test'. Only the training photos get random changes."""
    training = part == "train"
    photos = load_photos(AUGMENTATIONS[augmentation]["train" if training else "test"])
    idx = get_split(photos.targets)[part]
    if max_batches:                                    # for quick checks only
        idx = np.random.default_rng(SEED).permutation(idx)[:max_batches * BATCH_SIZE]
    return DataLoader(Subset(photos, idx), batch_size=BATCH_SIZE, shuffle=training,     # type: ignore
                      num_workers=workers, persistent_workers=workers > 0,
                      pin_memory=torch.cuda.is_available())


def get_class_weights(augmentation):
    """Abdullah's class weights, or a weight of 1 for every class (the same as no weights)."""
    if not AUGMENTATIONS[augmentation]["class_weights"]:
        return torch.ones(len(CLASSES))
    targets = np.array(load_photos().targets)
    counts = np.bincount(targets[get_split(targets)["train"]], minlength=len(CLASSES))
    return torch.tensor(counts.sum() / (len(CLASSES) * counts), dtype=torch.float32)


# ---------------------------------------------------------------- models

def build_model(name, pretrained=True):
    """Returns the model, its new last layer, and its last block (used in stage 2)."""
    if name == "resnet50":
        model = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V2 if pretrained else None)
        model.fc = nn.Linear(model.fc.in_features, len(CLASSES))
        return model, model.fc, [model.layer4]
    if name == "attnet":
        from utils.attnet import AttNetT1              # needs timm, so import it only for AttNet
        model = AttNetT1(num_classes=1000)
        if pretrained:
            model.load_state_dict(torch.load(ATTNET_WEIGHTS, map_location="cpu", weights_only=True))
        model.head = nn.Linear(model.head.in_features, len(CLASSES))
        # ResNet's layer4 includes its own downsampling, so AttNet's last block does too
        return model, model.head, [model.downsample_layers[3], model.stages[3], model.norm]
    raise ValueError(f"Unknown model: {name}")


# ---------------------------------------------------------------- training

def run_epoch(model, loader, class_weights, device, optimizer=None):
    """Go through the loader once. The model learns only if there is an optimizer."""
    model.eval()                                       # as in Nour's notebook: keeps BatchNorm unchanged
    loss_sum, weight_sum, correct, seen = 0.0, 0.0, 0, 0
    for x, y in loader:
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        with torch.set_grad_enabled(optimizer is not None):
            scores = model(x)
            loss = nn.functional.cross_entropy(scores, y, weight=class_weights)
        if optimizer is not None:
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        batch_weight = class_weights[y].sum().item()   # equals the batch size when there are no weights
        loss_sum += loss.item() * batch_weight
        weight_sum += batch_weight
        correct += (scores.argmax(1) == y).sum().item()
        seen += len(y)
    if not np.isfinite(loss_sum):
        raise RuntimeError("The loss is not a number anymore. Stopping.")
    return loss_sum / weight_sum, correct / seen


def _save(path, write):
    """Write to a temporary file first, so a crash cannot leave a half-written file behind."""
    tmp = path.with_name(path.name + ".tmp")
    write(tmp)
    for _ in range(20):                                # OneDrive can hold a file for a moment
        try:
            return os.replace(tmp, path)
        except PermissionError:
            time.sleep(0.5)
    os.replace(tmp, path)


def fine_tune(model_name, augmentation, workers=4, max_batches=None, max_epochs=None,
              models_dir=MODELS_DIR, results_dir=RESULTS_DIR):
    """Train one model with one augmentation and save it. Returns the history (one row per epoch).

    Safe to run again: a finished model is not trained twice, and a finished stage 1 is reused.
    max_batches and max_epochs are only for quick checks.
    """
    run = f"{model_name}_{augmentation}"
    models_dir, results_dir = Path(models_dir), Path(results_dir)
    models_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)
    history_path = results_dir / f"{run}_history.json"
    stage_paths = {1: models_dir / f"{run}_stage1.pth", 2: models_dir / f"{run}.pth"}

    history = json.loads(history_path.read_text()) if history_path.exists() else []
    if stage_paths[2].exists() and any(row["stage"] == 2 for row in history):
        print(f"{run} is already trained: {stage_paths[2]}")
        return history

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"=== {run} on {torch.cuda.get_device_name() if device == 'cuda' else 'CPU (very slow)'}")
    train_loader = make_loader("train", augmentation, workers, max_batches)
    val_loader = make_loader("val", augmentation, min(2, workers), max_batches)
    class_weights = get_class_weights(augmentation).to(device)

    torch.manual_seed(SEED)
    model, head, last_block = build_model(model_name)
    model.to(device)

    for stage, settings in STAGES.items():
        # Skip stage 1 if it finished before
        if stage == 1 and stage_paths[1].exists() and any(row["stage"] == 1 for row in history):
            model.load_state_dict(torch.load(stage_paths[1], map_location=device, weights_only=True))
            print("Stage 1 was already finished, continuing with stage 2")
            continue
        history = [row for row in history if row["stage"] < stage]

        torch.manual_seed(SEED + stage)
        for p in model.parameters():
            p.requires_grad = False
        for part in [head] if stage == 1 else [head, *last_block]:
            for p in part.parameters():
                p.requires_grad = True
        learning = [p for p in model.parameters() if p.requires_grad]
        optimizer = torch.optim.Adam(learning, lr=settings["lr"])
        print(f"Stage {stage}: {sum(p.numel() for p in learning):,} parameters learn")

        best, wait, best_weights = float("inf"), 0, None
        for epoch in range(1, (max_epochs or settings["epochs"]) + 1):          # type: ignore
            start = time.time()
            train_loss, train_acc = run_epoch(model, train_loader, class_weights, device, optimizer)
            val_loss, val_acc = run_epoch(model, val_loader, class_weights, device)
            seconds = time.time() - start
            history.append(dict(stage=stage, epoch=epoch, train_loss=train_loss, val_loss=val_loss,
                                train_acc=train_acc, val_acc=val_acc, seconds=round(seconds, 1)))
            better = val_loss < best
            print(f"  epoch {epoch}: train {train_acc:.3f} | val {val_acc:.3f} | "
                  f"val loss {val_loss:.4f} | {seconds:.0f} s{'  <- best' if better else ''}", flush=True)
            if better:
                best, wait, best_weights = val_loss, 0, copy.deepcopy(model.state_dict())
            else:
                wait += 1
                if wait >= PATIENCE:
                    print("  stopped early")
                    break

        model.load_state_dict(best_weights)         # type: ignore
        _save(stage_paths[stage], lambda path: torch.save(best_weights, path))
        _save(history_path, lambda path: path.write_text(json.dumps(history, indent=1)))

    print(f"Finished. Saved {stage_paths[2]} ({sum(row['seconds'] for row in history) / 60:.0f} min)")
    return history


# ---------------------------------------------------------------- testing

@torch.no_grad()
def predict(model_name, augmentation, path, part="test", workers=2, max_batches=None):
    """Load a trained model and return its answers and the true classes."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = build_model(model_name, pretrained=False)[0]
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    model.to(device).eval()
    answers, truth = [], []
    for x, y in make_loader(part, augmentation, workers, max_batches):
        answers.append(model(x.to(device)).argmax(1).cpu())
        truth.append(y)
    return torch.cat(answers).numpy(), torch.cat(truth).numpy()


# ---------------------------------------------------------------- plots

def plot_history(history, title):
    """Loss and accuracy for every epoch. The dotted line is where stage 2 starts."""
    import matplotlib.pyplot as plt
    epochs = range(1, len(history) + 1)
    stage_2 = sum(row["stage"] == 1 for row in history) + 0.5
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.5))
    for ax, key, name in ((axes[0], "loss", "Loss"), (axes[1], "acc", "Accuracy")):
        ax.plot(epochs, [row[f"train_{key}"] for row in history], label="training")
        ax.plot(epochs, [row[f"val_{key}"] for row in history], label="validation")
        ax.axvline(stage_2, color="gray", linestyle=":")
        ax.set_title(f"{title}: {name}")
        ax.set_xlabel("Epoch")
        ax.legend()
    plt.tight_layout()
    plt.show()
