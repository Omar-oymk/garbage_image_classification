"""3-fold cross-validation, done the same way as in Nour's notebook.

The training and validation photos are cut into 3 equal parts (folds). The model is trained 3 times,
and each time another part is used for validation. The average of the 3 scores is more reliable
than one score. The test photos are never used here.

As in Nour's notebook, only the new last layer learns, for up to 30 epochs, and the training stops
after 4 epochs without a better validation loss. The score of a fold is its best validation accuracy.
"""
import copy
import time

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import StratifiedKFold, train_test_split
from torch.utils.data import DataLoader, Subset

from utils.training import (AUGMENTATIONS, CLASSES, MODELS_DIR, PATIENCE, RESULTS_DIR, SEED, _save,
                            build_model, load_photos, make_loader, run_epoch)

FOLDS = 3
EPOCHS = 30

SETTINGS = {
    "base": dict(batch=32, lr=0.001, early_stop=True),
    "batch16": dict(batch=16, lr=0.001, early_stop=True),
    "batch64": dict(batch=64, lr=0.001, early_stop=True),
    "lr0.01": dict(batch=32, lr=0.01, early_stop=True),
    "lr0.0001": dict(batch=32, lr=0.0001, early_stop=True),
    # Not in Nour's notebook. It shows the effect of early stopping and of the number of epochs
    "no_early_stop": dict(batch=32, lr=0.001, early_stop=False),
}

# ResNet-50 with Nour's augmentation: best validation accuracy of each fold,
# copied from the output "Per fold best" in nourH_test/model1_test_nourH.ipynb
NOUR_RESNET50 = {
    "base": [0.9462, 0.9439, 0.9433],
    "batch16": [0.9444, 0.9453, 0.9439],
    "batch64": [0.9462, 0.9453, 0.9473],
    "lr0.01": [0.9312, 0.9387, 0.9274],
    "lr0.0001": [0.9349, 0.9364, 0.9297],
}


def get_folds(targets):
    """The same 3 folds as in Nour's notebook: a list of (training photos, validation photos)."""
    targets = np.array(targets)
    train_val, _ = train_test_split(
        np.arange(len(targets)), test_size=0.15, stratify=targets, random_state=SEED)
    folds = StratifiedKFold(n_splits=FOLDS, shuffle=True, random_state=SEED)
    return [(train_val[a], train_val[b]) for a, b in folds.split(train_val, targets[train_val])]


def _csv_path(model_name, augmentation, results_dir):
    return results_dir / f"cv_{model_name}_{augmentation}.csv"


def _head_path(model_name, augmentation, setting, fold, models_dir):
    # Only the last layer learns, so it is the only part we need to save
    return models_dir / f"cv_{model_name}_{augmentation}_{setting}_fold{fold}_head.pth"


def _train_fold(model_name, augmentation, fold, batch, lr, early_stop,
                workers=4, max_batches=None, max_epochs=None):
    """Train on two parts, validate on the third. Returns one row per epoch and the best last layer."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    train_photos = load_photos(AUGMENTATIONS[augmentation]["train"])
    val_photos = load_photos(AUGMENTATIONS[augmentation]["test"])
    targets = np.array(train_photos.targets)
    train_idx, val_idx = get_folds(targets)[fold]

    # Count only the training photos of this fold, so nothing is learned from its validation photos
    weights = torch.ones(len(CLASSES))
    if AUGMENTATIONS[augmentation]["class_weights"]:
        counts = np.bincount(targets[train_idx], minlength=len(CLASSES))
        weights = torch.tensor(counts.sum() / (len(CLASSES) * counts), dtype=torch.float32)
    weights = weights.to(device)

    if max_batches:                                    # for quick checks only
        shuffled = np.random.default_rng(SEED)
        train_idx = shuffled.permutation(train_idx)[:max_batches * batch]
        val_idx = shuffled.permutation(val_idx)[:max_batches * batch]

    torch.manual_seed(SEED)
    model, head, _ = build_model(model_name)
    for p in model.parameters():
        p.requires_grad = False
    for p in head.parameters():
        p.requires_grad = True
    model.to(device)
    optimizer = torch.optim.Adam(head.parameters(), lr=lr)

    def loader(photos, idx, shuffle, helpers):
        return DataLoader(Subset(photos, idx), batch_size=batch, shuffle=shuffle, num_workers=helpers,
                          persistent_workers=helpers > 0, pin_memory=device == "cuda")
    train_loader = loader(train_photos, train_idx, True, workers)
    val_loader = loader(val_photos, val_idx, False, min(2, workers))

    rows, best, wait, best_head = [], float("inf"), 0, None
    for epoch in range(1, (max_epochs or EPOCHS) + 1):
        start = time.time()
        train_loss, train_acc = run_epoch(model, train_loader, weights, device, optimizer)
        val_loss, val_acc = run_epoch(model, val_loader, weights, device)
        rows.append(dict(fold=fold + 1, epoch=epoch, train_loss=train_loss, val_loss=val_loss,
                         train_acc=train_acc, val_acc=val_acc, seconds=round(time.time() - start, 1)))
        print(f"    epoch {epoch}: train {train_acc:.3f} | val {val_acc:.3f} | val loss {val_loss:.4f}", flush=True)
        if val_loss < best:
            best, wait, best_head = val_loss, 0, copy.deepcopy(head.state_dict())
        else:
            wait += 1
            if early_stop and wait >= PATIENCE:
                break
    return rows, best_head


def cross_validate(model_name, augmentation, settings=("base",), results_dir=RESULTS_DIR,
                   models_dir=MODELS_DIR, **quick):
    """Cross-validate one model with one augmentation, for each of the settings.

    Safe to run again: the results are saved after every fold, and finished folds are skipped.
    """
    results_dir.mkdir(parents=True, exist_ok=True)
    path = _csv_path(model_name, augmentation, results_dir)
    results = pd.read_csv(path) if path.exists() else pd.DataFrame(columns=["setting", "fold"])
    for setting in settings:
        for fold in range(FOLDS):
            name = f"{model_name}, {augmentation}, {setting}, fold {fold + 1} of {FOLDS}"
            if ((results["setting"] == setting) & (results["fold"] == fold + 1)).any():
                print(f"{name}: already done")
                continue
            print(name, flush=True)
            rows, best_head = _train_fold(model_name, augmentation, fold, **SETTINGS[setting], **quick)
            _save(_head_path(model_name, augmentation, setting, fold + 1, models_dir),
                  lambda tmp: torch.save(best_head, tmp))
            new = pd.DataFrame(rows)
            new.insert(0, "setting", setting)
            results = new if results.empty else pd.concat([results, new], ignore_index=True)
            _save(path, lambda tmp: results.to_csv(tmp, index=False))
            print(f"  best validation accuracy {new['val_acc'].max():.4f} "
                  f"({new['seconds'].sum() / 60:.0f} min)", flush=True)
    return results


def cv_table(results_dir=RESULTS_DIR):
    """Every finished cross-validation in one table, in percent, with Nour's ResNet-50 results."""
    scores = {("resnet50", "nour", setting): folds for setting, folds in NOUR_RESNET50.items()}
    for model_name in ("resnet50", "attnet"):
        for augmentation in AUGMENTATIONS:
            path = _csv_path(model_name, augmentation, results_dir)
            if path.exists():
                best = pd.read_csv(path).groupby(["setting", "fold"])["val_acc"].max()
                for setting in SETTINGS:
                    if setting in best.index and len(best[setting]) == FOLDS:
                        scores[model_name, augmentation, setting] = best[setting].tolist()
    table = pd.DataFrame(scores, index=[f"fold {i + 1}" for i in range(FOLDS)]).T * 100
    table.index.names = ["model", "augmentation", "setting"]
    folds = table.copy()
    table["average"] = folds.mean(axis=1)
    table["spread (std)"] = folds.std(axis=1)
    return table.round(2)


def best_setting(model_name, augmentation, results_dir=RESULTS_DIR):
    """The setting with the highest average validation accuracy, chosen the way Nour did."""
    table = cv_table(results_dir).xs((model_name, augmentation), level=("model", "augmentation"))
    table = table[[SETTINGS[setting]["early_stop"] for setting in table.index]]
    best = table["average"].idxmax()
    print(f"Best of {', '.join(table.index)}: {best} ({table.loc[best, 'average']:.2f}%)")
    return best


@torch.no_grad()
def test_fold(model_name, augmentation, setting, fold=1, part="test",
              models_dir=MODELS_DIR, workers=2, **quick):
    """Test the model of one fold on the test photos. Returns its answers and the true classes.

    Nour tested the model of the first fold, so that is the default here too.
    """
    path = _head_path(model_name, augmentation, setting, fold, models_dir)
    if not path.exists():
        print(f"The model of {setting}, fold {fold} was not saved, so it is trained again first")
        with torch.enable_grad():
            _, best_head = _train_fold(model_name, augmentation, fold - 1, **SETTINGS[setting], **quick)
        _save(path, lambda tmp: torch.save(best_head, tmp))
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, head, _ = build_model(model_name)
    head.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    model.to(device).eval()
    answers, truth = [], []
    for x, y in make_loader(part, augmentation, workers, quick.get("max_batches")):
        answers.append(model(x.to(device)).argmax(1).cpu())
        truth.append(y)
    return torch.cat(answers).numpy(), torch.cat(truth).numpy()


def plot_cv(results, title):
    """Loss and accuracy of every fold, one row per setting."""
    import matplotlib.pyplot as plt
    settings = list(dict.fromkeys(results["setting"]))
    fig, axes = plt.subplots(len(settings), 2, figsize=(12, 3.8 * len(settings)), squeeze=False)
    for row, setting in zip(axes, settings):
        for ax, key, name in ((row[0], "loss", "Loss"), (row[1], "acc", "Accuracy")):
            for fold, part in results[results["setting"] == setting].groupby("fold"):
                ax.plot(part["epoch"], part[f"train_{key}"], color=f"C{fold}", label=f"fold {fold} training")
                ax.plot(part["epoch"], part[f"val_{key}"], "--", color=f"C{fold}", label=f"fold {fold} validation")
            ax.set_title(f"{title}, {setting}: {name}")
            ax.set_xlabel("Epoch")
            ax.legend(fontsize=7)
    plt.tight_layout()
    plt.show()
