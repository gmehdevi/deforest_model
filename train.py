#!/usr/bin/env python3

import os
import sys
import glob
import torch
import configparser
import numpy as np
import segmentation_models_pytorch as smp
from torchmetrics import JaccardIndex, F1Score
from torch import optim
from torch.utils.data import Dataset, DataLoader, random_split
from torchvision import transforms
from PIL import Image

# ─── GLOBAL CONSTANTS ─────────────────────────────────────────────────────────
ENCODER_NAME    = "resnet34"
ENCODER_WEIGHTS = None
# ─────────────────────────────────────────────────────────────────────────────

class PatchDataset(Dataset):
    def __init__(self, img_paths, mask_paths, augment=False,
                 variable_input=False, image_size=None):
        self.img_paths  = img_paths
        self.mask_paths = mask_paths
        self.augment    = augment
        self.variable   = variable_input
        self.sz         = image_size
        self.to_tensor  = transforms.ToTensor()
        self.aug_tf     = transforms.Compose([
            transforms.RandomHorizontalFlip(),
            transforms.RandomVerticalFlip(),
            transforms.RandomRotation(90),
        ])

    def __len__(self):
        return len(self.img_paths)

    def __getitem__(self, i):
        img = np.load(self.img_paths[i])    # (C,H,W)
        msk = np.load(self.mask_paths[i])   # (H,W)
        img = np.moveaxis(img, 0, -1)       # to HWC

        # 1) fixed-size resize?
        if self.sz and not self.variable:
            img = transforms.functional.resize(
                Image.fromarray(img),
                (self.sz, self.sz)
            )
            msk = transforms.functional.resize(
                Image.fromarray(msk),
                (self.sz, self.sz),
                interpolation=0
            )
            img = np.array(img)
            msk = np.array(msk)

        # 2) augmentation?
        if self.augment:
            seed = np.random.randint(0, 1_000_000)
            torch.manual_seed(seed)
            img = self.aug_tf(Image.fromarray(img))
            torch.manual_seed(seed)
            msk = self.aug_tf(Image.fromarray(msk))
            img = np.array(img)
            msk = np.array(msk)

        # 3) to tensor
        img = self.to_tensor(img.astype(np.float32))
        msk = torch.from_numpy(msk.astype(np.float32)).unsqueeze(0)
        return img, msk

class EarlyStopping:
    """Simple early-stopping on a chosen metric."""
    def __init__(self, patience=10, min_delta=1e-4, mode='max'):
        self.patience  = patience
        self.min_delta = min_delta
        self.mode      = mode
        self.best      = None
        self.num_bad   = 0

    def step(self, metric):
        if self.best is None:
            self.best = metric
            return False
        improvement = ((metric - self.best) if self.mode=='max'
                       else (self.best - metric))
        if improvement > self.min_delta:
            self.best    = metric
            self.num_bad = 0
        else:
            self.num_bad += 1
        return self.num_bad >= self.patience

def main():
    # ─── 1) Load config ───────────────────────────────────────────────────────
    cfg = configparser.ConfigParser()
    cfg.read('config.ini')
    d = cfg['DEFAULT']
    t = cfg['TRAINING']

    # ─── 2) Hyperparams & paths ───────────────────────────────────────────────
    data_dir   = d.get('data_dir')
    out_path   = d.get('model_output')
    img_dir    = os.path.join(data_dir, 'images')
    mask_dir   = os.path.join(data_dir, 'masks')
    size       = d.getint('image_size')
    bs         = d.getint('batch_size')
    epochs     = d.getint('epochs')
    val_frac   = d.getfloat('val_ratio')
    fine_tune  = d.getboolean('fine_tune')
    var_input  = d.getboolean('variable_input')
    augment    = d.getboolean('augment')
    shuffle    = d.getboolean('shuffle')
    lr         = d.getfloat('learning_rate')
    model_key  = d.get('model_type').lower()

    # ─── 3) Build model ───────────────────────────────────────────────────────
    model_factories = {
        'deeplabv3+': lambda: smp.DeepLabV3Plus(
            encoder_name=ENCODER_NAME,
            encoder_weights=ENCODER_WEIGHTS,
            classes=1, activation=None
        ),
        'fpn':        lambda: smp.FPN(
            encoder_name=ENCODER_NAME,
            encoder_weights=ENCODER_WEIGHTS,
            classes=1, activation=None
        ),
        'unet':       lambda: smp.Unet(
            encoder_name=ENCODER_NAME,
            encoder_weights=ENCODER_WEIGHTS,
            classes=1, activation=None
        ),
    }
    if model_key not in model_factories:
        print(f"Unknown model_type `{model_key}`. Choose from {list(model_factories)}.")
        sys.exit(1)
    model = model_factories[model_key]()
    if not fine_tune:
        for p in model.encoder.parameters():
            p.requires_grad = False

    # ─── 4) Device & data loaders ────────────────────────────────────────────
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model.to(device)

    imgs  = sorted(glob.glob(os.path.join(img_dir,  '*.npy')))
    masks = sorted(glob.glob(os.path.join(mask_dir, '*.npy')))
    assert len(imgs)==len(masks), "Image/mask count mismatch"

    dataset = PatchDataset(
        img_paths=imgs,
        mask_paths=masks,
        augment=augment,
        variable_input=var_input,
        image_size=size
    )
    n_val       = int(len(dataset)*val_frac)
    n_tr        = len(dataset) - n_val
    tr_ds, val_ds = random_split(dataset, [n_tr, n_val])

    tr_loader  = DataLoader(tr_ds,  batch_size=bs, shuffle=shuffle,
                            num_workers=4, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=bs, shuffle=False,
                            num_workers=2, pin_memory=True)

    # ─── 5) Loss, metrics, optimizer ─────────────────────────────────────────
    criterion  = smp.losses.DiceLoss(mode='binary')
    iou_metric = JaccardIndex(task='binary').to(device)
    f1_metric  = F1Score(task='binary').to(device)
    optimizer  = optim.Adam(model.parameters(), lr=lr)

    # ─── 6) Early stopping setup ──────────────────────────────────────────────
    monitor_key = t.get('early_stopping_monitor', 'val_iou')
    es = EarlyStopping(
        patience  = t.getint('early_stopping_patience'),
        min_delta = t.getfloat('early_stopping_min_delta'),
        mode      = t.get('early_stopping_mode', 'max')
    ) if t.getboolean('use_early_stopping') else None

    best_metric = -float('inf')
    best_state  = None

    # ─── 7) Training loop ─────────────────────────────────────────────────────
    for ep in range(1, epochs+1):
        model.train()
        total_train_loss = 0.0
        for xb, yb in tr_loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            pred = model(xb)
            loss = criterion(pred, yb)
            loss.backward()
            optimizer.step()
            total_train_loss += loss.item() * xb.size(0)
        train_loss = total_train_loss / n_tr

        # ─── 8) Validation ───────────────────────────────────────────────────
        model.eval()
        total_val_loss = total_acc = total_iou = total_f1 = 0.0
        with torch.no_grad():
            for xb, yb in val_loader:
                xb, yb = xb.to(device), yb.to(device)
                out = model(xb)
                total_val_loss += criterion(out, yb).item() * xb.size(0)

                pred_bin = (torch.sigmoid(out) > 0.5).float()
                total_acc  += (pred_bin == yb).float().mean().item() * xb.size(0)
                total_iou  += iou_metric(out, yb).item() * xb.size(0)
                total_f1   += f1_metric(out, yb).item() * xb.size(0)

        val_loss = total_val_loss / n_val
        val_acc  = total_acc  / n_val
        val_iou  = total_iou  / n_val
        val_f1   = total_f1   / n_val

        # choose monitored metric
        current = {
            'val_accuracy': val_acc,
            'val_iou':      val_iou,
            'val_f1':       val_f1,
            'val_loss':    -val_loss
        }[monitor_key]

        # early stopping
        if es and es.step(current):
            print(f"Early stopping at epoch {ep} (no improvement in {monitor_key})")
            break

        # save best
        if current > best_metric:
            best_metric = current
            best_state  = model.state_dict()
            # checkpoint dict:
            torch.save({
                'model_state_dict': best_state,
                'model_type':       model_key,
                'encoder_name':     ENCODER_NAME,
                'encoder_weights':  ENCODER_WEIGHTS,
            }, out_path)

        # log
        print(f"Epoch {ep}/{epochs} | "
              f"train_loss={train_loss:.4f} | val_loss={val_loss:.4f} | "
              f"val_acc={val_acc:.4f} | val_iou={val_iou:.4f} | val_f1={val_f1:.4f}")

    # ─── 9) Final evaluation on best ──────────────────────────────────────────
    if best_state is not None:
        model.load_state_dict(best_state)
        model.eval()
        tot = len(val_ds)
        vl = va = vi = vf = 0.0
        with torch.no_grad():
            for xb, yb in val_loader:
                xb, yb = xb.to(device), yb.to(device)
                out = model(xb)
                vl += criterion(out, yb).item() * xb.size(0)
                pb = (torch.sigmoid(out)>0.5).float()
                va += (pb==yb).float().mean().item() * xb.size(0)
                vi += iou_metric(out, yb).item() * xb.size(0)
                vf += f1_metric(out, yb).item() * xb.size(0)

        print("\n=== Final on best model ===")
        print(f"val_loss={vl/tot:.4f} | val_acc={va/tot:.4f} | "
              f"val_iou={vi/tot:.4f} | val_f1={vf/tot:.4f}")

    print(f"\nTraining complete. Best {monitor_key} = {best_metric:.4f}")
    print("Checkpoint saved to", out_path)


if __name__ == '__main__':
    main()
