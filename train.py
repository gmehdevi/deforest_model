#!/usr/bin/env python3
import os
import sys
import glob
import torch
import configparser
import numpy as np
import segmentation_models_pytorch as smp
from torch import optim
from torch.utils.data import Dataset, DataLoader, random_split, WeightedRandomSampler
from torchvision import transforms
from PIL import Image

# -----------------------------------------------------------------------------
# Dataset
# -----------------------------------------------------------------------------
class PatchDataset(Dataset):
    def __init__(self, img_paths, mask_paths, augment=False, variable_input=False, image_size=None):
        self.img_paths  = img_paths
        self.mask_paths = mask_paths
        self.augment    = augment
        self.variable   = variable_input
        self.sz         = image_size
        self.to_tensor = transforms.ToTensor()
        self.aug_tf = transforms.Compose([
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

        # resize if fixed size
        if self.sz and not self.variable:
            img = transforms.functional.resize(
                Image.fromarray(img), (self.sz, self.sz))
            msk = transforms.functional.resize(
                Image.fromarray(msk), (self.sz, self.sz), interpolation=0)
            img = np.array(img)
            msk = np.array(msk)

        # augment
        if self.augment:
            seed = np.random.randint(0, 1e6)
            torch.manual_seed(seed)
            img = self.aug_tf(Image.fromarray(img))
            torch.manual_seed(seed)
            msk = self.aug_tf(Image.fromarray(msk))
            img = np.array(img)
            msk = np.array(msk)

        # to tensor & normalize 0–1
        img = self.to_tensor(img.astype(np.float32))
        msk = torch.from_numpy(msk.astype(np.float32)).unsqueeze(0)  # 1xHxW
        return img, msk

# -----------------------------------------------------------------------------
# Early Stopping
# -----------------------------------------------------------------------------
class EarlyStopping:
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
        improvement = (metric - self.best) if self.mode=='max' else (self.best - metric)
        if improvement > self.min_delta:
            self.best    = metric
            self.num_bad = 0
        else:
            self.num_bad += 1
        return self.num_bad >= self.patience

# -----------------------------------------------------------------------------
# Main
# -----------------------------------------------------------------------------
def main():
    # load config
    cfg = configparser.ConfigParser()
    cfg.read('config.ini')
    d = cfg['DEFAULT']
    t = cfg['TRAINING']

    # paths & hyperparams
    data_dir     = d.get('data_dir')
    out_path     = d.get('model_output')
    img_dir      = os.path.join(data_dir, 'images')
    mask_dir     = os.path.join(data_dir, 'masks')
    size         = d.getint('image_size')
    bs           = d.getint('batch_size')
    epochs       = d.getint('epochs')
    val_frac     = d.getfloat('val_ratio')
    fine_tune    = d.getboolean('fine_tune')
    var_input    = d.getboolean('variable_input')
    augment      = d.getboolean('augment')
    shuffle      = d.getboolean('shuffle')
    lr           = d.getfloat('learning_rate')
    model_key    = d.get('model_type').lower()
    balance      = d.getboolean('balance_sampler')
    scheduler_ty = t.get('lr_scheduler', 'none').lower()
    plateau_pat  = t.getint('lr_scheduler_patience', 5)
    plateau_fac  = t.getfloat('lr_scheduler_factor', 0.1)

    # build model
    model_map = {
        'deeplabv3+': lambda: smp.DeepLabV3Plus(
            encoder_name='resnet34', encoder_weights='imagenet',
            classes=1, activation=None),
        'fpn':        lambda: smp.FPN(
            encoder_name='resnet34', encoder_weights='imagenet',
            classes=1, activation=None),
        'unet':       lambda: smp.Unet(
            encoder_name='resnet34', encoder_weights='imagenet',
            classes=1, activation=None),
    }
    if model_key not in model_map:
        print(f"Unknown model_type `{model_key}`. Choose from {list(model_map)}.")
        sys.exit(1)
    model = model_map[model_key]()

    # freeze only first two ResNet blocks if not fine_tune
    if not fine_tune:
        enc = model.encoder
        # freeze conv1 + layer1
        for p in enc.conv1.parameters(): p.requires_grad=False
        for p in enc.bn1.parameters():   p.requires_grad=False
        for p in enc.layer1.parameters():p.requires_grad=False
        # leave layer2, layer3, layer4 trainable
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model.to(device)

    # gather paths
    imgs  = sorted(glob.glob(os.path.join(img_dir,  '*.npy')))
    masks = sorted(glob.glob(os.path.join(mask_dir, '*.npy')))
    assert len(imgs)==len(masks), "Image/mask count mismatch"

    # dataset + split
    ds    = PatchDataset(imgs, masks, augment=augment, variable_input=var_input, image_size=size)
    n_val = int(len(ds)*val_frac)
    n_tr  = len(ds) - n_val
    tr_ds, val_ds = random_split(ds, [n_tr, n_val])

    # optionally build a balanced sampler
    if balance:
        # compute positive/negative counts
        labels = []
        for _, m in tr_ds:
            labels.append(m.sum().item()>0)
        pos = sum(labels); neg = len(labels)-pos
        # give each sample a weight inversely proportional to its class freq
        weights = [ (neg/pos) if l else 1.0 for l in labels ]
        sampler = WeightedRandomSampler(weights, num_samples=len(weights), replacement=True)
        tr_loader = DataLoader(tr_ds, batch_size=bs, sampler=sampler, num_workers=4, pin_memory=True)
    else:
        tr_loader = DataLoader(tr_ds, batch_size=bs, shuffle=shuffle, num_workers=4, pin_memory=True)

    val_loader = DataLoader(val_ds, batch_size=bs, shuffle=False, num_workers=2, pin_memory=True)

    # losses + metrics
    criterion  = smp.losses.DiceLoss(mode='binary')
    iou_metric = smp.metrics.IoU(threshold=0.5, activation='sigmoid')
    f1_metric  = smp.metrics.Fscore(threshold=0.5, activation='sigmoid')
    optimizer  = optim.Adam(filter(lambda p: p.requires_grad, model.parameters()), lr=lr)

    # LR scheduler
    if scheduler_ty == 'plateau':
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode='max', patience=plateau_pat, factor=plateau_fac)
    elif scheduler_ty == 'cosine':
        scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    else:
        scheduler = None

    # early stopping
    monitor_key = t.get('early_stopping_monitor', 'val_iou')
    es = EarlyStopping(
        patience  = t.getint('early_stopping_patience'),
        min_delta = t.getfloat('early_stopping_min_delta'),
        mode      = t.get('early_stopping_mode', 'max')
    ) if t.getboolean('use_early_stopping') else None

    best_metric = -1e9
    best_state  = None

    for ep in range(1, epochs+1):
        # --- train ---
        model.train()
        train_loss = 0.0
        for xb, yb in tr_loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            pred = model(xb)
            loss = criterion(pred, yb)
            loss.backward()
            optimizer.step()
            train_loss += loss.item() * xb.size(0)
        train_loss /= n_tr

        # --- validate ---
        model.eval()
        val_loss = val_iou = val_f1 = 0.0
        with torch.no_grad():
            for xb, yb in val_loader:
                xb, yb = xb.to(device), yb.to(device)
                out = model(xb)
                val_loss += criterion(out, yb).item()*xb.size(0)
                val_iou  += iou_metric(out, yb).item()*xb.size(0)
                val_f1   += f1_metric(out, yb).item()*xb.size(0)
        val_loss /= n_val
        val_iou  /= n_val
        val_f1   /= n_val

        # pick monitor
        current = {'val_iou':val_iou,'val_f1':val_f1}.get(monitor_key, val_iou)

        # LR scheduler step
        if scheduler_ty=='plateau' and scheduler:
            scheduler.step(current)

        # early stop
        if es and es.step(current):
            print(f"⏹ Early stop @ epoch {ep} ({monitor_key})")
            break

        # save best
        if current > best_metric:
            best_metric = current
            best_state  = model.state_dict()
            torch.save({
                'model_type':      model_key,
                'encoder_name':    model.encoder_name,
                'encoder_weights': model.encoder_weights,
                'model_state_dict': best_state
            }, out_path)

        print(f"[{ep}/{epochs}] tl={train_loss:.4f} vl={val_loss:.4f} "
              f"IoU={val_iou:.4f} F1={val_f1:.4f}")

    # final evaluation
    if best_state:
        model.load_state_dict(best_state)
        model.eval()
        vl=vi=vf=0.0
        with torch.no_grad():
            for xb, yb in val_loader:
                xb, yb = xb.to(device), yb.to(device)
                out = model(xb)
                vl += criterion(out, yb).item()*xb.size(0)
                vi += iou_metric(out, yb).item()*xb.size(0)
                vf += f1_metric(out, yb).item()*xb.size(0)
        print(f"\n▶ Final ▶ loss={vl/n_val:.4f} IoU={vi/n_val:.4f} F1={vf/n_val:.4f}")

    print(f"\n✅ Done. Best {monitor_key}={best_metric:.4f}")
    print("✔ Model saved to", out_path)


if __name__=='__main__':
    main()
