#!/usr/bin/env python3
import os
import sys
import glob
import torch
import configparser
import numpy as np
import segmentation_models_pytorch as smp
from segmentation_models_pytorch.utils.metrics import IoU, Fscore
from torch import optim
from torch.utils.data import Dataset, DataLoader, random_split
from torchvision import transforms
from PIL import Image

# -----------------------------------------------------------------------------
# Dataset
# -----------------------------------------------------------------------------
class PatchDataset(Dataset):
    def __init__(self, img_paths, mask_paths,
                 augment=False, variable_input=False, image_size=None):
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
        img = np.moveaxis(img, 0, -1)       # HWC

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
        # higher-is-better if mode=='max'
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

    # model factory
    model_map = {
        'deeplabv3+': lambda: smp.DeepLabV3Plus(
            encoder_name=d.get('encoder_name','resnet34'),
            encoder_weights=d.get('encoder_weights','imagenet'),
            classes=1, activation=None),
        'fpn': lambda: smp.FPN(
            encoder_name=d.get('encoder_name','resnet34'),
            encoder_weights=d.get('encoder_weights','imagenet'),
            classes=1, activation=None),
        'unet': lambda: smp.Unet(
            encoder_name=d.get('encoder_name','resnet34'),
            encoder_weights=d.get('encoder_weights','imagenet'),
            classes=1, activation=None),
    }
    if model_key not in model_map:
        print(f"Unknown model_type `{model_key}`. Choose from {list(model_map)}.")
        sys.exit(1)

    model = model_map[model_key]()
    if not fine_tune:
        for p in model.encoder.parameters():
            p.requires_grad = False

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model.to(device)

    # collect & split
    imgs  = sorted(glob.glob(os.path.join(img_dir,  '*.npy')))
    masks = sorted(glob.glob(os.path.join(mask_dir, '*.npy')))
    assert len(imgs)==len(masks), "Image/mask count mismatch"
    ds    = PatchDataset(imgs, masks,
                         augment=augment,
                         variable_input=var_input,
                         image_size=size)
    n_val = int(len(ds)*val_frac)
    n_tr  = len(ds) - n_val
    tr_ds, val_ds = random_split(ds, [n_tr, n_val])

    tr_loader = DataLoader(tr_ds,  batch_size=bs,
                           shuffle=shuffle, num_workers=4,
                           pin_memory=True)
    val_loader= DataLoader(val_ds, batch_size=bs,
                           shuffle=False, num_workers=2,
                           pin_memory=True)

    # losses & metrics
    criterion  = smp.losses.DiceLoss(mode='binary')
    iou_metric = IoU(threshold=0.5, activation='sigmoid')
    f1_metric  = Fscore(threshold=0.5, activation='sigmoid')
    optimizer  = optim.Adam(filter(lambda p: p.requires_grad, model.parameters()),
                            lr=lr)

    # early stopping setup
    monitor_key = t.get('early_stopping_monitor', 'val_accuracy')
    es = EarlyStopping(
        patience  = t.getint('early_stopping_patience'),
        min_delta = t.getfloat('early_stopping_min_delta'),
        mode      = t.get('early_stopping_mode', 'max')
    ) if t.getboolean('use_early_stopping') else None

    best_metric = -1e9
    best_ckpt   = None

    for ep in range(1, epochs+1):
        # --- TRAIN ---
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

        # --- VALIDATE ---
        model.eval()
        val_loss = val_acc = val_iou = val_f1 = 0.0
        with torch.no_grad():
            for xb, yb in val_loader:
                xb, yb = xb.to(device), yb.to(device)
                pred = model(xb)
                val_loss += criterion(pred, yb).item() * xb.size(0)

                binp = (torch.sigmoid(pred) > 0.5).float()
                val_acc  += (binp == yb).float().mean().item() * xb.size(0)
                val_iou  += iou_metric(pred, yb).item() * xb.size(0)
                val_f1   += f1_metric(pred, yb).item() * xb.size(0)

        val_loss /= n_val
        val_acc  /= n_val
        val_iou  /= n_val
        val_f1   /= n_val

        # pick monitored metric
        current = {
            'val_accuracy': val_acc,
            'val_iou':      val_iou,
            'val_f1':       val_f1,
            'val_loss':    -val_loss
        }.get(monitor_key, val_acc)

        # early stopping
        if es and es.step(current):
            print(f"⏹ Early stopping at epoch {ep} (no improvement in `{monitor_key}`)")
            break

        # save best
        if current > best_metric:
            best_metric = current
            # build checkpoint
            ckpt = {
                'model_state_dict':       model.state_dict(),
                'optimizer_state_dict':   optimizer.state_dict(),
                'epoch':                  ep,
                'model_type':             model_key,
                'encoder_name':           d.get('encoder_name','resnet34'),
                'encoder_weights':        d.get('encoder_weights','imagenet'),
                'config':                 dict(d),
                'training_metrics': {
                    'val_loss': val_loss,
                    'val_accuracy': val_acc,
                    'val_iou': val_iou,
                    'val_f1': val_f1
                }
            }
            best_ckpt = ckpt
            torch.save(ckpt, out_path)

        # epoch summary
        print(
            f"Epoch {ep:>3}/{epochs:<3} | "
            f"train_loss={train_loss:.4f} | "
            f"val_loss={val_loss:.4f} | "
            f"val_acc={val_acc:.4f} | "
            f"val_iou={val_iou:.4f} | "
            f"val_f1={val_f1:.4f}"
        )

    # final eval on best model
    if best_ckpt:
        print("\n=== Final performance on best saved model ===")
        model.load_state_dict(best_ckpt['model_state_dict'])
        model.eval()
        tot = len(val_ds)
        vl = va = vi = vf = 0.0
        with torch.no_grad():
            for xb, yb in val_loader:
                xb, yb = xb.to(device), yb.to(device)
                out = model(xb)
                vl += criterion(out, yb).item()*xb.size(0)
                bp = (torch.sigmoid(out)>0.5).float()
                va += (bp==yb).float().mean().item()*xb.size(0)
                vi += iou_metric(out, yb).item()*xb.size(0)
                vf += f1_metric(out, yb).item()*xb.size(0)

        print(f"val_loss={vl/tot:.4f} | val_acc={va/tot:.4f} | "
              f"val_iou={vi/tot:.4f} | val_f1={vf/tot:.4f}")

    print(f"\n🏁 Training complete. Best `{monitor_key}` = {best_metric:.4f}")
    print("💾 Checkpoint saved to", out_path)


if __name__=='__main__':
    main()
