#!/usr/bin/env python3

import os
import sys
import glob
import random
import torch
import configparser
import numpy as np
import segmentation_models_pytorch as smp
from torchmetrics import JaccardIndex, F1Score
from torch import optim
from torch.utils.data import Dataset, DataLoader, random_split
from torchvision import transforms
from torchvision.transforms import InterpolationMode
from PIL import Image, ImageDraw

# Available backbones and their pretrained-weights options:
#   • resnet18        → ['imagenet', 'ssl', 'swsl']
#   • resnet34        → ['imagenet']
#   • resnet50        → ['imagenet', 'ssl', 'swsl']
#   • resnet101       → ['imagenet']
#   • resnet152       → ['imagenet']
#   • resnext50_32x4d → ['imagenet', 'ssl', 'swsl']
#   • resnext101_32x4d → ['ssl', 'swsl']
#   • resnext101_32x8d → ['imagenet', 'instagram', 'ssl', 'swsl']
#   • resnext101_32x16d → ['instagram', 'ssl', 'swsl']
#   • resnext101_32x32d → ['instagram']
#   • resnext101_32x48d → ['instagram']
#   • dpn68           → ['imagenet']
#   • dpn68b          → ['imagenet+5k']
#   • dpn92           → ['imagenet+5k']
#   • dpn98           → ['imagenet']
#   • dpn107          → ['imagenet+5k']
#   • dpn131          → ['imagenet']
#   • vgg11           → ['imagenet']
#   • vgg11_bn        → ['imagenet']
#   • vgg13           → ['imagenet']
#   • vgg13_bn        → ['imagenet']
#   • vgg16           → ['imagenet']
#   • vgg16_bn        → ['imagenet']
#   • vgg19           → ['imagenet']
#   • vgg19_bn        → ['imagenet']
#   • senet154        → ['imagenet']
#   • se_resnet50     → ['imagenet']
#   • se_resnet101    → ['imagenet']
#   • se_resnet152    → ['imagenet']
#   • se_resnext50_32x4d → ['imagenet']
#   • se_resnext101_32x4d → ['imagenet']
#   • densenet121     → ['imagenet']
#   • densenet169     → ['imagenet']
#   • densenet201     → ['imagenet']
#   • densenet161     → ['imagenet']
#   • inceptionresnetv2 → ['imagenet', 'imagenet+background']
#   • inceptionv4     → ['imagenet', 'imagenet+background']
#   • efficientnet-b0 → ['imagenet', 'advprop']
#   • efficientnet-b1 → ['imagenet', 'advprop']
#   • efficientnet-b2 → ['imagenet', 'advprop']
#   • efficientnet-b3 → ['imagenet', 'advprop']
#   • efficientnet-b4 → ['imagenet', 'advprop']
#   • efficientnet-b5 → ['imagenet', 'advprop']
#   • efficientnet-b6 → ['imagenet', 'advprop']
#   • efficientnet-b7 → ['imagenet', 'advprop']
#   • mobilenet_v2    → ['imagenet']
#   • xception        → ['imagenet']
#   • timm-efficientnet-b0 → ['imagenet', 'advprop', 'noisy-student']
#   • timm-efficientnet-b1 → ['imagenet', 'advprop', 'noisy-student']
#   • timm-efficientnet-b2 → ['imagenet', 'advprop', 'noisy-student']
#   • timm-efficientnet-b3 → ['imagenet', 'advprop', 'noisy-student']
#   • timm-efficientnet-b4 → ['imagenet', 'advprop', 'noisy-student']
#   • timm-efficientnet-b5 → ['imagenet', 'advprop', 'noisy-student']
#   • timm-efficientnet-b6 → ['imagenet', 'advprop', 'noisy-student']
#   • timm-efficientnet-b7 → ['imagenet', 'advprop', 'noisy-student']
#   • timm-efficientnet-b8 → ['imagenet', 'advprop']
#   • timm-efficientnet-l2 → ['noisy-student', 'noisy-student-475']
#   • timm-tf_efficientnet_lite0 → ['imagenet']
#   • timm-tf_efficientnet_lite1 → ['imagenet']
#   • timm-tf_efficientnet_lite2 → ['imagenet']
#   • timm-tf_efficientnet_lite3 → ['imagenet']
#   • timm-tf_efficientnet_lite4 → ['imagenet']
#   • timm-skresnet18 → ['imagenet']
#   • timm-skresnet34 → ['imagenet']
#   • timm-skresnext50_32x4d → ['imagenet']
#   • mit_b0          → ['imagenet']
#   • mit_b1          → ['imagenet']
#   • mit_b2          → ['imagenet']
#   • mit_b3          → ['imagenet']
#   • mit_b4          → ['imagenet']
#   • mit_b5          → ['imagenet']
#   • mobileone_s0    → ['imagenet']
#   • mobileone_s1    → ['imagenet']
#   • mobileone_s2    → ['imagenet']
#   • mobileone_s3    → ['imagenet']
#   • mobileone_s4    → ['imagenet']

ENCODER_NAME    = "efficientnet-b7"
ENCODER_WEIGHTS = "imagenet"

class PatchDataset(Dataset):
    def __init__(self, img_paths, mask_paths, augment=False, image_size=None):
        self.img_paths  = img_paths
        self.mask_paths = mask_paths
        self.augment    = augment
        self.sz         = image_size

        self.to_tensor  = transforms.ToTensor()

        self.img_tf     = transforms.Compose([
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomVerticalFlip(p=0.5),
            transforms.ColorJitter(
                brightness=0.2,
                contrast=0.2,
                saturation=0.2,
                hue=0.2
            ),
        ])
        self.mask_tf    = transforms.Compose([
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomVerticalFlip(p=0.5),
        ])

    def __len__(self):
        return len(self.img_paths)

    def __getitem__(self, i):
        img = np.load(self.img_paths[i])
        msk = np.load(self.mask_paths[i])
        img = np.moveaxis(img, 0, -1) 

        pil_img = transforms.functional.resize(
            Image.fromarray(img.astype(np.uint8)),
            (self.sz, self.sz)
        )
        pil_msk = transforms.functional.resize(
            Image.fromarray(msk.astype(np.uint8)),
            (self.sz, self.sz),
            interpolation=InterpolationMode.NEAREST
        )

        if self.augment:
            seed = random.randint(0, 1_000_000)
            torch.manual_seed(seed)
            pil_img = self.img_tf(pil_img)
            torch.manual_seed(seed)
            pil_msk = self.mask_tf(pil_msk)

        img = np.array(pil_img).astype(np.float32)
        msk = np.array(pil_msk).astype(np.float32)

        img = self.to_tensor(img) 
        msk = torch.from_numpy(msk).unsqueeze(0) 

        return img, msk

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

def make_rgb_from_tensor(img_tensor):
    patch = img_tensor.cpu().numpy()
    C, H, W = patch.shape
    bands = patch[:3] if C>=3 else np.concatenate([patch[0:1]]*3, axis=0)
    rgb = np.stack([
        ((b - b.min())/(b.max()-b.min())*255).astype(np.uint8)
        for b in bands
    ], axis=-1)
    return rgb

def save_visual(epoch, out_dir, img_tensor, label_mask, pred_mask):
    label_arr = label_mask.squeeze().cpu().numpy()
    pred_arr  = pred_mask.squeeze().cpu().numpy()
    img_arr   = make_rgb_from_tensor(img_tensor)

    H, W = label_arr.shape
    canvas = Image.new('RGB', (W*3, H))
    canvas.paste(Image.fromarray(img_arr),             (0,   0))
    canvas.paste(Image.fromarray((label_arr*255).astype(np.uint8)).convert('RGB'), (W,   0))
    canvas.paste(Image.fromarray((pred_arr*255).astype(np.uint8)).convert('RGB'),  (2*W, 0))

    draw = ImageDraw.Draw(canvas)
    draw.text((5, 5), "Image", fill="white")
    draw.text((W+5, 5), "Label", fill="white")
    draw.text((2*W+5,5), "Pred",  fill="white")
    canvas.save(os.path.join(out_dir, f'epoch_{epoch:03d}.png'))

class DiceTverskyLoss(torch.nn.Module):
    def __init__(self, dice_weight: float = 1.0, tversky_weight: float = 1.0):
        super().__init__()
        self.dice     = smp.losses.DiceLoss(mode='binary')
        self.tversky  = smp.losses.TverskyLoss(mode='binary')
        self.dw       = dice_weight
        self.tw       = tversky_weight

    def forward(self, y_pred, y_true):
        d = self.dice(y_pred, y_true)
        t = self.tversky(y_pred, y_true)
        return self.dw * d + self.tw * t
    

class EdgeWeightedDiceLoss(torch.nn.Module):
    def __init__(self, edge_weight: float = 2.0, smooth: float = 1e-6):
        super().__init__()
        self.edge_weight = edge_weight
        self.smooth      = smooth
        self.register_buffer('laplacian', torch.tensor([[[[ 1,  1,  1],
                                                          [ 1, -8,  1],
                                                          [ 1,  1,  1]]]],
                                                        dtype=torch.float32))
    def forward(self, y_pred, y_true):
        kernel = self.laplacian.to(y_true.device)
        edges  = torch.nn.functional.conv2d(y_true, kernel, padding=1).abs()
        edge_mask = (edges > 0).float()
        weight_map = 1.0 + self.edge_weight * edge_mask

        inter = (weight_map * y_pred * y_true).sum(dim=(2,3))
        union = (weight_map * y_pred).sum(dim=(2,3)) + \
                (weight_map * y_true).sum(dim=(2,3))

        dice_score = (2*inter + self.smooth) / (union + self.smooth)
        return 1.0 - dice_score.mean()


def main():
    cfg = configparser.ConfigParser()
    cfg.read('config.ini')
    d = cfg['DEFAULT']; t = cfg['TRAINING']

    data_dir     = d.get('data_dir')
    out_path     = d.get('model_output')
    img_dir      = os.path.join(data_dir, 'images')
    mask_dir     = os.path.join(data_dir, 'masks')
    size         = d.getint('image_size')
    bs           = d.getint('batch_size')
    epochs       = d.getint('epochs')
    val_frac     = d.getfloat('val_ratio')
    fine_tune    = d.getboolean('fine_tune')
    augment      = d.getboolean('augment')
    shuffle      = d.getboolean('shuffle')
    lr           = d.getfloat('learning_rate')
    model_key    = d.get('model_type').lower()
    loss_type    = d.get('loss_type').lower()
    sched_type   = d.get('scheduler', fallback='none').lower()
    sched_type   = None if sched_type=='none' else sched_type
    sched_patience= t.getint('scheduler_patience')

    factories = {
        'deeplabv3+': lambda: smp.DeepLabV3Plus(
            encoder_name=ENCODER_NAME,
            encoder_weights=ENCODER_WEIGHTS,
            classes=1, activation=None
        ),
        'fpn': lambda: smp.FPN(
            encoder_name=ENCODER_NAME,
            encoder_weights=ENCODER_WEIGHTS,
            classes=1, activation=None
        ),
        'unet': lambda: smp.Unet(
            encoder_name=ENCODER_NAME,
            encoder_weights=ENCODER_WEIGHTS,
            classes=1, activation=None
        ),
    }
    if model_key not in factories:
        print(f"Unknown model_type `{model_key}`."); sys.exit(1)
    model = factories[model_key]()
    if not fine_tune:
        for p in model.encoder.parameters(): p.requires_grad=False


    losses = {
        'dice':    lambda: smp.losses.DiceLoss(mode='binary'),
        'bce':     lambda: smp.losses.SoftBCEWithLogitsLoss(),
        'focal':   lambda: smp.losses.FocalLoss(mode='binary'),
        'tversky': lambda: smp.losses.TverskyLoss(mode='binary'),
        'jaccard': lambda: smp.losses.JaccardLoss(mode='binary'),
        'lovasz':  lambda: smp.losses.LovaszLoss(mode='binary'),
        'dice_tversky':   lambda: DiceTverskyLoss(dice_weight=0.2, tversky_weight=0.8),
        'edge_weighted_dice': lambda: EdgeWeightedDiceLoss(edge_weight=1.2),
    }
    if loss_type not in losses:
        print(f"Unknown loss_type `{loss_type}`."); sys.exit(1)
    criterion = losses[loss_type]()

    device      = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model.to(device)

    imgs  = sorted(glob.glob(os.path.join(img_dir,  '*.npy')))
    masks = sorted(glob.glob(os.path.join(mask_dir, '*.npy')))
    assert len(imgs)==len(masks), "Image/mask count mismatch"

    dataset = PatchDataset(imgs, masks, augment=augment, image_size=size)
    n_val   = int(len(dataset)*val_frac)
    n_tr    = len(dataset)-n_val
    tr_ds, val_ds = random_split(dataset, [n_tr, n_val])

    tr_loader = DataLoader(tr_ds,  batch_size=bs, shuffle=shuffle, num_workers=4, pin_memory=True)
    val_loader= DataLoader(val_ds, batch_size=bs, shuffle=False,   num_workers=2, pin_memory=True)

    optimizer = optim.Adam(model.parameters(), lr=lr)
    if sched_type=='plateau':
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=sched_patience)
    elif sched_type=='cosine':
        scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    else:
        scheduler = None

    iou_metric = JaccardIndex(task='binary').to(device)
    f1_metric  = F1Score(task='binary').to(device)
    es         = EarlyStopping(
        patience=t.getint('early_stopping_patience'),
        min_delta=t.getfloat('early_stopping_min_delta'),
        mode=t.get('early_stopping_mode','max')
    ) if t.getboolean('use_early_stopping') else None

    best_metric = -float('inf'); best_state=None
    vis_dir = os.path.join(data_dir,'visualizations'); os.makedirs(vis_dir,exist_ok=True)

    for ep in range(1, epochs+1):
        # ─── TRAIN ───────────────────────────────────────────────────
        model.train()
        train_loss = 0.0
        for xb,yb in tr_loader:
            xb,yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            out = model(xb)
            loss= criterion(out,yb)
            loss.backward()
            optimizer.step()
            train_loss += loss.item()*xb.size(0)
        train_loss /= n_tr

        # ─── VALID ───────────────────────────────────────────────────
        model.eval()
        val_loss=val_acc=val_iou=val_f1=0.0
        with torch.no_grad():
            for xb,yb in val_loader:
                xb,yb = xb.to(device), yb.to(device)
                out = model(xb)
                val_loss += criterion(out,yb).item()*xb.size(0)
                pred = (torch.sigmoid(out)>0.5).float()
                val_acc += (pred==yb).float().mean().item()*xb.size(0)
                val_iou += iou_metric(pred,yb).item()*xb.size(0)
                val_f1  += f1_metric(pred,yb).item()*xb.size(0)

        val_loss /= n_val; val_acc/= n_val; val_iou/=n_val; val_f1/=n_val

        # ─── VISUALIZE───────────────────────────────
        idx_vis = random.randrange(len(val_ds))
        xb0,yb0 = val_ds[idx_vis]
        with torch.no_grad():
            out0 = model(xb0.unsqueeze(0).to(device))
            pred0= (torch.sigmoid(out0)>0.5).float().cpu()
        save_visual(ep, vis_dir, xb0.cpu(), yb0.cpu(), pred0)

        # ─── SCHEDULER & EARLY STOP ──────────────────────────────────
        if scheduler:
            if sched_type=='plateau': scheduler.step(val_loss)
            else:                     scheduler.step()
        current = val_iou if t.get('early_stopping_monitor','val_iou')=='val_iou' else -val_loss
        if es and es.step(current):
            print(f"Early stopping at epoch {ep}"); break

        # ─── CHECKPOINT ──────────────────────────────────────────────
        if current > best_metric:
            best_metric, best_state = current, model.state_dict()
            torch.save({
                'model_state_dict': best_state,
                'model_type':       model_key,
                'encoder_name':     ENCODER_NAME,
                'encoder_weights':  ENCODER_WEIGHTS
            }, out_path)

        print(f"Epoch {ep}/{epochs} "
              f"train_loss={train_loss:.4f} val_loss={val_loss:.4f} "
              f"val_acc={val_acc:.4f} val_iou={val_iou:.4f} val_f1={val_f1:.4f}")

    # ─── FINAL EVAL ON BEST ────────────────────────────────────────
    if best_state is not None:
        model.load_state_dict(best_state)
        model.eval()
        tot= len(val_ds); vl=va=vi=vf=0.0
        with torch.no_grad():
            for xb,yb in val_loader:
                xb,yb = xb.to(device), yb.to(device)
                out = model(xb)
                vl += criterion(out,yb).item()*xb.size(0)
                pred= (torch.sigmoid(out)>0.5).float()
                va += (pred==yb).float().mean().item()*xb.size(0)
                vi += iou_metric(pred,yb).item()*xb.size(0)
                vf += f1_metric(pred,yb).item()*xb.size(0)
        print("\n=== Final on best model ===")
        print(f"val_loss={vl/tot:.4f} val_acc={va/tot:.4f} "
              f"val_iou={vi/tot:.4f} val_f1={vf/tot:.4f}")

    print(f"\nTraining complete. Best val_iou = {best_metric:.4f}")
    print("Checkpoint saved to", out_path)


if __name__ == '__main__':
    main()
