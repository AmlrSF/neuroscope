"""Train the MRI classifier.   Run from backend/:  python -m ml.image.train
Override config values:  python -m ml.image.train --epochs 5 --batch-size 16 --arch efficientnet_b0
"""
from __future__ import annotations
import argparse, datetime as dt, time
import numpy as np, pandas as pd, torch, torch.nn as nn, yaml

from ml.common import ARTIFACTS_DIR, CONFIGS_DIR, set_seed, write_json
from ml.image.dataset import build_transforms, get_dataset_class, make_splits, scan
from ml.image.evaluate import compute_metrics, save_confusion_png
from ml.image.model import build_model

def run_epoch(model, loader, device, criterion, optimizer=None):
    train = optimizer is not None
    model.train(train)
    total, loss_sum, preds, ys = 0, 0.0, [], []
    with torch.set_grad_enabled(train):
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            out = model(x); loss = criterion(out, y)
            if train:
                optimizer.zero_grad(); loss.backward(); optimizer.step()
            loss_sum += loss.item() * len(y); total += len(y)
            preds.append(out.argmax(1).cpu().numpy()); ys.append(y.cpu().numpy())
    return loss_sum / total, np.concatenate(ys), np.concatenate(preds)

def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(CONFIGS_DIR / "image.yaml"))
    ap.add_argument("--epochs", type=int); ap.add_argument("--batch-size", type=int)
    ap.add_argument("--lr", type=float); ap.add_argument("--arch"); ap.add_argument("--seed", type=int)
    ap.add_argument("--images-root", help="override data/raw/images")
    ap.add_argument("--no-pretrained", action="store_true")
    a = ap.parse_args(argv)
    cfg = yaml.safe_load(open(a.config))
    for k, v in {"epochs": a.epochs, "batch_size": a.batch_size, "learning_rate": a.lr,
                 "architecture": a.arch, "seed": a.seed}.items():
        if v is not None: cfg[k] = v
    if a.no_pretrained: cfg["pretrained"] = False
    set_seed(cfg["seed"])
    device = torch.device("cuda" if torch.cuda.is_available() else
                          "mps" if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available() else "cpu")
    names = cfg["class_names"]; out = ARTIFACTS_DIR / "image"; out.mkdir(parents=True, exist_ok=True)
    print(f"Device: {device} | arch: {cfg['architecture']} | pretrained: {cfg['pretrained']}")

    from pathlib import Path
    df, report = scan(names, Path(a.images_root) if a.images_root else None)
    print("Dataset report:", report)
    df = make_splits(df, cfg["val_fraction_folds"], cfg["seed"])
    df.drop(columns=["dhash"]).to_csv(out / "splits.csv", index=False)
    report["split_counts"] = {s: df[df.split == s]["class"].value_counts().to_dict() for s in ("train", "val", "test")}
    write_json(out / "dataset_report.json", report)

    train_tf, eval_tf = build_transforms(cfg["image_size"])
    DS = get_dataset_class()
    mk = lambda s, tf, sh: torch.utils.data.DataLoader(
        DS(df[df.split == s], tf), batch_size=cfg["batch_size"], shuffle=sh,
        num_workers=cfg["num_workers"], pin_memory=device.type == "cuda")
    dl_tr, dl_va, dl_te = mk("train", train_tf, True), mk("val", eval_tf, False), mk("test", eval_tf, False)

    counts = df[df.split == "train"]["label"].value_counts().reindex(range(len(names))).fillna(1).values
    weights = torch.tensor(counts.sum() / (len(names) * counts), dtype=torch.float32, device=device)
    criterion = nn.CrossEntropyLoss(weight=weights)  # ModerateDemented is very rare
    model = build_model(cfg["architecture"], len(names), cfg["pretrained"]).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["learning_rate"], weight_decay=cfg["weight_decay"])
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=2)

    best_f1, bad, history = -1.0, 0, []
    ckpt = out / "best.pt"
    for ep in range(1, cfg["epochs"] + 1):
        t0 = time.time()
        tr_loss, _, _ = run_epoch(model, dl_tr, device, criterion, opt)
        va_loss, yv, pv = run_epoch(model, dl_va, device, criterion)
        m = compute_metrics(yv, pv, names); sched.step(va_loss)
        history.append({"epoch": ep, "train_loss": tr_loss, "val_loss": va_loss,
                        "val_accuracy": m["accuracy"], "val_macro_f1": m["macro_f1"]})
        print(f"epoch {ep:02d} | train {tr_loss:.4f} | val {va_loss:.4f} | acc {m['accuracy']:.4f} | "
              f"macroF1 {m['macro_f1']:.4f} | {time.time()-t0:.0f}s")
        if m["macro_f1"] > best_f1:
            best_f1, bad = m["macro_f1"], 0
            torch.save({"state_dict": model.state_dict(), "class_names": names,
                        "architecture": cfg["architecture"], "image_size": cfg["image_size"]}, ckpt)
        else:
            bad += 1
            if bad >= cfg["early_stopping_patience"]:
                print("Early stopping."); break

    state = torch.load(ckpt, map_location=device)
    model.load_state_dict(state["state_dict"])
    _, yt, pt = run_epoch(model, dl_te, device, criterion)
    test = compute_metrics(yt, pt, names)
    save_confusion_png(test["confusion_matrix"], names, out / "confusion_matrix.png")
    version = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%d-%H%M%S")
    write_json(out / "metrics.json", {
        "version": version, "architecture": cfg["architecture"], "pretrained": cfg["pretrained"],
        "config": cfg, "best_val_macro_f1": best_f1, "test": test, "history": history,
        "limitations": ["Possible subject/augmentation leakage (no patient IDs) -> metrics likely optimistic.",
                        "ModerateDemented has very few images; its per-class metrics are unreliable.",
                        "Dataset labels are not verified clinical diagnoses."]})
    print(f"\nTEST accuracy {test['accuracy']:.4f} | macro-F1 {test['macro_f1']:.4f}")
    print(f"Artifacts saved in {out}")

if __name__ == "__main__":
    main()
