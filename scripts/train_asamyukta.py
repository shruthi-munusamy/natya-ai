"""Train asamyukta classifier — MLP baseline and attention model.

Reproduce the shipped one-hand model (checkpoints/asamyukta_attention.pt):
    python scripts/train_asamyukta.py --arch attention --seed 42

Each model is seeded just before it is built, and the data order and all
augmentation draws come from generators seeded from --seed, so a rerun gives
the same weights. Checked on CPU and on Apple's MPS backend with the same
torch version (2.12); other versions or hardware may differ slightly.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.data.preprocess import build_asamyukta_dataset, horizontal_flip, random_rotate
from src.models.classifier import MLPClassifier, AttentionClassifier

DEFAULT_EPOCHS = 80


def seed_everything(seed: int):
    torch.manual_seed(seed)
    np.random.seed(seed)


def train_one_model(model, data, epochs, batch_size, lr, device, flip_prob=0.5,
                    rotate_prob=0.8, max_tilt_deg=0.0, seed=42):
    rng = np.random.default_rng(seed)
    x_train = torch.from_numpy(data["x_train"]).float()
    y_train = torch.from_numpy(data["y_train"]).long()
    x_val = torch.from_numpy(data["x_val"]).float().to(device)
    y_val = torch.from_numpy(data["y_val"]).long().to(device)

    loader = DataLoader(
        TensorDataset(x_train, y_train),
        batch_size=batch_size, shuffle=True,
        generator=torch.Generator().manual_seed(seed),
    )
    model = model.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    crit = nn.CrossEntropyLoss()
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    best_acc, best_state = 0.0, None
    for epoch in range(epochs):
        model.train()
        for xb, yb in loader:
            xb_np = xb.numpy()
            if flip_prob > 0:
                flip = rng.random(len(xb_np)) < flip_prob
                if flip.any():
                    xb_np[flip] = horizontal_flip(xb_np[flip])
            if rotate_prob > 0:
                rotate = rng.random(len(xb_np)) < rotate_prob
                if rotate.any():
                    xb_np[rotate] = random_rotate(xb_np[rotate], max_tilt_deg=max_tilt_deg, rng=rng)
            xb = torch.from_numpy(xb_np).to(device)
            yb = yb.to(device)
            logits = model(xb)
            loss = crit(logits, yb)
            opt.zero_grad()
            loss.backward()
            opt.step()
        sched.step()

        model.eval()
        with torch.no_grad():
            logits = model(x_val)
            preds = logits.argmax(dim=-1)
            acc = (preds == y_val).float().mean().item()
            top3 = (logits.topk(3, dim=-1).indices == y_val.unsqueeze(-1)).any(dim=-1).float().mean().item()

        if acc > best_acc:
            best_acc = acc
            best_state = {k: v.clone().cpu() for k, v in model.state_dict().items()}

        if (epoch + 1) % 5 == 0 or epoch == 0 or epoch == epochs - 1:
            print(f"  epoch {epoch+1:3d}/{epochs}  val_acc={acc:.4f}  top3={top3:.4f}")

    return best_acc, best_state


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=DEFAULT_EPOCHS)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--seed", type=int, default=42, help="training seed")
    parser.add_argument("--split-seed", type=int, default=42, help="train/val split seed")
    parser.add_argument("--arch", choices=["mlp", "attention", "both"], default="both")
    parser.add_argument("--checkpoint-dir", default="checkpoints")
    parser.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
    args = parser.parse_args()
    print(f"Device: {args.device}")

    data = build_asamyukta_dataset(seed=args.split_seed)
    print(f"Classes: {data['n_classes']}, train: {data['n_train']}, val: {data['n_val']}, test: {data['n_test']} (not used here)\n")

    out = Path(args.checkpoint_dir)
    out.mkdir(parents=True, exist_ok=True)
    results = {}
    for arch, cls in [("mlp", MLPClassifier), ("attention", AttentionClassifier)]:
        if args.arch not in (arch, "both"):
            continue
        print(f"Training {arch} (seed {args.seed}, {args.epochs} epochs)")
        seed_everything(args.seed)
        model = cls(n_classes=data["n_classes"])
        acc, state = train_one_model(model, data, args.epochs, args.batch_size, 1e-3,
                                     args.device, seed=args.seed)
        torch.save({"state_dict": state, "class_names": data["class_names"], "arch": arch,
                    "seed": args.seed, "epochs": args.epochs, "split_seed": args.split_seed},
                   out / f"asamyukta_{arch}.pt")
        results[arch] = acc
        print(f"{arch} best val acc: {acc:.4f}\n")

    print(f"=== {data['n_classes']}-class asamyukta ===")
    for arch, acc in results.items():
        print(f"{arch:<10} {acc:.4f}")


if __name__ == "__main__":
    main()
