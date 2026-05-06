import argparse
import copy
import json
from pathlib import Path

import torch
import torch.nn.functional as F

from data import get_dataset
from model import StrictSGET
from utils import set_seed


def build_parser():
    parser = argparse.ArgumentParser(description="Train Strict-SGET and save the best checkpoint.")
    parser.add_argument(
        "--dataset",
        type=str,
        required=True,
        choices=["Photo", "Computers", "Cora", "CiteSeer", "PubMed", "CS", "Physics", "arXiv"],
    )
    parser.add_argument("--data_path", type=str, default="/data")
    parser.add_argument("--device", type=str, default="0")
    parser.add_argument("--seed", type=int, default=6)
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--hidden_dim", type=int, default=64)
    parser.add_argument("--time_steps", type=int, default=16)
    parser.add_argument("--dt", type=float, default=1.0)
    parser.add_argument("--tau", type=float, default=2.0)
    parser.add_argument("--alpha", type=float, default=2.0)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--weight_decay", type=float, default=5e-4)
    parser.add_argument("--dropout", type=float, default=0.6)
    parser.add_argument("--hidden_dropout", type=float, default=0.0)
    parser.add_argument("--use_I2", type=int, default=1, choices=[0, 1])
    parser.add_argument("--energy_mode", type=str, default="continuous", choices=["continuous", "discrete"])
    parser.add_argument("--use_external", type=int, default=1, choices=[0, 1])
    parser.add_argument("--use_internal", type=int, default=1, choices=[0, 1])
    parser.add_argument("--use_attention", type=int, default=1, choices=[0, 1])
    parser.add_argument("--use_hopfield", type=int, default=1, choices=[0, 1])
    parser.add_argument("--forward_threshold", type=str, default="hard", choices=["hard", "soft"])
    parser.add_argument("--use_checkpoint", type=int, default=0, choices=[0, 1])
    parser.add_argument("--use_hidden_spike", type=int, default=1, choices=[0, 1])
    parser.add_argument("--output_dir", type=Path, required=True)
    parser.add_argument("--report_interval", type=int, default=25)
    return parser


def masked_accuracy(logits, y, mask):
    pred = logits.argmax(dim=1)
    return float((pred[mask] == y[mask]).float().mean().item())


def main():
    args = build_parser().parse_args()
    set_seed(args.seed)

    device = torch.device(args.device)
    amp_enabled = device.type == "cuda"

    data, num_features, num_classes = get_dataset(args.dataset, args.data_path)
    data = data.to(device)

    model = StrictSGET(
        in_features=num_features,
        num_classes=num_classes,
        hidden_dim=args.hidden_dim,
        time_steps=args.time_steps,
        dt=args.dt,
        tau=args.tau,
        dropout_p=args.dropout,
        hidden_dropout_p=args.hidden_dropout,
        use_I2=bool(args.use_I2),
        energy_mode=args.energy_mode,
        use_external=bool(args.use_external),
        use_internal=bool(args.use_internal),
        use_attention=bool(args.use_attention),
        use_hopfield=bool(args.use_hopfield),
        forward_threshold=args.forward_threshold,
        use_checkpoint=bool(args.use_checkpoint),
        use_hidden_spike=bool(args.use_hidden_spike),
    ).to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scaler = torch.cuda.amp.GradScaler(enabled=amp_enabled)

    best_state = None
    best_val = -1.0
    best_epoch = 0
    history = []

    for epoch in range(1, args.epochs + 1):
        model.train()
        optimizer.zero_grad()
        with torch.cuda.amp.autocast(enabled=amp_enabled):
            logits = model(data, alpha=args.alpha)
            loss = F.nll_loss(logits[data.train_mask], data.y[data.train_mask])
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        scaler.step(optimizer)
        scaler.update()

        model.eval()
        with torch.no_grad():
            with torch.cuda.amp.autocast(enabled=amp_enabled):
                logits = model(data, alpha=args.alpha)
            train_acc = masked_accuracy(logits, data.y, data.train_mask)
            val_acc = masked_accuracy(logits, data.y, data.val_mask)
            test_acc = masked_accuracy(logits, data.y, data.test_mask)

        history.append(
            {
                "epoch": epoch,
                "loss": float(loss.item()),
                "train_acc": train_acc,
                "val_acc": val_acc,
                "test_acc": test_acc,
            }
        )

        if val_acc > best_val:
            best_val = val_acc
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())

        if args.report_interval > 0 and (epoch % args.report_interval == 0 or epoch == 1 or epoch == args.epochs):
            print(
                f"[train] epoch={epoch:03d} loss={loss.item():.4f} "
                f"train={train_acc:.4f} val={val_acc:.4f} test={test_acc:.4f}",
                flush=True,
            )

    if best_state is not None:
        model.load_state_dict(best_state)

    model.eval()
    with torch.no_grad():
        with torch.cuda.amp.autocast(enabled=amp_enabled):
            logits = model(data, alpha=args.alpha)
        metrics = {
            "train_acc": masked_accuracy(logits, data.y, data.train_mask),
            "val_acc": masked_accuracy(logits, data.y, data.val_mask),
            "test_acc": masked_accuracy(logits, data.y, data.test_mask),
        }

    args.output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = args.output_dir / "best_model.pt"
    summary_path = args.output_dir / "summary.json"

    torch.save(model.state_dict(), checkpoint_path)
    summary = {
        "config": {
            "dataset": args.dataset,
            "data_path": args.data_path,
            "device": args.device,
            "seed": args.seed,
            "epochs": args.epochs,
            "hidden_dim": args.hidden_dim,
            "time_steps": args.time_steps,
            "dt": args.dt,
            "tau": args.tau,
            "alpha": args.alpha,
            "lr": args.lr,
            "weight_decay": args.weight_decay,
            "dropout": args.dropout,
            "hidden_dropout": args.hidden_dropout,
            "use_I2": args.use_I2,
            "energy_mode": args.energy_mode,
            "use_external": args.use_external,
            "use_internal": args.use_internal,
            "use_attention": args.use_attention,
            "use_hopfield": args.use_hopfield,
            "forward_threshold": args.forward_threshold,
            "use_checkpoint": args.use_checkpoint,
            "use_hidden_spike": args.use_hidden_spike,
        },
        "best_epoch": best_epoch,
        "metrics": metrics,
        "history_tail": history[-10:],
        "checkpoint": str(checkpoint_path),
    }
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
