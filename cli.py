"""LoRA rank-sweep demo (original code, inspired by Hu et al. 2022).

Synthetic task: a frozen base weight W0, a true target W* = W0 + low-rank
Delta* (true rank 2), regression y = X @ W*.T + small noise. We sweep the
LoRA rank and compare trainable-parameter counts and final loss against
full fine-tuning.
"""
import csv
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lora import LoRALinear, train_full, param_count_lora  # noqa: E402


def main():
    rng = np.random.default_rng(42)
    in_f, out_f, n = 20, 16, 256
    X = rng.normal(size=(n, in_f))

    # Build W0 and a rank-2 true delta.
    probe = LoRALinear(in_f, out_f, rank=2, seed=7)
    W0 = probe.W0.copy()
    U = rng.normal(0.0, 0.6, size=(out_f, 2))
    V = rng.normal(0.0, 0.6, size=(2, in_f))
    delta_true = U @ V
    W_target = W0 + delta_true
    y = X @ W_target.T + rng.normal(0.0, 0.01, size=(n, out_f))

    steps, lr = 800, 0.08
    rows = []

    for rank in [1, 2, 4, 8, 16]:
        model = LoRALinear(in_f, out_f, rank=rank, seed=7)  # same W0/A-seed base
        model.W0 = W0.copy()
        losses = model.train(X, y, steps=steps, lr=lr)
        rows.append({
            "rank": rank,
            "trainable_params": model.trainable_params(),
            "init_loss": losses[0],
            "final_loss": losses[-1],
        })
        print(f"LoRA r={rank:<2} params={model.trainable_params():>4} "
              f"init_loss={losses[0]:.6f} final_loss={losses[-1]:.6f}")

    # Full fine-tuning baseline
    W_full, losses_full = train_full(X, y, W0, steps=steps, lr=lr)
    rows.append({
        "rank": "full",
        "trainable_params": int(out_f * in_f),
        "init_loss": losses_full[0],
        "final_loss": losses_full[-1],
    })
    print(f"FULL      params={out_f*in_f:>4} init_loss={losses_full[0]:.6f} "
          f"final_loss={losses_full[-1]:.6f}")

    out_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "outputs")
    os.makedirs(out_dir, exist_ok=True)
    csv_path = os.path.join(out_dir, "lora_sweep.csv")
    with open(csv_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["rank", "trainable_params", "init_loss", "final_loss"])
        for r in rows:
            w.writerow([r["rank"], r["trainable_params"],
                        f"{r['init_loss']:.8f}", f"{r['final_loss']:.8f}"])

    print("\nRank sweep table")
    print(f"{'rank':>6} {'params':>8} {'init_loss':>12} {'final_loss':>12}")
    for r in rows:
        print(f"{str(r['rank']):>6} {r['trainable_params']:>8} "
              f"{r['init_loss']:>12.6f} {r['final_loss']:>12.6f}")
    print(f"\nSaved: {csv_path}")

    # Sanity assertions for the demo narrative (also covered by tests).
    by_rank = {str(r["rank"]): r for r in rows}
    assert int(by_rank["2"]["trainable_params"]) == param_count_lora(2, in_f, out_f)
    assert by_rank["2"]["final_loss"] < by_rank["1"]["final_loss"], "r=2 should beat r=1"
    assert by_rank["4"]["final_loss"] < 0.05, f"r=4 loss unexpectedly high: {by_rank['4']['final_loss']}"
    print("Demo checks passed: r=2 beats r=1; r=4 reaches low loss with "
          f"{by_rank['4']['trainable_params']} params vs {by_rank['full']['trainable_params']} full.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
