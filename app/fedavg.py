from __future__ import annotations

import math
import random
from typing import Any

NODE_NAMES = ("Hospital-North", "Bank-Core", "Telco-Edge", "Clinic-South", "Retail-EU", "Fintech-APAC", "Grid-West", "BioLab-East")


def _sigmoid(z: float) -> float:
    return 1.0 / (1.0 + math.exp(-max(-25.0, min(25.0, z))))


class FederatedEdgeNode:
    """Isolated client holding private local feature shards trained strictly on-device."""

    def __init__(self, node_id: str, shard_size: int, seed: int, non_iid_bias: float) -> None:
        self.node_id = node_id
        self.rng = random.Random(seed)
        self.samples: list[tuple[list[float], int]] = []

        # Generate deterministic private separable client distribution (never exported)
        true_w = [1.8, -1.4, 1.1]
        true_b = -0.3 + non_iid_bias * 0.25
        for _ in range(shard_size):
            x = [self.rng.gauss(non_iid_bias * 0.2, 1.0) for _ in range(3)]
            logit = true_b + sum(wi * xi for wi, xi in zip(true_w, x))
            y = 1 if logit >= 0.0 else 0
            self.samples.append((x, y))

    def local_sgd(self, global_w: list[float], global_b: float, local_epochs: int = 3, lr: float = 0.35, dp_noise: float = 0.0) -> tuple[list[float], float, int, float]:
        w = list(global_w)
        b = float(global_b)
        n = len(self.samples)

        for _ in range(local_epochs):
            gw = [0.0, 0.0, 0.0]
            gb = 0.0
            for x, y in self.samples:
                p = _sigmoid(b + sum(wi * xi for wi, xi in zip(w, x)))
                err = p - y
                gb += err
                for i in range(3):
                    gw[i] += err * x[i]
            b -= lr * (gb / n)
            for i in range(3):
                w[i] -= lr * (gw[i] / n + 0.005 * w[i])

        # Differential privacy Gaussian perturbation on transmitted parameter delta only
        if dp_noise > 0.0:
            w = [val + self.rng.gauss(0.0, dp_noise) for val in w]
            b += self.rng.gauss(0.0, dp_noise)

        loss = 0.0
        for x, y in self.samples:
            p = _sigmoid(b + sum(wi * xi for wi, xi in zip(w, x)))
            loss += -(y * math.log(p + 1e-12) + (1 - y) * math.log(1.0 - p + 1e-12))
        return w, b, n, round(loss / n, 4)


def run_fedavg_simulation(
    *,
    num_nodes: int = 5,
    rounds: int = 8,
    local_epochs: int = 3,
    learning_rate: float = 0.35,
    dp_noise: float = 0.02,
) -> dict[str, Any]:
    """Executes multi-round weighted Federated Averaging without centralizing raw node datasets."""
    nodes = [
        FederatedEdgeNode(
            node_id=NODE_NAMES[i] if i < len(NODE_NAMES) else f"Edge-Node-{i + 1}",
            shard_size=80 + ((i * 37) % 90),
            seed=2026 + i * 17,
            non_iid_bias=(i - num_nodes / 2.0) * 0.4,
        )
        for i in range(num_nodes)
    ]

    # Hold-out global verification shard for coordinator evaluation
    val_rng = random.Random(9991)
    eval_set: list[tuple[list[float], int]] = []
    for _ in range(180):
        x = [val_rng.gauss(0.0, 1.0) for _ in range(3)]
        y = 1 if (-0.3 + 1.8 * x[0] - 1.4 * x[1] + 1.1 * x[2]) >= 0.0 else 0
        eval_set.append((x, y))

    global_w = [0.0, 0.0, 0.0]
    global_b = 0.0
    history: list[dict[str, Any]] = []

    for r in range(1, rounds + 1):
        updates = []
        total_samples = 0
        node_summaries = []
        for node in nodes:
            nw, nb, count, n_loss = node.local_sgd(global_w, global_b, local_epochs, learning_rate, dp_noise)
            updates.append((nw, nb, count))
            total_samples += count
            node_summaries.append({"node_id": node.node_id, "samples": count, "local_loss": n_loss})

        agg_w = [0.0, 0.0, 0.0]
        agg_b = 0.0
        for nw, nb, count in updates:
            weight = count / total_samples
            agg_b += nb * weight
            for i in range(3):
                agg_w[i] += nw[i] * weight
        global_w = agg_w
        global_b = agg_b

        g_loss = 0.0
        correct = 0
        for x, y in eval_set:
            p = _sigmoid(global_b + sum(wi * xi for wi, xi in zip(global_w, x)))
            g_loss += -(y * math.log(p + 1e-12) + (1 - y) * math.log(1.0 - p + 1e-12))
            if (1 if p >= 0.5 else 0) == y:
                correct += 1

        history.append(
            {
                "round": r,
                "global_loss": round(g_loss / len(eval_set), 4),
                "global_accuracy": round((correct / len(eval_set)) * 100.0, 2),
                "participating_nodes": len(nodes),
                "total_private_samples": total_samples,
                "nodes": node_summaries,
            }
        )

    return {
        "num_nodes": num_nodes,
        "rounds": rounds,
        "dp_noise": dp_noise,
        "final_loss": history[-1]["global_loss"],
        "final_accuracy": history[-1]["global_accuracy"],
        "global_weights": {"w": [round(v, 4) for v in global_w], "b": round(global_b, 4)},
        "round_history": history,
    }
