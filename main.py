from __future__ import annotations

import argparse
import json
import sys

import uvicorn

from app.config import load_settings
from app.fedavg import run_fedavg_simulation


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Federated Learning FedAvg Simulator v1.0")
    sub = parser.add_subparsers(dest="cmd")

    sim_p = sub.add_parser("simulate", help="Run multi-round FedAvg simulation")
    sim_p.add_argument("--nodes", type=int, default=5)
    sim_p.add_argument("--rounds", type=int, default=8)
    sim_p.add_argument("--dp-noise", type=float, default=0.02)

    sub.add_parser("serve", help="Run FastAPI Federated Coordinator UI")
    args = parser.parse_args(argv)

    if args.cmd == "simulate":
        rep = run_fedavg_simulation(num_nodes=args.nodes, rounds=args.rounds, dp_noise=args.dp_noise)
        sys.stdout.write(json.dumps(rep, indent=2) + "\n")
        return 0

    cfg = load_settings()
    uvicorn.run("app.main:app", host=cfg.host, port=cfg.port, log_level=cfg.log_level.lower())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
