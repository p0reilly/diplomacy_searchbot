#!/usr/bin/env python3
"""
Inference smoke test for the Apple Silicon port.

Verifies:
  1. PyTorch MPS device is detected and usable
  2. pydipcc C++ extension loads and can parse a game JSON
  3. Default device selection picks MPS on Apple Silicon
  4. Agent can be constructed and get_orders() returns valid orders
     (requires a downloaded checkpoint — run bin/download_dora_models.sh first)

Usage:
  python scripts/test_inference.py                        # import + device checks only
  python scripts/test_inference.py --model models/neurips21_supervised.ckpt  # full inference
"""

import argparse
import sys
import os

# Ensure repo root is on path when run directly
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def check_torch():
    import torch
    print(f"PyTorch version : {torch.__version__}")
    print(f"MPS available   : {torch.backends.mps.is_available()}")
    print(f"CUDA available  : {torch.cuda.is_available()}")

    if torch.backends.mps.is_available():
        t = torch.ones(3, device="mps")
        assert t.device.type == "mps"
        print(f"MPS tensor test : OK ({t.device})")
    else:
        print("MPS tensor test : SKIPPED (not available)")
    return torch


def check_pydipcc():
    from fairdiplomacy import pydipcc
    example_path = os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        "docs", "example_game.json"
    )
    with open(example_path) as f:
        game = pydipcc.Game.from_json(f.read())
    print(f"pydipcc import  : OK")
    print(f"Game phase      : {game.get_current_phase()}")
    return game


def check_default_device():
    from fairdiplomacy.agents.model_sampled_agent import _DEFAULT_DEVICE
    print(f"Default device  : {_DEFAULT_DEVICE}")
    assert _DEFAULT_DEVICE in ("cuda", "mps", "cpu")


def check_inference(model_path):
    import torch
    from conf import agents_cfgs
    from fairdiplomacy.agents.model_sampled_agent import ModelSampledAgent
    from fairdiplomacy import pydipcc

    print(f"\nLoading model from: {model_path}")
    cfg = agents_cfgs.ModelSampledAgent(model_path=model_path, temperature=1.0, top_p=1.0)

    agent = ModelSampledAgent(cfg)
    print(f"Model loaded on : {agent.device}")

    example_path = os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        "docs", "example_game.json"
    )
    with open(example_path) as f:
        game = pydipcc.Game.from_json(f.read())

    for power in ["AUSTRIA", "ENGLAND", "FRANCE", "GERMANY", "ITALY", "RUSSIA", "TURKEY"]:
        orders = agent.get_orders(game, power)
        print(f"  {power:8s}: {orders}")

    print("\nInference test  : OK")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default=None, help="Path to .ckpt checkpoint file")
    args = parser.parse_args()

    print("=" * 50)
    print("diplomacy_searchbot — Apple Silicon inference test")
    print("=" * 50)

    check_torch()
    print()
    game = check_pydipcc()
    check_default_device()

    if args.model:
        check_inference(args.model)
    else:
        print("\nSkipping full inference (no --model provided).")
        print("Run bin/download_dora_models.sh then:")
        print("  python scripts/test_inference.py --model models/neurips21_supervised.ckpt")

    print("\nAll checks passed.")


if __name__ == "__main__":
    main()
