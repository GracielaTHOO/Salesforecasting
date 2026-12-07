"""Interface en ligne de commande : python -m salesforecast <commande>.

Commandes :
    synth      génère un jeu synthétique au format M5 (démo / tests)
    eda        exploration du jeu (figures + rapport Markdown)
    backtest   backtest annuel par magasin (SeasonalNaive vs MSTL)
    global     modèle global LightGBM, holdout 28 jours
    all        backtest + global
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

from .data import load_m5, make_synthetic_m5, store_daily
from .global_model import GlobalModelConfig, run_global_model


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="salesforecast", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("synth", help="génère des données synthétiques au format M5")
    p.add_argument("--out", default="data/synthetic")
    p.add_argument("--items", type=int, default=60)
    p.add_argument("--seed", type=int, default=42)

    for name in ("eda", "backtest", "global", "all"):
        p = sub.add_parser(name)
        p.add_argument("--data-dir", default="data/m5")
        p.add_argument("--out", default="results/m5")
        if name in ("backtest", "all"):
            p.add_argument("--years", type=int, nargs="+", default=[2014, 2015, 2016])
        if name in ("global", "all"):
            p.add_argument("--train-days", type=int, default=GlobalModelConfig.train_days)
            p.add_argument("--gap", type=int, default=GlobalModelConfig.gap,
                           help="décalage minimal des features de ventes (28 = sans fuite)")
            p.add_argument("--n-boot", type=int, default=GlobalModelConfig.n_boot)
            p.add_argument("--learning-rate", type=float, default=GlobalModelConfig.learning_rate)

    args = parser.parse_args(argv)
    t0 = time.time()

    if args.cmd == "synth":
        out = make_synthetic_m5(args.out, n_items=args.items, seed=args.seed)
        print(f"Données synthétiques écrites dans {out}")
        return

    if args.cmd == "eda":
        from .eda import run_eda

        run_eda(args.data_dir, Path(args.out) / "eda")
        return

    data = load_m5(args.data_dir)
    print(f"{len(data.sales):,} séries x {len(data.d_cols)} jours chargées depuis {args.data_dir}")

    if args.cmd in ("backtest", "all"):
        from .backtest import run_store_backtest

        print("\n=== Backtest annuel par magasin ===")
        run_store_backtest(store_daily(data), args.years, Path(args.out) / "backtest")

    if args.cmd in ("global", "all"):
        cfg = GlobalModelConfig(train_days=args.train_days, gap=args.gap, n_boot=args.n_boot,
                                learning_rate=args.learning_rate)
        sub_dir = "global" if args.gap >= cfg.horizon else f"global_gap{args.gap}"
        print(f"\n=== Modèle global LightGBM (gap = {args.gap}) ===")
        run_global_model(data, cfg, Path(args.out) / sub_dir)

    print(f"\nTerminé en {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
