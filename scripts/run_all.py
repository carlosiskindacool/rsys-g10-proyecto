"""Un solo comando: raw -> validación -> tablas -> split -> go/no-go."""
import argparse

from src.data.build import build_global
from src.data.config import load_config
from src.data.download import download_raw
from src.data.go_no_go import run as go_no_go
from src.data.split import build_split
from src.data.validate import write_report


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=None)
    a = ap.parse_args()
    cfg = load_config()
    seed = cfg["split"]["seed"] if a.seed is None else a.seed
    download_raw(cfg)
    print("validación:", write_report(cfg))
    build_global(cfg)
    print("split:", build_split(cfg, seed))
    print("go/no-go:", go_no_go(cfg, seed))


if __name__ == "__main__":
    main()
