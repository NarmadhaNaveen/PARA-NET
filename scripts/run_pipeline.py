#!/usr/bin/env python
"""Run the PARA-Net pipeline outside a notebook.

The stage scripts in pipeline/ are the notebook cells in their original order. They share one namespace,
exactly as the cells share the notebook kernel, so a stage can use everything defined by the stages before it.
Every stage is resumable: finished work is detected on disk and skipped.

Examples
    python scripts/run_pipeline.py --list
    python scripts/run_pipeline.py                                  # every stage (finished stages are skipped)
    python scripts/run_pipeline.py --to 23                          # data preparation and setup only
    python scripts/run_pipeline.py --config configs/paranet.yaml

Later stages use names defined by earlier ones, so every run starts at stage 00.
"""
import argparse
import os
import sys
import time
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PIPE = ROOT / 'pipeline'


def as_tuple(v):
    # YAML lists → tuples (the configuration uses tuples, e.g. spacing, patch size, strides, seeds)
    if isinstance(v, list): return tuple(as_tuple(x) for x in v)
    if isinstance(v, dict): return {k: as_tuple(x) for k, x in v.items()}
    return v


def load_config(path):
    import yaml
    cfg = yaml.safe_load(Path(path).read_text()) or {}
    paths = cfg.get('paths', {}) or {}
    c_over = {**{k: as_tuple(v) for k, v in (cfg.get('preprocessing', {}) or {}).items()},
              **{k: v for k, v in paths.items() if k in ('drive_root', 'local_root', 'project') and v}}
    cfg_over = {k: as_tuple(v) for k, v in (cfg.get('paranet', {}) or {}).items() if v is not None}
    for k in ('seeds', 'extra_seeds', 'nnu_seeds', 'extra_baselines', 'nnu_seed_models'):
        if k in cfg_over: cfg_over[k] = tuple(cfg_over[k])
    if 'anat_labels' in cfg_over: cfg_over['anat_labels'] = dict(cfg_over['anat_labels'])
    return c_over, cfg_over


def stages():
    return sorted(PIPE.glob('[0-9][0-9]_*.py'))


def select(all_st, a):
    hi = (a.to or "99").zfill(2)
    return [p for p in all_st if p.name[:2] <= hi]


def headless():
    # No notebook front end: draw figures off-screen (they are still saved by the stages) and keep plotly from opening a browser.
    os.environ.setdefault('MPLBACKEND', 'Agg')
    try:
        import plotly.graph_objects as go
        go.Figure.show = lambda self, *a, **k: None
    except ImportError:
        pass


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--config', default=str(ROOT / 'configs' / 'paranet.yaml'), help='YAML configuration (default: configs/paranet.yaml)')
    ap.add_argument('--to', help='last stage number, e.g. 39')
    ap.add_argument('--list', action='store_true', help='list the stages and exit')
    a = ap.parse_args()

    all_st = stages()
    if a.list:
        for p in all_st: print(p.name)
        return
    run = select(all_st, a)
    if not run: sys.exit('no stage selected')

    headless()
    c_over, cfg_over = load_config(a.config) if a.config and Path(a.config).exists() else ({}, {})
    ns = {'__name__': '__main__', '__file__': str(PIPE / 'pipeline.py'), 'C_OVERRIDES': c_over, 'CFG_OVERRIDES': cfg_over}
    os.chdir(ROOT)
    for p in run:
        t0 = time.time(); print(f'\n══════ {p.name} ══════', flush=True)
        try:
            exec(compile(p.read_text(encoding='utf-8'), str(p), 'exec'), ns)
        except SystemExit as e:
            print(f'\n{p.name} stopped: {e}'); sys.exit(1)
        except Exception:
            traceback.print_exc(); print(f'\n{p.name} failed. Fix the cause and rerun (finished stages are skipped)'); sys.exit(1)
        print(f'══════ {p.name} done in {(time.time() - t0) / 60:.1f} min', flush=True)


if __name__ == '__main__':
    main()
