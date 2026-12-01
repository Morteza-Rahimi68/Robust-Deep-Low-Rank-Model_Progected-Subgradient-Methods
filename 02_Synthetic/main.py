"""Exact-rank RDMF/RDNMF numerical experiment with one timestamped folder per run.

Run: python main.py --max-iter 10000 --plot-iter 2000
Each run creates results/YYYY-MM-DD_HH-MM-SS/ containing three standalone
PDF figures (when orbit diagnostics are enabled), scalar histories and metadata.
"""
import argparse
import csv
from datetime import datetime
import json
from pathlib import Path
import numpy as np
from data_generation import generate_exact_ground_truth, initialize_factors
from objective import compute_objective
from optimizer import projected_subgradient_method
from step_sizes import get_step_size
from plotting import make_figures

# Empirically tuned for near-optimum initializations of the supplied experiment.
# alpha_0 is the numerator scale (not necessarily the actual first step).
METHODS = {
    'Pol':     dict(method='pol',     alpha_0=0.4,   k_0=1,   q=0.996),
    'Log':     dict(method='log',     alpha_0=0.06,  k_0=10,  q=0.996),
    'Log-Lin': dict(method='log-lin', alpha_0=115,   k_0=100, q=0.996),
    'Geo1':     dict(method='geo',     alpha_0=0.4,   k_0=2,   q=0.97),
    'Geo2':     dict(method='geo',     alpha_0=0.4,   k_0=2,   q=0.99),
}


def make_timestamped_run_dir(base_dir='results'):
    """Create a distinct folder using the computer's local date and time.

    If two runs start in the same second, append a numeric suffix. This avoids
    overwriting previous runs without relying on random directory names.
    """
    root = Path(base_dir)
    root.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().astimezone().strftime('%Y-%m-%d_%H-%M-%S')
    for suffix in range(1000):
        folder = root / (stamp if suffix == 0 else f'{stamp}_{suffix:03d}')
        try:
            folder.mkdir(parents=False, exist_ok=False)
            return folder
        except FileExistsError:
            continue
    raise RuntimeError('Could not create a unique timestamped results folder')


def run_experiment(max_iter=10000, plot_iter=2000, seed=100, dims=None,
                   out_dir='results', orbit=True, noise_level=0.1,
                   init_method='near_optimum', reg_lambda=0.5,
                   nonnegative=True, save_npz=True):
    if dims is None:
        dims = [50, 5, 5, 5, 60]
    if not 0 < plot_iter <= max_iter:
        raise ValueError('Require 0 < plot_iter <= max_iter')

    out = make_timestamped_run_dir(out_dir)
    X, W_star = generate_exact_ground_truth(dims, seed=42)
    W0 = initialize_factors(
        X, W_star, dims,
        init_method=init_method,
        noise_level=noise_level,
        nonnegative=nonnegative,
        seed=seed,
    )

    fstar = compute_objective(W_star, X, reg_lambda)[0]
    feasible_label = 'W_+' if nonnegative else 'W'
    print('Feasible set X = %s | Exact balanced target: f(W*) = %.4e; initial objective = %.6g' % (
        feasible_label, fstar, compute_objective(W0, X, reg_lambda)[0]), flush=True)
    print('Writing this run to:', out.resolve(), flush=True)

    results = {}
    rows = []
    if save_npz:
        (out / 'histories').mkdir(exist_ok=True)

    for name, cfg in METHODS.items():
        _, h = projected_subgradient_method(
            X_tilde=X, W_0=W0, reg_lambda=reg_lambda,
            max_iter=max_iter, nonnegative=nonnegative,
            W_star=W_star if orbit else None,
            orbit_track_until=plot_iter, orbit_stride=1, orbit_sweeps=12,
            step_method=cfg['method'], alpha_0=cfg['alpha_0'],
            k_0=cfg['k_0'], q=cfg['q'],
        )
        results[name] = h
        idx = {int(k): i for i, k in enumerate(h['iteration'])}
        row = dict(
            method=name, alpha_scale=cfg['alpha_0'], shift=cfg['k_0'],
            q=cfg['q'],
            alpha_at_1=get_step_size(cfg['method'], 1, cfg['alpha_0'],
                                     cfg['k_0'], cfg['q']),
            f0=h['loss'][0],
            f_at_plot=h['loss'][idx[plot_iter]] if plot_iter in idx else float('nan'),
            f_final=h['loss'][-1], final_iteration=h['iteration'][-1],
            relative_product_error=h['relative_product_error'][-1],
            orbit_distance_at_plot=(h['orbit_distance_est'][idx[plot_iter]]
                                    if orbit and plot_iter in idx else float('nan')),
            elapsed_seconds=h['elapsed_sec'][-1],
            algorithm_seconds_excluding_orbit=h['algorithm_elapsed_sec'][-1],
            status=h['status'],
        )
        rows.append(row)
        if save_npz:
            arrays = {key: np.asarray(values, dtype=float)
                      for key, values in h.items() if isinstance(values, list)}
            np.savez_compressed(out / 'histories' / (name.replace('-', '_') + '.npz'),
                                **arrays)
        print('%-8s f(%4d)=%.6g f(%5d)=%.6g rel_prod=%.3g '
              'orbit(%d)=%g status=%s' % (
                  name, plot_iter, row['f_at_plot'], max_iter, row['f_final'],
                  row['relative_product_error'], plot_iter,
                  row['orbit_distance_at_plot'], h['status']), flush=True)

    with (out / 'summary.csv').open('w', newline='', encoding='utf8') as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    with (out / 'config.json').open('w', encoding='utf8') as fh:
        json.dump({
            'run_started_local_time': datetime.now().astimezone().isoformat(),
            'dims': dims, 'data_seed': 42, 'init_seed': seed,
            'nonnegative': nonnegative,
            'initialization': init_method, 'noise_level': noise_level,
            'reg_lambda': reg_lambda, 'max_iter': max_iter,
            'plot_iter': plot_iter, 'orbit_diagnostics': orbit,
            'save_npz': save_npz, 'methods': METHODS,
        }, fh, indent=2)

    figures = make_figures(results, out, plot_iter=plot_iter, plot_orbit=orbit)
    for label, file in figures.items():
        print(f'  {label}: {file.name}', flush=True)
    print('Results written to:', out.resolve(), flush=True)
    return results, rows


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--max-iter', type=int, default=2000)
    parser.add_argument('--plot-iter', type=int, default=2000)
    parser.add_argument('--seed', type=int, default=100)
    parser.add_argument('--dims', type=int, nargs='+', default=[50, 5, 5, 5, 60])
    parser.add_argument('--noise-level', type=float, default=0.1)
    parser.add_argument('--init_method', '--init-method', dest='init_method',
                        type=str, default='near_optimum')  # svd, random, near_optimum
    parser.add_argument('--reg-lambda', type=float, default=0.5)
    parser.add_argument('--unconstrained', action='store_true',
                        help='Use X = W instead of X = W_+')
    parser.add_argument('--output', default='results',
                        help='Base directory; every execution creates a dated subfolder')
    parser.add_argument('--no-orbit', action='store_true',
                        help='Skip orbit estimation and its PDF (for faster timing studies)')
    parser.add_argument('--no-npz', action='store_true',
                        help='Do not save compressed scalar-history arrays')
    args = parser.parse_args()
    run_experiment(
        max_iter=args.max_iter, plot_iter=args.plot_iter,
        seed=args.seed, dims=args.dims, out_dir=args.output,
        orbit=not args.no_orbit, noise_level=args.noise_level,
        init_method=args.init_method, reg_lambda=args.reg_lambda,
        nonnegative=not args.unconstrained, save_npz=not args.no_npz,
    )