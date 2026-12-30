"""Run the original experimental implementations in a fresh output directory."""
import argparse
import hashlib
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EXPECTED_SHA256 = '5d9553d995a5d0c2ea87b8fb39667d45bb2f43ce28eed66fc41fabda6def7c77'

def run(directory: Path, script: str, *args):
    subprocess.run([sys.executable, str(directory / script), *map(str, args)],
                   cwd=directory, check=True)

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('workbook', type=Path, help='Original supplementary .xlsx file')
    p.add_argument('--stage', choices=['all', 'within', 'cross', 'sensitivity'], default='all')
    p.add_argument('--out', type=Path, default=ROOT / 'reruns/reproduction')
    p.add_argument('--workers', type=int, default=4, help='Workers for grouped and sensitivity fits; within-system uses four.')
    p.add_argument('--prior', type=Path, default=ROOT / 'results/cross_system',
                   help='LOFSO results directory used for sensitivity-only replay.')
    p.add_argument('--allow-different-workbook', action='store_true',
                   help='Allow a workbook with a different hash, after checking provenance and format.')
    a = p.parse_args()
    wb = a.workbook.resolve(strict=True)
    if not wb.is_file(): p.error('workbook must be a file')
    digest = hashlib.sha256(wb.read_bytes()).hexdigest()
    if digest != EXPECTED_SHA256:
        if not a.allow_different_workbook:
            p.error('Workbook SHA-256 does not match the archived study. Check the source.')
        print('WARNING: workbook hash differs from the archived experiment.', file=sys.stderr)
    if a.workers < 1: p.error('--workers must be positive')
    out = a.out.resolve()
    if out.exists(): p.error(f'Output already exists: {out}; choose a fresh --out directory.')
    out.mkdir(parents=True)
    prior = a.prior.resolve()
    if a.stage in ('all', 'within'):
        where = out / 'repeated_seeds'
        shutil.copytree(ROOT / 'code/repeated_seeds', where)
        run(where, 'run_all.py', wb)
        run(where, 'diagnose.py', wb)
        run(where, 'summarize.py')
    if a.stage in ('all', 'cross'):
        where = out / 'cross_system'
        shutil.copytree(ROOT / 'code/cross_system', where)
        prior = where / 'results'
        run(where, 'run_loso.py', wb, '--out', prior, '--workers', a.workers, '--maxiter', 2000)
        import pandas as pd
        pd.read_csv(prior / 'outer_metrics.csv').pivot(index='outer', columns='model', values='NMSE').to_csv(prior / 'NMSE_by_system.csv')
    if a.stage in ('all', 'sensitivity'):
        where = out / 'optimization_sensitivity'
        shutil.copytree(ROOT / 'code/optimization_sensitivity', where)
        run(where, 'run_sensitivity.py', wb, '--prior', prior, '--out', where / 'results', '--workers', a.workers)
        run(ROOT / 'code', 'summarize_sensitivity.py', where / 'results', prior)
    if a.stage == 'all':
        run(ROOT / 'code','plot_figure.py',
            '--within',out/'repeated_seeds/summary/NMSE_by_seed.csv',
            '--held',out/'optimization_sensitivity/results/extended_NMSE_by_system.csv',
            '--out',out/'figures/pressure_drop_transfer_figure')
    print('Completed:', out)

if __name__ == '__main__':
    main()
