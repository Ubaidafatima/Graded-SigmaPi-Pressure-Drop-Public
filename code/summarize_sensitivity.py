"""Generate the two sensitivity tables from the completed optimization runs."""
from pathlib import Path
import argparse
import pandas as pd

MODELS = ['Graded Sigma-Pi', 'Wrapped MLP', 'Ordinary MLP', 'Graded polynomial ridge']

def summarize(sensitivity: Path, grouped: Path):
    sens = pd.read_csv(sensitivity / 'outer_metrics.csv')
    outer = pd.read_csv(grouped / 'outer_metrics.csv')
    assert len(sens) == 60 and len(outer) == 20
    summary = sens.groupby(['cap', 'pool', 'model']).agg(
        mean_NMSE=('NMSE', 'mean'), sd_NMSE=('NMSE', 'std'),
        mean_RMSE_Pa=('RMSE_Pa', 'mean'), mean_MAE_Pa=('MAE_Pa', 'mean'),
        mean_R2=('R2', 'mean'), converged=('success', 'sum')).reset_index()
    comparison = sens[(sens.cap == 4000) & (sens.pool == 4)].pivot(
        index='outer', columns='model', values='NMSE').reindex(columns=MODELS[:3])
    ridge = outer[outer.model == MODELS[3]].set_index('outer').NMSE
    comparison[MODELS[3]] = ridge
    assert comparison.shape == (5, 4) and comparison.notna().all().all()
    summary.to_csv(sensitivity / 'sensitivity_summary.csv', index=False)
    comparison.to_csv(sensitivity / 'extended_NMSE_by_system.csv')

if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('sensitivity', type=Path)
    p.add_argument('grouped', type=Path)
    a = p.parse_args()
    summarize(a.sensitivity, a.grouped)
