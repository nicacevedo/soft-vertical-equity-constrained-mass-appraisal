"""Run a configured comparison on local data; no network or automatic downloads."""
import argparse
import json
import platform
import subprocess
import hashlib
from pathlib import Path
import numpy as np
import pandas as pd
import lightgbm
import sklearn
import yaml
from soft_constrained_models.validation import (
    run_temporal_cv, leave_one_fold_out, paired_sale_bootstrap, export_candidates,
    show_selections,
)
from soft_constrained_models.selection import Tolerances
from soft_constrained_models.diagnostics import DELTA_NL_PROTOCOL
from soft_constrained_models.diagnostics import compute_ratio_profile, plot_ratio_profiles


def read_data(path):
    return pd.read_csv(path) if Path(path).suffix=='.csv' else pd.read_parquet(path)


def run_config(config):
    cfg=yaml.safe_load(Path(config).read_text())
    inp=cfg['input']
    model=cfg['model']
    cv=cfg['cv']
    selection=cfg['selection']
    if selection.get('change_points'):
        raise ValueError('Descriptive screening is research-only; see docs/reproduction.md')
    if cfg.get('paper_protocol'):
        raise ValueError('Paper reproduction is disabled until original data, splits and final research conventions are verified. See docs/reproduction.md.')
    manifest = read_data(cv['split_manifest']) if cv.get('split_manifest') else None
    strict_dates = cv.get('strict_dates', True)
    if not strict_dates and manifest is None:
        raise ValueError('Non-strict reproduction requires an explicit split manifest')
    vei_grouping = selection.get('vei_grouping', 'r7')
    data=read_data(inp['path'])
    test=read_data(inp['test_path']) if inp.get('test_path') else None
    forward=read_data(inp['forward_path']) if inp.get('forward_path') else None
    if inp.get('ccao_filters'):
        from examples.ccao import prepare_ccao
        data=prepare_ccao(data)
        if test is not None:
            test=prepare_ccao(test)
        if forward is not None:
            forward=prepare_ccao(forward)
    params=dict(model['hyperparameter']['default'])
    params.update(model.get('engine_params',{}))
    params['log_sale_price']=model['log_sale_price']
    grid=selection['rho_grid']
    rho=np.geomspace(grid['min'],grid['max'],grid['num']) if isinstance(grid,dict) else grid
    tolerances=Tolerances(**{k:v for k,v in selection.items() if k in Tolerances.__dataclass_fields__})
    result = run_temporal_cv(
        data, target=inp['target'], date=inp['date'], id_col=inp['sale_id'],
        predictors=inp['predictors'], categorical_feature=inp.get('categorical_feature', []),
        rho_grid=rho, params=params, num_folds=cv['num_folds'], split_prop=cv['split_prop'],
        window_ends=cv.get('window_ends'), tolerances=tolerances,
        affine=selection.get('affine', False), test_data=test,
        full_test_path=selection.get('full_test_path', False), forward_data=forward,
        strict_dates=strict_dates, split_manifest=manifest, vei_grouping=vei_grouping,
    )
    out=Path(cfg.get('output','output'))
    out.mkdir(parents=True,exist_ok=True)
    figures=out/'figures'
    figures.mkdir(exist_ok=True)
    for name,frame in result.items():
        if name == 'selections':
            continue
        if 'objective' in frame and 'rho' in frame:
            frame = export_candidates(frame)
        if name.endswith('predictions'):
            try:
                frame.to_parquet(out/f'{name}.parquet',index=False)
            except ImportError:
                frame.to_csv(out/f'{name}.csv',index=False)
        else:
            frame.to_csv(out/f'{name}.csv',index=False)
    metric_columns = [c for c in result['cv_summary'].columns if c not in ('objective', 'rho')]
    std = result['cv_metrics'].groupby(['objective', 'rho'])[metric_columns].std().reset_index()
    export_candidates(std).to_csv(out / 'cv_std.csv', index=False)
    selection_table = pd.DataFrame.from_dict(result['selections'], orient='index').rename_axis('objective')
    selection_table['coordinate'] = ['affine_fraction' if obj == 'affine' else 'rho' for obj in selection_table.index]
    selection_table.to_csv(out / 'selections.csv')
    from soft_constrained_models.selection import cost_losses, prb_reduction
    costs = []
    for obj, group in result['cv_summary'].groupby('objective'):
        if obj == 'regression':
            continue
        baseline = group.loc[group.rho == 0].iloc[0]
        for _, row in group.iterrows():
            losses = cost_losses(row, baseline, tolerances)
            costs.append(dict(objective=obj, rho=row.rho, prb_reduction=prb_reduction(row, baseline), **losses))
    export_candidates(pd.DataFrame(costs)).to_csv(out / 'cv_cost_losses.csv', index=False)
    def file_sha256(path):
        digest = hashlib.sha256()
        with open(path, 'rb') as stream:
            for chunk in iter(lambda: stream.read(1024*1024), b''):
                digest.update(chunk)
        return digest.hexdigest()
    fingerprints = {k: file_sha256(inp[k]) for k in ('path','test_path','forward_path') if inp.get(k)}
    if cv.get('split_manifest'):
        fingerprints['split_manifest'] = file_sha256(cv['split_manifest'])
    try:
        commit = subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True, stderr=subprocess.DEVNULL).strip()
    except (OSError, subprocess.CalledProcessError):
        commit = None
    stability=leave_one_fold_out(result['cv_metrics'],tolerances)

    metadata = dict(
        config=cfg, data_sha256=fingerprints, git_commit=commit,
        vei_grouping=vei_grouping, strict_dates=strict_dates,
        affine_stability="conditional on fixed calibrated grid",
        python=platform.python_version(), lightgbm=lightgbm.__version__,
        numpy=np.__version__, pandas=pd.__version__, sklearn=sklearn.__version__,
        rho_grid=list(rho), selections=result['selections'], leave_one_fold_out=stability,
        delta_nl_protocol=DELTA_NL_PROTOCOL,
    )
    (out / 'run_metadata.json').write_text(json.dumps(metadata, indent=2, default=str))
    if selection.get('bootstrap_replicates',0):
        paired_sale_bootstrap(result['cv_predictions'],replicates=selection['bootstrap_replicates'],tolerances=tolerances,vei_grouping=vei_grouping).to_csv(out/'bootstrap.csv',index=False)
    for sample in ('test', 'forward'):
        key = f'{sample}_predictions'
        if key not in result:
            continue
        profiles = {}
        tables = []
        metrics = result[f'{sample}_metrics'].set_index(['objective', 'rho'])
        for (obj, r), group in result[key].groupby(['objective', 'rho']):
            profile = compute_ratio_profile(group.y_true, group.y_pred)
            scale = group.b.iloc[0]
            model_label = metrics.loc[(obj, r), 'model_label']
            label = f'{model_label} (b={scale:.4f})' if obj == 'affine' else f'{model_label} (rho={r:g})'
            # Keep both aliases in CSV; show the shared origin once in figures.
            if not (obj == 'mse_cov_surrogate' and r == 0):
                profiles[label] = profile
            tables.append(profile.assign(objective=obj, rho=r if obj != 'affine' else np.nan,
                                         affine_fraction=r if obj == 'affine' else np.nan, b=scale,
                                         model_label=model_label))
        pd.concat(tables, ignore_index=True).to_csv(out / f'{sample}_ratio_profiles.csv', index=False)
        plot_ratio_profiles(profiles, figures / f'{sample}_ratio_profiles.png')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(2,2,figsize=(9,6))
    summary = result['cv_summary']
    baseline = summary.loc[(summary.objective == 'mse_cov') & (summary.rho == 0)].iloc[0]
    for ax, metric in zip(axes.flat, ('prb', 'rmse_log', 'delta_nl', 'cod')):
        ax.axhline(baseline[metric], color='gray', linestyle='--', label='Shared rho=0 baseline')
        for obj, label in (('mse_cov', 'Direct'), ('mse_cov_surrogate', 'Surrogate')):
            g = summary.query('objective == @obj and rho > 0')
            line, = ax.plot(g.rho, g[metric], label=label)
            choices = result['selections'][obj]
            for rule, marker in (('constrained', 'o'), ('nash', 'x')):
                choice = choices[rule]
                if choice is not None:
                    selected = g.loc[g.rho == choice]
                    ax.scatter(selected.rho, selected[metric], marker=marker,
                               color=line.get_color(), zorder=3)
        ax.set(xscale='log', xlabel='rho (positive grid)', ylabel=metric)
    fig.suptitle('Development CV: circle = constrained, cross = Nash')
    axes[0,0].legend()
    fig.tight_layout()
    fig.savefig(figures/'regularization_paths.png',dpi=150)
    plt.close(fig)
    show_selections(result['cv_summary'], result['selections'], tolerances)
    return result


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',default='params.yaml')
    args=parser.parse_args()
    run_config(args.config)
