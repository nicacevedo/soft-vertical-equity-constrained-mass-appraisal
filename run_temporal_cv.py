"""Run a configured comparison on local data; no network or automatic downloads."""
import argparse
import json
import platform
import hashlib
from pathlib import Path
import numpy as np
import pandas as pd
import lightgbm
import sklearn
import yaml
from soft_constrained_models.validation import run_temporal_cv, leave_one_fold_out, paired_sale_bootstrap
from soft_constrained_models.selection import Tolerances
from soft_constrained_models.change_points import find_change_point_region
from soft_constrained_models.diagnostics import compute_ratio_profile, plot_ratio_profiles


def read_data(path):
    return pd.read_csv(path) if Path(path).suffix=='.csv' else pd.read_parquet(path)


def run_config(config):
    cfg=yaml.safe_load(Path(config).read_text()); inp=cfg['input']; model=cfg['model']; cv=cfg['cv']; selection=cfg['selection']
    if cfg.get('paper_protocol') and not cfg.get('research_inputs_verified'):
        raise ValueError('Paper protocol requires original data/split identifiers and tuned hyperparameters. See docs/methods.md; set research_inputs_verified only after verifying those inputs.')
    data=read_data(inp['path']); test=read_data(inp['test_path']) if inp.get('test_path') else None
    forward=read_data(inp['forward_path']) if inp.get('forward_path') else None
    if inp.get('ccao_filters'):
        from examples.ccao import prepare_ccao
        data=prepare_ccao(data)
        if test is not None: test=prepare_ccao(test)
        if forward is not None: forward=prepare_ccao(forward)
    params=dict(model['hyperparameter']['default']); params.update(model.get('engine_params',{})); params['log_sale_price']=model['log_sale_price']
    grid=selection['rho_grid']; rho=np.geomspace(grid['min'],grid['max'],grid['num']) if isinstance(grid,dict) else grid
    tolerances=Tolerances(**{k:v for k,v in selection.items() if k in Tolerances.__dataclass_fields__})
    result=run_temporal_cv(data,target=inp['target'],date=inp['date'],id_col=inp['sale_id'],predictors=inp['predictors'],categorical_feature=inp.get('categorical_feature',[]),rho_grid=rho,params=params,num_folds=cv['num_folds'],split_prop=cv['split_prop'],window_ends=cv.get('window_ends'),tolerances=tolerances,affine=selection.get('affine',False),test_data=test,full_test_path=selection.get('full_test_path',False),forward_data=forward)
    out=Path(cfg.get('output','output')); out.mkdir(parents=True,exist_ok=True); figures=out/'figures'; figures.mkdir(exist_ok=True)
    for name,frame in result.items():
        if name=='selections': continue
        if name.endswith('predictions'):
            try: frame.to_parquet(out/f'{name}.parquet',index=False)
            except ImportError: frame.to_csv(out/f'{name}.csv',index=False)
        else: frame.to_csv(out/f'{name}.csv',index=False)
    metric_columns = [c for c in result['cv_summary'].columns if c not in ('objective', 'rho')]
    result['cv_metrics'].groupby(['objective', 'rho'])[metric_columns].std().to_csv(out/'cv_std.csv')
    pd.DataFrame.from_dict(result['selections'],orient='index').rename_axis('objective').to_csv(out/'selections.csv')
    def file_sha256(path):
        digest = hashlib.sha256()
        with open(path, 'rb') as stream:
            for chunk in iter(lambda: stream.read(1024*1024), b''):
                digest.update(chunk)
        return digest.hexdigest()
    fingerprints = {k: file_sha256(inp[k]) for k in ('path','test_path','forward_path') if inp.get(k)}
    stability=leave_one_fold_out(result['cv_metrics'],tolerances)
    changes={obj:find_change_point_region(result['cv_metrics'],obj) for obj in ('mse_cov','mse_cov_surrogate')} if selection.get('change_points') else {}
    (out/'run_metadata.json').write_text(json.dumps(dict(config=cfg,data_sha256=fingerprints,python=platform.python_version(),lightgbm=lightgbm.__version__,numpy=np.__version__,pandas=pd.__version__,sklearn=sklearn.__version__,rho_grid=list(rho),selections=result['selections'],leave_one_fold_out=stability,change_points=changes),indent=2,default=str))
    if selection.get('bootstrap_replicates',0):
        paired_sale_bootstrap(result['cv_predictions'],replicates=selection['bootstrap_replicates'],tolerances=tolerances).to_csv(out/'bootstrap.csv',index=False)
    profiles={f'{obj} ({r:g})':compute_ratio_profile(g.y_true,g.y_pred) for (obj,r),g in result['test_predictions'].groupby(['objective','rho'])}
    plot_ratio_profiles(profiles,figures/'ratio_profiles.png')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(2,2,figsize=(9,6))
    for ax,metric in zip(axes.flat,('prb','rmse_log','delta_nl','cod')):
        for obj in ('mse_cov','mse_cov_surrogate'):
            g=result['cv_summary'].query('objective == @obj and rho > 0'); ax.plot(g.rho,g[metric],label=obj)
        ax.set(xscale='log',xlabel='rho',ylabel=metric)
    axes[0,0].legend(); fig.tight_layout(); fig.savefig(figures/'regularization_paths.png',dpi=150); plt.close(fig)
    print(pd.DataFrame.from_dict(result['selections'],orient='index')[['lower','upper','constrained','nash']].to_string())
    return result


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__); parser.add_argument('--config',default='params.yaml'); args=parser.parse_args(); run_config(args.config)
