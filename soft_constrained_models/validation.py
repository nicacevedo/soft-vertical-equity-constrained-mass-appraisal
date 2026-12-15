"""Chronological comparisons on prepared sales; no data preparation leakage."""
from time import perf_counter
import numpy as np
import pandas as pd
from .model import train_lightgbm, predict_lightgbm
from .metrics import evaluate_predictions
from .diagnostics import DeltaNL, compute_ratio_profile, compute_trough_depth
from .selection import summarize_cv, select_path, Tolerances
from .posthoc import affine_rescale, calibrate_affine_scale

METHODS=('mse_cov','mse_cov_surrogate')


def chronological_split(data,date,id_col,split_prop=.9):
    if not 0<split_prop<1 or data[id_col].isna().any() or data[id_col].duplicated().any():
        raise ValueError('Require unique sale identifiers and 0 < split_prop < 1')
    d=data.copy(); d[date]=pd.to_datetime(d[date],errors='raise')
    if d[date].isna().any(): raise ValueError('Missing sale date')
    d=d.sort_values([date,id_col]).reset_index(drop=True)
    k=int(len(d)*split_prop)
    if not 0<k<len(d): raise ValueError('Empty temporal split')
    return d.iloc[:k],d.iloc[k:]


def temporal_folds(development,date,num_folds=5,split_prop=.9,window_ends=None):
    if not 0<split_prop<1 or num_folds<2: raise ValueError('Invalid fold settings')
    # Default: expanding windows with the newest 10% in each for validation.
    ends=(np.linspace(.5,1,num_folds)*len(development)).astype(int) if window_ends is None else [int((development[date]<=pd.Timestamp(end)).sum()) for end in window_ends]
    if len(ends)!=num_folds or any(a>=b for a,b in zip(ends,ends[1:])): raise ValueError('Empty or repeated CV windows')
    for end in ends:
        k=int(end*split_prop)
        if not 0<k<end: raise ValueError('Empty fold')
        yield development.iloc[:k],development.iloc[k:end]


def _features(train,valid,predictors,categorical_feature):
    x=train[predictors].copy(); z=valid[predictors].copy()
    for c in categorical_feature:
        # Categories are learned from the fitting rows; unknowns become missing.
        x[c]=pd.Categorical(x[c]); z[c]=pd.Categorical(z[c],categories=x[c].cat.categories)
    return x,z


def _fit_predict(train,valid,target,predictors,categorical_feature,objective,rho,params):
    x,z=_features(train,valid,predictors,categorical_feature)
    start=perf_counter()
    model=train_lightgbm(x,train[target],objective=objective,mse_cov_rho=rho,categorical_feature=categorical_feature,**params)
    elapsed=perf_counter()-start
    return predict_lightgbm(model,z),model.y_mean,elapsed


def _record(valid,target,id_col,pred,objective,rho,fold,y_mean,elapsed,diagnostic,b=1.):
    m=evaluate_predictions(valid[target],pred); m['delta_nl']=diagnostic(pred)
    m['trough_depth']=compute_trough_depth(compute_ratio_profile(valid[target],pred))
    m.update(objective=objective,rho=rho,fold=fold,b=b,runtime_seconds=elapsed,n=len(valid))
    p=pd.DataFrame(dict(sale_id=valid[id_col].to_numpy(),y_true=valid[target].to_numpy(),y_pred=pred,objective=objective,rho=rho,fold=fold,y_mean=y_mean,b=b))
    return m,p


def evaluate_stored_predictions(predictions):
    """External R or Python predictions; dollar prices, unique sale/fold/model rows."""
    keys=['objective','rho','fold']
    if predictions.duplicated(keys+['sale_id']).any(): raise ValueError('Duplicate prediction keys')
    rows=[]
    for fold,block in predictions.groupby('fold'):
        origin=block[block.objective=='mse_cov']
        origin=origin[origin.rho==0].sort_values('sale_id')
        if origin.empty: raise ValueError('Missing shared baseline')
        delta=DeltaNL(origin.y_true)
        for (obj,rho),g in block.groupby(['objective','rho']):
            g=g.sort_values('sale_id')
            if not np.array_equal(g.sale_id,origin.sale_id) or not np.array_equal(g.y_true,origin.y_true): raise ValueError('Candidate evaluation rows differ from baseline')
            m=evaluate_predictions(g.y_true,g.y_pred); m.update(delta_nl=delta(g.y_pred),trough_depth=compute_trough_depth(compute_ratio_profile(g.y_true,g.y_pred)),objective=obj,rho=rho,fold=fold)
            rows.append(m)
    return pd.DataFrame(rows)


def run_temporal_cv(data,*,target,date,id_col,predictors,categorical_feature=(),rho_grid=(.1,.3,1.,3.),params=None,num_folds=5,split_prop=.9,window_ends=None,tolerances=Tolerances(),affine=False,test_data=None,full_test_path=False,forward_data=None):
    params=dict(params or {}); params.setdefault('log_sale_price',True)
    if not params['log_sale_price']: raise ValueError('Covariance comparison requires log targets')
    if not predictors or set(predictors)&{target,date,id_col}: raise ValueError('Supply explicit predictors excluding target/date/id')
    if not set(categorical_feature)<=set(predictors): raise ValueError('Categorical features must be predictors')
    grid=sorted(set(float(r) for r in rho_grid));
    if not grid or not np.isfinite(grid).all() or grid[0]<=0: raise ValueError('Expected positive finite penalty grid')
    if test_data is None:
        dev,test=chronological_split(data,date,id_col,split_prop)
    else:
        dev=data.copy(); test=test_data.copy()
        for d in (dev,test):
            d[date]=pd.to_datetime(d[date]);
            if d[id_col].isna().any() or d[id_col].duplicated().any() or d[date].isna().any(): raise ValueError('Invalid sale ids or dates')
        if set(dev[id_col])&set(test[id_col]) or dev[date].max()>test[date].min(): raise ValueError('Test data overlaps development or is earlier')
        dev=dev.sort_values([date,id_col]); test=test.sort_values([date,id_col])
    rows=[]; preds=[]
    for i,(train,valid) in enumerate(temporal_folds(dev,date,num_folds,split_prop,window_ends),1):
        valid=valid.sort_values(id_col)
        delta=DeltaNL(valid[target])
        base=None
        for objective,rho in [('regression',0),('mse_cov',0),('mse_cov_surrogate',0)]+[(obj,rho) for obj in METHODS for rho in grid]:
            if objective=='mse_cov_surrogate' and rho==0:
                pred,mean,_=base; elapsed=0.
            else:
                pred,mean,elapsed=_fit_predict(train,valid,target,predictors,categorical_feature,objective,rho,params)
                if objective=='mse_cov' and rho==0: base=(pred,mean,elapsed)
            m,p=_record(valid,target,id_col,pred,objective,rho,i,mean,elapsed,delta); rows.append(m); preds.append(p)
    fold_metrics=pd.DataFrame(rows); predictions=pd.concat(preds,ignore_index=True); summary=summarize_cv(fold_metrics)
    selections={obj:select_path(summary[summary.objective==obj],tolerances) for obj in METHODS}
    if affine:
        base=predictions[(predictions.objective=='mse_cov')&(predictions.rho==0)]
        try:
            root=calibrate_affine_scale(fold_metrics[(fold_metrics.objective=='mse_cov')&(fold_metrics.rho==0)].beta_log)
        except ValueError:
            root=1.
        # rho column denotes fractional progress toward the calibrated root for affine only.
        affine_designs={fold:DeltaNL(g.y_true) for fold,g in base.groupby('fold')}
        for fraction in np.linspace(0,1,11):
            b=1+fraction*(root-1)
            for fold,g in base.groupby('fold'):
                pred=g.y_pred.to_numpy().copy() if b==1 else np.exp(affine_rescale(np.log(g.y_pred),g.y_mean.iloc[0],b)); delta=affine_designs[fold]
                m=evaluate_predictions(g.y_true,pred); m.update(delta_nl=delta(pred),trough_depth=compute_trough_depth(compute_ratio_profile(g.y_true,pred)),objective='affine',rho=fraction,fold=fold,b=b,n=len(g),runtime_seconds=0.)
                rows.append(m); preds.append(g.assign(y_pred=pred,objective='affine',rho=fraction,b=b))
        fold_metrics=pd.DataFrame(rows); predictions=pd.concat(preds,ignore_index=True); summary=summarize_cv(fold_metrics)
        selections['affine']=select_path(summary[summary.objective=='affine'],tolerances)
        selections['affine']['root_b']=root
    candidates = [('regression', 0), ('mse_cov', 0)]
    if full_test_path:
        candidates += [('mse_cov_surrogate', 0)]
        candidates += [(obj, rho) for obj in METHODS for rho in grid]
    else:
        candidates += [(obj, rho) for obj in METHODS
                       for rho in sorted({selections[obj]['constrained'], selections[obj]['nash']} - {None})]
    if affine:
        candidates += [('affine', rho) for rho in sorted({selections['affine']['constrained'], selections['affine']['nash']} - {None})]

    def evaluate_final(fit_data, evaluation_data, name):
        evaluation_data = evaluation_data.sort_values(id_col)
        delta = DeltaNL(evaluation_data[target])
        final_rows, final_preds = [], []
        base = None
        for obj, rho in candidates:
            b = 1.0
            if obj == 'affine':
                pred, mean, _ = base
                b = 1 + rho * (selections[obj]['root_b'] - 1)
                pred = np.exp(affine_rescale(np.log(pred), mean, b))
                elapsed = 0.0
            elif obj == 'mse_cov_surrogate' and rho == 0:
                pred, mean, _ = base
                elapsed = 0.0
            else:
                pred, mean, elapsed = _fit_predict(fit_data, evaluation_data, target, predictors, categorical_feature, obj, rho, params)
                if obj == 'mse_cov' and rho == 0:
                    base = (pred, mean, elapsed)
            m, p = _record(evaluation_data, target, id_col, pred, obj, rho, name, mean, elapsed, delta, b=b)
            final_rows.append(m)
            final_preds.append(p)
        return pd.DataFrame(final_rows), pd.concat(final_preds, ignore_index=True)

    test_metrics, test_predictions = evaluate_final(dev, test, 'test')
    result = dict(cv_predictions=predictions, cv_metrics=fold_metrics, cv_summary=summary,
                  selections=selections, test_predictions=test_predictions, test_metrics=test_metrics)
    if forward_data is not None:
        forward = forward_data.copy()
        forward[date] = pd.to_datetime(forward[date], errors='raise')
        refit = pd.concat([dev, test], ignore_index=True).sort_values([date, id_col])
        if (forward[id_col].isna().any() or forward[id_col].duplicated().any()
                or forward[date].isna().any() or refit[date].max() >= forward[date].min()
                or set(refit[id_col]) & set(forward[id_col])):
            raise ValueError('Forward sample must have distinct IDs and strictly later dates')
        result['forward_metrics'], result['forward_predictions'] = evaluate_final(refit, forward, 'forward')
    return result


def leave_one_fold_out(fold_metrics,tolerances=Tolerances()):
    return {str(f):{obj:select_path(summarize_cv(g[g.fold!=f]),tolerances) for obj,g in fold_metrics.groupby('objective') if obj!='regression'} for f in fold_metrics.fold.unique()}


def paired_sale_bootstrap(predictions, *, replicates=200, seed=2026, tolerances=Tolerances()):
    """Optional selection stability on stored predictions; no model refits.

    Jointly sample distinct sale IDs across overlapping folds. Return band
    endpoints and choices for every replicate. Computationally expensive.
    """
    rng=np.random.default_rng(seed); ids=predictions.sale_id.unique(); out=[]
    for i in range(replicates):
        draws=pd.DataFrame({'sale_id':rng.choice(ids,len(ids),replace=True),'draw_id':np.arange(len(ids))})
        p=predictions.merge(draws,on='sale_id').drop(columns='sale_id').rename(columns={'draw_id':'sale_id'})
        summary=summarize_cv(evaluate_stored_predictions(p))
        for obj,g in summary.groupby('objective'):
            if obj=='regression': continue
            out.append({'replicate':i,'objective':obj,**select_path(g,tolerances)})
    return pd.DataFrame(out)
