"""Chronological comparisons on prepared sales; upstream features must be leakage-free."""
from time import perf_counter
from decimal import Decimal
import hashlib
import numpy as np
import pandas as pd
from .model import train_lightgbm, predict_lightgbm
from .metrics import evaluate_predictions
from .diagnostics import DeltaNL, compute_ratio_profile, compute_trough_depth
from .selection import summarize_cv, select_path, Tolerances, cost_losses, prb_reduction
from .posthoc import affine_rescale, calibrate_affine_scale

METHODS=('mse_cov','mse_cov_surrogate')



def annotate_final_metrics(table, selections):
    """Attach development-only selection provenance to internal metrics rows.

    The internal rho coordinate is an affine fraction for objective=affine.
    Use export_candidates() before writing these rows to disk.
    """
    result = table.copy()
    labels = {
        "regression": "Ordinary LightGBM",
        "mse_cov": "Direct",
        "mse_cov_surrogate": "Surrogate",
        "affine": "Affine rescaling",
    }
    result["model_label"] = result.objective.map(labels)
    shared = result.objective.isin(METHODS) & (result.rho == 0)
    result.loc[shared, "model_label"] = "Shared custom baseline"
    for rule in ("constrained", "nash"):
        result[f"selected_{rule}"] = [
            coordinate != 0 and selections.get(obj, {}).get(rule) == coordinate
            for obj, coordinate in zip(result.objective, result.rho)
        ]
    return result


def selection_label(row):
    """Readable label for a final metric row; no effect on model selection."""
    if row.objective == "regression":
        return "Native baseline"
    if row.objective in METHODS and row.rho == 0:
        return "Reference"
    rules = [name for name, selected in (
        ("Constrained", row.selected_constrained), ("Nash", row.selected_nash)
    ) if selected]
    return " + ".join(rules) if rules else "Not selected"


def show_selections(cv_summary, selections, tolerances=Tolerances()):
    """Print choices and binding costs using full-precision CV metrics."""
    labels = {"mse_cov": "Direct", "mse_cov_surrogate": "Surrogate", "affine": "Affine"}
    limits = {name: tolerances.prediction_tolerance for name in
              ("r_squared", "mae", "mape", "rmse_log")}
    limits.update(cod=tolerances.cod_tolerance, delta_nl=tolerances.delta_nl_tolerance,
                  median_ratio=tolerances.median_ratio_tolerance)
    for objective, result in selections.items():
        coordinate = "affine fraction" if objective == "affine" else "rho"
        lower, upper = result["lower"], result["upper"]
        band = "None" if lower is None else f"[{lower:g}, {upper:g}]"
        print(f"{labels[objective]} ({coordinate}): band {band}")
        path = cv_summary.loc[cv_summary.objective == objective].set_index("rho")
        for rule in ("constrained", "nash"):
            choice = result[rule]
            if choice is None:
                reason = result.get("reason") or result.get(f"{rule}_reason") or "No selection"
                print(f"  {rule}: Abstain ({reason})")
                if rule == "constrained" and result.get("points"):
                    reductions = [prb_reduction(path.loc[p], path.loc[0]) for p in result["points"]]
                    finite = [v for v in reductions if np.isfinite(v)]
                    if finite:
                        print(f"    Best band PRB reduction: {max(finite):.2%}; required: "
                              f"{tolerances.constrained_prb_reduction:.2%}")
            else:
                reduction = prb_reduction(path.loc[choice], path.loc[0])
                print(f"  {rule}: {choice:g} (CV |PRB| reduction: {reduction:.2%})")
        if result.get("zero_baseline_delta_nl"):
            print("  Baseline DeltaNL is zero: any positive gap violates the relative tolerance.")
        if result.get("binding"):
            failure = result["first_failure"]
            losses = cost_losses(path.loc[failure], path.loc[0], tolerances)
            print(f"  First cost violation after band entry: {coordinate}={failure:g}")
            for metric in result["binding"]:
                loss = losses[metric]
                label = "1 - R^2" if metric == "r_squared" else metric
                if not np.isfinite(loss):
                    detail = "undefined cost" if np.isnan(loss) else "positive cost from zero baseline"
                elif metric == "median_ratio":
                    detail = f"{loss * limits[metric]:.6g} absolute increase; limit {limits[metric]:g}"
                else:
                    detail = f"{loss * limits[metric]:.3%} deterioration; limit {limits[metric]:.3%}"
                print(f"    {label}: {detail}")
        elif lower is not None:
            print("  Upper endpoint not established within the tested grid.")

def _split_index(data, date, split_prop, strict_dates=True):
    # The paper floors the validation count, not the training count.
    n_valid = int(len(data) * (Decimal(1) - Decimal(str(split_prop))))
    k = len(data) - n_valid
    if not 0 < k < len(data):
        raise ValueError('Empty temporal split')
    if strict_dates:
        # Move the entire boundary calendar day to validation.
        days = data[date].dt.normalize()
        k = int((days < days.iloc[k]).sum())
    if not 0 < k < len(data):
        raise ValueError('No nonempty strictly separated temporal split')
    return k


def chronological_split(data, date, id_col, split_prop=.9):
    if not 0 < split_prop < 1 or data[id_col].isna().any() or data[id_col].duplicated().any():
        raise ValueError('Require unique sale identifiers and 0 < split_prop < 1')
    d = data.copy()
    d[date] = pd.to_datetime(d[date], errors='raise')
    if d[date].isna().any():
        raise ValueError('Missing sale date')
    d = d.sort_values([date, id_col]).reset_index(drop=True)
    k = _split_index(d, date, split_prop)
    return d.iloc[:k], d.iloc[k:]


def temporal_folds(development, date, num_folds=5, split_prop=.9,
                   window_ends=None, *, strict_dates=True, split_manifest=None,
                   id_col=None):
    """Expanding windows, or explicit original sale IDs for reproduction.

    Manifest columns: fold (1-based), sale_id, role (train or validation).
    Same-date overlap is allowed only when strict_dates=False.
    """
    if not 0 < split_prop < 1 or num_folds < 2:
        raise ValueError('Invalid fold settings')
    development = development.copy()
    development[date] = pd.to_datetime(development[date], errors='raise')
    if development[date].isna().any() or not development[date].is_monotonic_increasing:
        raise ValueError('Development rows must be sorted by nonmissing date')
    days = development[date].dt.normalize()
    if split_manifest is not None:
        if id_col is None or development[id_col].duplicated().any():
            raise ValueError('Manifest requires unique development sale IDs')
        manifest = split_manifest
        if (manifest.duplicated(['fold', 'sale_id']).any()
                or not set(manifest.role) <= {'train', 'validation'}
                or set(manifest.fold) != set(range(1, num_folds + 1))
                or not set(manifest.sale_id) <= set(development[id_col])):
            raise ValueError('Invalid split manifest')
        for fold in range(1, num_folds + 1):
            block = manifest[manifest.fold == fold]
            train = development[development[id_col].isin(block.loc[block.role == 'train', 'sale_id'])]
            valid = development[development[id_col].isin(block.loc[block.role == 'validation', 'sale_id'])]
            if train.empty or valid.empty or train[date].max() > valid[date].min():
                raise ValueError('Manifest fold is empty or temporally reversed')
            if strict_dates and train[date].max().normalize() >= valid[date].min().normalize():
                raise ValueError('Manifest violates strict date separation')
            yield train, valid
        return
    if window_ends is None:
        ends = (np.linspace(.5, 1, num_folds) * len(development)).astype(int)
        if strict_dates:
            ends = [int((days <= days.iloc[end - 1]).sum()) for end in ends if end > 0]
    else:
        ends = [int((days <= pd.Timestamp(end).normalize()).sum()) for end in window_ends]
    if len(ends) != num_folds or any(a >= b for a, b in zip(ends, ends[1:])):
        raise ValueError('Empty or repeated CV windows')
    for end in ends:
        window = development.iloc[:end]
        k = _split_index(window, date, split_prop, strict_dates)
        yield window.iloc[:k], window.iloc[k:]


def _features(train, valid, predictors, categorical_feature):
    x = train[predictors].copy()
    z = valid[predictors].copy()
    for c in categorical_feature:
        # Categories are learned from the fitting rows; unknowns become missing.
        x[c] = pd.Categorical(x[c]).remove_unused_categories()
        z[c] = pd.Categorical(z[c]).set_categories(
            x[c].cat.categories, ordered=x[c].cat.ordered
        )
    return x,z


def _fit_predict(train,valid,target,predictors,categorical_feature,objective,rho,params):
    x,z=_features(train,valid,predictors,categorical_feature)
    start=perf_counter()
    model=train_lightgbm(x,train[target],objective=objective,mse_cov_rho=rho,categorical_feature=categorical_feature,**params)
    elapsed=perf_counter()-start
    return predict_lightgbm(model, z), model.y_mean, elapsed, model.booster.current_iteration()


def _record(valid,target,id_col,pred,objective,rho,fold,y_mean,elapsed,diagnostic,b=1.,vei_grouping="r7",realized_iterations=None):
    m=evaluate_predictions(valid[target],pred,vei_grouping=vei_grouping)
    m['delta_nl']=diagnostic(pred)
    m['trough_depth']=compute_trough_depth(compute_ratio_profile(valid[target],pred))
    m.update(objective=objective,rho=rho,fold=fold,b=b,runtime_seconds=elapsed,n=len(valid),realized_iterations=realized_iterations)
    p=pd.DataFrame(dict(sale_id=valid[id_col].to_numpy(),y_true=valid[target].to_numpy(),y_pred=pred,objective=objective,rho=rho,fold=fold,y_mean=y_mean,b=b))
    return m,p


def export_candidates(table):
    """Separate actual covariance penalties from affine fractions in saved tables."""
    result = table.copy(deep=False)
    affine = result.objective == 'affine'
    result['affine_fraction'] = result.rho.where(affine)
    result['rho'] = result.rho.where(~affine)
    return result


def evaluate_stored_predictions(predictions, *, vei_grouping="r7"):
    """External R or Python predictions; dollar prices, unique sale/fold/model rows."""
    keys = ['objective', 'rho', 'fold']
    if 'affine_fraction' in predictions:
        predictions = predictions.copy()
        affine = predictions.objective == 'affine'
        predictions.loc[affine, 'rho'] = predictions.loc[affine, 'affine_fraction']
    required = keys + ['sale_id', 'y_true', 'y_pred']
    if predictions.empty or predictions[required].isna().any().any():
        raise ValueError('Missing prediction values or identifiers')
    if (not np.isfinite(predictions.rho).all() or (predictions.rho < 0).any()
            or not set(predictions.objective) <= {'regression', 'mse_cov', 'mse_cov_surrogate', 'affine'}):
        raise ValueError('Invalid objective or candidate coordinate')
    if predictions.duplicated(keys + ['sale_id']).any():
        raise ValueError('Duplicate prediction keys')
    rows=[]
    for fold,block in predictions.groupby('fold'):
        origin=block[block.objective=='mse_cov']
        origin=origin[origin.rho==0].sort_values('sale_id')
        if origin.empty:
            raise ValueError('Missing shared baseline')
        for obj in ('mse_cov_surrogate', 'affine'):
            candidate = block[block.objective == obj]
            if not candidate.empty and not (candidate.rho == 0).any():
                raise ValueError(f'Missing {obj} zero-penalty baseline')
        diagnostic_ids = origin.get("diagnostic_id", origin.sale_id)
        delta = DeltaNL(origin.y_true, diagnostic_ids)
        for (obj,rho),g in block.groupby(['objective','rho']):
            g=g.sort_values('sale_id')
            if not np.array_equal(g.sale_id,origin.sale_id) or not np.array_equal(g.y_true,origin.y_true):
                raise ValueError('Candidate evaluation rows differ from baseline')
            if "diagnostic_id" in g and not np.array_equal(g.diagnostic_id, diagnostic_ids):
                raise ValueError("Candidate diagnostic IDs differ from baseline")
            if obj in ("mse_cov_surrogate", "affine") and rho == 0 and not np.array_equal(g.y_pred, origin.y_pred):
                raise ValueError("Custom zero-penalty predictions must share the same baseline")
            m=evaluate_predictions(g.y_true,g.y_pred,vei_grouping=vei_grouping)
            m.update(delta_nl=delta(g.y_pred),trough_depth=compute_trough_depth(compute_ratio_profile(g.y_true,g.y_pred)),objective=obj,rho=rho,fold=fold)
            rows.append(m)
    return pd.DataFrame(rows)


def run_temporal_cv(
    data, *, target, date, id_col, predictors, categorical_feature=(),
    rho_grid=(.1, .3, 1., 3.), params=None, num_folds=5, split_prop=.9,
    window_ends=None, tolerances=Tolerances(), affine=False, test_data=None,
    full_test_path=False, forward_data=None, strict_dates=True,
    split_manifest=None, vei_grouping="r7",
):
    """Compare candidate paths; select on development folds only.

    In-memory tables retain the historical rho coordinate for affine fractions.
    export_candidates separates these fields for persisted data.
    """
    params=dict(params or {})
    params.setdefault('log_sale_price',True)
    if not params['log_sale_price']:
        raise ValueError('Covariance comparison requires log targets')
    if not predictors or set(predictors)&{target,date,id_col}:
        raise ValueError('Supply explicit predictors excluding target/date/id')
    if not set(categorical_feature)<=set(predictors):
        raise ValueError('Categorical features must be predictors')
    grid=sorted(set(float(r) for r in rho_grid))
    if not grid or not np.isfinite(grid).all() or grid[0]<=0:
        raise ValueError('Expected positive finite penalty grid')
    if not strict_dates and (split_manifest is None or test_data is None):
        raise ValueError('Historical non-strict validation requires explicit folds and test data')
    if test_data is None:
        dev,test=chronological_split(data,date,id_col,split_prop)
    else:
        dev=data.copy()
        test=test_data.copy()
        for d in (dev,test):
            d[date]=pd.to_datetime(d[date])
            if d.empty or d[id_col].isna().any() or d[id_col].duplicated().any() or d[date].isna().any():
                raise ValueError('Invalid sale ids or dates')
        if set(dev[id_col])&set(test[id_col]) or (dev[date].max().normalize() >= test[date].min().normalize() if strict_dates else dev[date].max() > test[date].min()):
            raise ValueError('Test data overlaps development or is earlier')
        dev=dev.sort_values([date,id_col])
        test=test.sort_values([date,id_col])
    rows = []
    preds = []
    split_rows = []

    def id_hash(block):
        hashes = pd.util.hash_pandas_object(block[id_col], index=False).to_numpy()
        return hashlib.sha256(hashes.tobytes()).hexdigest()

    for i,(train,valid) in enumerate(temporal_folds(dev,date,num_folds,split_prop,window_ends,strict_dates=strict_dates,split_manifest=split_manifest,id_col=id_col),1):
        split_rows.append(dict(fold=i, n_train=len(train), n_validation=len(valid),
                               train_end=str(train[date].max()), validation_start=str(valid[date].min()),
                               validation_end=str(valid[date].max()),
                               train_id_hash=id_hash(train), validation_id_hash=id_hash(valid)))
        valid=valid.sort_values(id_col)
        delta=DeltaNL(valid[target], valid[id_col])
        base=None
        for objective,rho in [('regression',0),('mse_cov',0),('mse_cov_surrogate',0)]+[(obj,rho) for obj in METHODS for rho in grid]:
            if objective=='mse_cov_surrogate' and rho==0:
                pred, mean, _, iterations = base
                elapsed = 0.
            else:
                pred,mean,elapsed,iterations=_fit_predict(train,valid,target,predictors,categorical_feature,objective,rho,params)
                if objective=='mse_cov' and rho==0:
                    base=(pred,mean,elapsed,iterations)
            m,p=_record(valid,target,id_col,pred,objective,rho,i,mean,elapsed,delta,vei_grouping=vei_grouping,realized_iterations=iterations)
            rows.append(m)
            preds.append(p)
    fold_metrics = pd.DataFrame(rows)
    predictions = pd.concat(preds, ignore_index=True)
    preds.clear()
    summary = summarize_cv(fold_metrics)
    selections={obj:select_path(summary[summary.objective==obj],tolerances) for obj in METHODS}
    if affine:
        base=predictions[(predictions.objective=='mse_cov')&(predictions.rho==0)]
        try:
            root=calibrate_affine_scale(fold_metrics[(fold_metrics.objective=='mse_cov')&(fold_metrics.rho==0)].beta_log)
        except ValueError as exc:
            selections["affine"] = dict(points=[], lower=None, upper=None, constrained=None, nash=None, reason=str(exc))
            affine = False
    if affine:
        # rho column denotes fractional progress toward the calibrated root for affine only.
        affine_designs={fold:DeltaNL(g.y_true, g.sale_id) for fold,g in base.groupby('fold')}
        for fraction in np.linspace(0,1,11):
            b=1+fraction*(root-1)
            for fold,g in base.groupby('fold'):
                pred=g.y_pred.to_numpy().copy() if b==1 else np.exp(affine_rescale(np.log(g.y_pred),g.y_mean.iloc[0],b))
                delta=affine_designs[fold]
                m=evaluate_predictions(g.y_true,pred,vei_grouping=vei_grouping)
                m.update(delta_nl=delta(pred),trough_depth=compute_trough_depth(compute_ratio_profile(g.y_true,pred)),objective='affine',rho=fraction,fold=fold,b=b,n=len(g),runtime_seconds=0.,realized_iterations=int(fold_metrics.loc[(fold_metrics.objective == 'mse_cov') & (fold_metrics.rho == 0) & (fold_metrics.fold == fold), 'realized_iterations'].iloc[0]))
                rows.append(m)
                preds.append(g.assign(y_pred=pred,objective='affine',rho=fraction,b=b))
        fold_metrics = pd.DataFrame(rows)
        predictions = pd.concat([predictions, *preds], ignore_index=True)
        preds.clear()
        summary = summarize_cv(fold_metrics)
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
        delta = DeltaNL(evaluation_data[target], evaluation_data[id_col])
        final_rows, final_preds = [], []
        base = None
        for obj, rho in candidates:
            b = 1.0
            if obj == 'affine':
                pred, mean, _, iterations = base
                b = 1 + rho * (selections[obj]['root_b'] - 1)
                if b != 1:
                    pred = np.exp(affine_rescale(np.log(pred), mean, b))
                elapsed = 0.0
            elif obj == 'mse_cov_surrogate' and rho == 0:
                pred, mean, _, iterations = base
                elapsed = 0.0
            else:
                pred, mean, elapsed, iterations = _fit_predict(fit_data, evaluation_data, target, predictors, categorical_feature, obj, rho, params)
                if obj == 'mse_cov' and rho == 0:
                    base = (pred, mean, elapsed, iterations)
            m, p = _record(evaluation_data, target, id_col, pred, obj, rho, name, mean, elapsed, delta, b=b, vei_grouping=vei_grouping, realized_iterations=iterations)
            final_rows.append(m)
            final_preds.append(p)
        return annotate_final_metrics(pd.DataFrame(final_rows), selections), pd.concat(final_preds, ignore_index=True)

    test_metrics, test_predictions = evaluate_final(dev, test, 'test')
    result = dict(cv_predictions=predictions, cv_metrics=fold_metrics, cv_summary=summary,
                  selections=selections, test_predictions=test_predictions, test_metrics=test_metrics,
                  cv_splits=pd.DataFrame(split_rows))
    if forward_data is not None:
        forward = forward_data.copy()
        forward[date] = pd.to_datetime(forward[date], errors='raise')
        refit = pd.concat([dev, test], ignore_index=True).sort_values([date, id_col])
        if (forward.empty or forward[id_col].isna().any() or forward[id_col].duplicated().any()
                or forward[date].isna().any() or refit[date].max().normalize() >= forward[date].min().normalize()
                or set(refit[id_col]) & set(forward[id_col])):
            raise ValueError('Forward sample must have distinct IDs and strictly later dates')
        result['forward_metrics'], result['forward_predictions'] = evaluate_final(refit, forward, 'forward')
    return result


def leave_one_fold_out(fold_metrics,tolerances=Tolerances()):
    return {str(f):{obj:select_path(summarize_cv(g[g.fold!=f]),tolerances) for obj,g in fold_metrics.groupby('objective') if obj!='regression'} for f in fold_metrics.fold.unique()}


def paired_sale_bootstrap(predictions, *, replicates=200, seed=2026, tolerances=Tolerances(), vei_grouping="r7"):
    """Optional selection stability on stored predictions; no model refits.

    Jointly sample distinct sale IDs across overlapping folds. Return band
    endpoints and choices for every replicate. Computationally expensive.
    """
    rng=np.random.default_rng(seed)
    ids=predictions.sale_id.unique()
    out=[]
    for i in range(replicates):
        draws=pd.DataFrame({'sale_id':rng.choice(ids,len(ids),replace=True),'draw_id':np.arange(len(ids))})
        p = predictions.merge(draws, on='sale_id')
        p['diagnostic_id'] = p['sale_id']
        p = p.drop(columns='sale_id').rename(columns={'draw_id': 'sale_id'})
        summary=summarize_cv(evaluate_stored_predictions(p, vei_grouping=vei_grouping))
        for obj,g in summary.groupby('objective'):
            if obj=='regression':
                continue
            out.append({'replicate':i,'objective':obj,**select_path(g,tolerances)})
    return pd.DataFrame(out)
