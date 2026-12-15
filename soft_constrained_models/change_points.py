"""Descriptive Appendix E.5 screen, not a selection constraint.

The paper does not fully specify raw-path event tests. This conservative
reference uses a majority of raw differences in the fitted direction and a
net change over each segment. Exact published endpoints require the original
executed event-detection code. No interpolation or CCAO-specific cutoffs.
"""
from itertools import combinations
import numpy as np
from .selection import summarize_cv


def _segments(x,y):
    if not np.isfinite(y).all():
        return []
    n=len(x); best=None
    for k in range(3):
        for breaks in combinations(range(4,n-4),k):
            edges=(0,*breaks,n-1)
            if min(np.diff(edges))<4: continue
            a=np.column_stack([np.ones(n),x,*[np.maximum(x-x[j],0) for j in breaks]])
            coef=np.linalg.lstsq(a,y,rcond=None)[0]
            rss=np.sum((y-a@coef)**2)
            bic=n*np.log(max(rss/n,np.finfo(float).tiny))+(2+2*k)*np.log(n)
            if best is None or bic<best[0]:
                slopes=np.cumsum(coef[1:]); best=(bic,edges,slopes)
    return [] if best is None else [(i,j,s) for i,j,s in zip(best[1][:-1],best[1][1:],best[2])]


def _event(x,y,direction,after=0,baseline=None):
    for i,j,s in _segments(x,y):
        i=max(i,after)
        if j-i<4 or direction*s<=0: continue
        raw=y[i:j+1]; differences=np.diff(raw)
        if direction*(raw[-1]-raw[0])<=0 or np.mean(direction*differences>0)<.5: continue
        if baseline is not None:
            matches=np.flatnonzero(raw>baseline)
            if not len(matches): continue
            i+=int(matches[0])
        return i
    return None


def _cluster(events,x,step):
    events=sorted(i for i in events if i is not None)
    return next((a for a,b in zip(events,events[1:]) if x[b]-x[a]<=2*step),None)


def _screen(path,objective):
    path=path.sort_values('rho'); baseline=path[path.rho==0].iloc[0]; t=path[path.rho>0]; x=np.log10(t.rho.to_numpy()); step=np.median(np.diff(x))
    neutral={'prd':1,'prb':0,'mki':1,'vei':0,'beta_log':0}
    activity=sorted(i for k,v in neutral.items() if (i:=_event(x,abs(t[k].to_numpy()-v),-1)) is not None)
    onset=activity[2] if len(activity)>=3 else None
    bend=[]; harm=[]
    for k in ('r_squared','mae','mape','rmse_log'):
        sign=-1 if k=='r_squared' else 1
        y=sign*t[k].to_numpy()
        bend.append(_event(x,y,1)); harm.append(_event(x,y,1,baseline=sign*baseline[k]))
    predictive=_cluster(bend,x,step); harm_event=_cluster(harm,x,step)
    delta=t.delta_nl.to_numpy(); rebound=_event(x,delta,1,after=int(np.argmin(delta))) if np.isfinite(delta).all() else None
    candidates={'predictive_deterioration':predictive} if objective=='mse_cov' else {'predictive_harm':harm_event,'delta_nl_rebound':rebound}
    eligible={k:v for k,v in candidates.items() if v is not None}
    event=min(eligible,key=eligible.get) if eligible else None
    upper=eligible[event] if event else None
    return onset,upper,event,x


def find_change_point_region(fold_metrics, objective):
    data=fold_metrics[fold_metrics.objective==objective]; folds=data.fold.unique()
    if len(folds)!=7 or data.rho.nunique()<16:
        return dict(region=None,reason='Screen requires seven folds and a dense grid (at least 15 positive points)')
    onset,upper,event,x=_screen(summarize_cv(data),objective)
    if onset is None or upper is None or upper<onset:
        return dict(region=None,reason='No supported ordered events')
    count=[0,0]; step=np.median(np.diff(x))
    for fold in folds:
        a,b,e,z=_screen(summarize_cv(data[data.fold!=fold]),objective)
        count[0]+=a is not None and abs(z[a]-x[onset])<=4*step+1e-12
        count[1]+=b is not None and e==event and abs(z[b]-x[upper])<=4*step+1e-12
    if min(count)<5:
        return dict(region=None,reason='Leave-one-fold-out stability not met',support=count)
    rho=np.sort(data.loc[data.rho>0,'rho'].unique())
    return dict(region=[float(rho[onset]),float(rho[upper])],event=event,support=count)
