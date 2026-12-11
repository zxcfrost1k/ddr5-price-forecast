"""Offline evaluation on the fixed holdout and chronological archive batches."""
from pathlib import Path
import json

import joblib
import numpy as np
import pandas as pd
from matplotlib import pyplot as plt
from threadpoolctl import threadpool_limits

from .experiments import metric_values, training_split
from .features import BASE, NEW, INITIAL, ROOT, TARGET, build_features, label_rows, read_observations
from .model import make_pipeline
from sklearn.ensemble import GradientBoostingRegressor

PROTOCOL = json.loads(Path(__file__).with_name("protocol.json").read_text())
BATCHES = sorted((ROOT / "data/incoming").glob("batch_*.csv"))


def quality(valid, baseline, truth):
    return {"n": len(truth), "model": metric_values(truth, valid), "baseline": metric_values(truth, baseline)} if len(truth) else {"n": 0}


def psi(reference, sample):
    cuts = np.unique(reference.dropna().quantile([.2, .4, .6, .8]).to_numpy())
    edges = np.r_[-np.inf, cuts, np.inf]
    def bins(series):
        counts = np.r_[np.histogram(series.dropna(), bins=edges)[0], series.isna().sum()] + .5
        return counts / counts.sum()
    a, b = bins(reference), bins(sample)
    return float(np.sum((b - a) * np.log(b / a)))


def acceptance(candidate, baseline):
    limits=PROTOCOL["acceptance"]
    return bool(candidate["mae"] <= limits["mae_rub"]
                and candidate["mae"] <= baseline["mae"] * (1 - limits["relative_mae_improvement"])
                and candidate["rmse"] <= baseline["rmse"] * limits["max_rmse_ratio"])


def evaluate(output):
    output.mkdir(parents=True, exist_ok=True)
    rng=np.random.default_rng(PROTOCOL["seed"])
    model=joblib.load(ROOT/"models/model_v1.joblib")
    initial,_=read_observations(INITIAL)
    train, _, split=training_split(initial)
    initial_features=build_features(initial)
    test=label_rows(initial,initial_features)
    test=test[test.feature_date.ge(split["holdout_start"])].reset_index(drop=True)
    assert len(test)==split["holdout"]
    train_art=set(train.model_id)
    y=test[TARGET].to_numpy()
    base=test.current_price_rub.to_numpy()
    pred=model.predict(test)
    challenger=make_pipeline(GradientBoostingRegressor(n_estimators=75,max_depth=1,learning_rate=.08,
                                                       min_samples_leaf=5,random_state=42))
    challenger.fit(train, train[TARGET].to_numpy())
    alternate=challenger.predict(test)
    metrics=quality(pred,base,y)
    metrics['challenger']=metric_values(y,alternate)
    metrics['passes']=acceptance(metrics["model"],metrics["baseline"])
    grouped=[g.index.to_numpy() for _,g in test.groupby("model_id")]
    bootstrap=[]
    for _ in range(PROTOCOL["bootstrap_repeats"]):
        ix=np.concatenate([grouped[j] for j in rng.integers(len(grouped),size=len(grouped))])
        pm,pb,pa=metric_values(y[ix],pred[ix]),metric_values(y[ix],base[ix]),metric_values(y[ix],alternate[ix])
        bootstrap.append([pm["mae"],pm["rmse"],pm["mape"],pb["mae"],pb["rmse"],pb["mape"],
                          pm["mae"]-pb["mae"],pm["mae"]-pa["mae"]])
    keys=["mae","rmse","mape","baseline_mae","baseline_rmse","baseline_mape","delta_baseline","delta_boost"]
    metrics['ci95']=dict(zip(keys,np.quantile(bootstrap,[.025,.975],axis=0).T.tolist()))
    metrics['bootstrap_clusters']=len(grouped)
    slices={}
    for key,group in test.groupby("total_capacity_gb"):
        ix=group.index
        slices[f"{key} ГБ"]=quality(pred[ix],base[ix],y[ix])
    for key, ix in [('Известный артикул',test.index[test.model_id.isin(train_art)]),
                    ('Новый артикул',test.index[~test.model_id.isin(train_art)])]:
        slices[key]=quality(pred[ix],base[ix],y[ix])
    baseline_error=metrics["model"]["mae"]
    importance={}
    for feature in ["brand",*BASE,*NEW]:
        perturbed=test.copy()
        changes=[]
        for _ in range(12):
            perturbed[feature]=rng.permutation(test[feature].to_numpy())
            changes.append(metric_values(y,model.predict(perturbed))["mae"]-baseline_error)
        importance[feature]=float(np.mean(changes))
    important=[k for k in sorted(importance,key=importance.get,reverse=True)
               if pd.api.types.is_numeric_dtype(test[k]) and test[k].nunique()>1]
    dependence={}
    for key in important[:2]:
        grid=np.unique(test[key].dropna().quantile(np.linspace(.1,.9,9)))
        pdp=[]
        for value in grid:
            frame=test.assign(**{key:value})
            pdp.append(float(np.mean(model.predict(frame))))
        dependence[key]={"grid":grid.tolist(),"mean_prediction":pdp}
    noise=test.copy()
    noise["current_price_rub"]*=np.maximum(.05,1+rng.normal(0,.05,len(test)))
    missing=test.copy()
    for feature in ("cl","cas_latency_ns","lag1_price_rub","lag2_price_rub"):
        missing.loc[rng.choice(len(missing),size=len(missing)//5,replace=False),feature]=np.nan
    stability={"noise_5pct":metric_values(y,model.predict(noise)),"missing_20pct":metric_values(y,model.predict(missing))}
    audit=test[["model_id","feature_date","target_date",TARGET,"current_price_rub","total_capacity_gb","gap_days","price_vs_segment"]].copy()
    audit["pred"]=pred
    audit["residual"]=pred-y
    audit["abs_error"]=abs(pred-y)
    audit.to_csv(output/"holdout_predictions.csv",index=False)
    examples=json.loads(audit.loc[[audit.abs_error.idxmin(),audit.abs_error.idxmax()]].to_json(orient='records',date_format='iso'))
    all_data=initial.copy()
    windows=[]
    for path in BATCHES:
        observed,protocol=read_observations(path)
        all_data=pd.concat([all_data,observed],ignore_index=True)
        b=build_features(all_data,start=observed.date.min())
        labelled=label_rows(all_data,b)
        p=model.predict(labelled) if len(labelled) else []
        report=quality(p,labelled.current_price_rub.to_numpy(),labelled[TARGET].to_numpy())
        windows.append({"file":path.name,"coverage":len(labelled)/len(b),"quality":protocol,
                        "metrics":report,"psi":{field:psi(train[field],b[field]) for field in PROTOCOL["psi_fields"]}})
    output.joinpath("evaluation.json").write_text(json.dumps(dict(metrics=metrics,slices=slices,importance=importance,
        dependence=dependence,stability=stability,examples=examples,batches=windows),ensure_ascii=False,indent=2))
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":10})
    fig,ax=plt.subplots(1,2,figsize=(10,3.8))
    ax[0].scatter(y,pred,s=16,alpha=.7)
    axes=[min(y.min(),pred.min()),max(y.max(),pred.max())]
    ax[0].plot(axes,axes,'--',color='gray')
    ax[0].set(xlabel='Фактическая цена, руб.',ylabel='Прогноз, руб.')
    ax[1].hist(pred-y,bins=14,color='#315a77')
    ax[1].set(xlabel='Прогноз минус факт, руб.',ylabel='Число наблюдений')
    fig.tight_layout(); fig.savefig(output/'holdout.png',dpi=180); plt.close(fig)
    fig,ax=plt.subplots(1,len(dependence),figsize=(10,3.7),squeeze=False)
    for axis,(name,values) in zip(ax[0],dependence.items()):
        axis.plot(values['grid'],values['mean_prediction'],marker='o')
        axis.set(xlabel=name,ylabel='Средний прогноз, руб.')
    fig.tight_layout(); fig.savefig(output/'dependence.png',dpi=180); plt.close(fig)
    fig,ax=plt.subplots(1,2,figsize=(10,3.9))
    ids=np.arange(1,len(windows)+1)
    for key,caption in [('model','kNN'),('baseline','Текущая цена')]:
        ax[0].plot(ids,[b['metrics'].get(key,{}).get('mae',np.nan) for b in windows],marker='o',label=caption)
    ax[0].set(xlabel='Порция',ylabel='MAE, руб.',xticks=ids); ax[0].legend()
    for key in PROTOCOL['psi_fields']:
        ax[1].plot(ids,[b['psi'][key] for b in windows],marker='o',label=key)
    ax[1].axhline(PROTOCOL['monitoring']['psi_warn'],linestyle='--',color='gray')
    ax[1].set(xlabel='Порция',ylabel='PSI',xticks=ids); ax[1].legend(fontsize=7)
    fig.tight_layout(); fig.savefig(output/'drift.png',dpi=180); plt.close(fig)


if __name__=="__main__":
    with threadpool_limits(1):
        evaluate(ROOT/"reports/final")
