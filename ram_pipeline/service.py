"""Transactional batch replay, monitoring, and model version registry."""
import argparse
from contextlib import contextmanager
import json
from pathlib import Path
import sqlite3
from time import perf_counter

import joblib
import pandas as pd
from sklearn.neighbors import KNeighborsRegressor
from threadpoolctl import threadpool_limits

from .evaluation import PROTOCOL, psi, acceptance
from .experiments import metric_values, training_split
from .features import HORIZON, INITIAL, ROOT, TARGET, build_features, file_hash, label_rows, read_observations
from .model import make_pipeline

SCHEMA = """
CREATE TABLE IF NOT EXISTS observation (model_id TEXT, day TEXT, payload TEXT, PRIMARY KEY (model_id,day));
CREATE TABLE IF NOT EXISTS forecast (model_id TEXT, day TEXT, due TEXT, price REAL, predicted REAL,
                                     version TEXT, shadow REAL, PRIMARY KEY (model_id,day));
CREATE TABLE IF NOT EXISTS batch (sha TEXT PRIMARY KEY, filename TEXT, finished TEXT DEFAULT CURRENT_TIMESTAMP,
                                 status TEXT, details TEXT);
CREATE TABLE IF NOT EXISTS registry (name TEXT PRIMARY KEY, artifact TEXT, sha TEXT, metadata TEXT);
CREATE TABLE IF NOT EXISTS setting (key TEXT PRIMARY KEY, value TEXT);
CREATE TABLE IF NOT EXISTS transition (id INTEGER PRIMARY KEY, version TEXT, reason TEXT, at TEXT DEFAULT CURRENT_TIMESTAMP);
"""


@contextmanager
def connect(db):
    connection=sqlite3.connect(db,timeout=60)
    connection.row_factory=sqlite3.Row
    try:
        connection.executescript(SCHEMA)
        with connection:
            yield connection
    finally:
        connection.close()


def add_observations(c, observations):
    frame=observations.assign(date=observations.date.dt.strftime('%Y-%m-%d'))
    records=json.loads(frame.to_json(orient='records'))
    c.executemany("INSERT INTO observation VALUES (?,?,?)",[(r["model_id"],r["date"],json.dumps(r,ensure_ascii=False)) for r in records])


def history(c):
    result=pd.DataFrame.from_records([json.loads(r[0]) for r in c.execute("SELECT payload FROM observation ORDER BY day, model_id")])
    result["date"]=pd.to_datetime(result.date)
    return result


def active(c):
    return c.execute("SELECT value FROM setting WHERE key='active'").fetchone()[0]


def register(c,name,path,meta):
    c.execute("INSERT INTO registry VALUES (?,?,?,?)",(name,str(path.resolve()) if path else None,file_hash(path) if path else None,json.dumps(meta,ensure_ascii=False)))


def select_version(c,name,reason):
    c.execute("INSERT OR REPLACE INTO setting VALUES ('active',?)",(name,))
    c.execute("INSERT INTO transition(version,reason) VALUES (?,?)",(name,reason))


def initialize(db, version):
    with connect(db) as c:
        c.execute('BEGIN IMMEDIATE')
        if c.execute("SELECT count(*) FROM registry").fetchone()[0]:
            raise ValueError("Хранилище уже инициализировано")
        observations,_=read_observations(INITIAL)
        add_observations(c,observations)
        path=ROOT/"models/model_v1.joblib"
        info=json.loads(path.with_suffix('.json').read_text())
        register(c,"v1",path,info)
        register(c,"baseline",None,{"algorithm":"persistence"})
        select_version(c,version,"начальная конфигурация")


def load_model(c, name):
    if name=="baseline":
        return None
    row=c.execute("SELECT artifact,sha FROM registry WHERE name=?",(name,)).fetchone()
    if not row or file_hash(row["artifact"])!=row["sha"]:
        raise ValueError("Отсутствует артефакт с подтверждённой контрольной суммой")
    return joblib.load(row["artifact"])


def predictions(model, frame):
    return model.predict(frame) if model is not None else frame.current_price_rub.to_numpy()


def window_quality(c, end):
    limits=PROTOCOL["monitoring"]
    out=[]
    for offset in (0,1):
        right=end-pd.Timedelta(days=offset*limits["window_days"])
        left=right-pd.Timedelta(days=limits["window_days"]-1)
        rows=c.execute("""SELECT f.price,f.predicted, json_extract(o.payload,'$.price_rub') AS truth
                          FROM forecast f LEFT JOIN observation o ON o.day=f.due AND o.model_id=f.model_id
                          WHERE f.due BETWEEN ? AND ? AND f.version=?""",
                          (str(left.date()),str(right.date()),active(c))).fetchall()
        labelled=[r for r in rows if r["truth"] is not None]
        stats={"available":len(labelled),"due":len(rows),"coverage":len(labelled)/len(rows) if len(rows) else None}
        if labelled:
            actual=[r["truth"] for r in labelled]
            stats["model"]=metric_values(actual,[r["predicted"] for r in labelled])
            stats["baseline"]=metric_values(actual,[r["price"] for r in labelled])
        out.append(stats)
    return out


def degradation(windows):
    cfg=PROTOCOL["monitoring"]
    return all(w["available"]>=cfg["minimum_labels"] and
               w["model"]["mae"]>w["baseline"]["mae"]*(1+cfg["relative_mae_degradation"]) for w in windows)


def update(db,path):
    start=perf_counter()
    sha=file_hash(path)
    try:
        batch,quality=read_observations(path)
        with connect(db) as c:
            c.execute('BEGIN IMMEDIATE')
            seen=c.execute("SELECT status,details FROM batch WHERE sha=?",(sha,)).fetchone()
            if seen:
                return {"status":"duplicate","previous":seen["status"]}
            if quality['accepted']!=quality['read']:
                raise ValueError(f"Недопустимые или повторные строки: {quality}")
            past=history(c)
            if batch.date.min()<=past.date.max():
                raise ValueError("Порция перекрывает уже обработанный период")
            full=pd.concat([past,batch],ignore_index=True)
            x=build_features(full,start=batch.date.min())
            # The fixed initial snapshot is the reference across all updates.
            initial,_=read_observations(INITIAL)
            reference,_,_=training_split(initial)
            cfg=PROTOCOL["monitoring"]
            version=active(c)
            with threadpool_limits(1):
                pred=predictions(load_model(c,version),x)
                candidate=predictions(load_model(c,"v1"),x)
            add_observations(c,batch)
            values=[(r.model_id,str(r.feature_date.date()),str((r.feature_date+HORIZON).date()),r.current_price_rub,
                     float(p),version,float(shadow)) for r,p,shadow in zip(x.itertuples(),pred,candidate)]
            c.executemany("INSERT INTO forecast VALUES (?,?,?,?,?,?,?)",values)
            windows=window_quality(c,batch.date.max())
            drift={field:psi(reference[field],x[field]) for field in PROTOCOL["psi_fields"]}
            current_prices=x.current_price_rub.to_numpy()
            ratio=candidate/current_prices-1
            published_ratio=pred/current_prices-1
            segment_change=(x.assign(change_pct=100*published_ratio)
                            .groupby("total_capacity_gb")["change_pct"].median()
                            .to_dict())
            missing=float(x.cl_missing.mean())
            alerts=[f"PSI {key} {value:.3f}" for key,value in drift.items() if value>=cfg["psi_warn"]]
            if missing>cfg["missing_cl_warn"]:
                alerts.append("Превышен порог доли пропусков CL")
            if windows[0]["coverage"] is not None and windows[0]["coverage"]<cfg["coverage_warn"]:
                alerts.append("Низкое покрытие недельными метками")
            if degradation(windows):
                alerts.append("Два окна деградации. Требуется переобучение")
            if version=='baseline':
                alerts.append("Публикуется базовое правило. Прогноз kNN доступен в режиме наблюдения")
            summary={"status":"accepted","file":path.name,"version":version,"rows":len(x),
                     "quality":quality,"missing_cl":missing,"median_price":float(x.current_price_rub.median()),
                     "median_forecast":float(pd.Series(pred).median()),"candidate_median_change":float(pd.Series(ratio).median()*100),
                     "candidate_drop_share":float((ratio<=-.05).mean()),
                     "published_drop_share":float((published_ratio<=-.05).mean()),
                     "segment_change_pct":{str(key):value for key,value in segment_change.items()},
                     "invalid_fraction":quality["invalid"]/quality["read"],
                     "psi":drift,"windows":windows,
                     "alerts":alerts,"seconds":perf_counter()-start}
            c.execute("INSERT INTO batch(sha,filename,status,details) VALUES (?,?,?,?)",
                      (sha,path.name,"accepted",json.dumps(summary,ensure_ascii=False)))
            return summary
    except ValueError as exc:
        failed={"status":"rejected","file":path.name,"reason":str(exc)}
        with connect(db) as c:
            c.execute("INSERT OR IGNORE INTO batch(sha,filename,status,details) VALUES (?,?,?,?)",
                      (sha,path.name,"rejected",json.dumps(failed,ensure_ascii=False)))
        return failed


def retrain(db, directory, evaluate_only):
    with connect(db) as c:
        c.execute('BEGIN IMMEDIATE')
        obs=history(c)
        windows=window_quality(c,obs.date.max())
        if not evaluate_only and not degradation(windows):
            return {"status":"skipped","reason":"Два окна деградации не зафиксированы"}
        data=label_rows(obs,build_features(obs))
        dates=sorted(data.feature_date.unique())
        cutoff=dates[int(len(dates)*.8)]
        train=data[data.target_date.lt(cutoff)]
        valid=data[data.feature_date.ge(cutoff)]
        if len(train)<25 or len(valid)<PROTOCOL["monitoring"]["minimum_labels"]:
            return {"status":"skipped","reason":"Недостаточно размеченных наблюдений"}
        model=make_pipeline(KNeighborsRegressor(n_neighbors=25,weights="distance"),scale=True)
        with threadpool_limits(1):
            model.fit(train,train[TARGET].to_numpy())
            scores=metric_values(valid[TARGET],model.predict(valid))
            baseline=metric_values(valid[TARGET],valid.current_price_rub)
            current=metric_values(valid[TARGET],predictions(load_model(c,active(c)),valid))
        name='knn-'+str(obs.date.max().date())
        passed=acceptance(scores,baseline) and scores['mae']<current['mae']
        comparisons={"version":name,"train":len(train),"validation":len(valid),"start":str(pd.Timestamp(cutoff).date()),
                     "candidate":scores,"baseline":baseline,"current":current,"passes":passed}
        directory.mkdir(parents=True,exist_ok=True)
        artifact=directory/(name+'.joblib')
        if not c.execute("SELECT 1 FROM registry WHERE name=?",(name,)).fetchone():
            joblib.dump(model,artifact)
            register(c,name,artifact,comparisons)
        if passed and not evaluate_only:
            select_version(c,name,"кандидат превзошёл действующую версию и базу")
        return {"status":"evaluated",**comparisons,"activated":passed and not evaluate_only}


def rollback(db):
    with connect(db) as c:
        c.execute('BEGIN IMMEDIATE')
        name=active(c)
        row=c.execute("SELECT version FROM transition WHERE version<>? ORDER BY id DESC LIMIT 1",(name,)).fetchone()
        if row is None:
            return {"status":"unavailable"}
        select_version(c,row[0],"откат оператором")
        return {"status":"rolled_back","version":row[0]}


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--db",type=Path,required=True)
    ops=parser.add_subparsers(dest='operation',required=True)
    init=ops.add_parser('init'); init.add_argument('--version',choices=['baseline','v1'],default='baseline')
    load=ops.add_parser('update'); load.add_argument('file',type=Path)
    fit=ops.add_parser('retrain'); fit.add_argument('--artifacts',type=Path,required=True)
    fit.add_argument('--evaluate-only',action='store_true')
    ops.add_parser('rollback')
    args=parser.parse_args()
    if args.operation=='init':
        initialize(args.db,args.version)
        summary={'status':'initialized','version':args.version}
    elif args.operation=='update':
        summary=update(args.db,args.file)
    elif args.operation=='retrain':
        summary=retrain(args.db,args.artifacts,args.evaluate_only)
    else:
        summary=rollback(args.db)
    print(json.dumps(summary,ensure_ascii=False,indent=2))


if __name__=='__main__':
    main()
