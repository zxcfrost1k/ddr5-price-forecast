"""Replay the four batches, test endpoints, and export evidence for the report."""
from datetime import date
from pathlib import Path
import json
from shutil import copy2
import statistics
from tempfile import TemporaryDirectory
from time import perf_counter

from fastapi.testclient import TestClient

from ram_pipeline import api
from ram_pipeline.evaluation import BATCHES
from ram_pipeline.features import ROOT
from ram_pipeline.service import active, connect, degradation, initialize, retrain, rollback, select_version, update


def verify(tmp):
    api.DB=tmp/"demo.sqlite"
    assert not api.stale("2026-11-16",date(2026,11,17))
    assert api.stale("2026-11-15",date(2026,11,17))
    window={"available":30,"model":{"mae":120},"baseline":{"mae":100}}
    assert degradation([window,window])
    assert not degradation([window,{**window,"available":29}])
    initialize(api.DB,"baseline")
    runs=[]
    with TestClient(api.app) as client:
        for index,path in enumerate(BATCHES,1):
            result=update(api.DB,path)
            assert result["status"]=="accepted",result
            runs.append(result)
            response=client.get("/")
            assert response.status_code==200 and path.name in response.text
            (tmp/f'dashboard_{index}.html').write_text(response.text)
        assert client.get("/health").json()=={"status":"ok","version":"baseline"}
        assert client.get("/metrics").json()["current"]["file"]==BATCHES[-1].name
        with connect(api.DB) as c:
            key=c.execute("SELECT model_id FROM forecast LIMIT 1").fetchone()[0]
            before=c.execute("SELECT count(*) FROM forecast").fetchone()[0]
        good=client.get("/prediction/"+key)
        assert good.status_code==200 and good.json()["price"]==good.json()["predicted"]
        assert client.get("/prediction/UNKNOWN-SKU").status_code==404
        assert client.get("/prediction/INVALID!").status_code==422
        duration=[]
        for _ in range(100):
            now=perf_counter()
            assert client.get("/prediction/"+key).status_code==200
            duration.append((perf_counter()-now)*1000)
    assert update(api.DB,BATCHES[-1])["status"]=="duplicate"
    lines=BATCHES[-1].read_text(encoding="utf-8-sig").splitlines()
    broken=tmp/"broken.csv"
    import csv
    rows=list(csv.DictReader(lines))
    for row,column,value in zip(rows,("date","price_rub","total_capacity_gb","currency","cl_missing"),
                                ("2026-02-31","-10","1","USD","2")):
        row[column]=value
    with broken.open("w") as stream:
        writer=csv.DictWriter(stream,fieldnames=rows[0].keys()); writer.writeheader(); writer.writerows(rows[:5]+rows[6:7])
    refused=update(api.DB,broken)
    assert refused['status']=='rejected' and "'invalid': 5" in refused['reason'],refused
    with connect(api.DB) as c:
        assert c.execute("SELECT count(*) FROM forecast").fetchone()[0]==before
    dry=retrain(api.DB,tmp/"versions",False)
    candidate=retrain(api.DB,tmp/"versions",True)
    with connect(api.DB) as c:
        assert active(c)=="baseline"
        select_version(c,"v1","контрольное переключение на стенде")
        assert active(c)=="v1"
    result=rollback(api.DB)
    assert result=={"status":"rolled_back","version":"baseline"}
    return {"runs":runs,"duplicate":"duplicate","rejected":refused["reason"],"forecasts":before,
            "api":{"tests":5,"median_ms":statistics.median(duration),"p95_ms":sorted(duration)[94]},
            "retrain":dry,"candidate":candidate,"rollback":result}


if __name__=="__main__":
    with TemporaryDirectory() as directory:
        tmp=Path(directory)
        result=verify(tmp)
        reports=ROOT/"reports/final"
        reports.mkdir(parents=True,exist_ok=True)
        for html in tmp.glob("dashboard_*.html"):
            copy2(html,reports/html.name)
        (reports/"service.json").write_text(json.dumps(result,ensure_ascii=False,indent=2))
