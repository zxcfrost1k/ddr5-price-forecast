"""Read-only HTTP API and dashboard over the local SQLite report."""
from datetime import date, datetime
import json
from html import escape
from os import environ
from pathlib import Path
from typing import Annotated
from zoneinfo import ZoneInfo

from fastapi import FastAPI, HTTPException, Path as ParamPath
from fastapi.responses import HTMLResponse

from .service import active, connect

DB=Path(environ.get("RAM_VITRINA_DB","vitrina.sqlite"))
app=FastAPI(title="Цены DDR5",version="1.0")


def current(c):
    records=[json.loads(r[0]) for r in c.execute("SELECT details FROM batch WHERE status='accepted' ORDER BY rowid")]
    return records


@app.get("/health")
def health():
    if not DB.is_file():
        raise HTTPException(503,"Хранилище не инициализировано")
    with connect(DB) as c:
        return {"status":"ok","version":active(c)}


@app.get("/metrics")
def metrics():
    health()
    with connect(DB) as c:
        values=current(c)
    return {"current":values[-1] if values else None,"history":values}


def stale(day, today=None):
    today = today or datetime.now(ZoneInfo("Europe/Moscow")).date()
    return (today-date.fromisoformat(day)).days > 1


@app.get("/prediction/{model_id}")
def prediction(model_id:Annotated[str,ParamPath(min_length=2,max_length=64,pattern=r"^[A-Za-z0-9._+-]+$")]):
    health()
    with connect(DB) as c:
        row=c.execute("SELECT * FROM forecast WHERE model_id=? ORDER BY day DESC LIMIT 1",(model_id,)).fetchone()
    if row is None:
        raise HTTPException(404,"Прогноз для артикула отсутствует")
    return {**dict(row), "stale": stale(row["day"])}


@app.get("/",response_class=HTMLResponse)
def dashboard():
    state=metrics()
    history=state["history"]
    if not history:
        return "<!doctype html><meta charset=utf-8><h1>Прогноз цен DDR5</h1><p>Порции ещё не обработаны.</p>"
    last=history[-1]
    kpis=[("Наблюдений",last["rows"],"rows"),("Медианная цена",round(last["median_price"]),"median_price"),
          ("Медианный прогноз",round(last["median_forecast"]),"median_forecast")]
    previous=history[-2] if len(history)>1 else None
    cards=''.join(f'<div><small>{label}</small><strong>{value:,}</strong><small>{value-round(previous[key]):+,} к предыдущей порции</small></div>'
                  if previous else f'<div><small>{label}</small><strong>{value:,}</strong></div>' for label,value,key in kpis).replace(',', ' ')
    total=max(r['median_price'] for r in history)
    bars=''.join(f'<div class="bar"><span>{escape(item["file"])}</span><b style="width:{item["median_price"]/total*65:.1f}%"></b> {item["median_price"]:,.0f} ₽</div>'
                 for item in history)
    window=last['windows'][0]
    coverage='—' if window['coverage'] is None else f'{100*window["coverage"]:.1f} %'
    mae='—' if 'model' not in window else f'{window["model"]["mae"]:.0f} ₽'
    notes=''.join(f'<li>{escape(alert)}</li>' for alert in last['alerts'])
    with connect(DB) as c:
        rows=c.execute("""SELECT f.model_id,f.day,f.due,f.price,f.predicted
                          FROM forecast f WHERE f.day=(SELECT MAX(day) FROM forecast WHERE model_id=f.model_id)
                          ORDER BY ABS(f.predicted-f.price) DESC, f.day DESC, f.model_id LIMIT 6""").fetchall()
    objects=''.join('<tr>'+''.join(f'<td>{escape(str(v))}</td>' for v in row)
                    +f'<td>{"Устарел" if stale(row[1]) else "Актуален"}</td></tr>' for row in rows)
    segments=', '.join(f'{escape(capacity)} ГБ: {change:+.1f}%'
                       for capacity,change in last.get('segment_change_pct',{}).items())
    return f"""<!doctype html><html lang="ru"><meta charset="utf-8"><title>Прогноз цен DDR5</title>
<style>body{{font:16px system-ui;color:#162636;background:#eef3f8;max-width:1100px;margin:40px auto;padding:0 24px}}
section{{background:#fff;border-radius:12px;padding:20px;margin-top:16px}}.cards{{display:flex;gap:40px}}
small,strong{{display:block}}strong{{font-size:29px;margin:7px 0}} .bar{{display:flex;gap:12px;margin:8px 0;align-items:center}}
.bar span{{width:114px}}.bar b{{display:block;height:10px;background:#256381;border-radius:5px}}
td,th{{padding:7px 15px;text-align:left}}li{{margin:4px 0}}h2{{margin:0 0 14px}}a{{color:#155672}}</style>
<h1>Прогноз цен DDR5</h1><p>Порция {escape(last['file'])} · Версия выпуска {escape(last['version'])} · <a href="/docs">API</a></p>
<section class="cards">{cards}</section><section><h2>Динамика медианной цены</h2>{bars}</section>
<section><h2>Качество и предупреждения</h2><p>MAE за 14 дней {mae} · Покрытие {coverage} ·
Пропуски CL {last['quality']['accepted'] and last.get('missing_cl',0):.1%}</p>
<p>Некорректные строки в принятой порции {last.get('invalid_fraction',0):.1%} ·
Снижение от 5%: выпуск {last.get('published_drop_share',0):.1%}, kNN {last['candidate_drop_share']:.1%}</p>
<p>Медианное изменение по объёму: {segments or '—'}</p><ul>{notes}</ul></section>
<section><h2>Последние прогнозы по артикулам</h2><table><tr><th>Артикул</th><th>Дата наблюдения</th><th>Дата прогноза</th>
<th>Текущая цена</th><th>Прогноз</th><th>Статус</th></tr>{objects}</table></section></html>"""
