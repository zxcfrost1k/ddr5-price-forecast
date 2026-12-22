# Прогнозирование цен на оперативную память DDR5

Исходный срез PCstonks / DNS содержит 7 116 очищенных наблюдений по 236 артикулам DDR5. Одна строка описывает однозначную цену комплекта в наличии на дату события. Цена указана в рублях. Источник: https://pcstonks.com/catalog/.

## Материалы

- [Курсовая работа (PDF)](outputs/coursework_section1/Курсовая%20работа.pdf)
- [Отчёт по учебной практике (PDF)](outputs/Практика/Учебная%20практика.pdf) с описанием парсинга PCstonks, ER-схемой SQLite, визуализациями и оценкой множественной линейной регрессии.
- [Снимок PCstonks и парсер](outputs/ddr5_catalog/ddr5_data_and_parser.zip). Архив сохраняет 92 исходные страницы каталога, 1 374 ответа карточек и метаданные запросов.
- [Подготовленный датасет](outputs/coursework_dataset_ready.zip) в CSV, Excel и SQLite.
- [Модель прогноза](models/model_v1.joblib), [метаданные модели](models/model_v1.json) и [журнал экспериментов](reports/experiments.csv).

## Воспроизведение парсинга из архива

Команды запускаются из корня репозитория. Для повторной сборки используются сохранённые ответы PCstonks.

```sh
replay_dir="$(mktemp -d)"
unzip -q outputs/ddr5_catalog/ddr5_data_and_parser.zip -d "$replay_dir"
python3 "$replay_dir/scripts/analyze_ddr5_catalog.py"
python3 scripts/prepare_coursework_dataset.py --source "$replay_dir/data/ram_ddr5" --output "$replay_dir/dataset"
python3 scripts/verify_coursework_dataset.py "$replay_dir/dataset"
cmp data/raw/observations.csv "$replay_dir/dataset/observations.csv"
```

Первый скрипт извлекает историю цен из сохранённых ответов, объединяет карточки по артикулу и применяет фильтр DDR5 с долей событий «Нет в наличии» менее 20%. Второй строит таблицу достоверно наблюдавшихся цен. Успешное сравнение `cmp` подтверждает побайтовое совпадение с входом модели.

## Версии

- `pr1` — архитектурные решения, схемы и пересчёт недельного базового прогноза.
- `pr2` — хронологические порции, разведочный анализ, статистические проверки и схемы проектирования системы.
- `pr3` — воспроизводимые эксперименты по временны́м блокам, артефакт регрессии и отчёты главы 3.

## Воспроизведение расчётов

Из корня репозитория выполните две команды. Для них достаточно Python 3.10+ и стандартной библиотеки.

```sh
python3 scripts/summarize_snapshot.py
python3 scripts/prepare_data.py
```

Первая команда описывает полный срез и пересчитывает MAE правила сохранения текущей цены на тесте. Вторая читает `data/raw/observations.csv` без записи в него, сохраняет раннюю часть в `data/initial/initial.csv` и четыре последующие порции в `data/incoming/`. Записи одной даты принадлежат одной части. Периоды и SHA-256 фиксируются в `data/manifest.json`. Порции имитируют обновления из архива. Проектируемый рабочий режим использует суточные обновления.

Отчёт `reports/eda_initial.json` и пары `reports/eda_target_7d.csv` рассчитаны внутри исходной части. Пары требуют однозначной цены на обе даты, разнесённые ровно на семь дней. В статистических проверках применяется одна агрегированная оценка на бренд или артикул, односторонние критерии и поправка Холма на четыре гипотезы. Перестановки используют 9 999 повторов и фиксированное начальное число 42. Независимость групп предполагается для формального расчёта; общие рыночные факторы могут связывать группы.

## Диаграммы

В `diagrams/` находятся готовые рисунки в PNG и редактируемый исходник `render.py`. Чтобы пересобрать рисунки, установите Pillow и запустите `python3 diagrams/render.py`. Переменная `RAM_DIAGRAM_FONTS` задаёт каталог с файлами `Times New Roman.ttf` и `Times New Roman Bold.ttf`. Скрипт использует данные из `reports/eda_target_7d.csv`.

## Модель недельной цены

Создайте окружение Python 3.12 и установите зафиксированные зависимости.

```sh
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements-training.txt
python -m ram_pipeline train --date 2026-11-20
```

Команда использует `data/initial/initial.csv`, выделяет по времени обучающую часть и отложенный отрезок, сравнивает модели на пяти проверочных блоках обучающей выборки. Примеры с метками, пересекающими границу обучения, исключаются. Для отложенного отрезка метрики не считаются. Артефакт `models/model_v1.joblib` предсказывает цену в рублях и сопровождается `models/model_v1.json`. Результаты всех блоков находятся в `reports/experiments.csv`, сводные оценки — в `reports/experiment_summary.csv`, границы — в `reports/training_split.json`. Время обучения замеряется заново.

Подготовить вход для сохранённого пайплайна можно одной командой. `--history` принимает более ранние файлы и может повторяться. Входной CSV должен соответствовать структуре исходного архива с очищенными предложениями DDR5 в наличии. Режим `predict` использует те же аргументы и возвращает недельные оценки на дату каждой записи без сопоставления с фактическим исходом.

```sh
python -m ram_pipeline prepare --data data/incoming/batch_01.csv --history data/initial/initial.csv --out reports/matrix.csv
python scripts/verify_pipeline.py
```

Проверка дважды формирует матрицу для каждого файла, сверяет обработку порциями с обработкой полного архива, а затем дважды выпускает прогнозы первой порции. Результаты и SHA-256 записываются в `reports/pipeline_verification.json`. Для пересборки графиков установите `requirements-figures.txt` и запустите `python diagrams/render_experiments.py`.

## Итоговая проверка и запуск прототипа

Используйте Python 3.12. Из корня репозитория выполните:

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-service.txt
python -m ram_pipeline.evaluation
python -m scripts.verify_service
```

[Результаты оценки](reports/final/evaluation.json) содержат метрики отложенного периода, бутстрэп-интервалы, срезы и результаты четырёх последующих порций. [Отчёт прогона витрины](reports/final/service.json) содержит результаты проверок API, повторной подачи файла, отклонения испорченной порции, проверки переобучения и отката.

Для просмотра панели подготовьте отдельную SQLite-витрину и подайте порции по порядку:

```sh
python -m ram_pipeline.service --db ./vitrina.sqlite init
for batch in data/incoming/batch_*.csv; do
  python -m ram_pipeline.service --db ./vitrina.sqlite update "$batch"
done
RAM_VITRINA_DB=./vitrina.sqlite python -m uvicorn ram_pipeline.api:app
```

Панель доступна на [127.0.0.1:8000](http://127.0.0.1:8000/). [Описание HTTP API](http://127.0.0.1:8000/docs) включает маршруты `/health`, `/metrics` и `/prediction/{model_id}`. Рабочий выпуск использует текущую цену. Прогноз kNN рассчитывается для сравнения и хранится вместе с результатом выпуска.

```sh
python -m ram_pipeline.service --db ./vitrina.sqlite retrain --artifacts ./versions --evaluate-only
python -m ram_pipeline.service --db ./vitrina.sqlite rollback
```

Проверочный режим рассчитывает кандидата без переключения. Откат меняет активную версию для последующих выпусков и сохраняет историю прежних расчётов.
