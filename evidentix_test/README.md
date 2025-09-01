## Product Extractor — GPT / Local NER

Один проект, два режима извлечения названий товаров мебели с сайтов:

- **Mode = "gpt"** — быстро и гибко (OpenAI), строгий JSON-вывод.
- **Mode = "local"** — дёшево и офлайн (Transformers), с эвристиками.

### Структура
```
src/
  crawl.py        # crawling по одному домену
  parse.py        # JSON-LD, meta, h1, селекторы
  preprocess.py   # html -> текстовые чанки + JSON-LD hints
  gpt_extract.py  # обращение к OpenAI, строгий JSON
  weak_label.py   # вспомогательно: BIO из кандидатов
  ner_infer.py    # локальный NER-инференс (Transformers)
  pipeline.py     # оркестратор: gpt | local
webapp.py         # Streamlit UI
api.py            # FastAPI /extract
requirements.txt
```

### Установка
PowerShell (Windows):
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Mac/Linux:
```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

OpenAI ключ для GPT-режима:
```powershell
$env:OPENAI_API_KEY = "sk-..."
```
или
```bash
export OPENAI_API_KEY=sk-...
```

### Запуск UI
```bash
streamlit run webapp.py
```

### API
```bash
uvicorn api:app --reload --port 8000
# GET /extract?url=https://<домен>&mode=gpt|local&limit=20
```

### Использование из Python
```python
from src.pipeline import run
products = run("https://<домен>", mode="gpt", limit=30)
```

### Локальная модель NER
По умолчанию используется публичная модель `tomaarsen/span-marker-multinerd-bert-base-multilingual-cased`.
Можно передать свой путь `model_dir` (локальная папка или имя на HF Hub).

### Заметки
- В проде стоит включить robots, rate limit, кэш, а для SPA — Playwright.
- Эвристики (`parse.py`) применяются в обоих режимах для лучшего recall.
- Crawling намеренно упрощён: один домен, HTML-страницы, максимум `limit`.


## Подход и оценка

### Идея
Один проект, два режима извлечения названий товаров:
- GPT-режим: быстро и гибко, строгий JSON. Если нет `OPENAI_API_KEY`, включается “заглушка” (возвращаем JSON‑LD name/brand, если есть).
- Local-режим: дёшево и офлайн — скрапинг + эвристики + дообученная локальная NER.

Эвристики (JSON‑LD, ссылки на карточки, цена поблизости, aria/title, data-* атрибуты) работают в обоих режимах и дают прирост качества.

### Архитектура
- `src/crawl.py`: простой BFS-краулер по домену; для глубокой ссылки ограничиваемся тем же path-префиксом.
- `src/parse.py`: кандидаты + скоринг + фильтры категорий/навигации (Unicode NFKC; case-insensitive dedup; “ссылка на товар” и “цена рядом” дают высокий вес).
- `src/preprocess.py`: Readability → текстовые чанки; JSON‑LD hints.
- `src/gpt_extract.py`: строгий JSON; fallback-заглушка без API‑ключа.
- `src/weak_label.py`: слабая BIO-разметка из текста и список кандидатов (NFKC + case-insensitive).
- `src/train_ner.py`: обучение локальной NER (выравнивание меток под сабтокены, fallback на более лёгкую модель, `tqdm`).
- `src/ner_infer.py`: инференс локальной модели (HF token-classification pipeline).
- `src/pipeline.py`: оркестратор — объединяет эвристики + (GPT|Local).
- `webapp.py` / `api.py`: UI на Streamlit и REST API на FastAPI.

### Пайплайн
1) Crawl: собираем `(url, html)`.
2) Parse: вытаскиваем кандидатов и считаем веса.
3) Preprocess: текстовые чанки + JSON‑LD подсказки.
4) Extract:
   - GPT: чанк → строгий JSON (или заглушка из hints).
   - Local: весь текст → локальная NER.
5) Merge + dedup: объединяем и удаляем дубли по `casefold()`.

### Эвристики и скоринг (parse.py)
- Источники: JSON‑LD Product.name (сильный сигнал), `.product-title`/карточки, `aria-label/title` у ссылок, `data-*` атрибуты, ссылки на карточки (`/product|/products|/p|/item|/sku`), наличие цены рядом (регэксп).
- Нормализация: Unicode NFKC, схлопывание пробелов, чистка хвостов вида `(425)`/« 8 ».
- Фильтры навигации/категорий: короткие заголовки из “общих слов” (sofas, furniture, outdoor, clearance, new...) отбрасываются.
- Порог по типу страницы:
  - `product`: минимальный вес ниже.
  - `category`: требуем более высокий вес (обычно “ссылка на товар + цена рядом”).

### Локальная NER и слабые метки
- Weak labels: ищем точные совпадения фраз-кандидатов в тексте (после нормализации и без учёта регистра) → ставим BIO.
- Обучение: `xlm-roberta-base` (fallback: `distilbert-base-multilingual-cased`), 1–2 эпохи, выравнивание меток под сабтокены (первые — исходная метка, последующие — I).
- Инференс: HF `token-classification` pipeline, агрегируем сущности PRODUCT.

### Оценка (Golden Dataset)
1) Набор:
   - 100–200 страниц из разных доменов (микс product/listing).
   - Ручная разметка product‑имен по чётким правилам (границы, регистр, бренды).
   - (Опционально) согласованность разметки: 2 аннотатора на поднабор.
2) Метрики:
   - Точный матч: Precision / Recall / F1 (по span+тексту).
   - (Опц.) Токен‑уровень: micro F1 (частичный матч).
   - Отчёт отдельно по типам страниц (product vs category) и по доменам.
3) Сравнение:
   - Сравниваем GPT и Local (оба с включёнными эвристиками).
   - Также фиксируем задержку (латентность) и стоимость (для GPT).

Пример таблицы результатов:
| Режим     | Precision | Recall | F1   | Latency/стр | Cost/100 стр |
|-----------|-----------|--------|------|-------------|--------------|
| GPT       |           |        |      |             |              |
| Local NER |           |        |      |             |              |

Мини‑шаблон выводов:
- На product‑страницах лучший результат у … (причина: JSON‑LD/h1/цена).
- На listing‑страницах лучший результат у … (причина: “ссылка+цена” критерий).
- Эвристики дают +recall обоим режимам (особенно на доменах без хорошего JSON‑LD).

### Roadmap
- Краулер: robots, rate‑limit, retry, кэш; Playwright для SPA; параллельный сбор.
- Авто‑поиск шаблонов карточек: по ссылкам на товар строим LCA‑контейнер и “учим” селекторы без ручных костылей.
- Weak labels: fuzzy‑match с порогом для мягких вариаций, hard‑negative mining.
- Модель: CRF‑голова; 2–3 эпохи; выбор лучшего чекпоинта по F1.
- Прод: ONNX/quantization; кэш GPT‑ответов; регрессионные тесты на golden set; телеметрия.

