# CloudOps — инженерный AI-ассистент SRE

Задание на зачёт реализует обе опции из SPEC.md, раздел 1508–1541. Агент LangGraph маршрутизирует запросы между четырьмя инструментами, использует локальный Qdrant с гибридным поиском BM25 + Dense (RRF), хранит диалоги в SQLite и записывает трассы. Учебные данные синтетические, содержат конкретные пороги, команды, SLA, владельцев и историю инцидентов.

## Архитектура

```mermaid
flowchart TD
    U[Пользователь / thread_id] --> G[Input guardrail]
    G -->|Разрешён| L[LLM reasoning]
    G -->|Заблокирован| F[Final response]
    L -->|tool calls| T[Instrumented execution]
    T --> Q[Qdrant cosine + BM25 RRF]
    T --> D[SQLite query incidents]
    T --> C[SLA calculator]
    T --> I[SQLite create ticket]
    Q --> L
    D --> L
    C --> L
    I --> L
    L -->|final answer| F
    L <--> M[SQLite checkpointer]
    F --> O[JSONL + Langfuse]
```

| Инструмент | Назначение |
|---|---|
| `search_knowledge_base` | Гибридное извлечение из Qdrant, с обязательными ссылками на doc_id |
| `query_incidents_db` | Параметризованная выборка строк оперативного журнала по service, status, severity; подсчёт инцидентов и MTTR |
| `calculate_sla_metrics` | Доступность, error budget, факт нарушения и финансовое влияние |
| `create_incident_ticket` | Реальная локальная запись инцидента и маршрут эскалации |

Корпус: 24 документа, 72 чанка в 6 категориях. 15 исходных инцидентов. Модель `intfloat/multilingual-e5-small` формирует 384-мерные векторы на CPU, с префиксами `passage: ` и `query: `. Данные хранятся в persistent Qdrant; BM25 индексируется из JSON. RRF объединяет ранги по формуле Σ 1/(60 + rank). При изменении корпуса или модели fingerprint коллекции инициирует повторную индексацию. Поиск возвращает данные непосредственно из payload Qdrant для Dense/Hybrid.

## Запуск

Из корня репозитория в виртуальном окружении Python. Заполните `.env` ключами OpenAI, OpenRouter и Langfuse и загрузите настройки перед запуском.

```bash
set -a
source .env
set +a
python 3740982-final/eval/upload_dataset.py
python 3740982-final/eval/run_eval.py
python -m jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.kernel_name=python3 --ExecutePreprocessor.timeout=600 3740982-final/notebooks/final_agent_rag_showcase.ipynb
python 3740982-final/eval/verify_langfuse.py
(cd 3740982-final && python -m pytest -v)
```

Окружение: langchain 1.7.1, langgraph 1.3.6, langchain-openai 1.8.11, langfuse 5.3.0, qdrant-client 1.21.0, sentence-transformers 6.3.0, rank-bm25 0.2.2, pydantic 2.14.4, python-dotenv, pytest 9.2.0, nbconvert 7.18.0, pandas, numpy, matplotlib, tabulate.

Ключи OpenAI и OpenRouter, а также API-ключи и адрес Langfuse задаются через переменные окружения. Локальная embedding-модель скачивается один раз в стандартный кэш Hugging Face.

| Модель | Провайдер и API | Reasoning | Input / output, USD за 1M токенов |
|---|---|---|---:|
| gpt-6-luna | OpenAI Platform, `https://api.openai.com/v1` | none | 0.10 / 0.50 |
| deepseek/deepseek-v4.1-flash-1214 | OpenRouter, `https://openrouter.ai/api/v1` | disabled | 0.019 / 0.130 |

`src/config.py` создаёт ChatOpenAI с температурой 0 и Chat Completions API, проверяет совместимость модели и base URL. По умолчанию используется gpt-6-luna.

| Переменная | По умолчанию |
|---|---|
| EMBEDDING_MODEL | intfloat/multilingual-e5-small |
| QDRANT_PATH | qdrant_storage/vectors |
| SQLITE_DB_PATH | qdrant_storage/threads.db |
| INCIDENTS_DB_PATH | qdrant_storage/incidents.db |
| ARTIFACTS_DIR | artifacts |
| CHECKPOINTER_BACKEND | sqlite |

Вся изменяемая БД размещена в игнорируемом `qdrant_storage/`. Расход рассчитывается по указанным тарифам и реальному usage каждого поколения. Настраиваемый бюджет по умолчанию $0.25. Запуск eval и showcase ограничен $0.20 с учётом накопленных трасс.

## Диалоговая память

`src/memory.py` реализует SQLite-backed InMemorySaver: сериализованные checkpoint, channel blobs и pending writes сохраняются транзакционно после каждого изменения. Граф восстанавливается по `thread_id` после открытия экземпляра. SQLite предназначен для локального последовательного запуска с одним владельцем файла. `CHECKPOINTER_BACKEND=memory` включает временную память; для PostgreSQL установите `langgraph-checkpoint-postgres` в отдельном окружении и задайте `CHECKPOINTER_BACKEND=postgres` и `POSTGRES_DSN`. При открытии вызывается `PostgresSaver.setup()`. Пакет PostgresSaver в текущем окружении отсутствует.

## Трассировка

Каждый turn и judge записывают `artifacts/execution_logs.jsonl`, `artifacts/traces/trace_*.json` и `artifacts/langfuse_traces_export.json`. Сохраняются thread ID, выбранные tools, arguments/output, latency, полный извлечённый контекст и preview, dense/BM25/RRF scores, модель, токены, стоимость, исходный ответ модели (`raw_answer`) и итоговый ответ (`final_answer`). Формат экспорта использует поля trace/session ID, timestamps, observations и parentObservationId; generation содержит usageDetails и costDetails.

Адрес сервера Langfuse v3.227.1 задаётся переменной `LANGFUSE_HOST`. SDK 5.3 проверяет `auth_check()`, использует явный trace ID, `propagate_attributes` с тегами `final-3740982`, `agent-system`, `model:<model>`, `provider:<provider>` и session ID с префиксом `final-3740982-`. Оценки сохраняются через `create_score`. Адаптер HTTP-клиента преобразует пакетные запросы SDK 5 в одиночные записи API версии 3.227.1.

Upload upsert использует устойчивые UUID для 36 элементов датасета `final-3740982-rag-eval`. Eval очищает предыдущие локальные файлы трасс, выполняет одинаковые сценарии обеими моделями и проверяет результат через API. `eval/verify_langfuse.py` проверяет health, список trace IDs по тегу, вложенные observations, scores и dataset items. Параметр `--sync-scores` позволяет повторно отправить отсутствующие оценки из сохранённого eval без вызовов LLM. Сводка трассировки сохраняется в `artifacts/langfuse_live_api_proof.json`; ключи и заголовки авторизации остаются в процессе.

Guardrail использует правила обнаружения распространённых prompt injection / SQLi; SQL параметризован, конфиденциальные шаблоны редактируются перед логированием. Это базовая защита от типовых инъекций; эвристические правила могут пропускать сложные атаки.

## Соответствие заданию

| Требование SPEC.md | Реализация / доказательство |
|---|---|
| Агент ≥3 tools, динамическое переключение | `src/agent.py`, `src/tools.py`; `eval/tool_routing_dataset.json` (12 сценариев на модель) |
| Лог выбранного инструмента | `artifacts/execution_logs.jsonl`, поля selected_tools, spans |
| Векторная база и извлечение | `src/vector_store.py`, `data/knowledge_base.json`, cosine Qdrant + BM25 + RRF |
| Доказательство использования извлечённых данных | `search_knowledge_base`, retrieved_chunks с doc_id, chunk_id, scores, text_preview; ссылки в ответах |
| Метрики качества | `eval/metrics.py`, `eval/run_eval.py`, `artifacts/eval_summary.json`; Hybrid Recall@3/5 = 1.0 |
| Память | `src/memory.py`, тест перезапуска, thread_id в notebook |
| Трейсинг | `src/observability.py`, локальные и подтверждённые API trace observations |
| Датасет для векторного поиска | `eval/rag_eval_dataset.json` (36 вопросов), `artifacts/langfuse_rag_dataset.json` |
| Живые прогоны | `notebooks/final_agent_rag_showcase.ipynb` (6 реплик + 2 сравнительных запроса), `artifacts/eval_report.md`, `tests/` |

## Измеренные результаты

Метрики CLI сравнивают три режима на 36 запросах без фильтра по истинной категории. Единица ранжирования — чанк, релевантность определяется doc_id. LLM-as-a-Judge gpt-6-luna оценивает одинаковые 18 вопросов для каждого провайдера (по easy, medium и hard для каждой категории). Citation grounding учитывает поддержку утверждения процитированным контекстом. Citation precision вычисляет долю указанных ID среди извлечённых документов по исходному тексту модели `raw_answer`. Маршрутизация сравнивает множества инструментов с размеченным эталоном.

### Векторный поиск (36 вопросов)

|        |   Hit@1 |   Hit@3 |   Hit@5 |   Recall@3 |   Recall@5 |   MRR@5 |   NDCG@5 |   latency_ms |
|:-------|--------:|--------:|--------:|-----------:|-----------:|--------:|---------:|-------------:|
| bm25   |  0.9444 |       1 |       1 |     0.9861 |     0.9861 |  0.9676 |   0.9651 |       0.1433 |
| dense  |  0.9722 |       1 |       1 |     0.9861 |     1      |  0.9861 |   0.9863 |      14.443  |
| hybrid |  0.9444 |       1 |       1 |     1      |     1      |  0.9722 |   0.9795 |      13.9905 |

![Сравнение метрик retrieval](artifacts/retrieval_metrics_comparison.png)

### Сравнение моделей (18 RAG + 12 routing на провайдера)

| model                             | provider   |   faithfulness |   correctness |   citation_grounding |   citation_precision |   exact_match |   tool_recall |   latency_ms |   input_tokens |   output_tokens |   agent_cost_usd |   cost_with_judge_usd |
|:----------------------------------|:-----------|---------------:|--------------:|---------------------:|---------------------:|--------------:|--------------:|-------------:|---------------:|----------------:|-----------------:|----------------------:|
| gpt-6-luna                        | openai     |       0.991667 |      0.916667 |                    1 |             1        |             1 |             1 |      3829.02 |          91646 |            5561 |         0.011945 |              0.01526  |
| deepseek/deepseek-v4.1-flash-1214 | openrouter |       0.979444 |      1        |                    1 |             0.981481 |             1 |             1 |      3783.6  |         133677 |           14529 |         0.004429 |              0.009387 |

Маршрутизация: gpt-6-luna — 12/12; deepseek/deepseek-v4.1-flash-1214 — 12/12. Отклонения correctness или citation precision от 1: gpt-6-luna RAG-14 (correctness 0, citation precision 1), gpt-6-luna RAG-35 (correctness 0.5, citation precision 1), deepseek/deepseek-v4.1-flash-1214 RAG-23 (correctness 1, citation precision 0.667). Средняя задержка, токены и agent_cost относятся к 30 ответам агента, cost_with_judge включает также 18 вызовов judge.

### Проверка и бюджет

- Pytest — **32 passed за 73.36 с**, включая три live-теста и два регрессионных теста времени жизни observations. Unit-тесты изолированы от API-ключей.
- Notebook — **8 исполненных code cells, 0 ошибок**. Шесть реплик демонстрируют извлечение, query + SLA, создание тикета, SQLite memory после пересоздания экземпляра, canary RAG, блокировку injection. Два дополнительных вызова сравнивают провайдеров на одном запросе.
- Финальная оценка — run ID `9b2a4e18`. Все 104 локальных trace ID совпадают с JSONL, индивидуальными файлами, агрегированным экспортом и списком серверных IDs. Все traces имеют статус `langfuse_live`.
- Расход рассчитан по usage сохранённых трасс и тарифам моделей.

| Прогон | Трассы | Input tokens | Output tokens | Стоимость, USD |
|---|---:|---:|---:|---:|
| Eval  обе модели + judge | 96 | 292 273 | 23 247 | 0.024647233 |
| Showcase | 8 | 35 646 | 1 972 | 0.003858420 |
| **Всего в artifacts** | 104 | 327 919 | 25 219 | 0.028505653 |
| Live pytest  временные каталоги | 6 | 12 051 | 1 013 | 0.001190595 |
| **Общий расход** | 110 | 339 970 | 26 232 | 0.029696248 |

### Live Langfuse v3.227.1

- API health — HTTP 200, status OK, auth_check True.
- В артефактах eval + showcase подтверждены **104** трассы, **560** вложенных observations, включая 169 LLM generations.
- `GET /api/public/scores` подтвердил **168** числовых оценок текущего прогона, по 36 faithfulness, correctness, citation_grounding и citation_precision, 24 tool_routing_accuracy.
- Датасет `final-3740982-rag-eval` — **36** уникальных элементов.
- Guardrail, generation, retriever, tool и final-answer открывают SDK observation до выполнения и завершают после операции. Повторная отправка потерянной трассы использует исходные timestamps через OTel. API подтверждает длительности generation, близкие к измеренным в приложении; для коротких операций возможны значения 0 мс из-за миллисекундной точности API.

| Пример | Подтверждённый trace ID | Latency generation API / измерено, мс |
|---|---|---|
| eval:openai | `e451909ef0974a229afbb18636f4e91b` | 1994.0 / 1991.0, 1818.0 / 1816.9 |
| eval:judge | `1bb59b43c62e44868fca859046acc07e` | 1351.0 / 1349.2 |
| eval:openrouter | `c280fa3ead80426a9d9c4166072fe297` | 1530.0 / 1515.3, 1411.0 / 1401.7 |
| showcase:openai | `811e9e6414734608ba0d432359248961` | 3558.0 / 3556.0, 1737.0 / 1734.2 |
| showcase:openrouter | `200f1ebed440454d8bbc7a49001173d5` | 3226.0 / 3210.9, 1598.0 / 1584.8 |

Подробные данные — [eval report](artifacts/eval_report.md), [eval summary](artifacts/eval_summary.json), [execution logs](artifacts/execution_logs.jsonl), [trace export](artifacts/langfuse_traces_export.json), [выгрузка трейсов и оценок через Langfuse API](artifacts/langfuse_live_api_proof.json) и [выполненный notebook](notebooks/final_agent_rag_showcase.ipynb).

## Скриншоты Langfuse

Список трасс `cloudops-turn` с задержками и оценками:

![Список трасс CloudOps в Langfuse](artifacts/screenshots/01_langfuse_traces_list.png)

Трасса gpt-6-luna: агент, retriever, инструмент, генерации и оценки:

![Трасса gpt-6-luna в Langfuse](artifacts/screenshots/02_langfuse_trace_waterfall_gpt6_luna.png)

Трасса DeepSeek через OpenRouter с деревом RAG-вызовов:

![Трасса DeepSeek в Langfuse](artifacts/screenshots/03_langfuse_trace_waterfall_deepseek.png)

Оценки ответов и маршрутизации, связанные с трассами:

![Таблица оценок в Langfuse](artifacts/screenshots/04_langfuse_scores_view.png)
