# Системы LLM-агентов

Учебные работы курса «Инженерия больших языковых моделей»: инструменты, память, LangGraph, RAG и наблюдаемость.

В версии 2 все три проекта используют `gpt-6-luna` через OpenAI API; итоговый проект дополнительно сравнивает её с `deepseek/deepseek-v4.1-flash-1214` через OpenRouter.

- [Практика 5 — агент командировок](3724775-agent/): поиск поездок, расчёт стоимости, проверка политики и создание заявки с подтверждением человека. Демо включает 7 ходов и 2 возобновления.
- [Практика 6 — расширенный граф](3724776-graph/): 4 инструмента, защита, middleware, память и подтверждение человеком; 7 узлов графа и 9 проверочных случаев инструментов.
- [Итоговый проект — CloudOps](3740982-final/): SRE-ассистент с 4 инструментами, гибридным поиском Qdrant/BM25, SQLite-памятью и трассировкой.

Итоговая оценка CloudOps на корпусе из 24 документов и 72 чанков: на 36 вопросах гибридный поиск достиг Recall@3 **1.0000**, Recall@5 **1.0000**, MRR@5 **0.9722** и NDCG@5 **0.9795**. На 18 вопросах для каждой модели LLM-судья оценил faithfulness в **0.9917 / 0.9794**, correctness в **0.9167 / 1.0000** и citation grounding в **1.0000 / 1.0000** (OpenAI / OpenRouter). Обе модели прошли **12/12** сценариев маршрутизации. Подробности и ограничения — в [README проекта](3740982-final/README.md) и [результатах оценки](3740982-final/artifacts/eval_summary.json).

В [артефактах проекта](3740982-final/artifacts/) сохранены **104 трассы и 560 observations**, экспорт датасета и [выгрузка трейсов и оценок через Langfuse API](3740982-final/artifacts/langfuse_live_api_proof.json): Langfuse v3.227.1, **168 scores** и **36 элементов** датасета. Для live-трассировки задайте `LANGFUSE_HOST`, `LANGFUSE_PUBLIC_KEY` и `LANGFUSE_SECRET_KEY`; для LangSmith — `LANGCHAIN_TRACING_V2=true` и `LANGCHAIN_API_KEY`.

Зафиксированные результаты pytest: `3724775-agent` — **14 passed**, `3724776-graph` — **20 passed**, `3740982-final` — **32 passed**, всего **66/66**.

## Интерфейс Langfuse

Список трасс CloudOps:

![Список трасс CloudOps](3740982-final/artifacts/screenshots/01_langfuse_traces_list.png)

Дерево вызовов gpt-6-luna с оценками и метаданными (trace ID `e451909ef0974a229afbb18636f4e91b`):

![Трасса gpt-6-luna](3740982-final/artifacts/screenshots/02_langfuse_trace_waterfall_gpt6_luna.png)

Дерево вызовов DeepSeek через OpenRouter (trace ID `c280fa3ead80426a9d9c4166072fe297`):

![Трасса DeepSeek](3740982-final/artifacts/screenshots/03_langfuse_trace_waterfall_deepseek.png)

Таблица оценок трасс:

![Оценки Langfuse](3740982-final/artifacts/screenshots/04_langfuse_scores_view.png)

## Быстрый старт

Используйте Python 3.11+ в виртуальном окружении. Установите основные зависимости, скопируйте шаблон и заполните `OPENAI_API_KEY` в `.env`; для сравнения в итоговом проекте также задайте `OPENROUTER_API_KEY`. Переменные трассировки необязательны.

```bash
python -m pip install langchain langgraph langchain-openai langfuse qdrant-client sentence-transformers rank-bm25 pydantic python-dotenv pytest matplotlib pandas tabulate
cp .env.example .env
# Заполните OPENAI_API_KEY в .env, затем загрузите настройки в окружение:
set -a
source .env
set +a
(cd 3724775-agent && python -m pytest -v tests)
(cd 3724776-graph && python -m pytest -v tests)
python -m pytest -v 3740982-final/tests
```

Тесты включают реальные вызовы API и могут требовать оплаты. Команды выполнения ноутбуков, повторной оценки и настройки окружения приведены в README соответствующих работ.
