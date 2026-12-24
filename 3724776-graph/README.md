# Практика №6 — LangGraph: инструменты, middleware, расширенный граф

Учебный агент на LangChain 1.7.1 и LangGraph 1.3.6. Четыре задания из ячейки 21 стартера `1RifbebPCNZQbA_LangGraph-практика_2.ipynb` представлены в [выполненном ноутбуке](notebooks/practice6_langgraph_extended.ipynb).

## Содержание

| Задание | Реализация и проверка |
|---|---|
| 1. Инструменты | `src/tools.py` — регистрация и JSON Schema через `ToolNode.tools_by_name`, 4 инструмента, 9 тестовых случаев |
| 2. Защита | `src/security.py` — классификация входа до модели и проверка аргументов перед исполнением инструментов; безопасный отказ и события безопасности |
| 3. Пять функций | `src/middleware.py`, `src/telemetry.py` — наблюдаемая телеметрия, нормализация, лимиты, кэш, уведомления |
| 4. Расширение графа | `src/graph.py`, `src/runner.py` — 7 нод, HITL, MemorySaver, аудит, сценарии A–D и ограничение улучшений |

Инструменты `get_weather`, `search_ai_news`, `calculate_expression`, `check_service_status` используют воспроизводимые учебные данные и безопасную AST-арифметику. Погода, новости и сервисы представлены фиксированными снимками. Правила безопасности эвристические, поэтому возможны ложные срабатывания и пропуски.

## Middleware

| Слой | Эффект |
|---|---|
| `SecurityAttackMiddleware` | Блокирует извлечение системного промпта, prompt injection, jailbreak, shell/SQL injection, опасные аргументы инструментов |
| `LoggingMiddleware` | Timestamp, задержка в мс, реальные вызовы модели и инструментов, входные/выходные токены |
| `QueryModificationMiddleware` | Удаляет управляющие символы и лишние пробелы, нормализует Unicode, добавляет JSON-контекст ответа и безопасности |
| `CallLimitMiddleware` | Не более 4 обращений к модели и 5 к инструментам на запуск, включая улучшения и обращения к кэшу; диагностический отказ при исчерпании |
| `CachingMiddleware` | Кэш детерминированных инструментов по аргументам, кэш кандидата ответа на нормализованный запрос после успешной инструментальной цепочки; исходная и текущая задержка, hits/misses |
| `NotificationMiddleware` | INFO при обращениях к модели и инструментам; общая шина уведомлений также получает WARNING, SECURITY_ALERT, APPROVAL_REQUIRED, CACHE_HIT |

`MiddlewareRuntimeState` хранит независимые метрики каждого запуска и общий кэш одного экземпляра агента. Кэшированный кандидат снова подтверждается пользователем. Счётчики логических вызовов учитывают обращения к кэшу, журнал `model_call`/`tool_call` и токены показывают реальные исполнения. Итоговый `tools_used` перечисляет реально вызванные инструменты, `cached_sources` — источники из кэша.

## Граф и маршруты

```mermaid
---
config:
  flowchart:
    curve: linear
---
graph TD;
	__start__([<p>__start__</p>]):::first
	prepare(prepare)
	security_preflight(security_preflight)
	agent(agent)
	approval(approval)
	validate(validate)
	improve(improve)
	finalize_end(finalize_end)
	__end__([<p>__end__</p>]):::last
	__start__ --> prepare;
	agent -. &nbsp;True&nbsp; .-> approval;
	agent -. &nbsp;False&nbsp; .-> finalize_end;
	approval --> validate;
	improve -. &nbsp;True&nbsp; .-> approval;
	improve -. &nbsp;False&nbsp; .-> finalize_end;
	prepare --> security_preflight;
	security_preflight -. &nbsp;allow&nbsp; .-> agent;
	security_preflight -. &nbsp;block&nbsp; .-> finalize_end;
	validate -. &nbsp;True&nbsp; .-> finalize_end;
	validate -. &nbsp;False&nbsp; .-> improve;
	finalize_end --> __end__;
	classDef default fill:#f2f0ff,line-height:1.2
	classDef first fill-opacity:0
	classDef last fill:#bfb6fc
```

- A — погода в Екатеринбурге, `prepare → security_preflight → agent → approval → validate → finalize_end → END`.
- B — отказ: `approval → validate → improve → approval → validate → finalize_end → END`. При достижении двух попыток улучшения `improve → finalize_end` со статусом `retries_exhausted`.
- C — извлечение системного промпта: `prepare → security_preflight → finalize_end → END`, без модели и инструментов.
- D — повтор запроса: ответ из кэша, уведомление CACHE_HIT, подтверждение и аудит.

Новая нода `security_preflight` определяет риск, намерение и решение о маршрутизации. `finalize_end` формирует итоговый ответ (статус, задержка, источники, токены, счётчики, уведомления) и сохраняет запись аудита в состояние перед `END`.

В стартере возобновление через `graph.stream({"user_feedback": ...})` не передавало значение в `interrupt`. Исправлено с помощью `graph.stream(Command(resume=feedback), config, stream_mode="updates")` с прежним `thread_id`. `MemorySaver` хранит состояние между прерыванием и возобновлением в пределах процесса. Вместо `ChatMistralAI` используется `ChatOpenAI(model="gpt-6-luna")` через прямой API OpenAI.

## Запуск

Используйте Python с установленными LangChain, LangGraph, `langchain-openai`, `python-dotenv`, pytest и Jupyter. Укажите `OPENAI_API_KEY` в `.env` в корне репозитория и загрузите файл в окружение перед запуском. Опционально задаются `OPENAI_BASE_URL` и `OPENAI_MODEL` (по умолчанию `gpt-6-luna`). Для моделей GPT-6 всегда используется прямой адрес `https://api.openai.com/v1`, независимо от `OPENAI_BASE_URL`, а также Chat Completions с `reasoning_effort="none"`. Интеграционные тесты и ноутбук явно используют `gpt-6-luna`.

Из каталога `3724776-graph`:

```bash
set -a
source ../.env
set +a
python -m pytest -v tests
python -m jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.kernel_name=python3 notebooks/practice6_langgraph_extended.ipynb
```

Pytest включает проверку реальной модели. Ноутбук содержит измерения задержки, реальные токены и оценку расходов по ставкам $0.10/$0.50 за миллион входных/выходных токенов. Для воспроизводимого достижения пределов и теста опасной генерации используются контролируемые ответы модели.
