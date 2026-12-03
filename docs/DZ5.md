# ДЗ5: наблюдаемость конвейера ДЗ4

За основу взят коммит `7a3b1cc8e50e46b4744f06bb7d5f460a0d7b25fe` из `origin/hw4`.
Исходный ДЗ4 уже реализует конвейер; ДЗ5 добавляет его наблюдаемость.

## Что сохранено из ДЗ4

- FastStream 0.7.x и установка всех зависимостей через общий `pyproject.toml`/`uv.lock`.
- `messaging.py`, classic queue `predict.tasks`, durable queues, publisher confirms.
- `BACKPRESSURE_ENABLED`, `WORKER_CONCURRENCY`, `WORKER_PREFETCH_COUNT` и отдельный ThreadPoolExecutor.
- CLI источника `mlops-source --count ... --csv ... --batch-id ...`, стабильные UUID5 задач внутри batch.
- `Idempotency-Key`, `Location`, ответы QUEUED/COMPLETED и ограничение `API_MAX_INFLIGHT`.
- UUID task_id, completed_at, processing_ms/total_ms, таблица task_attempts и уникальность результата.
- Проверка уже готового результата до inference; повтор записи после сбоя БД без повторного inference.
- ASGI health endpoint воркера и graceful shutdown.
- TestRabbitBroker, Testcontainers, `scripts/experiment.py`, `scripts/smoke.py` и все `results/experiment/*`.

Таблицы, том `rabbitmq_data` и имя очереди не переименованы. Миграция данных не нужна.
Аргументы существующей очереди не менялись ради наблюдаемости.

## Что добавлено

`telemetry.py` настраивает OTel SDK, OTLP-экспорт, метрики, ContextVar task_id/attempt,
resource-атрибуты и бакеты. Инструментация добавлена непосредственно в исходные
модули ДЗ4, без параллельной реализации брокера и хранилища.

Логи: JSON stdout → Alloy → Loki. Индексные лейблы — service, level, env.
Task ID и trace ID остаются полями записи. Alloy фильтрует контейнеры по Compose project.
Docker socket смонтирован `:ro`; это свойство mount, а не полная изоляция Docker API.

Трейсы: API/source → publish → process → attempt → inference; запись результата
отмечена отдельным `db.write_result`. W3C traceparent передаётся в RabbitMQ headers.
Task ID передаётся также как message_id/correlation_id. В исходный executor явно
передаётся `copy_context().run`, поэтому inference остаётся в том же трейсе.

На каждой попытке есть delivery.attempt; ошибки получают ERROR и обезличенный exception
event. Логи обработчика сохраняют traceback и имя класса, но не полный payload исключения.
Инвалидный JSON/схема сразу отправляется в DLQ — это исходная политика ДЗ4. Ошибки
inference повторяются до MAX_ATTEMPTS; временный сбой БД удерживает задачу и повторяет
операцию хранилища. Эти разные виды ошибок не были объединены в общий requeue.

Длительность `process` включает обработку одной доставки, `attempt` — попытку inference.
`messaging.message.age_seconds` — возраст от submitted_at до начала доставки, не всегда
чистое ожидание очереди: при повторной доставке он включает предшествующую обработку.
Успешная end-to-end метрика измеряется до коммита результата; ack выполняет FastStream
после возврата обработчика. Время ack отдельно не измеряется.

## Запуск

Нужны Docker Engine и Docker Compose v2. Обычный запуск ДЗ4 не требует хранилищ
наблюдаемости. Стек ДЗ5 подключается дополнительным Compose-файлом через `-f`.
Все относительные bind-пути в нём заданы от корня репозитория.

В PowerShell из этой папки:

```powershell
if (!(Test-Path .env)) { Copy-Item .env.example .env }
```

Заполните POSTGRES_PASSWORD в `.env`. RABBITMQ_PASSWORD сохранён из ДЗ4; для учебного
стенда задайте свои значения. Для наблюдаемости установите OTEL_SDK_DISABLED=false
и GRAFANA_PASSWORD. Адрес OTLP для Docker — `http://otel-collector:4318`.

Первая подготовка основной системы остаётся такой же, как в ДЗ4:

```powershell
docker compose up -d --build --wait db rabbitmq mlflow
docker compose --profile training run --rm train
```

Затем весь стенд:

```powershell
docker compose -f docker-compose.yml -f observability/compose.yaml --profile observability up -d --build --wait
```

После изменения env у уже работающего API/воркера:

```powershell
docker compose up -d --force-recreate app worker
```

Сигналы можно включать отдельно, заменив observability на logs, traces или metrics.
Профиль traces поднимает Collector/Tempo; metrics — Collector/Prometheus; logs — Alloy/Loki.
Collector имеет оба pipelines: без соответствующего хранилища часть данных не сохраняется,
но это не влияет на обработку задач. Обычный `docker compose up -d` запускает только ДЗ4.

Проверка:

```powershell
docker compose -f docker-compose.yml -f observability/compose.yaml --profile observability ps
docker compose logs --tail=80 app worker
```

| Интерфейс | Адрес |
| --- | --- |
| Swagger | http://127.0.0.1:8000/docs |
| RabbitMQ | http://127.0.0.1:15672 |
| MLflow | http://127.0.0.1:5001 |
| Grafana | http://127.0.0.1:3000/d/pipeline |

Grafana: admin / пароль из GRAFANA_PASSWORD. Datasources, dashboard и alert rules
загружаются из provisioning-файлов; ручная настройка не требуется.

## Нагрузка и защита

Для быстрой демонстрации можно задать INFERENCE_DELAY=0.1 в `.env` и пересоздать
worker. Исходное значение ДЗ4 1.0 сохранено. Лимит очереди не меняйте без перехода
на новое имя очереди: RabbitMQ отвергает несовпадающие declaration arguments.

```powershell
docker compose run --rm source mlops-source --count 6000
```

В другом терминале:

```powershell
docker compose up -d --no-deps --scale worker=2 worker
```

На графике сравниваются скорость источника и суммарный throughput воркеров; переменная
worker позволяет выбрать конкретный instance ID. Не обещается строгое удвоение: его
нужно измерить на реальной машине. Для сравнения bounded/unlimited остаётся прежний
`scripts/experiment.py`; его сохранённые результаты находятся в `results/experiment`.

Task ID можно взять из POST-ответа или исходной таблицы task_results. Поиск Loki:

```logql
{env="dev"} | json | task_id="TASK_UUID"
```

Из TraceID записи открывается Tempo; из Tempo настроен обратный поиск Loki.
Подавленные DEBUG healthcheck-и не засоряют INFO-логи. Для ошибок за 15 минут
выставьте диапазон Grafana и запрос `{env="dev"} | json | level=~"ERROR|CRITICAL"`.

Сценарии сохранены: отправка невалидного сообщения → DLQ, ошибка inference → повторы,
API overload → 503, SIGTERM → завершение активной работы. В частности:

```powershell
docker compose stop -t 70 worker
docker compose up -d --no-deps worker
docker compose -f docker-compose.yml -f observability/compose.yaml --profile observability stop otel-collector
```

При остановке Collector сообщения продолжают обрабатываться; часть телеметрии может
быть потеряна. Старые healthcheck-и и smoke-проверка ДЗ4 остаются доступны.

## Метрики и SLO

API: pipeline_api_requests_total{route,status}, pipeline_api_duration_seconds.
Источник: pipeline_source_published_total, pipeline_source_rejected_total и
pipeline_source_wait_seconds_total. Последний считает паузы публикации в рабочую очередь.
Воркер: pipeline_worker_processed_total{result}, pipeline_worker_inflight,
pipeline_worker_redeliveries_total, pipeline_inference_duration_seconds,
pipeline_queue_wait_seconds, pipeline_task_duration_seconds. RSS — pipeline_process_memory_bytes.

result имеет ограниченный набор ok/error/dlq/duplicate. error — неудачная попытка,
а не обязательно окончательный исход. duplicate не увеличивает успешный end-to-end SLO
повторно. Redeliveries считает повторные брокерные доставки; повторы inference внутри
одной доставки видны отдельно как attempt-спаны и error-счётчик.

Ready/unacked/DLQ получаются непосредственно из RabbitMQ plugin на 15692 через
`/metrics/detailed?family=queue_coarse_metrics`. Приложение не вычисляет размер очереди.

Приложения push-ят OTLP в Collector, который отдаёт метрики Prometheus. Это позволяет
короткому источнику сделать финальный flush. Данные в памяти exporter сохраняются до
24 часов; последнее значение RSS после завершения источника не доказывает его жизнь.
Для детекции смерти push-процесса требуется отдельный heartbeat/last-seen, а не `up`
Collector. Внезапный SIGKILL не гарантирует финальную отправку метрик.

Бакеты inference/API зависят от INFERENCE_DELAY; дополнительно заданы пороги 0.01,
0.05, 0.1, 0.5, 1, 2, 5, 15 и 30 с. При delay=1 это 9 конечных границ, B+3=12 рядов
на комбинацию лейблов classic histogram. Два воркера дают 24 ряда inference histogram.
Счётчик исходов: максимум 2×4=8 рядов. Условные 10 API-маршрутов и 6 статусов дают
до 60 рядов counter и 10×12=120 рядов histogram без status. Это оценки семейств,
а не измеренный полный размер хранилища. resource instance ID создаёт новые ряды
при перезапусках; task_id и trace_id в лейблы метрик не добавляются.

SLO дашборда: 99% завершённых задач успешно записаны в БД до 15 с от submitted_at.
DLQ включается в знаменатель, duplicate и промежуточные error — нет. Зависшие задачи
появятся только после завершения: для полноценного SLO по дедлайнам нужно отдельно
контролировать возраст backlog. При нулевом трафике требуется интерпретация NoData,
а не вывод о реальном нулевом качестве. Error budget — 1% терминальных исходов.

Перцентили вычисляются по объединённым бакетам через histogram_quantile, не усредняются
между воркерами. Запросы хранятся в `observability/grafana/dashboards/pipeline.json`.
Два алерта: ready >90% лимита в течение 1 минуты; DLQ >0 в течение 15 секунд.

Для одной активной очереди правило заполнения использует её суммарный ready и max
pipeline_queue_limit. После экспериментов с несколькими очередями очистите неиспользуемые
тестовые очереди либо уточните фильтр правила: сумма разных очередей не является
заполнением одной очереди. Prometheus-сборщик читает данные брокера, а не application gauges.

## Независимость, семплирование и память

При OTEL_SDK_DISABLED=true SDK не создаёт exporters. При включённом SDK экспорт
фоновой, очередь спанов ограничена 1024, timeout OTLP — 1 с, flush — до 2 с на provider.
Отказ хранилища может привести к сбросу данных; бесконечная доставка не обещается.
Приложение не зависит от Collector через depends_on.

Sampler стенда — parentbased_always_on: все новые корневые задачи выбираются, входящий
sampling flag наследуется. Для production можно использовать tail sampling ошибок и
медленных трейсов при отправке всех спанов в Collector; head sampling не позволяет
позже восстановить отброшенные ошибки. Окно tail sampling должно учитывать ожидание
в очереди и повторы. Tail sampling в текущем конфиге не включён.

| Компонент | Лимит MiB |
| --- | ---: |
| Loki | 256 |
| Alloy | 128 |
| Tempo | 256 |
| Collector | 192 |
| Prometheus | 192 |
| Grafana | 256 |
| Всего | 1280 (1.25 GiB) |

Это лимиты наблюдаемости, не фактические замеры и не память самого приложения/VM.
Loki/Tempo — retention 48h, Prometheus — 2d с ограничением размера 256MB (оно может
удалять данные раньше двух дней). Grafana и Alloy сохраняют служебное состояние в томах.
Образы хранилищ закреплены; distroless Tempo/Collector дополнены busybox health probe.

Проверка ресурсов под нагрузкой:

```powershell
docker stats --no-stream
```

Collector: memory_limiter перед batch, 140 MiB + spike 20 MiB при лимите контейнера
192 MiB. Экспортная очередь 256 элементов, retry не дольше 10 с. Дисковая очередь
телеметрии не настроена. Размер очереди exporter — не количество отдельных спанов.

## Проверки и границы результата

Все исходные тесты, scripts и experiment artifacts ДЗ4 сохранены. Новые проверки
находятся в `tests/test_observability.py`: единый trace_id API/брокер/executor,
попытки и DLQ, 503 ERROR, контекст логов, SDK disabled и конфигурация SDK.

```powershell
uv sync --locked
uv run pytest -m "not integration" --cov --cov-report=term-missing
uv run pytest -m integration
uv run ruff check .
uv run ruff format --check .
docker compose -f docker-compose.yml -f observability/compose.yaml --profile observability config --quiet
```

Результаты текущей проверки фиксируются в `docs/VALIDATION.md`. Сохранённые CSV/PNG
ДЗ4 являются историческими измерениями той работы; они не выдаются за новый замер
расхода памяти Grafana/Loki/Tempo и не доказывают Firing новых алертов.
