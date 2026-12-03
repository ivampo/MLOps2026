# Изменения ДЗ5 относительно ДЗ4

Основа — коммит `7a3b1cc` ветки `hw4`. Реализация находится в отдельной рабочей
копии `MLOps2026-dz5-fixed`, ветка `dz5-on-dz4`. Исходная старая копия не заменена.
Изменения предназначены для отдельной ветки `dz5-on-dz4`.

## Новые файлы

- `src/mlops/telemetry.py` — SDK OpenTelemetry, ресурсы, метрики, contextvars,
  передача trace context и корректное завершение экспортёров.
- `logging.json` — JSON-конфигурация логов uvicorn.
- `rabbitmq/enabled_plugins` — management и Prometheus plugins.
- `observability/` — Compose overlay, Loki, Alloy, Tempo, Collector, Prometheus,
  health probe и provisioning Grafana: dashboard, источники данных и два алерта.
- `scripts/check_observability.py` — проверка трёх сигналов через Grafana.
- `tests/test_observability.py` — тесты телеметрии поверх существующего пайплайна.
- `docs/DZ5.md`, `docs/DZ5_DEFENSE.md`, `docs/VALIDATION.md`, этот файл — запуск,
  устройство работы, теория и фактические результаты проверок.

## Изменённые файлы

- `src/mlops/logging.py` — service/environment, task/trace/span ID и сокрытие паролей.
- `src/mlops/main.py`, `__main__.py` — HTTP spans/метрики, запуск и завершение SDK.
- `src/mlops/api/v1/tasks.py` — контекст задачи, публикация с trace headers и логи.
- `src/mlops/messaging.py` — producer spans, trace headers и метрики ожидания.
- `src/mlops/source.py` — task spans, метрики публикации и завершение по сигналу.
- `src/mlops/worker.py` — consumer/inference/attempt spans, перенос контекста в пул
  потоков, метрики и события ошибок с сохранением алгоритма повторов ДЗ4.
- `src/mlops/storage.py` — spans чтения/записи; схема и SQL-контракт сохранены.
- `docker-compose.yml`, `Dockerfile`, `.env.example` — настройки телеметрии,
  закреплённые версии образов, подключение RabbitMQ plugins и JSON-логов.
- `pyproject.toml`, `uv.lock` — зависимости OpenTelemetry и psutil.
- `.github/workflows/ci.yml` — запуск и проверка observability в Docker job.
- `tests/test_training.py` — временный artifact root тестового MLflow-эксперимента.
- `README.md` — ссылка на описание ДЗ5, инструкция ДЗ4 сохранена.

Возможный коммит включает перечисленные изменения. Локальные `.env`, `.venv`,
кэши и отчёт покрытия игнорируются Git. Удалений файлов ДЗ4 нет.
