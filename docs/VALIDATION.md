# Проверка ДЗ5 на основе ДЗ4

Дата: 03.12.2026. Основа: `origin/hw4`, коммит
`7a3b1cc8e50e46b4744f06bb7d5f460a0d7b25fe` (`feat: done hw4`).
Ветка реализации: `dz5-on-dz4`.

## Выполненные проверки

| Проверка | Результат |
| --- | --- |
| Python | 3.12.12, как в `.python-version` ДЗ4 |
| Установка зависимостей | `uv sync --locked` выполнена успешно |
| `pytest -m "not integration" --cov --cov-report=term-missing -q --tb=short` | 72 passed, 4 deselected; покрытие 89.22%, порог 85% пройден |
| `ruff check .` | Успешно |
| `ruff format --check .` | 45 файлов соответствуют форматированию |
| `git diff --check` | Успешно |
| Docker Compose 2.40.3: базовая конфигурация | `config --quiet` успешно |
| Compose overlay: logs, traces, metrics, observability | Все четыре конфигурации успешно разобраны настоящим Compose |
| Сеть и сбор логов | Сервисы находятся в backend; фильтр Alloy получает имя текущего Compose-проекта |
| Лимиты памяти наблюдаемости | Суммарно 1280 MiB для шести сервисов |

Тесты запускаются в обычном asyncio event loop. Новый набор проверяет общий trace ID
API → RabbitMQ → worker → inference в ThreadPoolExecutor, ошибки и попытки обработки,
DLQ, HTTP 503, JSON-логи, сокрытие паролей в URL, выключенный SDK и конфигурацию
экспортёров с завершением работы. Сохранены тесты ДЗ4, включая обучение и загрузку
модели через локальный MLflow.

В `tests/test_training.py` добавлен явный временный artifact root для эксперимента.
Это позволяет запускать исходный тест обучения в ограниченном Windows-окружении;
код обучения и исходные проверки теста сохранены.

## Что требует Docker

Четыре интеграционных теста с настоящими PostgreSQL/RabbitMQ и полный запуск стека
не выполнялись: Docker Desktop на этом ПК не установлен до конца. В журнале
установщика указано, что компонент Windows `VirtualMachinePlatform` не включён.
Наличие отдельно скачанной CLI Compose позволяет проверить конфигурации, но не
заменяет Docker Engine.

Поэтому фактическая доставка в Loki/Tempo/Prometheus, состояние Firing алертов,
измеренный RSS и накладные расходы всего стека пока не подтверждены. Лимиты памяти
в Compose являются настройками, а не измерениями потребления.

После исправления установки Docker выполнить команды запуска из [DZ5.md](DZ5.md),
затем:

```powershell
uv run pytest -m integration
python scripts/smoke.py
python scripts/check_observability.py
docker stats --no-stream
```

Если пароль Grafana изменён, передать его скрипту через `GRAFANA_PASSWORD`.
Скрипт проверяет provisioned dashboard и правила алертов, метрики, логи и полный
trace. Срабатывание алертов проверяется отдельно под нагрузкой и при появлении DLQ.
В CI добавлены запуск стека и эта проверка, но новый workflow ещё не запускался
на GitHub.

## Сохранность ДЗ4

Сохранены контракт API и Idempotency-Key, существующая схема БД, UUID5 источника,
publisher confirms и backpressure, ограничение очереди, prefetch/concurrency,
счётчик попыток, DLQ и повтор записи результата без повторного inference.
`schemas.py`, `config.py`, исходные scripts эксперимента/smoke и файлы
`results/experiment/` сохранены. Удалённых отслеживаемых файлов нет.

Исторические CSV/PNG ДЗ4 не выдаются за новые измерения ДЗ5.
