# X-Ray Defect Detection — End-to-End MLOps Service

## Бизнес-ценность (Business Value)
**Проблема:** На производстве контроль качества сварных швов и инженерных деталей (рентген) часто выполняется вручную дефектоскопистами. Это медленно, дорого и подвержено человеческому фактору (усталость, пропуск мелких дефектов).
**Решение:** Наш сервис автоматически классифицирует рентгеновские снимки на 4 класса (NoDifetto, Difetto1, Difetto2, Difetto4) с точностью **85.34%** (95% CI: 71.2-92.2%) и **Macro F1 75.97%** на честном тесте (Grouped Splits, где тестовые радиограммы не пересекаются с обучающими).
**Ценность:** Сервис работает как асинхронный API (17 мс на инференс), что позволяет интегрировать его в конвейер производства. Система мониторинга (Grafana) и ETL (Airflow) позволяют технологам отслеживать качество в реальном времени и выявлять дрейф данных.

## Архитектура

```mermaid
flowchart TD
    subgraph Client
        UI[Streamlit UI]
    end

    subgraph MLOps Core
        API[FastAPI Service]
        Redis[(Redis Broker)]
        Worker[Celery Worker]
        DB[(PostgreSQL)]
    end

    subgraph Data & Monitoring
        Airflow[Airflow ETL]
        Prometheus[Prometheus]
        Grafana[Grafana]
    end

    UI -- POST /predict --> API
    API -- Push Task --> Redis
    Redis -- Consume --> Worker
    Worker -- Save Result --> DB
    UI -- GET /predict/id --> API
    API -- Read Status --> DB
    UI -- Read Analytics --> DB

    Airflow -- Schedule (hourly) --> DB
    Prometheus -- Scrape /metrics --> API
    Grafana -- Visualize --> Prometheus
    Grafana -- Visualize --> DB
```

## Стек технологий и обоснование
* **ML:** PyTorch (обучение) + **ONNX Runtime** (инференс в проде). ONNX уменьшил размер образа в 5 раз и ускорил инференс.
* **API:** FastAPI. Асинхронный, с автоматической OpenAPI (Swagger) документацией.
* **Брокер:** Redis. Легковесная альтернатива RabbitMQ.
* **БД:** PostgreSQL. Хранит историю предсказаний и агрегированные витрины.
* **UI:** Streamlit. Дашборд для инженера + аналитика.
* **ETL:** Apache Airflow. Оркестрация часовых джобов.
* **Мониторинг:** Prometheus + Grafana.

## Запуск одной командой
Требуется: Docker и Docker Compose.

```bash
git clone https://github.com/jeweller9/xray-defect.git
cd xray-defect
dvc pull
docker compose up --build -d
```

Доступные сервисы (после 30-60 секунд ожидания):
* **UI (Streamlit):** http://localhost:8501
* **API (Swagger):** http://localhost:8000/docs
* **Airflow:** http://localhost:8080 — логин `admin`, пароль из `AIRFLOW_ADMIN_PASSWORD` в `.env`
* **Grafana:** http://localhost:3000 — логин `admin`, пароль из `GRAFANA_ADMIN_PASSWORD` в `.env`

## Структура проекта
* `src/` — код ML-модели (ONNX inference, загрузчики).
* `api/` — FastAPI приложение, Celery таски, модели БД.
* `ui/` — Streamlit интерфейс.
* `airflow/dags/` — ETL пайплайн.
* `monitoring/` — конфиги Prometheus и Grafana.
* `scripts/` — скрипты обучения и экспорта в ONNX.
* `reports/` — отчеты о метриках модели.

## Результаты
* **Accuracy (Grouped Test):** 85.34% [95% CI: 71.21%, 92.22%] (EfficientNet-B0).
* **Macro F1 (Grouped Test):** 75.97%.
* **Latency:** ~17 мс на CPU (ONNX).
* **Объем данных:** 21 964 рентгеновских снимка (RIAWELC).
* Подробный отчет: `reports/final_test_report.txt` и `reports/baselines.md`.
* **Важное ограничение:** Recall для Difetto4 составляет 38%, так как классы Difetto4 и Difetto1 сильно перемешаны в источниках датасета (D4 в основном представлен в RRT-20R).
