# 🔬 X-Ray Defect Detection — End-to-End MLOps Service

## 📌 Бизнес-ценность (Business Value)
**Проблема:** На производстве контроль качества сварных швов и инженерных деталей (рентген) часто выполняется вручную дефектоскопистами. Это медленно, дорого и подвержено человеческому фактору (усталость, пропуск мелких дефектов).
**Решение:** Наш сервис автоматически классифицирует рентгеновские снимки на 4 класса (NoDifetto, Difetto1, Difetto2, Difetto4) с точностью **92.25%** (на честном тесте, где тестовые источники не пересекаются с обучающими).
**Ценность:** Сервис работает как асинхронный API (17 мс на инференс), что позволяет интегрировать его в конвейер производства. Система мониторинга (Grafana) и ETL (Airflow) позволяют технологам отслеживать качество в реальном времени и выявлять дрейф данных.

## 🏗 Архитектура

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

## 🛠 Стек технологий и обоснование
* **ML:** PyTorch (обучение) + **ONNX Runtime** (инференс в проде). ONNX уменьшил размер образа в 5 раз и ускорил инференс.
* **API:** FastAPI. Асинхронный, с автоматической OpenAPI (Swagger) документацией.
* **Брокер:** Redis. Легковесная альтернатива RabbitMQ.
* **БД:** PostgreSQL. Хранит историю предсказаний и агрегированные витрины.
* **UI:** Streamlit. Дашборд для инженера + аналитика.
* **ETL:** Apache Airflow. Оркестрация часовых джобов.
* **Мониторинг:** Prometheus + Grafana.

## 🚀 Запуск одной командой
Требуется: Docker и Docker Compose.

```bash
git clone https://github.com/jeweller9/xray-defect.git
cd xray-defect

# 1. Скачиваем модель из DVC-хранилища (обязательно!)
dvc pull

# 2. Поднимаем всю систему
docker compose up --build -d
```

Доступные сервисы (после 30-60 секунд ожидания):
* **UI (Streamlit):** http://localhost:8501
* **API (Swagger):** http://localhost:8000/docs
* **Airflow:** http://localhost:8080 (admin / admin)
* **Grafana:** http://localhost:3000 (admin / admin)

## 📂 Структура проекта
* `src/` — код ML-модели (ONNX inference, загрузчики).
* `api/` — FastAPI приложение, Celery таски, модели БД.
* `ui/` — Streamlit интерфейс.
* `airflow/dags/` — ETL пайплайн.
* `monitoring/` — конфиги Prometheus и Grafana.
* `scripts/` — скрипты обучения и экспорта в ONNX.
* `reports/` — отчеты о метриках модели.

## 📊 Результаты
* **Accuracy (Source-Holdout):** 92.25% (EfficientNet-B0 + AdaBN).
* **Latency:** ~17 мс на CPU (ONNX).
* **Объем данных:** 21 964 рентгеновских снимка (RIAWELC).
* Подробный отчет: `reports/baselines.md`.
