# Reports & Analysis

Этот каталог содержит публичные результаты проекта. Внутренние логи и
промежуточные артефакты не публикуются (см. `reports/archive/`, gitignored).

## Документы

- **[baselines.md](baselines.md)** — сравнение всех подходов (Random, Classical HOG+SVM, EfficientNet-B0 frozen, fine-tuned).
- **[final_test_report.txt](final_test_report.txt)** — финальные метрики на отложенном test-сплите (Grouped Splits, no leakage).
- **[label_qa.md](label_qa.md)** — аудит данных: обнаруженная утечка в RIAWELC (test ⊂ train) и её устранение.
- **[taxonomy.md](taxonomy.md)** — соответствие локальных классов (`Difetto1/2/4`) стандартным RIAWELC (`LP/PO/CR`).
- **[license_audit.md](license_audit.md)** — лицензии использованных датасетов.

## Figures

Публикационные графики в **[figures/](figures/)**:
- `fig1_accuracy_progression.png` — эволюция моделей от классики до fine-tune.
- `fig6_error_anatomy.png` — распределение ошибок по парам классов.
- `fig7_task_difficulty.png` — сравнение 4-class vs binary.
- `gradcam_example.png` — Grad-CAM анализ ошибок.

## Методология

- **Протокол оценки:** grouped-by-radiogram splits (никакой утечки между train/dev/test).
- **Финальные метрики:** accuracy 85.34% [95% CI: 71.21%, 92.22%], macro F1 75.97%.
- **Модель:** EfficientNet-B0 (fine-tuned) + ONNX Runtime, latency ~25 ms на CPU.
