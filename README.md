# ML model service

Сервис для обучения простых моделей ML (machine learning, машинное обучение) на датасете Iris.

Реализовано:

1. REST API (Representational State Transfer, архитектурный стиль прикладного интерфейса) на FastAPI.
2. Обучение моделей логистической регрессии и случайного леса.
3. Хранение нескольких обученных моделей и предсказания по ним.
4. Переобучение и удаление моделей.
5. Эндпоинт `/health` для проверки статуса сервиса.
6. Интерактивный дашборд на Streamlit.
7. Простая аутентификация по API key (Application Programming Interface key, ключ для прикладного интерфейса).

# Требования

* Python версии не ниже 3.10
* Установленный `pip`

# Установка и запуск

## 1. Создание и активация виртуального окружения

Создание виртуального окружения:

```bash
python -m venv .venv
```

## Активация в Linux и macOS:

```
source .venv/bin/activate
```

## Активация в Windows PowerShell:

```
.\.venv\Scripts\Activate.ps1
```

## 2. Установка зависимостей

```
pip install -r requirements.txt
```

## 3. Запуск API сервиса

```
uvicorn app.main:app --reload
```

Или с явным указанием интерпретатора Python:
```
python -m uvicorn app.main:app --reload
```

Сервис по умолчанию доступен по адресу:
```text
http://localhost:8000
```

## 4. Документация Swagger

```text
http://localhost:8000/docs
```

## 5. Запуск дашборда
В отдельном терминале, тоже с активированным виртуальным окружением:

```bash
streamlit run dashboard/app.py
```
После запуска Streamlit откроет страницу дашборда в браузере или выведет адрес, по которому он доступен.

# Аутентификация
Для включения проверки API key перед запуском сервиса нужно установить переменную окружения API_KEY.

- Пример для Linux и macOS:
```bash
export API_KEY=secret123
python -m uvicorn app.main:app --reload
```

Пример для Windows PowerShell:
```powershell
$env:API_KEY="secret123"
python -m uvicorn app.main:app --reload
```

После этого для всех защищённых эндпоинтов нужно передавать заголовок:
```
X-API-Key: secret123
```

Эндпоинт /health доступен без аутентификации.

# Структура проекта
Краткая структура директорий:

``` text
.
├── app
│   ├── core
│   ├── ml
│   ├── schemas
│   ├── services
│   └── main.py
├── dashboard
│   └── app.py
├── models_storage
├── requirements.txt
├── pyproject.toml
└── README.md
```
## Основные компоненты:

### app/main.py
Точка входа FastAPI приложения.

### app/core
Настройки сервиса и конфигурация логирования.

### app/ml
Описание доступных классов моделей и фабрика для создания моделей.

### app/services
Логика обучения, хранения и предсказаний.

### app/schemas
Pydantic схемы запросов и ответов.

### dashboard/app.py
Streamlit дашборд для интерактивной работы с сервисом.

## Основные эндпоинты

Все пути указаны относительно http://localhost:8000.

### GET /health
Проверка статуса сервиса.

### GET /model_classes
Список доступных классов моделей и их гиперпараметров.

### GET /models
Список обученных моделей. Требует заголовок X-API-Key, если аутентификация включена.

### POST /models/train
Обучение новой модели. Требует заголовок X-API-Key, если аутентификация включена.

### POST /models/{model_id}/retrain
Переобучение существующей модели. Требует заголовок X-API-Key, если аутентификация включена.

### DELETE /models/{model_id}
Удаление обученной модели. Требует заголовок X-API-Key, если аутентификация включена.

### POST /models/{model_id}/predict
Получение предсказаний от обученной модели. Требует заголовок X-API-Key, если аутентификация включена.

# Примеры запросов
Примеры для утилиты командной строки curl при запущенном сервисе
```
python -m uvicorn app.main:app --reload
```
на http://localhost:8000.

Если аутентификация включена, добавьте заголовок
```
-H "X-API-Key: secret123"
```
ко всем запросам, кроме /health.

## 1. Проверка статуса сервиса
```
curl http://localhost:8000/health
```

## 2. Список классов моделей
```
curl http://localhost:8000/model_classes
```

## 3. Обучение модели логистической регрессии

```bash
curl -X POST http://localhost:8000/models/train \
  -H "Content-Type: application/json" \
  -H "X-API-Key: secret123" \
  -d '{"model_class": "logreg", "hyperparams": {"C": 0.5, "max_iter": 200}}'
```
При отключённой аутентификации заголовок X-API-Key можно удалить.

## 4. Список обученных моделей

```
curl http://localhost:8000/models \
  -H "X-API-Key: secret123"
```

## 5. Предсказание по конкретной модели
Подставьте идентификатор модели вместо <MODEL_ID>.
```
curl -X POST http://localhost:8000/models/<MODEL_ID>/predict \
  -H "Content-Type: application/json" \
  -H "X-API-Key: secret123" \
  -d '{"data": [[5.1, 3.5, 1.4, 0.2]]}'
```

## 6. Удаление обученной модели

```
curl -X DELETE http://localhost:8000/models/<MODEL_ID> \
  -H "X-API-Key: secret123"
```