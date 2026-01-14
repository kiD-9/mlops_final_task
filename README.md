Для сборки и запуска последовательно выполнить команды:
* docker compose build
* docker compose up -d

Данные добавляются в папку /data:
* train_iris.csv - оригинальные данные
* current_iris.csv - данные для проверки data drift

Все адреса, на которых разворачивается проект:
* Airflow Webserver - http://localhost:8080
* Airflow DAG Executor - разворачивается как scheduler в docker-compose без указания порта
* MLFlow - http://localhost:5000
* Flask API - http://localhost:5001

Для проверки моделей через flask можно использовать свагер: http://localhost:5001/docs/

Примеры данных для Flask (нужно брать массив features):
```
[
    {
        "name": "Типичная Setosa",
        "features": [5.1, 3.5, 1.4, 0.2],
        "expected": "Iris-setosa"
    },
    {
        "name": "Большая Setosa",
        "features": [5.8, 4.0, 1.2, 0.2],
        "expected": "Iris-setosa"
    },
    {
        "name": "Типичная Versicolor",
        "features": [6.0, 3.0, 4.0, 1.5],
        "expected": "Iris-versicolor"
    },
    {
        "name": "Пограничная Versicolor с признаками близкими к Virginica",
        "features": [5.7, 2.8, 4.1, 1.3],
        "expected": "Iris-versicolor"
    },
    {
        "name": "Типичная Virginica",
        "features": [7.0, 3.2, 5.0, 2.0],
        "expected": "Iris-virginica"
    },
    {
        "name": "Очень большая Virginica",
        "features": [7.7, 3.8, 6.7, 2.2],
        "expected": "Iris-virginica"
    }
]
```
