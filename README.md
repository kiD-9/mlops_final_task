Для запуска:

docker compose build
docker compose up postgres redis -d
docker compose run --rm airflow-webserver airflow  db init
docker compose run --rm airflow-webserver airflow  users create --username admin --firstname Admin --lastname User --role Admin --email admin@example.com --password admin
docker compose up -d

Проверки flask-ом:

curl -X POST http://localhost:5001/predict -H "Content-Type: application/json" -d "{\"features\": [5.1, 3.5, 1.4, 0.2]}"
curl -X POST http://localhost:5001/traffic -H "Content-Type: application/json" -d "{\"b_ratio\": 0.5}"