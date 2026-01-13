Для запуска:

mkdir -p {dags,logs,data,models}
docker compose up postgres redis -d
sleep 30
docker compose up airflow-webserver airflow-scheduler -d
docker compose exec airflow-webserver airflow db init