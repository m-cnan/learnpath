import json
import psycopg2


with open("python_ml.json") as f:
    dag = json.load(f)
conn = psycopg2.connect(
    dbname="learnpath_1",
    user="cnan",
)

cur = conn.cursor()

cur.execute("""
    INSERT INTO pedagogy_dags (topic_slug, title, dag_json)
    VALUES (%s, %s, %s)
    ON CONFLICT (topic_slug)
    DO UPDATE SET
        title = EXCLUDED.title,
        dag_json = EXCLUDED.dag_json
""", (
    "python_ml",
    "Python for Machine Learning",
    json.dumps(dag)
))

conn.commit()
cur.close()
conn.close()

print("Inserted successfully.")

