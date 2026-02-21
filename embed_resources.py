import psycopg2
from sentence_transformers import SentenceTransformer

# 1. Load embedding model
model = SentenceTransformer("all-MiniLM-L6-v2")

# 2. Connect to Postgres
conn = psycopg2.connect(
    dbname="learnpath_1",
    user="cnan",
    password="",   # empty if using peer auth
    host="localhost",
    port=5432
)
cur = conn.cursor()

# 3. Fetch resources without embeddings
cur.execute("""
    SELECT id, content_summary
    FROM resources
    WHERE embedding IS NULL
""")

rows = cur.fetchall()
print(f"Embedding {len(rows)} resources...")

# 4. Generate + store embeddings
for resource_id, summary in rows:
    embedding = model.encode(summary).tolist()

    cur.execute(
        "UPDATE resources SET embedding = %s WHERE id = %s",
        (embedding, resource_id)
    )

conn.commit()
cur.close()
conn.close()

print("Done.")

