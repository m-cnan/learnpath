import json
import psycopg2
from sentence_transformers import SentenceTransformer


# ==============================
# CONFIG
# ==============================

DB_NAME = "learnpath_1"
DB_USER = "cnan"
TOPIC_SLUG = "python_ml"

model = SentenceTransformer("all-MiniLM-L6-v2")


# ==============================
# DATABASE
# ==============================

def get_connection():
    return psycopg2.connect(
        dbname=DB_NAME,
        user=DB_USER
    )


# ==============================
# LOAD DAG
# ==============================

def load_dag():
    with get_connection() as conn:
        with conn.cursor() as cur:
            cur.execute("""
                SELECT dag_json
                FROM pedagogy_dags
                WHERE topic_slug = %s
            """, (TOPIC_SLUG,))
            result = cur.fetchone()

    if not result:
        raise Exception("DAG not found")

    return result[0]


# ==============================
# BUILD GRAPH STRUCTURES
# ==============================

def build_graph_structures(dag):
    nodes = {node["id"]: node["concept"] for node in dag["nodes"]}

    adj = {node_id: [] for node_id in nodes}
    reverse_adj = {node_id: [] for node_id in nodes}
    indegree = {node_id: 0 for node_id in nodes}

    for u, v in dag["edges"]:
        adj[u].append(v)
        reverse_adj[v].append(u)
        indegree[v] += 1

    return nodes, adj, reverse_adj, indegree


# ==============================
# GET REQUIRED PREREQUISITES
# ==============================

def extract_required_subgraph(target_id, reverse_adj):
    required = set()
    stack = [target_id]

    while stack:
        current = stack.pop()
        if current not in required:
            required.add(current)
            for parent in reverse_adj[current]:
                stack.append(parent)

    return required


# ==============================
# TOPOLOGICAL SORT (Kahn)
# ==============================

def topological_sort(sub_nodes, adj, indegree):
    local_indegree = {}

    for node in sub_nodes:
        # Count only incoming edges from within subgraph
        count = 0
        for u in adj:
            if u in sub_nodes and node in adj[u]:
                count += 1
        local_indegree[node] = count

    queue = [node for node in sub_nodes if local_indegree[node] == 0]
    result = []

    while queue:
        current = queue.pop(0)
        result.append(current)

        for neighbor in adj[current]:
            if neighbor in local_indegree:
                local_indegree[neighbor] -= 1
                if local_indegree[neighbor] == 0:
                    queue.append(neighbor)

    return result

# ==============================
# SEMANTIC MATCH
# ==============================

def find_best_resource(cur, concept_text):
    embedding = model.encode(concept_text).tolist()

    cur.execute("""
        SELECT title, url
        FROM resources
        ORDER BY embedding <=> %s
        LIMIT 1
    """, (embedding,))

    result = cur.fetchone()

    if result:
        return result[0], result[1]
    else:
        return "No resource found", None


# ==============================
# GENERATE PATH
# ==============================

def generate_path():
    dag = load_dag()
    nodes, adj, reverse_adj, indegree = build_graph_structures(dag)

    print("\nAvailable Concepts:\n")
    for node_id, concept in nodes.items():
        print(f"{node_id}: {concept}")

    start_id = int(input("\nEnter ID of what you already know: "))
    target_id = int(input("Enter ID of what you want to reach: "))

    if target_id not in nodes:
        print("Invalid target.")
        return

    # 1️⃣ Get all required prerequisites for target
    required_nodes = extract_required_subgraph(target_id, reverse_adj)

    # 2️⃣ Remove known concepts
    filtered_nodes = {node for node in required_nodes if node > start_id}

    # 3️⃣ Topologically sort
    ordered_nodes = topological_sort(filtered_nodes, adj, indegree)

    if not ordered_nodes:
        print("\nNothing to learn. You may already know everything required.")
        return

    print("\nGenerated Learning Path:\n")

    with get_connection() as conn:
        with conn.cursor() as cur:
            for node_id in ordered_nodes:
                concept = nodes[node_id]
                title, url = find_best_resource(cur, concept)

                print(f"Concept: {concept}")
                print(f"Resource: {title}")
                print(f"Link: {url}")
                print("-" * 50)


# ==============================
# MAIN
# ==============================

if __name__ == "__main__":
    generate_path()
