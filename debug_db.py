import sqlite3
from pathlib import Path

# Use absolute path for robustness on Windows
db_path = Path("e:/Istafam Abbas/internship/sentiment_forum/data/sentiment.db")

print(f"Checking DB at: {db_path.absolute()}")

if not db_path.exists():
    print(f"ERROR: {db_path} does not exist!")
    exit(1)

try:
    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    
    posts_count = conn.execute("SELECT COUNT(*) FROM posts").fetchone()[0]
    results_count = conn.execute("SELECT COUNT(*) FROM sentiment_results").fetchone()[0]

    print(f"Posts in DB: {posts_count}")
    print(f"Results in DB: {results_count}")

    if results_count > 0:
        row = conn.execute("SELECT * FROM sentiment_results LIMIT 1").fetchone()
        print(f"Sample Result Post ID: {row['post_id']}")
        print(f"Sample Label: {row['label']}")

    conn.close()
except Exception as e:
    print(f"SQLite Error: {e}")
