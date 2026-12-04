"""Quick DB check script."""
import sqlite3, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DB_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "database", "child_development.db")
conn = sqlite3.connect(DB_PATH)
cur = conn.cursor()
tables = [r[0] for r in cur.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()]
print("Tables:", tables)
recs_cols = [r[1] for r in cur.execute("PRAGMA table_info('recommendations')").fetchall()]
print("Recommendations cols:", recs_cols)
json_import = "json" in open(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "database", "database.py")).read().split("import")[1] if "import json" in open(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "database", "database.py")).read() else "MISSING"
print("json import:", json_import)
conn.close()
