"""
cleanup_test_data.py
====================
Safe, transactional cleanup utility for removing automated test fixtures and demo records.
Preserves all genuine parent, child, and screening records.

IMPORTANT:
Does NOT delete records unless explicitly invoked with the --execute flag.
Always performs an automated database backup prior to any modification.

Usage:
    Dry-run preview (safe):
        python scripts/cleanup_test_data.py

    Execute cleanup with automated backup:
        python scripts/cleanup_test_data.py --execute
"""

import os
import sys
import shutil
import sqlite3
import argparse
from datetime import datetime

# Set project root on sys.path
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from database.database import DB_PATH, get_connection


def create_backup():
    """Create a timestamped backup of the database before modification."""
    backup_dir = os.path.join(PROJECT_ROOT, "database", "backups")
    os.makedirs(backup_dir, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    backup_path = os.path.join(backup_dir, f"child_development_backup_{timestamp}.db")
    shutil.copy2(DB_PATH, backup_path)
    return backup_path


def main():
    parser = argparse.ArgumentParser(description="Clean test fixture records from child_development.db.")
    parser.add_argument("--execute", action="store_true", help="Explicitly approve and execute cleanup.")
    args = parser.parse_args()

    conn = get_connection()
    conn.row_factory = sqlite3.Row

    # Find genuine records
    genuine_users = conn.execute("SELECT id, name, email FROM users WHERE account_type = 'genuine'").fetchall()
    genuine_children = conn.execute("""
        SELECT c.id, c.name, u.name as parent_name FROM children c
        JOIN users u ON c.user_id = u.id WHERE u.account_type = 'genuine'
    """).fetchall()

    # Find test records
    test_users = conn.execute("SELECT id, name, email FROM users WHERE account_type = 'test'").fetchall()
    test_children = conn.execute("""
        SELECT c.id, c.name, u.name as parent_name FROM children c
        JOIN users u ON c.user_id = u.id WHERE u.account_type = 'test'
    """).fetchall()
    test_screenings = conn.execute("""
        SELECT s.id, s.prediction FROM screenings s
        JOIN users u ON s.user_id = u.id WHERE u.account_type = 'test'
    """).fetchall()
    test_admins = conn.execute("SELECT admin_id, username FROM admins WHERE account_type = 'test'").fetchall()

    print("==================================================================")
    print("  DATABASE DATA PURITY & CLEANUP AUDIT")
    print("==================================================================")
    print(f"Target Database: {DB_PATH}")
    print("\n[GENUINE RECORDS — ALWAYS PROTECTED & PRESERVED]:")
    for u in genuine_users:
        print(f"  • Parent #{u['id']}: {u['name']} ({u['email']})")
    for c in genuine_children:
        print(f"  • Child #{c['id']}: {c['name']} (Guardian: {c['parent_name']})")

    print("\n[TEST / DEMO FIXTURES IDENTIFIED]:")
    print(f"  • Test Parents:     {len(test_users)} records")
    for u in test_users:
        print(f"     - #{u['id']}: {u['name']} ({u['email']})")
    print(f"  • Test Children:    {len(test_children)} records")
    print(f"  • Test Screenings:  {len(test_screenings)} records")
    print(f"  • Test Admins:      {len(test_admins)} records")
    for a in test_admins:
        print(f"     - #{a['admin_id']}: {a['username']}")

    if not args.execute:
        print("\n" + "=" * 66)
        print("ℹ️  DRY-RUN MODE ACTIVE: NO RECORDS WERE DELETED.")
        print("To execute this cleanup with an automated backup, run:")
        print("    python scripts/cleanup_test_data.py --execute")
        print("=" * 66)
        conn.close()
        return

    # User explicitly requested execution with approval
    print("\n⚠️  EXECUTING CLEANUP UNDER TRANSACTION...")
    backup_path = create_backup()
    print(f"✅ Automated pre-cleanup backup created at:\n   {backup_path}")

    try:
        cur = conn.cursor()
        cur.execute("BEGIN TRANSACTION")

        # 1. Delete test screenings
        cur.execute("""
            DELETE FROM screenings WHERE user_id IN (
                SELECT id FROM users WHERE account_type = 'test'
            )
        """)

        # 2. Delete test children
        cur.execute("""
            DELETE FROM children WHERE user_id IN (
                SELECT id FROM users WHERE account_type = 'test'
            )
        """)

        # 3. Delete test users
        cur.execute("DELETE FROM users WHERE account_type = 'test'")

        # 4. Delete test admins
        cur.execute("DELETE FROM admins WHERE account_type = 'test'")

        conn.commit()
        print("✅ Cleanup completed successfully! All test fixtures purged.")
        print("✅ Genuine parent and child records remain intact and protected.")
    except Exception as e:
        conn.rollback()
        print(f"❌ Error during cleanup transaction: {e}")
        print("🔄 Changes rolled back safely.")
    finally:
        conn.close()


if __name__ == "__main__":
    main()
