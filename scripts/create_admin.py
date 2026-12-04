"""
create_admin.py
===============
One-time setup script to securely create or update an administrator account.
Project: Explainable AI for Child Development Prediction Using Random Forest and SHAP

Usage:
    python scripts/create_admin.py --username <username> --password <password>

Interactive Mode:
    python scripts/create_admin.py

Environment Variables:
    set ADMIN_USERNAME=admin
    set ADMIN_PASSWORD=SecureAdminPassword@123
    python scripts/create_admin.py
"""

import os
import sys
import argparse
import getpass

# Add project root to sys.path
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from database.database import init_db, create_admin, get_admin_by_username, get_connection, hash_password


def main():
    parser = argparse.ArgumentParser(description="Create or update an administrator account.")
    parser.add_argument("--username", "-u", type=str, help="Admin username")
    parser.add_argument("--password", "-p", type=str, help="Admin password")
    args = parser.parse_args()

    # Ensure database tables exist
    init_db()

    username = args.username or os.environ.get("ADMIN_USERNAME")
    password = args.password or os.environ.get("ADMIN_PASSWORD")

    if not username:
        username = input("Enter Admin Username: ").strip()
    if not password:
        password = getpass.getpass("Enter Admin Password: ").strip()

    if not username:
        print("❌ Error: Username cannot be blank.")
        sys.exit(1)
    if not password or len(password) < 6:
        print("❌ Error: Password must be at least 6 characters.")
        sys.exit(1)

    existing = get_admin_by_username(username)
    if existing:
        print(f"⚠️  Administrator '{username}' already exists. Updating password...")
        conn = get_connection()
        conn.execute(
            "UPDATE admins SET password_hash = ? WHERE username = ?",
            (hash_password(password), username)
        )
        conn.commit()
        conn.close()
        print(f"✅ Administrator '{username}' password successfully updated.")
    else:
        try:
            admin = create_admin(username, password)
            print(f"✅ Administrator '{admin['username']}' created successfully (ID: {admin['admin_id']}).")
        except Exception as e:
            print(f"❌ Error creating administrator: {e}")
            sys.exit(1)


if __name__ == "__main__":
    main()
