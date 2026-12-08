import re
import getpass
from passlib.context import CryptContext
from app.db import Session
from app.models import User

pwd = CryptContext(schemes=["bcrypt"], deprecated="auto")
session = Session()

try:
    admin_count = session.query(User).filter(
        User.role == "ADMIN"
    ).count()

    if admin_count > 0:
        print("STOP: An Admin account already exists. No changes made.")
        raise SystemExit(1)

    name = input("Admin full name: ").strip()
    email = input("Admin email: ").strip().lower()

    if not name or not re.fullmatch(r"[^@\s]+@[^@\s]+\.[^@\s]+", email):
        print("ERROR: Enter a valid name and email.")
        raise SystemExit(1)

    if session.query(User).filter(User.email == email).first():
        print("STOP: This email already belongs to an account. No changes made.")
        raise SystemExit(1)

    password = getpass.getpass("Create Admin password (minimum 12 characters): ")
    confirm = getpass.getpass("Confirm Admin password: ")

    if len(password) < 12:
        print("ERROR: Password must contain at least 12 characters.")
        raise SystemExit(1)

    if password != confirm:
        print("ERROR: Passwords do not match.")
        raise SystemExit(1)

    admin = User(
        name=name,
        email=email,
        password=pwd.hash(password),
        role="ADMIN"
    )

    session.add(admin)
    session.commit()
    session.refresh(admin)

    print(f"SUCCESS: Initial Admin account created. User ID: {admin.id}")
    print("Password was hashed before storage.")

except SystemExit:
    session.rollback()
    raise
except Exception as exc:
    session.rollback()
    print(f"ERROR: Admin bootstrap failed: {type(exc).__name__}")
    raise
finally:
    session.close()