"""
User accounts, password authentication, session tokens, and per-user profiles in Neon Postgres.
"""
import hashlib
import hmac
import os
import re
import secrets
import threading
from typing import Any, Dict, List, Optional, Set, Tuple

import food_utils
import photo_store

_USERNAME_RE = re.compile(r"^[a-z0-9._-]{3,32}$")
_PBKDF2_ITERATIONS = 200_000
_admin_sync_lock = threading.Lock()
_admin_synced = False


class AuthError(RuntimeError):
    def __init__(self, message: str, status_code: int = 400):
        super().__init__(message)
        self.status_code = status_code


def _normalize_username(username: str) -> str:
    clean = (username or "").strip().lower()
    if not _USERNAME_RE.match(clean):
        raise AuthError(
            "Username must be 3-32 characters and use only letters, numbers, '.', '_' or '-'.",
            status_code=400,
        )
    return clean


def _validate_name(name: str) -> str:
    clean = (name or "").strip()
    if len(clean) < 2 or len(clean) > 80:
        raise AuthError("Full name must be between 2 and 80 characters.", status_code=400)
    return clean


def _validate_password(password: str) -> str:
    if not password or len(password) < 4:
        raise AuthError("Password must be at least 4 characters long.", status_code=400)
    if len(password) > 128:
        raise AuthError("Password is too long.", status_code=400)
    return password


def _hash_password(password: str) -> str:
    salt = secrets.token_bytes(16)
    dk = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, _PBKDF2_ITERATIONS)
    return f"pbkdf2_sha256${_PBKDF2_ITERATIONS}${salt.hex()}${dk.hex()}"


def _verify_password(password: str, stored_hash: str) -> bool:
    try:
        algo, iters_s, salt_hex, hash_hex = stored_hash.split("$", 3)
        if algo != "pbkdf2_sha256":
            return False
        dk = hashlib.pbkdf2_hmac(
            "sha256",
            password.encode("utf-8"),
            bytes.fromhex(salt_hex),
            int(iters_s),
        )
        return hmac.compare_digest(dk.hex(), hash_hex)
    except Exception:
        return False


def _admin_usernames() -> Set[str]:
    names: Set[str] = set()
    primary = os.getenv("ADMIN_USERNAME", "").strip().lower()
    if primary:
        names.add(primary)
    raw = os.getenv("ADMIN_USERNAMES", "")
    for u in raw.split(","):
        clean = u.strip().lower()
        if clean:
            names.add(clean)
    return names


def is_admin_username(username: Optional[str]) -> bool:
    if not username:
        return False
    return username.strip().lower() in _admin_usernames()


def sync_admin_account(force: bool = False) -> None:
    """
    Ensures the admin user configured via ADMIN_USERNAME + ADMIN_PASSWORD exists
    and has the exact strong password from environment variables (e.g. Render / .env).
    """
    global _admin_synced
    if _admin_synced and not force:
        return
    with _admin_sync_lock:
        if _admin_synced and not force:
            return
        admin_user = os.getenv("ADMIN_USERNAME", "").strip().lower()
        if not admin_user:
            raw_list = [u.strip().lower() for u in os.getenv("ADMIN_USERNAMES", "").split(",") if u.strip()]
            admin_user = raw_list[0] if raw_list else ""
        admin_pass = os.getenv("ADMIN_PASSWORD", "").strip()
        admin_name = os.getenv("ADMIN_NAME", "").strip() or (admin_user.title() if admin_user else "Admin")

        if not admin_user or not admin_pass:
            _admin_synced = True
            return

        photo_store.ensure_schema()
        with photo_store._connect() as conn:
            row = conn.execute(
                "SELECT id, password_hash FROM users WHERE username = %s", (admin_user,)
            ).fetchone()
            if row:
                if not _verify_password(admin_pass, row["password_hash"]):
                    new_hash = _hash_password(admin_pass)
                    conn.execute(
                        "UPDATE users SET password_hash = %s, updated_at = NOW() WHERE id = %s",
                        (new_hash, row["id"]),
                    )
                    # Revoke old sessions whenever admin password rotates
                    conn.execute("DELETE FROM user_sessions WHERE user_id = %s", (row["id"],))
            else:
                bio = _compute_bio(25, "Male", 170.0, 68.0, "moderate", "maintain")
                new_hash = _hash_password(admin_pass)
                conn.execute(
                    """
                    INSERT INTO users (
                        username, name, password_hash,
                        age, gender, height_cm, weight_kg, activity_level, goal,
                        bmi, bmi_status, bmr, tdee,
                        target_calories, target_protein_g, target_carb_g, target_fat_g
                    )
                    VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                    """,
                    (
                        admin_user,
                        admin_name,
                        new_hash,
                        25,
                        "Male",
                        170.0,
                        68.0,
                        "moderate",
                        "maintain",
                        bio["bmi"],
                        bio["bmi_status"],
                        bio["bmr"],
                        bio["tdee"],
                        bio["target_calories"],
                        bio["target_protein_g"],
                        bio["target_carb_g"],
                        bio["target_fat_g"],
                    ),
                )
        _admin_synced = True


def _serialize_user(row: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "id": row["id"],
        "username": row["username"],
        "name": row["name"],
        "is_admin": is_admin_username(row["username"]),
        "age": int(row["age"]),
        "gender": row["gender"],
        "height_cm": float(row["height_cm"]),
        "weight_kg": float(row["weight_kg"]),
        "activity_level": row["activity_level"],
        "goal": row["goal"],
        "bmi": float(row["bmi"]),
        "bmi_status": row["bmi_status"],
        "bmr": round(float(row["bmr"])),
        "tdee": round(float(row["tdee"])),
        "target_calories": round(float(row["target_calories"])),
        "target_protein_g": round(float(row["target_protein_g"])),
        "target_carb_g": round(float(row["target_carb_g"])),
        "target_fat_g": round(float(row["target_fat_g"])),
        "created_at": row["created_at"].isoformat() if row.get("created_at") else None,
        "updated_at": row["updated_at"].isoformat() if row.get("updated_at") else None,
    }


def _compute_bio(
    age: int,
    gender: str,
    height_cm: float,
    weight_kg: float,
    activity_level: str,
    goal: str,
) -> Dict[str, Any]:
    bio = food_utils.calculate_biometrics(
        age=age,
        gender=gender,
        height_cm=height_cm,
        weight_kg=weight_kg,
        activity_level=activity_level,
        goal=goal,
    )
    return {
        "bmi": bio["bmi"],
        "bmi_status": bio["bmi_status"],
        "bmr": round(bio["bmr"]),
        "tdee": round(bio["tdee"]),
        "target_calories": round(bio["target_calories"]),
        "target_protein_g": round(bio["target_protein_g"]),
        "target_carb_g": round(bio["target_carbs_g"]),
        "target_fat_g": round(bio["target_fat_g"]),
    }


def _create_session(conn, user_id: int) -> str:
    token = secrets.token_urlsafe(32)
    conn.execute("INSERT INTO user_sessions (token, user_id) VALUES (%s, %s)", (token, user_id))
    return token


def register_user(
    username: str,
    password: str,
    name: str,
    age: int = 25,
    gender: str = "Male",
    height_cm: float = 170.0,
    weight_kg: float = 68.0,
    activity_level: str = "moderate",
    goal: str = "maintain",
) -> Tuple[str, Dict[str, Any]]:
    photo_store.ensure_schema()
    sync_admin_account()
    clean_username = _normalize_username(username)
    if is_admin_username(clean_username):
        raise AuthError("This username is reserved for admin.", status_code=403)
    clean_name = _validate_name(name)
    _validate_password(password)
    bio = _compute_bio(age, gender, height_cm, weight_kg, activity_level, goal)
    pw_hash = _hash_password(password)

    with photo_store._connect() as conn:
        existing = conn.execute(
            "SELECT id FROM users WHERE username = %s", (clean_username,)
        ).fetchone()
        if existing:
            raise AuthError("Username is already taken. Please choose another one.", status_code=409)

        row = conn.execute(
            """
            INSERT INTO users (
                username, name, password_hash,
                age, gender, height_cm, weight_kg, activity_level, goal,
                bmi, bmi_status, bmr, tdee,
                target_calories, target_protein_g, target_carb_g, target_fat_g
            )
            VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
            RETURNING *
            """,
            (
                clean_username,
                clean_name,
                pw_hash,
                age,
                gender,
                height_cm,
                weight_kg,
                activity_level,
                goal,
                bio["bmi"],
                bio["bmi_status"],
                bio["bmr"],
                bio["tdee"],
                bio["target_calories"],
                bio["target_protein_g"],
                bio["target_carb_g"],
                bio["target_fat_g"],
            ),
        ).fetchone()
        token = _create_session(conn, row["id"])

    return token, _serialize_user(row)


def login_user(username: str, password: str) -> Tuple[str, Dict[str, Any]]:
    photo_store.ensure_schema()
    sync_admin_account()
    clean_username = (username or "").strip().lower()
    if not clean_username or not password:
        raise AuthError("Username and password are required.", status_code=400)

    with photo_store._connect() as conn:
        row = conn.execute(
            "SELECT * FROM users WHERE username = %s", (clean_username,)
        ).fetchone()
        if not row or not _verify_password(password, row["password_hash"]):
            raise AuthError("Invalid username or password.", status_code=401)
        # Opportunistically clean expired sessions for this user
        conn.execute(
            "DELETE FROM user_sessions WHERE user_id = %s AND expires_at < NOW()",
            (row["id"],),
        )
        token = _create_session(conn, row["id"])

    return token, _serialize_user(row)


def get_user_by_token(token: str) -> Optional[Dict[str, Any]]:
    if not token:
        return None
    photo_store.ensure_schema()
    with photo_store._connect() as conn:
        row = conn.execute(
            """
            SELECT u.*
            FROM user_sessions s
            JOIN users u ON u.id = s.user_id
            WHERE s.token = %s AND s.expires_at > NOW()
            """,
            (token,),
        ).fetchone()
    return _serialize_user(row) if row else None


def logout_token(token: str) -> None:
    if not token:
        return
    photo_store.ensure_schema()
    with photo_store._connect() as conn:
        conn.execute("DELETE FROM user_sessions WHERE token = %s", (token,))


def update_user_profile(
    user_id: int,
    name: str,
    age: int,
    gender: str,
    height_cm: float,
    weight_kg: float,
    activity_level: str,
    goal: str,
) -> Dict[str, Any]:
    photo_store.ensure_schema()
    clean_name = _validate_name(name)
    bio = _compute_bio(age, gender, height_cm, weight_kg, activity_level, goal)

    with photo_store._connect() as conn:
        row = conn.execute(
            """
            UPDATE users
            SET name = %s,
                age = %s,
                gender = %s,
                height_cm = %s,
                weight_kg = %s,
                activity_level = %s,
                goal = %s,
                bmi = %s,
                bmi_status = %s,
                bmr = %s,
                tdee = %s,
                target_calories = %s,
                target_protein_g = %s,
                target_carb_g = %s,
                target_fat_g = %s,
                updated_at = NOW()
            WHERE id = %s
            RETURNING *
            """,
            (
                clean_name,
                age,
                gender,
                height_cm,
                weight_kg,
                activity_level,
                goal,
                bio["bmi"],
                bio["bmi_status"],
                bio["bmr"],
                bio["tdee"],
                bio["target_calories"],
                bio["target_protein_g"],
                bio["target_carb_g"],
                bio["target_fat_g"],
                user_id,
            ),
        ).fetchone()
        if not row:
            raise AuthError("User not found.", status_code=404)
        # Keep stored meal_photos user_name synchronized with the user's latest profile name
        conn.execute(
            "UPDATE meal_photos SET user_name = %s WHERE account_id = %s",
            (clean_name, user_id),
        )

    return _serialize_user(row)


def list_all_users_with_counts() -> List[Dict[str, Any]]:
    photo_store.ensure_schema()
    with photo_store._connect() as conn:
        rows = conn.execute(
            """
            SELECT u.id, u.username, u.name, COUNT(p.id) AS photo_count
            FROM users u
            LEFT JOIN meal_photos p ON p.account_id = u.id
            GROUP BY u.id
            ORDER BY u.created_at ASC, u.id ASC
            """
        ).fetchall()
    return [
        {
            "id": r["id"],
            "username": r["username"],
            "name": r["name"],
            "photo_count": int(r["photo_count"]),
        }
        for r in rows
    ]

