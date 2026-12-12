"""
Meal photo storage: images go to Cloudinary, metadata (image link) goes to Neon Postgres.

Required environment variables (backend/.env):
  DATABASE_URL           Neon connection string, e.g.
                         postgresql://user:pass@ep-xxx.ap-southeast-1.aws.neon.tech/neondb?sslmode=require
  CLOUDINARY_URL         cloudinary://<api_key>:<api_secret>@<cloud_name>
     -- or --
  CLOUDINARY_CLOUD_NAME, CLOUDINARY_API_KEY, CLOUDINARY_API_SECRET
Optional:
  CLOUDINARY_FOLDER      Cloudinary folder for uploads (default: nutrisense/meals)
"""
import os
import threading
from contextlib import contextmanager
from typing import Any, Dict, List, Optional

VALID_MEALS = ("breakfast", "lunch", "snack", "dinner")
MAX_UPLOAD_BYTES = 10 * 1024 * 1024  # 10 MB
ALLOWED_CONTENT_TYPES = {
    "image/jpeg", "image/jpg", "image/png", "image/webp", "image/heic", "image/heif", "image/gif"
}

_schema_lock = threading.Lock()
_schema_ready = False
_cloudinary_ready = False


class StorageNotConfigured(RuntimeError):
    pass


class StoragePermissionError(RuntimeError):
    pass


# ------------------------------------------------------------------------------
# Cloudinary
# ------------------------------------------------------------------------------
def _ensure_cloudinary():
    global _cloudinary_ready
    if _cloudinary_ready:
        return
    try:
        import cloudinary
    except ImportError as exc:
        raise StorageNotConfigured("cloudinary package not installed (pip install cloudinary).") from exc

    cloudinary_url = os.getenv("CLOUDINARY_URL", "").strip().strip('"').strip("'")
    if cloudinary_url:
        os.environ["CLOUDINARY_URL"] = cloudinary_url
        cloudinary.config(secure=True)
    else:
        cloud_name = os.getenv("CLOUDINARY_CLOUD_NAME", "").strip().strip('"').strip("'")
        api_key = os.getenv("CLOUDINARY_API_KEY", "").strip().strip('"').strip("'")
        api_secret = os.getenv("CLOUDINARY_API_SECRET", "").strip().strip('"').strip("'")
        if not (cloud_name and api_key and api_secret):
            raise StorageNotConfigured(
                "Cloudinary is not configured. Set CLOUDINARY_URL or "
                "CLOUDINARY_CLOUD_NAME / CLOUDINARY_API_KEY / CLOUDINARY_API_SECRET in backend/.env."
            )
        cloudinary.config(cloud_name=cloud_name, api_key=api_key, api_secret=api_secret, secure=True)
    _cloudinary_ready = True


def upload_image(data: bytes, user_id: str, meal: str) -> Dict[str, str]:
    _ensure_cloudinary()
    import cloudinary.uploader
    from cloudinary.exceptions import AuthorizationRequired, NotAllowed

    folder = os.getenv("CLOUDINARY_FOLDER", "nutrisense/meals").strip() or "nutrisense/meals"
    upload_preset = os.getenv("CLOUDINARY_UPLOAD_PRESET", "").strip()
    safe_user = "".join(ch for ch in user_id if ch.isalnum() or ch in "-_")[:64] or "anonymous"

    try:
        if upload_preset:
            result = cloudinary.uploader.unsigned_upload(
                data,
                upload_preset=upload_preset,
                folder=f"{folder}/{safe_user}",
                resource_type="image",
                tags=["nutrisense", meal],
            )
        else:
            result = cloudinary.uploader.upload(
                data,
                folder=f"{folder}/{safe_user}",
                resource_type="image",
                tags=["nutrisense", meal],
                # Normalise on Cloudinary: cap size, auto quality, deliver as jpg (HEIC friendly)
                transformation=[{"width": 1600, "height": 1600, "crop": "limit", "quality": "auto"}],
                format="jpg",
            )
    except (NotAllowed, AuthorizationRequired) as exc:
        raise StoragePermissionError(
            "Cloudinary rejected the upload due to missing API key permissions. "
            "Use a full-access API key in Cloudinary Console (Settings -> API Keys) "
            "or configure an unsigned CLOUDINARY_UPLOAD_PRESET in backend/.env."
        ) from exc

    return {"image_url": result["secure_url"], "public_id": result["public_id"]}


def delete_image(public_id: Optional[str]) -> None:
    if not public_id:
        return
    try:
        _ensure_cloudinary()
        import cloudinary.uploader
        cloudinary.uploader.destroy(public_id, resource_type="image", invalidate=True)
    except Exception as exc:  # never block DB changes on a Cloudinary cleanup failure
        print(f"[photo_store] Cloudinary delete failed for {public_id}: {exc}")


# ------------------------------------------------------------------------------
# Neon Postgres
# ------------------------------------------------------------------------------
def _database_url() -> str:
    url = os.getenv("DATABASE_URL", "").strip().strip('"').strip("'")
    if not url:
        raise StorageNotConfigured("DATABASE_URL (Neon connection string) is not set in backend/.env.")
    return url


@contextmanager
def _connect():
    try:
        import psycopg
        from psycopg.rows import dict_row
    except ImportError as exc:
        raise StorageNotConfigured("psycopg package not installed (pip install \"psycopg[binary]\").") from exc

    conn = psycopg.connect(_database_url(), row_factory=dict_row, connect_timeout=15)
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def ensure_schema() -> None:
    global _schema_ready
    if _schema_ready:
        return
    with _schema_lock:
        if _schema_ready:
            return
        with _connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS users (
                    id               BIGSERIAL PRIMARY KEY,
                    username         TEXT             UNIQUE NOT NULL,
                    name             TEXT             NOT NULL,
                    password_hash    TEXT             NOT NULL,
                    age              INTEGER          NOT NULL DEFAULT 25,
                    gender           TEXT             NOT NULL DEFAULT 'Male',
                    height_cm        DOUBLE PRECISION NOT NULL DEFAULT 170.0,
                    weight_kg        DOUBLE PRECISION NOT NULL DEFAULT 68.0,
                    activity_level   TEXT             NOT NULL DEFAULT 'moderate',
                    goal             TEXT             NOT NULL DEFAULT 'maintain',
                    bmi              DOUBLE PRECISION NOT NULL DEFAULT 23.5,
                    bmi_status       TEXT             NOT NULL DEFAULT 'Normal weight',
                    bmr              DOUBLE PRECISION NOT NULL DEFAULT 1600.0,
                    tdee             DOUBLE PRECISION NOT NULL DEFAULT 2480.0,
                    target_calories  DOUBLE PRECISION NOT NULL DEFAULT 2480.0,
                    target_protein_g DOUBLE PRECISION NOT NULL DEFAULT 136.0,
                    target_carb_g    DOUBLE PRECISION NOT NULL DEFAULT 310.0,
                    target_fat_g     DOUBLE PRECISION NOT NULL DEFAULT 77.0,
                    created_at       TIMESTAMPTZ      NOT NULL DEFAULT NOW(),
                    updated_at       TIMESTAMPTZ      NOT NULL DEFAULT NOW()
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS user_sessions (
                    token       TEXT        PRIMARY KEY,
                    user_id     BIGINT      NOT NULL REFERENCES users(id) ON DELETE CASCADE,
                    created_at  TIMESTAMPTZ NOT NULL DEFAULT NOW(),
                    expires_at  TIMESTAMPTZ NOT NULL DEFAULT (NOW() + INTERVAL '30 days')
                )
                """
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_user_sessions_user_id ON user_sessions (user_id)"
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS meal_photos (
                    id          BIGSERIAL PRIMARY KEY,
                    user_id     TEXT        NOT NULL,
                    user_name   TEXT,
                    meal        TEXT        NOT NULL CHECK (meal IN ('breakfast','lunch','snack','dinner')),
                    log_date    DATE        NOT NULL,
                    image_url   TEXT        NOT NULL,
                    public_id   TEXT,
                    created_at  TIMESTAMPTZ NOT NULL DEFAULT NOW(),
                    updated_at  TIMESTAMPTZ NOT NULL DEFAULT NOW()
                )
                """
            )
            conn.execute(
                "ALTER TABLE meal_photos ADD COLUMN IF NOT EXISTS account_id BIGINT REFERENCES users(id) ON DELETE CASCADE"
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_meal_photos_user_date ON meal_photos (user_id, log_date)"
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_meal_photos_account_date ON meal_photos (account_id, log_date)"
            )
        _schema_ready = True


def _serialize(row: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "id": row["id"],
        "account_id": row.get("account_id"),
        "user_id": row["user_id"],
        "user_name": row.get("user_name"),
        "meal": row["meal"],
        "log_date": row["log_date"].isoformat() if row.get("log_date") else None,
        "image_url": row["image_url"],
        "public_id": row.get("public_id"),
        "created_at": row["created_at"].isoformat() if row.get("created_at") else None,
        "updated_at": row["updated_at"].isoformat() if row.get("updated_at") else None,
    }


def list_photos(account_id: int, log_date: Optional[str]) -> List[Dict[str, Any]]:
    ensure_schema()
    with _connect() as conn:
        if log_date:
            rows = conn.execute(
                "SELECT * FROM meal_photos WHERE account_id = %s AND log_date = %s ORDER BY created_at",
                (account_id, log_date),
            ).fetchall()
        else:
            rows = conn.execute(
                "SELECT * FROM meal_photos WHERE account_id = %s ORDER BY log_date DESC, created_at",
                (account_id,),
            ).fetchall()
    return [_serialize(r) for r in rows]


def get_photo(photo_id: int, account_id: int) -> Optional[Dict[str, Any]]:
    ensure_schema()
    with _connect() as conn:
        row = conn.execute(
            "SELECT * FROM meal_photos WHERE id = %s AND account_id = %s", (photo_id, account_id)
        ).fetchone()
    return _serialize(row) if row else None


def insert_photo(
    account_id: int,
    user_name: str,
    meal: str,
    log_date: str,
    image_url: str,
    public_id: str,
) -> Dict[str, Any]:
    ensure_schema()
    with _connect() as conn:
        row = conn.execute(
            """
            INSERT INTO meal_photos (account_id, user_id, user_name, meal, log_date, image_url, public_id)
            VALUES (%s, %s, %s, %s, %s, %s, %s)
            RETURNING *
            """,
            (account_id, str(account_id), user_name, meal, log_date, image_url, public_id),
        ).fetchone()
    return _serialize(row)


def update_photo(
    photo_id: int,
    account_id: int,
    meal: Optional[str],
    log_date: Optional[str],
    image_url: Optional[str],
    public_id: Optional[str],
) -> Optional[Dict[str, Any]]:
    ensure_schema()
    sets, params = [], []
    if meal:
        sets.append("meal = %s"); params.append(meal)
    if log_date:
        sets.append("log_date = %s"); params.append(log_date)
    if image_url:
        sets.append("image_url = %s"); params.append(image_url)
        sets.append("public_id = %s"); params.append(public_id)
    sets.append("updated_at = NOW()")
    params.extend([photo_id, account_id])
    with _connect() as conn:
        row = conn.execute(
            f"UPDATE meal_photos SET {', '.join(sets)} WHERE id = %s AND account_id = %s RETURNING *",
            tuple(params),
        ).fetchone()
    return _serialize(row) if row else None


def delete_photo(photo_id: int, account_id: int) -> Optional[Dict[str, Any]]:
    ensure_schema()
    with _connect() as conn:
        row = conn.execute(
            "DELETE FROM meal_photos WHERE id = %s AND account_id = %s RETURNING *", (photo_id, account_id)
        ).fetchone()
    return _serialize(row) if row else None


def storage_status() -> Dict[str, bool]:
    cloud_ok = bool(os.getenv("CLOUDINARY_URL", "").strip()) or all(
        os.getenv(k, "").strip() for k in ("CLOUDINARY_CLOUD_NAME", "CLOUDINARY_API_KEY", "CLOUDINARY_API_SECRET")
    )
    return {"cloudinary_configured": cloud_ok, "database_configured": bool(os.getenv("DATABASE_URL", "").strip())}

