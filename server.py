import os
import re
import math
import json
import time
import hmac
from collections import defaultdict, deque
from fastapi import FastAPI, Query, HTTPException, Response, Request, UploadFile, File, Form
from fastapi.responses import JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from typing import List, Optional, Dict, Any

def _load_local_env():
    env_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".env")
    try:
        from dotenv import load_dotenv
        load_dotenv(env_path, override=True)
        return
    except ImportError:
        pass
    if os.path.exists(env_path):
        try:
            with open(env_path, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line or line.startswith("#") or "=" not in line:
                        continue
                    k, v = line.split("=", 1)
                    os.environ.setdefault(k.strip(), v.strip())
        except Exception:
            pass

_load_local_env()

import food_utils
import photo_store
import user_store
import excel_export

ENABLE_ML_MODELS = os.getenv("ENABLE_ML_MODELS", "false").strip().lower() == "true"
ENABLE_DOCS = os.getenv("ENABLE_DOCS", "false").strip().lower() == "true"
ENABLE_EXPORT = os.getenv("ENABLE_EXPORT", "false").strip().lower() == "true"
API_ACCESS_KEY = os.getenv("API_ACCESS_KEY", "").strip()
RATE_LIMIT_PER_MIN = int(os.getenv("RATE_LIMIT_PER_MIN", "120") or "120")

app = FastAPI(
    title="NutriSense AI Backend API",
    description="Intelligent Sequential Dietary Nutrition & Recommender Engine",
    version="2.0.0",
    docs_url="/docs" if ENABLE_DOCS else None,
    redoc_url="/redoc" if ENABLE_DOCS else None,
    openapi_url="/openapi.json" if ENABLE_DOCS else None,
)

# Sliding-window per-IP rate limiter storage
_RATE_BUCKETS: Dict[str, deque] = defaultdict(deque)

@app.middleware("http")
async def security_and_rate_limit_middleware(request: Request, call_next):
    # Allow CORS preflight & public health checks
    if request.method == "OPTIONS":
        return await call_next(request)

    path = request.url.path
    if path in ("/", "/api/health"):
        response = await call_next(request)
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["X-Frame-Options"] = "DENY"
        return response

    # 1. Per-IP sliding-window rate limit (prevents bulk automated scraping)
    forwarded_for = request.headers.get("x-forwarded-for", "")
    client_ip = forwarded_for.split(",")[0].strip() if forwarded_for else (request.client.host if request.client else "unknown")
    now = time.monotonic()
    bucket = _RATE_BUCKETS[client_ip]
    while bucket and (now - bucket[0]) > 60.0:
        bucket.popleft()
    if len(bucket) >= RATE_LIMIT_PER_MIN:
        return JSONResponse(
            status_code=429,
            content={"detail": "Rate limit exceeded. Please try again shortly."}
        )
    bucket.append(now)

    # 2. Optional API Client Key enforcement when API_ACCESS_KEY is configured
    if API_ACCESS_KEY and path.startswith("/api/"):
        provided_key = request.headers.get("x-client-key", "")
        if not hmac.compare_digest(provided_key, API_ACCESS_KEY):
            return JSONResponse(
                status_code=401,
                content={"detail": "Unauthorized API request."}
            )

    response = await call_next(request)
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["X-Frame-Options"] = "DENY"
    response.headers["Referrer-Policy"] = "strict-origin-when-cross-origin"
    if path.startswith("/api/"):
        response.headers["Cache-Control"] = "no-store"
    return response

# Configure CORS from CORS_ORIGINS env var (comma-separated) or allow all
raw_cors = os.getenv("CORS_ORIGINS", "*").strip()
if raw_cors == "*" or not raw_cors:
    allowed_origins = ["*"]
    allow_creds = False
else:
    allowed_origins = [o.strip().rstrip("/") for o in raw_cors.split(",") if o.strip()]
    allow_creds = True

app.add_middleware(
    CORSMiddleware,
    allow_origins=allowed_origins,
    allow_credentials=allow_creds,
    allow_methods=["GET", "POST", "PUT", "DELETE", "OPTIONS"],
    allow_headers=["Content-Type", "X-Client-Key", "Authorization"],
    expose_headers=["Content-Disposition"],
)

# ==============================================================================
# GLOBAL STATE & MODEL STORAGE
# ==============================================================================
STATE = {
    "df": None,
    "all_embeddings": None,
    "lstm_model": None,
    "transformer_model": None,
    "transformer_loaded": False,
    "staples_list": []
}

def init_system():
    """Optionally initializes legacy Nutrition Dataset and PyTorch models when ENABLE_ML_MODELS=true."""
    if not ENABLE_ML_MODELS:
        print("[NutriSense Backend] Running in lightweight Food Collector mode (ENABLE_ML_MODELS=false).")
        return

    import pandas as pd
    import torch
    from sklearn.impute import SimpleImputer
    from sklearn.preprocessing import MinMaxScaler
    import recommender_models

    torch.set_num_threads(1)
    backend_dir = os.path.dirname(os.path.abspath(__file__))
    
    # 1. Load Bangladeshi Everyday Staples (190 items)
    bd_path = os.path.join(backend_dir, "bangladesh_food_database.csv")
    df_bd = pd.read_csv(bd_path, encoding="utf-8")
    df_bd.columns = [c.replace('Âµg', 'µg').replace('Â', '') for c in df_bd.columns]
    df_bd['Origin'] = 'Bangladeshi Cuisine'
    if 'Clean_Name' not in df_bd.columns:
        df_bd['Clean_Name'] = df_bd['Shrt_Desc']
    if 'Category' not in df_bd.columns:
        df_bd['Category'] = df_bd['Shrt_Desc'].apply(food_utils.categorize_food)
        
    # 2. Load Global / International USDA Database (8,790 items)
    usda_path = os.path.join(backend_dir, "ABBREV.csv")
    df_usda = pd.read_csv(usda_path, encoding="latin1")
    df_usda.columns = [c.replace('Âµg', 'µg').replace('Â', '') for c in df_usda.columns]
    df_usda['Origin'] = 'Global / International'
    df_usda['Clean_Name'] = df_usda['Shrt_Desc'].apply(food_utils.clean_usda_name)
    df_usda['Category'] = df_usda['Shrt_Desc'].apply(food_utils.categorize_food)
    
    # 3. Combine into Master DataFrame (8,980 items total)
    df = pd.concat([df_bd, df_usda], ignore_index=True)
    df['index'] = df.index

    # Ensure every Clean_Name is strictly unique across all 8,980 items
    seen_names = {}
    unique_clean_names = []
    for _, row in df.iterrows():
        base_name = str(row.get('Clean_Name') or row.get('Shrt_Desc') or 'Food Item').strip()
        if base_name in seen_names:
            seen_names[base_name] += 1
            ndb = row.get('NDB_No')
            suffix = f"#{int(ndb)}" if pd.notna(ndb) and float(ndb) > 0 else f"Variant {seen_names[base_name]}"
            candidate = f"{base_name} [{suffix}]"
            if candidate in seen_names:
                candidate = f"{base_name} [{suffix}-{seen_names[base_name]}]"
            seen_names[candidate] = 1
            unique_clean_names.append(candidate)
        else:
            seen_names[base_name] = 1
            unique_clean_names.append(base_name)
    df['Clean_Name'] = unique_clean_names

    STATE["df"] = df

    # 4. Preprocess nutrient tensor for Autoencoder (46 numeric features)
    cols_to_drop = ['index', 'NDB_No', 'Shrt_Desc', 'Clean_Name', 'Category', 'GmWt_1', 'GmWt_Desc1', 'GmWt_2', 'GmWt_Desc2', 'Refuse_Pct', 'Origin']
    nutrient_data = df.drop(columns=cols_to_drop, errors='ignore')

    imputer = SimpleImputer(strategy='median')
    imputed_data = imputer.fit_transform(nutrient_data)

    scaler = MinMaxScaler()
    normalized_data = scaler.fit_transform(imputed_data)
    X_tensor = torch.tensor(normalized_data, dtype=torch.float32)
    num_features = X_tensor.shape[1]

    # 5. Load Nutritional Autoencoder
    autoencoder = recommender_models.NutritionalAutoencoder(input_dim=num_features, latent_dim=16)
    autoenc_path = os.path.join(backend_dir, "nutritional_autoencoder.pth")
    if os.path.exists(autoenc_path):
        autoencoder.load_state_dict(torch.load(autoenc_path, map_location="cpu"))
    autoencoder.eval()

    with torch.no_grad():
        all_embeddings, _ = autoencoder(X_tensor)
    STATE["all_embeddings"] = all_embeddings

    # 6. Load LSTM Dietary Tracker
    lstm_model = recommender_models.UserDietaryTracker(embedding_dim=16, hidden_dim=32)
    lstm_path = os.path.join(backend_dir, "lstm_dietary_tracker.pth")
    if os.path.exists(lstm_path):
        lstm_model.load_state_dict(torch.load(lstm_path, map_location="cpu"))
    lstm_model.eval()
    STATE["lstm_model"] = lstm_model

    # 7. Initialize Dietary Transformer (NutriFormer)
    transformer_model = recommender_models.DietaryTransformer(embedding_dim=16, num_heads=4, num_layers=2)
    tr_path = os.path.join(backend_dir, "dietary_transformer.pth")
    transformer_loaded = False
    if os.path.exists(tr_path):
        try:
            transformer_model.load_state_dict(torch.load(tr_path, map_location="cpu"))
            transformer_loaded = True
        except Exception:
            transformer_loaded = False
    STATE["transformer_model"] = transformer_model
    STATE["transformer_loaded"] = transformer_loaded

    # 8. Everyday staples
    STATE["staples_list"] = food_utils.get_everyday_staples(df)
    print(f"[NutriSense Backend] Initialized Master Dataset with {len(df)} items and Neural Models successfully.")

# Run init at startup
init_system()

# ==============================================================================
# PYDANTIC SCHEMAS
# ==============================================================================
class UserProfileInput(BaseModel):
    name: str = "Kamal"
    age: int = 35
    gender: str = "Male"
    height_cm: float = 175.0
    weight_kg: float = 75.0
    activity_level: str = "moderate"
    goal: str = "maintain"

class RecommendationRequest(BaseModel):
    consumed_indices: List[int] = Field(default_factory=list)
    remaining_calories: float = 1000.0
    target_meal: str = "Lunch"
    model_type: str = "Ensemble"
    top_k: int = 5
    choice_list: Optional[List[str]] = Field(default_factory=list)
    caution_free_only: bool = True

class LoggedCautionItem(BaseModel):
    index: int
    servings: float = 1.0
    meal: Optional[str] = None

class CautionRequest(BaseModel):
    total_calories: float
    target_calories: float
    logged_items: List[LoggedCautionItem] = Field(default_factory=list)

# ==============================================================================
# API ENDPOINTS
# ==============================================================================
@app.get("/")
def root_status():
    return {
        "status": "online",
        "service": "NutriSense AI Health & Nutrition Engine",
        "docs": "/docs"
    }

@app.get("/api/health")
def health_check():
    return {
        "status": "online",
        "service": "NutriSense Food Collector API",
        "ml_models_enabled": ENABLE_ML_MODELS,
        "total_foods": len(STATE["df"]) if STATE["df"] is not None else 0,
        "transformer_loaded": STATE["transformer_loaded"],
        **photo_store.storage_status()
    }

# ==============================================================================
# AUTHENTICATION, USER PROFILES, MEAL PHOTOS & EXCEL EXPORT
# ==============================================================================
_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")


class RegisterInput(BaseModel):
    username: str
    password: str
    name: str
    age: int = 25
    gender: str = "Male"
    height_cm: float = 170.0
    weight_kg: float = 68.0
    activity_level: str = "moderate"
    goal: str = "maintain"


class LoginInput(BaseModel):
    username: str
    password: str


def _extract_bearer_token(request: Request) -> str:
    auth = request.headers.get("authorization", "").strip()
    if auth.lower().startswith("bearer "):
        return auth[7:].strip()
    return ""


def _require_auth_user(request: Request) -> Dict[str, Any]:
    token = _extract_bearer_token(request)
    if not token:
        raise HTTPException(status_code=401, detail="Please log in to continue.")
    user = _storage_call(user_store.get_user_by_token, token)
    if not user:
        raise HTTPException(status_code=401, detail="Session expired or invalid. Please log in again.")
    return user


def _require_admin_user(request: Request) -> Dict[str, Any]:
    user = _require_auth_user(request)
    if not user.get("is_admin"):
        raise HTTPException(status_code=403, detail="Admin access required.")
    return user


def _validate_meal(meal: Optional[str], required: bool = True) -> Optional[str]:
    if meal is None or meal == "":
        if required:
            raise HTTPException(status_code=400, detail="meal is required.")
        return None
    m = meal.strip().lower()
    if m not in photo_store.VALID_MEALS:
        raise HTTPException(status_code=400, detail=f"meal must be one of {photo_store.VALID_MEALS}.")
    return m


def _validate_date(log_date: Optional[str], required: bool = True) -> Optional[str]:
    if not log_date:
        if required:
            raise HTTPException(status_code=400, detail="log_date (YYYY-MM-DD) is required.")
        return None
    if not _DATE_RE.match(log_date):
        raise HTTPException(status_code=400, detail="log_date must be YYYY-MM-DD.")
    return log_date


def _read_image(file: UploadFile) -> bytes:
    ctype = (file.content_type or "").lower()
    if ctype and ctype not in photo_store.ALLOWED_CONTENT_TYPES:
        raise HTTPException(status_code=415, detail="Only image uploads are allowed.")
    data = file.file.read(photo_store.MAX_UPLOAD_BYTES + 1)
    if not data:
        raise HTTPException(status_code=400, detail="Empty file.")
    if len(data) > photo_store.MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="Image is larger than 10 MB.")
    return data


def _storage_call(fn, *args, **kwargs):
    try:
        return fn(*args, **kwargs)
    except user_store.AuthError as exc:
        raise HTTPException(status_code=exc.status_code, detail=str(exc))
    except photo_store.StorageNotConfigured as exc:
        raise HTTPException(status_code=503, detail=str(exc))
    except photo_store.StoragePermissionError as exc:
        raise HTTPException(status_code=403, detail=str(exc))
    except HTTPException:
        raise
    except Exception as exc:
        print(f"[NutriSense Backend] Storage error: {exc}")
        raise HTTPException(status_code=502, detail="Database or storage service error. Please try again.")


@app.post("/api/auth/register")
def auth_register(payload: RegisterInput):
    token, user = _storage_call(
        user_store.register_user,
        username=payload.username,
        password=payload.password,
        name=payload.name,
        age=payload.age,
        gender=payload.gender,
        height_cm=payload.height_cm,
        weight_kg=payload.weight_kg,
        activity_level=payload.activity_level,
        goal=payload.goal,
    )
    return {"token": token, "user": user}


@app.post("/api/auth/login")
def auth_login(payload: LoginInput):
    token, user = _storage_call(user_store.login_user, payload.username, payload.password)
    return {"token": token, "user": user}


@app.post("/api/auth/logout")
def auth_logout(request: Request):
    token = _extract_bearer_token(request)
    if token:
        _storage_call(user_store.logout_token, token)
    return {"logged_out": True}


@app.get("/api/auth/me")
def auth_me(request: Request):
    user = _require_auth_user(request)
    return {"user": user}


@app.put("/api/auth/profile")
def auth_update_profile(payload: UserProfileInput, request: Request):
    current = _require_auth_user(request)
    updated = _storage_call(
        user_store.update_user_profile,
        user_id=current["id"],
        name=payload.name,
        age=payload.age,
        gender=payload.gender,
        height_cm=payload.height_cm,
        weight_kg=payload.weight_kg,
        activity_level=payload.activity_level,
        goal=payload.goal,
    )
    return {"user": updated}


@app.get("/api/users")
def list_registered_users(request: Request):
    _require_admin_user(request)
    return {"users": _storage_call(user_store.list_all_users_with_counts)}


@app.get("/api/meal-photos")
def list_meal_photos(request: Request, log_date: Optional[str] = Query(None)):
    user = _require_auth_user(request)
    d = _validate_date(log_date, required=False)
    return {"photos": _storage_call(photo_store.list_photos, user["id"], d)}


@app.post("/api/meal-photos")
def create_meal_photo(
    request: Request,
    file: UploadFile = File(...),
    meal: str = Form(...),
    log_date: str = Form(...),
):
    user = _require_auth_user(request)
    m = _validate_meal(meal)
    d = _validate_date(log_date)
    data = _read_image(file)
    folder_user = f"{user['username']}_{user['id']}"
    uploaded = _storage_call(photo_store.upload_image, data, folder_user, m)
    try:
        row = _storage_call(
            photo_store.insert_photo,
            user["id"],
            user["name"],
            m,
            d,
            uploaded["image_url"],
            uploaded["public_id"],
        )
    except HTTPException:
        photo_store.delete_image(uploaded["public_id"])
        raise
    return {"photo": row}


@app.put("/api/meal-photos/{photo_id}")
def update_meal_photo(
    photo_id: int,
    request: Request,
    meal: Optional[str] = Form(None),
    log_date: Optional[str] = Form(None),
    file: Optional[UploadFile] = File(None),
):
    user = _require_auth_user(request)
    m = _validate_meal(meal, required=False)
    d = _validate_date(log_date, required=False)
    existing = _storage_call(photo_store.get_photo, photo_id, user["id"])
    if not existing:
        raise HTTPException(status_code=404, detail="Photo not found.")

    new_url, new_public_id = None, None
    if file is not None and (file.filename or file.size):
        data = _read_image(file)
        folder_user = f"{user['username']}_{user['id']}"
        uploaded = _storage_call(photo_store.upload_image, data, folder_user, m or existing["meal"])
        new_url, new_public_id = uploaded["image_url"], uploaded["public_id"]

    row = _storage_call(photo_store.update_photo, photo_id, user["id"], m, d, new_url, new_public_id)
    if new_public_id:
        photo_store.delete_image(existing.get("public_id"))
    return {"photo": row}


@app.delete("/api/meal-photos/{photo_id}")
def delete_meal_photo(photo_id: int, request: Request):
    user = _require_auth_user(request)
    row = _storage_call(photo_store.delete_photo, photo_id, user["id"])
    if not row:
        raise HTTPException(status_code=404, detail="Photo not found.")
    photo_store.delete_image(row.get("public_id"))
    return {"deleted": True, "id": photo_id}


@app.get("/api/export/excel")
def export_all_users_excel(request: Request):
    """Exports all registered users and their meal photo logs as an Excel workbook (admin only)."""
    _require_admin_user(request)
    xlsx_bytes = _storage_call(excel_export.generate_users_excel_bytes)
    date_tag = food_utils.get_bdt_now().strftime("%Y-%m-%d")
    filename = f"NutriSense_Users_Meals_{date_tag}.xlsx"
    return Response(
        content=xlsx_bytes,
        media_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )

@app.get("/api/bdt-info")
def get_bdt_time_and_greetings():
    """Returns real-time Bangladesh Standard Time information, greeting, and meal windows."""
    bdt_period = food_utils.get_bdt_time_period()
    now = food_utils.get_bdt_now()
    return {
        "time_bdt": now.strftime("%I:%M:%S %p"),
        "date_bdt": now.strftime("%A, %d %B, %Y"),
        "hour": now.hour,
        "minute": now.minute,
        "second": now.second,
        "greeting": bdt_period["greeting"],
        "current_meal": bdt_period["current_meal"],
        "next_meal": bdt_period["next_meal"]
    }

@app.post("/api/profile/calculate")
def calculate_profile(profile: UserProfileInput):
    """Calculates BMI, BMR, TDEE, and macro targets based on Mifflin-St Jeor formula."""
    bio = food_utils.calculate_biometrics(
        age=profile.age,
        gender=profile.gender,
        height_cm=profile.height_cm,
        weight_kg=profile.weight_kg,
        activity_level=profile.activity_level,
        goal=profile.goal
    )
    return {
        "name": profile.name,
        "age": profile.age,
        "gender": profile.gender,
        "height_cm": profile.height_cm,
        "weight_kg": profile.weight_kg,
        "activity_level": profile.activity_level,
        "goal": profile.goal,
        "target_carb_g": bio["target_carbs_g"],
        **bio
    }

def _is_missing(val) -> bool:
    return val is None or (isinstance(val, float) and math.isnan(val)) or (val != val)


def _safe_float(val, default=0.0):
    try:
        if _is_missing(val):
            return float(default)
        f = float(val)
        return f if math.isfinite(f) else float(default)
    except Exception:
        return float(default)


def _safe_int(val, default=0):
    try:
        if _is_missing(val):
            return int(default)
        f = float(val)
        return int(f) if math.isfinite(f) else int(default)
    except Exception:
        return int(default)


def _safe_str(val, default=""):
    if _is_missing(val):
        return default
    s = str(val).strip()
    return s if s else default


@app.get("/api/foods")
def list_foods(
    scope: str = Query("bangladesh", description="Food scope: 'bangladesh' (190) or 'global' (8790) or 'all'"),
    category: Optional[str] = Query(None, description="Category filter"),
    search: Optional[str] = Query(None, description="Search keyword"),
    limit: int = Query(9000, ge=1, le=10000)
):
    """Searches and browses foods from the selected database scope."""
    df = STATE["df"]
    if df is None:
        raise HTTPException(status_code=500, detail="Database not initialized.")
        
    filtered = df
    if scope.lower() == "bangladesh":
        filtered = filtered[filtered["Origin"] == "Bangladeshi Cuisine"]
    elif scope.lower() == "global":
        filtered = filtered[filtered["Origin"] == "Global / International"]

    available_categories = sorted([str(c) for c in filtered["Category"].dropna().unique().tolist()])

    if category and category != "All Categories":
        filtered = filtered[filtered["Category"] == category]

    if search and search.strip():
        kw = search.strip().lower()
        filtered = filtered[
            filtered["Clean_Name"].str.lower().str.contains(kw, na=False, regex=False) |
            filtered["Shrt_Desc"].str.lower().str.contains(kw, na=False, regex=False) |
            filtered["Category"].str.lower().str.contains(kw, na=False, regex=False)
        ]

    total_count = len(filtered)
    sliced = filtered.head(limit)

    items = [
        {
            "index": _safe_int(idx_v),
            "NDB_No": _safe_int(ndb_v),
            "Clean_Name": _safe_str(cname_v, "Food Item"),
            "Category": _safe_str(cat_v, "Other Foods"),
            "Origin": _safe_str(orig_v, "Global / International"),
            "Energ_Kcal": _safe_float(kcal_v),
            "Protein_g": _safe_float(prot_v),
            "Carbohydrt_g": _safe_float(carb_v),
            "Lipid_Tot_g": _safe_float(fat_v),
            "Fiber_TD_g": _safe_float(fib_v),
            "GmWt_Desc1": _safe_str(gdesc_v, "100g standard"),
            "GmWt_1": _safe_float(gwt_v, 100.0)
        }
        for idx_v, ndb_v, cname_v, cat_v, orig_v, kcal_v, prot_v, carb_v, fat_v, fib_v, gdesc_v, gwt_v in zip(
            sliced["index"],
            sliced["NDB_No"] if "NDB_No" in sliced.columns else [0] * len(sliced),
            sliced["Clean_Name"],
            sliced["Category"],
            sliced["Origin"],
            sliced["Energ_Kcal"] if "Energ_Kcal" in sliced.columns else [0.0] * len(sliced),
            sliced["Protein_(g)"] if "Protein_(g)" in sliced.columns else [0.0] * len(sliced),
            sliced["Carbohydrt_(g)"] if "Carbohydrt_(g)" in sliced.columns else [0.0] * len(sliced),
            sliced["Lipid_Tot_(g)"] if "Lipid_Tot_(g)" in sliced.columns else [0.0] * len(sliced),
            sliced["Fiber_TD_(g)"] if "Fiber_TD_(g)" in sliced.columns else [0.0] * len(sliced),
            sliced["GmWt_Desc1"] if "GmWt_Desc1" in sliced.columns else ["100g standard"] * len(sliced),
            sliced["GmWt_1"] if "GmWt_1" in sliced.columns else [100.0] * len(sliced),
        )
    ]

    return {
        "total_count": total_count,
        "returned_count": len(items),
        "categories": available_categories,
        "items": items
    }

@app.post("/api/recommendations")
def get_recommendations(req: RecommendationRequest):
    """Generates intelligent sequential recommendations using PyTorch models."""
    df = STATE["df"]
    all_embeddings = STATE["all_embeddings"]
    lstm_model = STATE["lstm_model"]
    transformer_model = STATE["transformer_model"]
    
    if df is None or all_embeddings is None:
        raise HTTPException(status_code=500, detail="Models or dataset not initialized.")

    recs_df, justif, metrics = recommender_models.generate_recommendations(
        consumed_indices=req.consumed_indices,
        df=df,
        all_embeddings=all_embeddings,
        lstm_model=lstm_model,
        transformer_model=transformer_model,
        model_type=req.model_type,
        remaining_calories=req.remaining_calories,
        top_k=req.top_k,
        target_meal=req.target_meal,
        choice_list=req.choice_list,
        caution_free_only=req.caution_free_only
    )

    recs_list = []
    for _, row in recs_df.iterrows():
        recs_list.append({
            "index": _safe_int(row["index"]),
            "Clean_Name": _safe_str(row["Clean_Name"], "Food Item"),
            "Category": _safe_str(row["Category"], "Other Foods"),
            "Origin": _safe_str(row["Origin"], "Global / International"),
            "Energ_Kcal": _safe_float(row.get("Energ_Kcal", 0)),
            "Protein_g": _safe_float(row.get("Protein_(g)", 0)),
            "Carbohydrt_g": _safe_float(row.get("Carbohydrt_(g)", 0)),
            "Lipid_Tot_g": _safe_float(row.get("Lipid_Tot_(g)", 0)),
            "Fiber_TD_g": _safe_float(row.get("Fiber_TD_(g)", 0)),
            "GmWt_Desc1": _safe_str(row.get("GmWt_Desc1", "100g standard"), "100g standard"),
            "similarity_score": _safe_float(row.get("similarity_score", 95.0), 95.0)
        })

    return {
        "recommendations": recs_list,
        "justification": justif,
        "metrics": metrics
    }

@app.post("/api/caution")
def get_health_caution(req: CautionRequest):
    """Returns dynamic item-specific food cautions and database-backed recovery food recommendations."""
    df = STATE["df"]
    logged_dicts = [item.model_dump() for item in req.logged_items]
    caution = food_utils.analyze_food_cautions_and_recovery(
        total_cal=req.total_calories,
        target_cal=req.target_calories,
        logged_items=logged_dicts,
        df=df
    )
    if not caution.get("is_over") and not caution.get("item_cautions"):
        return {"caution": None}
    return {"caution": caution}

@app.get("/api/database/export")
def export_database(scope: str = Query("bangladesh")):
    """Exports CSV database only when explicitly enabled via ENABLE_EXPORT=true."""
    if not ENABLE_EXPORT:
        raise HTTPException(status_code=403, detail="Database bulk export is disabled.")
    df = STATE["df"]
    if df is None:
        raise HTTPException(status_code=500, detail="Database not ready.")
        
    if scope == "bangladesh":
        export_df = df[df["Origin"] == "Bangladeshi Cuisine"]
        filename = "bangladesh_food_database.csv"
    elif scope == "global":
        export_df = df[df["Origin"] == "Global / International"]
        filename = "global_nutrition_database.csv"
    else:
        export_df = df
        filename = "combined_nutrition_database.csv"

    csv_data = export_df.to_csv(index=False)
    return Response(
        content=csv_data,
        media_type="text/csv",
        headers={"Content-Disposition": f"attachment; filename={filename}"}
    )
