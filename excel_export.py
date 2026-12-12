"""
Excel (.xlsx) export generator: creates one worksheet per user (named after the user, e.g., Kamal, Karim)
containing their full profile details and all recorded meal photos with clickable Cloudinary links.
"""
import io
import re
from collections import defaultdict
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Set

from openpyxl import Workbook
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter

import photo_store

BDT_TZ = timezone(timedelta(hours=6))

MEAL_DISPLAY = {
    "breakfast": "Breakfast",
    "lunch": "Lunch",
    "snack": "Afternoon Snack",
    "dinner": "Dinner",
}

_INVALID_SHEET_CHARS = re.compile(r"[:\\/?*\[\]]")


def _safe_sheet_name(raw_name: str, used: Set[str]) -> str:
    cleaned = _INVALID_SHEET_CHARS.sub(" ", (raw_name or "User").strip())
    cleaned = re.sub(r"\s+", " ", cleaned).strip("'") or "User"
    base = cleaned[:31]
    candidate = base
    suffix = 2
    while candidate.lower() in used:
        tag = f" ({suffix})"
        candidate = f"{base[: 31 - len(tag)]}{tag}"
        suffix += 1
    used.add(candidate.lower())
    return candidate


def _format_bdt(dt: Any) -> str:
    if not dt:
        return ""
    if isinstance(dt, str):
        try:
            dt = datetime.fromisoformat(dt.replace("Z", "+00:00"))
        except Exception:
            return dt
    if isinstance(dt, datetime):
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.astimezone(BDT_TZ).strftime("%Y-%m-%d %I:%M %p")
    return str(dt)


def _auto_fit_columns(ws, min_width: int = 12, max_width: int = 58) -> None:
    for col_idx in range(1, ws.max_column + 1):
        letter = get_column_letter(col_idx)
        longest = min_width
        for row_idx in range(1, ws.max_row + 1):
            val = ws.cell(row=row_idx, column=col_idx).value
            if val is None:
                continue
            text = str(val)
            longest = max(longest, min(len(text) + 3, max_width))
        ws.column_dimensions[letter].width = longest


def _write_user_sheet(
    ws,
    user: Dict[str, Any],
    photos: List[Dict[str, Any]],
) -> None:
    title_fill = PatternFill(start_color="1E3A8A", end_color="1E3A8A", fill_type="solid")
    section_fill = PatternFill(start_color="EFF6FF", end_color="EFF6FF", fill_type="solid")
    header_fill = PatternFill(start_color="2563EB", end_color="2563EB", fill_type="solid")
    zebra_fill = PatternFill(start_color="F8FAFC", end_color="F8FAFC", fill_type="solid")

    title_font = Font(name="Calibri", size=14, bold=True, color="FFFFFF")
    section_font = Font(name="Calibri", size=11, bold=True, color="1E3A8A")
    label_font = Font(name="Calibri", size=10, bold=True, color="334155")
    value_font = Font(name="Calibri", size=10, color="0F172A")
    header_font = Font(name="Calibri", size=10, bold=True, color="FFFFFF")
    link_font = Font(name="Calibri", size=10, color="2563EB", underline="single")

    thin_side = Side(border_style="thin", color="CBD5E1")
    cell_border = Border(left=thin_side, right=thin_side, top=thin_side, bottom=thin_side)

    display_name = user.get("name") or "User"
    username = user.get("username") or ""
    banner_text = f"NutriSense Food Diary — {display_name}" + (f" (@{username})" if username else "")

    ws.merge_cells("A1:G1")
    ws["A1"] = banner_text
    ws["A1"].fill = title_fill
    ws["A1"].font = title_font
    ws["A1"].alignment = Alignment(horizontal="left", vertical="center", indent=1)
    ws.row_dimensions[1].height = 28

    # Section 1: User Profile Details
    ws.merge_cells("A3:G3")
    ws["A3"] = "User Profile Details"
    ws["A3"].fill = section_fill
    ws["A3"].font = section_font
    ws["A3"].alignment = Alignment(horizontal="left", vertical="center", indent=1)
    ws.row_dimensions[3].height = 22

    profile_rows = [
        ("Full Name", display_name, "Username", username or "—", "Total Meal Photos", len(photos)),
        (
            "Age",
            f"{user['age']} yrs" if user.get("age") is not None else "—",
            "Gender",
            user.get("gender") or "—",
            "Activity Level",
            str(user.get("activity_level") or "—").replace("_", " ").title(),
        ),
        (
            "Height",
            f"{user['height_cm']} cm" if user.get("height_cm") is not None else "—",
            "Weight",
            f"{user['weight_kg']} kg" if user.get("weight_kg") is not None else "—",
            "Goal",
            str(user.get("goal") or "—").replace("_", " ").title(),
        ),
        (
            "BMI",
            f"{user['bmi']} ({user.get('bmi_status', '')})" if user.get("bmi") is not None else "—",
            "Daily Target (TDEE)",
            f"{round(float(user['target_calories']))} kcal" if user.get("target_calories") is not None else "—",
            "Macro Targets",
            (
                f"P: {round(float(user['target_protein_g']))}g | "
                f"C: {round(float(user['target_carb_g']))}g | "
                f"F: {round(float(user['target_fat_g']))}g"
                if user.get("target_protein_g") is not None
                else "—"
            ),
        ),
        (
            "BMR",
            f"{round(float(user['bmr']))} kcal" if user.get("bmr") is not None else "—",
            "Registered (BDT)",
            _format_bdt(user.get("created_at")) or "—",
            "Profile Updated (BDT)",
            _format_bdt(user.get("updated_at")) or "—",
        ),
    ]

    row_cursor = 4
    for l1, v1, l2, v2, l3, v3 in profile_rows:
        entries = [(1, l1, True), (2, v1, False), (3, l2, True), (4, v2, False), (5, l3, True), (6, v3, False)]
        ws.merge_cells(start_row=row_cursor, start_column=6, end_row=row_cursor, end_column=7)
        for col, val, is_label in entries:
            c = ws.cell(row=row_cursor, column=col, value=val)
            c.font = label_font if is_label else value_font
            c.border = cell_border
            c.alignment = Alignment(horizontal="left", vertical="center")
            if is_label:
                c.fill = zebra_fill
        ws.cell(row=row_cursor, column=7).border = cell_border
        ws.row_dimensions[row_cursor].height = 20
        row_cursor += 1

    # Section 2: Meal Records
    row_cursor += 1
    ws.merge_cells(start_row=row_cursor, start_column=1, end_row=row_cursor, end_column=7)
    sec2 = ws.cell(row=row_cursor, column=1, value="Recorded Meal Photos")
    sec2.fill = section_fill
    sec2.font = section_font
    sec2.alignment = Alignment(horizontal="left", vertical="center", indent=1)
    ws.row_dimensions[row_cursor].height = 22
    row_cursor += 1

    headers = ["#", "User Name", "Date", "Meal", "Image Link", "Uploaded (BDT)", "Last Updated (BDT)"]
    for col_idx, text in enumerate(headers, start=1):
        c = ws.cell(row=row_cursor, column=col_idx, value=text)
        c.fill = header_fill
        c.font = header_font
        c.border = cell_border
        c.alignment = Alignment(horizontal="center" if col_idx in (1, 3, 4) else "left", vertical="center")
    ws.row_dimensions[row_cursor].height = 22
    header_row_idx = row_cursor
    row_cursor += 1

    if not photos:
        ws.merge_cells(start_row=row_cursor, start_column=1, end_row=row_cursor, end_column=7)
        empty_cell = ws.cell(row=row_cursor, column=1, value="No meal photos recorded yet for this user.")
        empty_cell.font = Font(name="Calibri", size=10, italic=True, color="64748B")
        empty_cell.alignment = Alignment(horizontal="center", vertical="center")
        ws.row_dimensions[row_cursor].height = 22
    else:
        for idx, photo in enumerate(photos, start=1):
            meal_label = MEAL_DISPLAY.get(str(photo.get("meal", "")).lower(), str(photo.get("meal", "")))
            log_date = photo["log_date"].isoformat() if hasattr(photo.get("log_date"), "isoformat") else str(photo.get("log_date") or "")
            img_url = str(photo.get("image_url") or "")
            row_vals = [
                idx,
                photo.get("user_name") or display_name,
                log_date,
                meal_label,
                img_url,
                _format_bdt(photo.get("created_at")),
                _format_bdt(photo.get("updated_at")),
            ]
            for col_idx, val in enumerate(row_vals, start=1):
                c = ws.cell(row=row_cursor, column=col_idx, value=val)
                c.border = cell_border
                if idx % 2 == 0:
                    c.fill = zebra_fill
                if col_idx == 5 and img_url.startswith(("http://", "https://")):
                    c.hyperlink = img_url
                    c.font = link_font
                else:
                    c.font = value_font
                c.alignment = Alignment(
                    horizontal="center" if col_idx in (1, 3, 4) else "left",
                    vertical="center",
                )
            ws.row_dimensions[row_cursor].height = 20
            row_cursor += 1

    ws.freeze_panes = f"A{header_row_idx + 1}"
    _auto_fit_columns(ws)
    ws.column_dimensions["A"].width = max(ws.column_dimensions["A"].width, 16)
    ws.column_dimensions["E"].width = max(ws.column_dimensions["E"].width, 46)


def generate_users_excel_bytes() -> bytes:
    """Builds an Excel (.xlsx) workbook with one worksheet per user."""
    photo_store.ensure_schema()
    with photo_store._connect() as conn:
        users = conn.execute("SELECT * FROM users ORDER BY created_at ASC, id ASC").fetchall()
        photos = conn.execute(
            "SELECT * FROM meal_photos ORDER BY log_date DESC, created_at ASC, id ASC"
        ).fetchall()

    photos_by_account: Dict[int, List[Dict[str, Any]]] = defaultdict(list)
    legacy_by_name: Dict[str, List[Dict[str, Any]]] = defaultdict(list)

    for p in photos:
        acc_id = p.get("account_id")
        if acc_id is not None:
            photos_by_account[int(acc_id)].append(p)
        else:
            guest_name = (p.get("user_name") or "Guest").strip() or "Guest"
            legacy_by_name[guest_name].append(p)

    wb = Workbook()
    default_ws = wb.active
    wb.remove(default_ws)

    used_names: Set[str] = set()

    for u in users:
        sheet_title = _safe_sheet_name(u.get("name") or u.get("username") or f"User {u['id']}", used_names)
        ws = wb.create_sheet(title=sheet_title)
        _write_user_sheet(ws, u, photos_by_account.get(int(u["id"]), []))

    for guest_name, guest_photos in legacy_by_name.items():
        sheet_title = _safe_sheet_name(guest_name, used_names)
        ws = wb.create_sheet(title=sheet_title)
        _write_user_sheet(ws, {"name": guest_name, "username": ""}, guest_photos)

    if not wb.sheetnames:
        ws = wb.create_sheet(title="No Users Yet")
        ws["A1"] = "No user profiles or meal records exist in the database yet."

    buf = io.BytesIO()
    wb.save(buf)
    buf.seek(0)
    return buf.getvalue()

