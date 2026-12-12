"""
Food Utilities: Name cleaning, categorization, biometric calculations, and BDT time helpers.
Enhanced with natural food title parsing for all 8,790+ USDA items and 50+ curated daily staples.
100% English language version.
"""

from datetime import datetime, timezone, timedelta
import re
import os
import json
try:
    import pandas as pd
except ImportError:
    pd = None

# Bangladesh Standard Time (UTC+6)
BDT_TIMEZONE = timezone(timedelta(hours=6))

def get_bdt_now():
    """Returns current datetime in Bangladesh Standard Time."""
    return datetime.now(BDT_TIMEZONE)

def get_bdt_time_period():
    """
    Returns time period, greeting in English, and suggested meal occasion based on BDT.
    """
    now = get_bdt_now()
    hour = now.hour
    
    if 5 <= hour < 12:
        period_key = "breakfast"
        greeting = "Good Morning"
        icon = ""
        current_meal = "Breakfast"
        next_meal = "Lunch"
    elif 12 <= hour < 16:
        period_key = "lunch"
        greeting = "Good Afternoon"
        icon = ""
        current_meal = "Lunch"
        next_meal = "Evening Snack"
    elif 16 <= hour < 19:
        period_key = "snack"
        greeting = "Good Evening"
        icon = ""
        current_meal = "Evening Snack"
        next_meal = "Dinner"
    else:
        period_key = "dinner"
        greeting = "Good Night"
        icon = ""
        current_meal = "Dinner"
        next_meal = "Next Day Breakfast"
        
    formatted_time = now.strftime("%I:%M %p")
    formatted_date = now.strftime("%d %B, %Y")
    
    return {
        "period_key": period_key,
        "greeting": greeting,
        "greeting_en": greeting,
        "greeting_bn": greeting,
        "icon": icon,
        "current_meal": current_meal,
        "next_meal": next_meal,
        "time_str": formatted_time,
        "date_str": formatted_date,
        "hour": hour
    }

# Prefixes to reorder or strip from the start of USDA descriptions
GENERIC_PREFIXES = [
    'BEVERAGES', 'BEVERAGE', 'BABYFOOD', 'FAST FOODS', 'FAST FOOD', 'CANDIES', 
    'CANDY', 'SNACKS', 'SNACK', 'SOUP', 'SOUPS', 'ALCOHOLIC BEV', 'ALCOHOLIC BEVERAGES',
    'CEREALS RTE', 'CEREALS', 'INF FORMULA', 'RESTAURANT', 'RESTAURANTS'
]

# Comprehensive USDA abbreviation expansion dictionary
ABBREV_MAP = {
    r'\bW/\b': 'with',
    r'\bWO/\b': 'without',
    r'\bWHL\b': 'Whole',
    r'\bCKD\b': 'Cooked',
    r'\bRAW\b': 'Raw',
    r'\bFRZ\b': 'Frozen',
    r'\bCND\b': 'Canned',
    r'\bDRD\b': 'Dried',
    r'\bPREP\b': 'Prepared',
    r'\bSOL&LIQUIDS\b': 'Liquid',
    r'\bSOL\b': 'Solids',
    r'\bLIQ\b': 'Liquid',
    r'\bCONC\b': 'Concentrate',
    r'\bAVG\b': '',
    r'\bLO\b': 'Low',
    r'\bHI\b': 'High',
    r'\bREG\b': 'Regular',
    r'\bLT\b': 'Light',
    r'\bCAL\b': 'Calorie',
    r'\bFLAV\b': 'Flavored',
    r'\bSTR\b': 'Strained',
    r'\bSWTND\b': 'Sweetened',
    r'\bUNSWTND\b': 'Unsweetened',
    r'\bVIT\b': 'Vitamin',
    r'\bENR\b': 'Enriched',
    r'\bBF\b': 'Beef',
    r'\bCHICK\b': 'Chicken',
    r'\bTURK\b': 'Turkey',
    r'\bVEG\b': 'Vegetable',
    r'\bBEV\b': 'Beverage',
    r'\bSTK\b': 'Steak',
    r'\bBNLES\b': 'Boneless',
    r'\bBNLESS\b': 'Boneless',
    r'\bSKN\b': 'Skin',
    r'\bLN\b': 'Lean',
    r'\bLN&FAT\b': 'Lean & Fat',
    r'\bGRDS\b': 'Grades',
    r'\bBLD\b': 'Boiled',
    r'\bBRLD\b': 'Broiled',
    r'\bCHS\b': 'Cheese',
    r'\bFRSH\b': 'Fresh',
    r'\bHTD\b': 'Heated',
    r'\bRSTD\b': 'Roasted',
    r'\bRST\b': 'Roast',
    r'\bPLN\b': 'Plain',
    r'\bSHLDR\b': 'Shoulder',
    r'\bDOM\b': 'Domestic',
    r'\bCHOIC\b': 'Choice',
    r'\bSHK&SIRL\b': 'Shank & Sirloin',
    r'\bCNTR\b': 'Center',
    r'\bNAT\b': 'Natural',
    r'\bPROC\b': 'Processed',
    r'\bFRENCH FR\b': 'French Fries',
    r'\bH2O\b': 'Water',
    r'\bUNPREP\b': '',
    r'\bDRK\b': 'Drink',
    r'\bPDR\b': 'Powder',
    r'\bBTLD\b': 'Bottled',
    r'\bCRM\b': 'Cream',
    r'\bCOND\b': 'Condensed',
    r'\bRTS\b': 'Ready-to-Serve',
    r'\bRTD\b': 'Ready-to-Drink',
    r'\bINST\b': 'Instant',
    r'\bW/EGG\b': 'with Egg',
    r'\bW/HAM\b': 'with Ham',
    r'\bW/CHS\b': 'with Cheese',
    r'\bW/SAUSAGE\b': 'with Sausage',
    r'\b&BACON\b': '& Bacon',
    r'\bWITHEGG\b': 'with Egg',
    r'\bWITHHAM\b': 'with Ham',
    r'\bWITHCHS\b': 'with Cheese',
    r'\bWITHSALT\b': 'with Salt',
    r'\bWITHOUTSALT\b': 'without Salt',
    r'\bWO/SALT\b': 'without Salt',
    r'\bW/SALT\b': 'with Salt',
    r'\bCKD IN SKN\b': 'Cooked with Skin',
    r'\bCKD WO/ SKN\b': 'Cooked without Skin',
    r'\bCOMMERCIALLY PREP\b': 'Baked',
    r'\bCOMMERCIALLY PREPARED\b': 'Baked',
    r'\bBROILERS OR FRYERS\b': '',
    r'\bMEAT ONLY\b': 'Meat Only',
    r'\bALL GRADES\b': '',
    r'\bALL GRDS\b': '',
    r'\b0"\s*FAT\b': 'Trimmed',
    r'\b1/4"\s*FAT\b': '',
    r'\b1/8"\s*FAT\b': '',
    r'\bYEAR ROUND AVERAGE\b': '',
    r'\bALL COMMERCIAL VARIETIES\b': '',
    r'\bCOMP OF RTL CUTS\b': '',
    r'\bRTE\b': '',
}

def clean_usda_name(desc):
    """
    Transforms bureaucratic USDA all-caps abbreviations into natural, readable English titles.
    e.g. 'BEVERAGES,MONSTER ENERGY DRK,LO CARB' -> 'Monster Energy Drink (Low Carb)'
    e.g. 'SOUP,CHICKEN NOODLE,CND' -> 'Chicken Noodle Soup (Canned)'
    e.g. 'CHICKEN,BROILERS OR FRYERS,BREAST,MEAT ONLY,CKD,ROASTED' -> 'Chicken Breast (Roasted, Meat Only)'
    """
    if not isinstance(desc, str):
        return ""
        
    raw = desc.strip()
    
    # 1. Expand all abbreviations
    for pattern, replacement in ABBREV_MAP.items():
        raw = re.sub(pattern, replacement, raw, flags=re.IGNORECASE)
        
    raw = re.sub(r'\s+', ' ', raw)
    parts = [p.strip() for p in raw.split(',') if p.strip()]
    if not parts:
        return desc
        
    first = parts[0].upper()
    
    # Check if first item is a generic group prefix like BEVERAGES, SOUP, FAST FOODS, CANDIES
    if any(first.startswith(p) for p in GENERIC_PREFIXES) and len(parts) > 1:
        is_soup = "SOUP" in first
        is_bev = "BEVERAGE" in first
        is_candy = "CAND" in first
        is_ff = "FAST FOOD" in first
        
        main_parts = parts[1:]
        clean_parts = []
        for p in main_parts:
            words = [w.capitalize() if not (w.isupper() and len(w) <= 2) else w.upper() for w in p.split()]
            cleaned_p = " ".join(words).strip()
            if cleaned_p and len(cleaned_p) > 1:
                clean_parts.append(cleaned_p)
                
        if not clean_parts:
            return parts[0].capitalize()
            
        head = clean_parts[0]
        tail = clean_parts[1:]
        
        if is_soup and "soup" not in head.lower():
            head = f"{head} Soup"
            
        if tail:
            tail_filtered = [t for t in tail if t.lower() not in head.lower()]
            if tail_filtered:
                return f"{head} ({', '.join(tail_filtered)})"
        return head

    # Regular items: [Category/Food], [Modifier], [Cut/Prep]
    clean_parts = []
    for p in parts:
        words = [w.capitalize() if not (w.isupper() and len(w) <= 2) else w.upper() for w in p.split()]
        cleaned_p = " ".join(words).strip()
        if cleaned_p and len(cleaned_p) > 1:
            clean_parts.append(cleaned_p)
            
    if not clean_parts:
        return desc
        
    if len(clean_parts) == 1:
        return clean_parts[0]
        
    main = clean_parts[0]
    rest = [r for r in clean_parts[1:] if r.lower() not in main.lower()]
    
    if not rest:
        return main
    if len(rest) == 1:
        return f"{main} ({rest[0]})"
    return f"{main} ({', '.join(rest)})"

def categorize_food(desc):
    """Categorizes food items into 10 intuitive English categories."""
    desc_u = desc.upper()
    if any(k in desc_u for k in ['MILK', 'CHEESE', 'YOGURT', 'BUTTER', 'CREAM', 'EGG', 'CUSTARD']):
        return 'Dairy & Eggs'
    elif any(k in desc_u for k in ['CHICKEN', 'TURKEY', 'DUCK', 'POULTRY']):
        return 'Poultry'
    elif any(k in desc_u for k in ['BEEF', 'PORK', 'LAMB', 'MUTTON', 'VEAL', 'MEAT', 'SAUSAGE', 'BACON', 'HAM']):
        return 'Meat'
    elif any(k in desc_u for k in ['FISH', 'SALMON', 'TUNA', 'SHRIMP', 'CRAB', 'LOBSTER', 'SEAFOOD', 'COD', 'TILAPIA', 'CARP']):
        return 'Fish & Seafood'
    elif any(k in desc_u for k in ['BREAD', 'RICE', 'PASTA', 'OAT', 'WHEAT', 'FLOUR', 'CORN', 'CEREAL', 'NOODLE', 'BARLEY', 'ROTI', 'FLATBREAD']):
        return 'Grains & Breads'
    elif any(k in desc_u for k in ['APPLE', 'BANANA', 'ORANGE', 'BERRY', 'MELON', 'GRAPE', 'MANGO', 'FRUIT', 'PEACH', 'PEAR', 'PAPAYA', 'GUAVA', 'WATERMELON']):
        return 'Fruits'
    elif any(k in desc_u for k in ['POTATO', 'SPINACH', 'TOMATO', 'ONION', 'PEPPER', 'VEGETABLE', 'SALAD', 'CABBAGE', 'CAULIFLOWER', 'EGGPLANT', 'OKRA', 'BEAN', 'LENTIL', 'PEA', 'CHICKPEA', 'CARROT']):
        return 'Vegetables & Legumes'
    elif any(k in desc_u for k in ['NUT', 'SEED', 'ALMOND', 'CASHEW', 'PEANUT', 'CHIP', 'COOKIE', 'CAKE', 'CANDY', 'CHOCOLATE', 'SWEET', 'ICE CREAM', 'BISCUIT', 'DATE']):
        return 'Snacks & Sweets'
    elif any(k in desc_u for k in ['COFFEE', 'TEA', 'BEVERAGE', 'DRINK', 'WATER', 'JUICE', 'SODA']):
        return 'Beverages'
    else:
        return 'Other Foods'

# Curated Comprehensive Everyday Staples (50+ Items in 100% English)
EVERYDAY_STAPLES = [
    # 1. Grains & Breads
    {"label": "White Rice (Cooked)", "search": "RICE,WHITE,LONG-GRAIN,REGULAR,COOKED"},
    {"label": "Brown Rice (Cooked)", "search": "RICE,BROWN,LONG-GRAIN,COOKED"},
    {"label": "Whole Wheat Roti / Flatbread", "search": "BREAD,WHOLE-WHEAT,COMMERCIALLY PREP"},
    {"label": "White Bread (Classic)", "search": "BREAD,WHITE,COMMERCIALLY PREPARED"},
    {"label": "Naan / Paratha / Flatbread", "search": "FLATBREAD"},
    {"label": "Oatmeal / Rolled Oats (Cooked)", "search": "CEREALS,OATS,REGULAR & QUICK & INSTANT,UNENRICHED,COOKED"},
    {"label": "Semolina / Farina (Cooked)", "search": "SEMOLINA"},

    # 2. Lentils & Legumes
    {"label": "Cooked Lentils / Dal (Yellow / Red)", "search": "LENTILS,MATURE SEEDS,COOKED,BOILED,WITHOUT SALT"},
    {"label": "Cooked Chickpeas / Garbanzo Beans", "search": "CHICKPEAS"},
    {"label": "Cooked Green Peas", "search": "PEAS,GRN,CKD,BLD,DRND,WO/SALT"},

    # 3. Eggs & Dairy
    {"label": "Hard-Boiled Whole Egg", "search": "EGG,WHL,CKD,HARD-BOILED"},
    {"label": "Fried Egg / Sunny Side Up", "search": "EGG,WHL,CKD,FRIED"},
    {"label": "Poached Egg", "search": "EGG,WHL,CKD,POACHED"},
    {"label": "Whole Fresh Milk (3.7% Fat)", "search": "MILK,PRODUCER,FLUID,3.7% MILKFAT"},
    {"label": "Low-Fat Milk (1% Fat)", "search": "MILK,LOWFAT,FLUID,1% MILKFAT"},
    {"label": "Plain Whole Milk Yogurt / Curd", "search": "YOGURT,PLN,WHL MILK,8 GRAMS PROT PER 8 OZ"},
    {"label": "Cottage Cheese / Paneer", "search": "CHEESE,COTTAGE,LOWFAT,2% MILKFAT"},
    {"label": "Pure Ghee / Butter Oil", "search": "BUTTER OIL,ANHYDROUS"},
    {"label": "Salted Butter", "search": "BUTTER,WITH SALT"},

    # 4. Fish & Seafood
    {"label": "Cooked Carp / Freshwater Fish", "search": "CARP,COOKED,DRY HEAT"},
    {"label": "Cooked Tilapia Fish Fillet", "search": "FISH,TILAPIA,COOKED,DRY HEAT"},
    {"label": "Cooked Wild Salmon Fillet", "search": "FISH,SALMON,ATLANTIC,WILD,CKD,DRY HEAT"},
    {"label": "Canned Light Tuna in Water", "search": "FISH,TUNA,LIGHT,CND IN H2O,DRND SOL"},
    {"label": "Cooked Shrimp / Prawns", "search": "CRUSTACEANS,SHRIMP,MIXED SPECIES,COOKED,MOIST HEAT"},

    # 5. Poultry & Meat
    {"label": "Roasted Chicken Breast (Lean)", "search": "CHICKEN,BROILERS OR FRYERS,BREAST,MEAT ONLY,CKD,ROASTED"},
    {"label": "Cooked Chicken Drumstick", "search": "CHICKEN,BROILERS OR FRYERS,DRUMSTICK,MEAT ONLY,CKD,ROASTED"},
    {"label": "Stewed Chicken Curry / Gravy", "search": "CHICKEN,BROILERS OR FRYERS,MEAT ONLY,CKD,STEWED"},
    {"label": "Braised Lean Beef Roast / Curry", "search": "BEEF,CHUCK,ARM POT ROAST,LN & FAT,0\" FAT,ALL GRDS,CKD,BRSD"},
    {"label": "Lean Ground Beef Patty (Cooked)", "search": "BEEF,GROUND,85% LN MEAT / 15% FAT,PATTY,CKD,PAN-BROILED"},
    {"label": "Cooked Mutton / Lamb", "search": "LAMB,DOM,COMP OF RTL CUTS,LN,1/4\"FAT,CHOIC,CKD"},

    # 6. Vegetables
    {"label": "Boiled Potatoes / Mashed Potato", "search": "POTATOES,BLD,CKD IN SKN,FLESH,WO/SALT"},
    {"label": "Pan-Fried Sliced Potatoes", "search": "POTATOES,PAN-FRIED"},
    {"label": "Cooked Eggplant / Aubergine", "search": "EGGPLANT,CKD,BLD,DRND,WO/SALT"},
    {"label": "Cooked Fresh Spinach", "search": "SPINACH,CKD,BLD,DRND,WO/SALT"},
    {"label": "Boiled Fresh Cauliflower", "search": "CAULIFLOWER,CKD,BLD,DRND,WO/SALT"},
    {"label": "Boiled Green Cabbage", "search": "CABBAGE,CKD,BLD,DRND,WO/SALT"},
    {"label": "Cooked Fresh Okra / Ladyfinger", "search": "OKRA,CKD,BLD,DRND,WO/SALT"},
    {"label": "Fresh Ripe Red Tomatoes", "search": "TOMATOES,RED,RIPE,RAW,YEAR ROUND AVERAGE"},
    {"label": "Fresh Cucumber Salad Slices", "search": "CUCUMBER,WITH PEEL,RAW"},
    {"label": "Cooked Sliced Carrots", "search": "CARROTS,CKD,BLD,DRND,WO/SALT"},
    {"label": "Fresh Raw Red Onions", "search": "ONIONS,RAW"},

    # 7. Fruits
    {"label": "Fresh Ripe Banana", "search": "BANANAS,RAW"},
    {"label": "Fresh Crisp Red Apple", "search": "APPLES,RAW,WITH SKIN"},
    {"label": "Fresh Ripe Sweet Mango", "search": "MANGOS,RAW"},
    {"label": "Fresh Ripe Papaya", "search": "PAPAYAS,RAW"},
    {"label": "Fresh Whole Orange", "search": "ORANGES,RAW,ALL COMMERCIAL VARIETIES"},
    {"label": "Fresh Watermelon Slices", "search": "WATERMELON,RAW"},

    # 8. Snacks & Beverages
    {"label": "Brewed Black Tea / Milk Tea", "search": "TEA,BREWED,PREPARED WITH TAP WATER"},
    {"label": "Brewed Ground Black Coffee", "search": "BEVERAGES,COFFEE,BREWED,BRKFST BLEND"},
    {"label": "Dry Roasted Peanuts", "search": "PEANUTS,ALL TYPES,DRY-ROASTED,WITHOUT SALT"},
    {"label": "Raw Whole Almonds", "search": "NUTS,ALMONDS"},
    {"label": "Dry Roasted Cashew Nuts", "search": "NUTS,CASHEW NUTS,DRY ROASTED,WITHOUT SALT"},
    {"label": "Sweet Dried Dates", "search": "DATES,DEGLET NOOR"},
    {"label": "Marie Tea Biscuits", "search": "COOKIES,MARIE"}
]

def get_everyday_staples(df):
    """
    Returns curated staple food items from the active food DataFrame.
    Gracefully supports both Bangladesh Food Database and USDA ABBREV datasets.
    """
    staples = []
    if 'Clean_Name' in df.columns and len(df) < 500:
        # Bangladesh curated dataset
        for idx, row in df.iterrows():
            staples.append({
                "label": row['Clean_Name'],
                "index": int(idx)
            })
    else:
        # Fallback for USDA ABBREV dataset
        shrt_desc_lower = df['Shrt_Desc'].str.lower()
        for item in EVERYDAY_STAPLES:
            search_term = item["search"].lower()
            matches = df[shrt_desc_lower.str.contains(search_term, na=False, regex=False)]
            if not matches.empty:
                staples.append({
                    "label": item["label"],
                    "index": int(matches.index[0])
                })
    return staples

def calculate_biometrics(age, gender, height_cm, weight_kg, activity_level="moderate", goal="maintain"):
    """
    Computes BMR and TDEE based on Mifflin-St Jeor equation.
    100% English version.
    """
    if str(gender).lower().startswith("m"):
        bmr = (10 * weight_kg) + (6.25 * height_cm) - (5 * age) + 5
    else:
        bmr = (10 * weight_kg) + (6.25 * height_cm) - (5 * age) - 161
        
    activity_factors = {
        "sedentary": 1.2,
        "light": 1.375,
        "moderate": 1.55,
        "moderately_active": 1.55,
        "active": 1.725,
        "very_active": 1.9
    }
    factor = activity_factors.get(str(activity_level).lower(), 1.55)
    tdee = bmr * factor
    
    if str(goal).lower() in ["weight_loss", "lose"]:
        target_calories = tdee - 400
    elif str(goal).lower() in ["weight_gain", "muscle_gain", "gain"]:
        target_calories = tdee + 400
    else:
        target_calories = tdee
        
    target_carbs_g = (target_calories * 0.50) / 4.0
    target_protein_g = (target_calories * 0.22) / 4.0
    target_fat_g = (target_calories * 0.28) / 9.0
    
    height_m = height_cm / 100.0
    bmi = weight_kg / (height_m ** 2) if height_m > 0 else 0
    
    if bmi < 18.5:
        bmi_status = "Underweight"
    elif 18.5 <= bmi < 24.9:
        bmi_status = "Normal weight"
    elif 25.0 <= bmi < 29.9:
        bmi_status = "Overweight"
    else:
        bmi_status = "Obese"
        
    return {
        "bmr": round(bmr, 1),
        "tdee": round(tdee, 1),
        "target_calories": round(target_calories, 1),
        "target_carbs_g": round(target_carbs_g, 1),
        "target_protein_g": round(target_protein_g, 1),
        "target_fat_g": round(target_fat_g, 1),
        "bmi": round(bmi, 1),
        "bmi_status": bmi_status
    }

def get_auto_next_recommendation_meal(meals_log):
    """
    Computes the logical next meal to recommend based on current log history:
      - None logged -> Lunch
      - Breakfast logged -> Lunch
      - Lunch logged -> Evening Snack
      - Evening Snack logged -> Dinner
      - Dinner logged -> Breakfast
    """
    has_b = len(meals_log.get('breakfast', [])) > 0
    has_l = len(meals_log.get('lunch', [])) > 0
    has_s = len(meals_log.get('snack', [])) > 0
    has_d = len(meals_log.get('dinner', [])) > 0
    
    if not has_b and not has_l:
        return "Lunch"
    elif has_b and not has_l:
        return "Lunch"
    elif has_l and not has_s:
        return "Evening Snack"
    elif has_s and not has_d:
        return "Dinner"
    else:
        return "Breakfast"

def get_realtime_meal_guidance(bdt_info, meals_log, remaining_calories=0):
    """
    Evaluates current BDT time window and checks for any missing prior meals.
    Returns tailored prompt message, missing meals list, recommended meal context,
    and whether lower recommendation sections should be locked until missing meals are logged.
    """
    period = bdt_info.get('period_key', 'breakfast')
    has_breakfast = len(meals_log.get('breakfast', [])) > 0
    has_lunch = len(meals_log.get('lunch', [])) > 0
    has_snack = len(meals_log.get('snack', [])) > 0
    has_dinner = len(meals_log.get('dinner', [])) > 0
    
    if period == "breakfast":
        if not has_breakfast:
            return {
                "title": "Breakfast Time",
                "message": "Start your day by logging what you had or are having for Breakfast. Once logged, I will calculate your morning nutrition and recommend an optimal Lunch for you.",
                "missing_meals": [],
                "target_meal_key": "breakfast",
                "rec_target": "Lunch",
                "badge": "Morning Routine",
                "is_blocked": False
            }
        else:
            return {
                "title": "Breakfast Logged",
                "message": "Your morning nutrition is tracked. When you're ready, click below to get personalized recommendations for your upcoming Lunch.",
                "missing_meals": [],
                "target_meal_key": "lunch",
                "rec_target": "Lunch",
                "badge": "On Track",
                "is_blocked": False
            }
            
    elif period == "lunch":
        if not has_breakfast and not has_lunch:
            return {
                "title": "Action Required: It's Lunch Time, But Breakfast is Missing",
                "message": "Your Breakfast is not logged yet. What did you have for Breakfast? Please log your Breakfast first so I can accurately calculate your macro deficit and recommend the ideal Lunch for you.",
                "missing_meals": ["breakfast"],
                "target_meal_key": "breakfast",
                "rec_target": "Lunch",
                "badge": "Breakfast Required",
                "is_blocked": True
            }
        elif has_breakfast and not has_lunch:
            return {
                "title": "Breakfast Recorded: Now Ready for Lunch",
                "message": "Your Breakfast is logged. Tell me what you had for Lunch, or explore Lunch recommendations tailored to your morning intake!",
                "missing_meals": [],
                "target_meal_key": "lunch",
                "rec_target": "Lunch",
                "badge": "Ready for Lunch",
                "is_blocked": False
            }
        else:
            return {
                "title": "Lunch Logged",
                "message": "Breakfast and Lunch are both tracked. You can now get healthy recommendations for your upcoming Evening Snack or Dinner.",
                "missing_meals": [],
                "target_meal_key": "snack",
                "rec_target": "Evening Snack",
                "badge": "On Track",
                "is_blocked": False
            }
            
    elif period == "snack":
        missing = []
        if not has_breakfast:
            missing.append("Breakfast")
        if not has_lunch:
            missing.append("Lunch")
            
        if missing:
            missing_text = " and ".join(missing)
            return {
                "title": f"Action Required: It's Evening, But {missing_text} Is Missing",
                "message": f"It is currently Evening Snack time, but your {missing_text} log is missing! Please click 'Log {missing[0]}' below to record what you ate. Once your daytime meals are logged, the Evening Snack recommendations below will automatically unlock!",
                "missing_meals": [m.lower() for m in missing],
                "target_meal_key": "breakfast" if not has_breakfast else "lunch",
                "rec_target": "Evening Snack",
                "badge": f"{missing_text} Missing",
                "is_blocked": True
            }
        elif has_snack:
            return {
                "title": "Evening Snack Logged",
                "message": "All daytime meals are tracked. Click below to get your personalized Dinner recommendations to complete your daily nutrition goals.",
                "missing_meals": [],
                "target_meal_key": "dinner",
                "rec_target": "Dinner",
                "badge": "Ready for Dinner",
                "is_blocked": False
            }
        else:
            return {
                "title": "Breakfast & Lunch Recorded: Ready for Evening Snack",
                "message": "Your Breakfast and Lunch are logged! What are you having for your Evening Snack? Or click below to get balanced snack recommendations to maintain energy until dinner.",
                "missing_meals": [],
                "target_meal_key": "snack",
                "rec_target": "Evening Snack",
                "badge": "Snack Time",
                "is_blocked": False
            }
            
    else:  # Dinner / Night
        missing = []
        if not has_breakfast:
            missing.append("Breakfast")
        if not has_lunch:
            missing.append("Lunch")
        if not has_snack:
            missing.append("Evening Snack")
            
        if missing:
            missing_text = ", ".join(missing)
            return {
                "title": f"Action Required: Earlier Meals ({missing_text}) Missing",
                "message": f"It is Dinner time, but your earlier meals ({missing_text}) are not logged yet. Please record what you've eaten today so I can accurately assess your remaining calorie budget (~{int(remaining_calories)} kcal) and unlock balanced Dinner recommendations!",
                "missing_meals": [m.lower().replace("evening ", "") for m in missing],
                "target_meal_key": "breakfast" if not has_breakfast else ("lunch" if not has_lunch else "snack"),
                "rec_target": "Dinner",
                "badge": "Prior Meals Missing",
                "is_blocked": True
            }
        elif has_dinner:
            return {
                "title": "Today's Meals Completed",
                "message": "You have tracked all 4 meals today. Review your nutritional summary below or prepare recommendations for tomorrow's Breakfast.",
                "missing_meals": [],
                "target_meal_key": "dinner",
                "rec_target": "Breakfast",
                "badge": "Day Complete",
                "is_blocked": False
            }
        else:
            return {
                "title": "It's Dinner Time",
                "message": f"All daytime meals are tracked! You have ~{int(remaining_calories)} kcal remaining in your budget. Click below to get healthy, balanced Dinner recommendations.",
                "missing_meals": [],
                "target_meal_key": "dinner",
                "rec_target": "Dinner",
                "badge": "Ready for Dinner",
                "is_blocked": False
            }

def get_calorie_caution_data(total_cal, target_cal):
    """
    Evaluates whether current intake exceeds the daily target.
    Loads structured clinical guidance from health_cautions.json.
    Returns None if calories are within budget, otherwise returns
    a comprehensive dictionary of clinical impacts, risks, and actionable remedies.
    """
    surplus = total_cal - target_cal
    if surplus <= 0:
        return None
    
    json_path = os.path.join(os.path.dirname(__file__), "health_cautions.json")
    if not os.path.exists(json_path):
        json_path = "health_cautions.json"
        
    cautions_db = {}
    if os.path.exists(json_path):
        try:
            with open(json_path, "r", encoding="utf-8") as f:
                cautions_db = json.load(f)
        except Exception:
            cautions_db = {}

    thresholds = cautions_db.get("surplus_thresholds", {})
    if surplus <= 250:
        level_data = thresholds.get("mild", {})
    elif surplus <= 550:
        level_data = thresholds.get("moderate", {})
    else:
        level_data = thresholds.get("severe", {})
        
    return {
        "is_over": True,
        "surplus_kcal": int(round(surplus)),
        "severity": level_data.get("severity", "moderate"),
        "title": level_data.get("title", f"Calorie Budget Exceeded (+{int(round(surplus))} kcal)"),
        "badge": level_data.get("badge", f"+{int(round(surplus))} kcal Surplus"),
        "color": level_data.get("color", "#dc2626"),
        "bg_color": level_data.get("bg_color", "#fef2f2"),
        "border_color": level_data.get("border_color", "#fca5a5"),
        "summary": level_data.get("summary", ""),
        "short_term_effects": level_data.get("short_term_effects", []),
        "long_term_risks": level_data.get("long_term_risks", []),
        "actionable_remedies": level_data.get("actionable_remedies", []),
        "recovery_food_guidelines": cautions_db.get("recovery_food_guidelines", [])
    }


def _sf(val, default=0.0):
    """Safe float conversion that turns NaN/None into default."""
    try:
        if val is None or pd.isna(val):
            return float(default)
        f = float(val)
        return f if pd.notna(f) else float(default)
    except Exception:
        return float(default)


def _load_cautions_db():
    json_path = os.path.join(os.path.dirname(__file__), "health_cautions.json")
    if not os.path.exists(json_path):
        json_path = "health_cautions.json"
    if os.path.exists(json_path):
        try:
            with open(json_path, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            pass
    return {}


def analyze_food_cautions_and_recovery(total_cal, target_cal, logged_items, df):
    """
    Generates item-specific clinical cautions for every logged food (all 190 Bangladeshi +
    8,790 Global USDA foods) and dynamically selects recovery/calorie-offsetting foods
    from the master dataset based on the user's exact logged foods and macro excesses.
    """
    cautions_db = _load_cautions_db()
    profile_rules = cautions_db.get("food_profile_cautions", {})

    # Aggregate servings per unique food index so duplicates in diary combine cleanly
    aggregated = {}
    for entry in (logged_items or []):
        idx = int(entry.get("index", -1))
        servings = float(entry.get("servings", 1.0) or 1.0)
        if idx < 0 or df is None or idx >= len(df):
            continue
        if idx not in aggregated:
            aggregated[idx] = {"servings": 0.0, "meals": set()}
        aggregated[idx]["servings"] += servings
        if entry.get("meal"):
            aggregated[idx]["meals"].add(str(entry["meal"]).title())

    item_cautions = []
    consumed_indices = set(aggregated.keys())
    total_logged_fat = 0.0
    total_logged_sat_fat = 0.0
    total_logged_carbs = 0.0
    total_logged_sugar = 0.0
    total_logged_sodium = 0.0
    bd_count = 0
    global_count = 0

    for idx, meta in aggregated.items():
        row = df.iloc[idx]
        s = meta["servings"]
        name = str(row.get("Clean_Name", "Food Item"))
        shrt = str(row.get("Shrt_Desc", ""))
        category = str(row.get("Category", "Other Foods"))
        origin = str(row.get("Origin", "Global / International"))
        if origin == "Bangladeshi Cuisine":
            bd_count += 1
        else:
            global_count += 1

        kcal = _sf(row.get("Energ_Kcal", 0)) * s
        prot = _sf(row.get("Protein_(g)", 0)) * s
        fat = _sf(row.get("Lipid_Tot_(g)", 0)) * s
        sat_fat = _sf(row.get("FA_Sat_(g)", 0)) * s
        carbs = _sf(row.get("Carbohydrt_(g)", 0)) * s
        fiber = _sf(row.get("Fiber_TD_(g)", 0)) * s
        sugar = _sf(row.get("Sugar_Tot_(g)", 0)) * s
        sodium = _sf(row.get("Sodium_(mg)", 0)) * s
        chol = _sf(row.get("Cholestrl_(mg)", 0)) * s

        total_logged_fat += fat
        total_logged_sat_fat += sat_fat
        total_logged_carbs += carbs
        total_logged_sugar += sugar
        total_logged_sodium += sodium

        flags = []
        notes = []
        mitigations = []
        risk_score = 0

        # Nutrient-driven clinical checks (applies uniquely to all 8,980 items)
        if kcal >= 350:
            flags.append(f"Calorie Dense ({int(round(kcal))} kcal)")
            notes.append(f"Contributes {int(round(kcal))} kcal ({round((kcal / max(target_cal, 1)) * 100)}% of daily target).")
            risk_score += 2
        elif kcal >= 200:
            flags.append(f"Moderate Energy ({int(round(kcal))} kcal)")
            risk_score += 1

        if sat_fat >= 5.0 or fat >= 15.0:
            flags.append(f"High Lipid/Sat-Fat ({fat:.1f}g fat / {sat_fat:.1f}g sat)")
            notes.append("Elevated saturated/total lipids can slow gastric emptying and raise postprandial triglycerides & LDL.")
            mitigations.append("Pair with fiber-rich greens or unsweetened green tea to support lipid clearance.")
            risk_score += 2

        if sugar >= 12.0:
            flags.append(f"High Sugar ({sugar:.1f}g)")
            notes.append(f"Contains {sugar:.1f}g simple sugars, causing rapid blood glucose & insulin spikes.")
            mitigations.append("Follow with a 15-20 min walk to boost muscle GLUT4 glucose uptake.")
            risk_score += 2
        elif carbs >= 35.0 and fiber < 2.5:
            flags.append(f"Refined Carbs ({carbs:.1f}g / {fiber:.1f}g fiber)")
            notes.append("Low-fiber carbohydrate load raises glycemic response when eaten without protein/vegetables.")
            mitigations.append("Balance with leafy vegetables or lean protein.")
            risk_score += 1

        if sodium >= 450.0:
            flags.append(f"High Sodium ({int(round(sodium))}mg)")
            notes.append(f"High sodium ({int(round(sodium))}mg) increases transient fluid retention and vascular blood pressure load.")
            mitigations.append("Increase plain water and potassium-rich foods (cucumber, spinach).")
            risk_score += 2

        if chol >= 100.0:
            flags.append(f"Dietary Cholesterol ({int(round(chol))}mg)")
            notes.append(f"Contains {int(round(chol))}mg cholesterol; keep accompanying fats light.")
            risk_score += 1

        # Match keyword clinical profile from health_cautions.json
        haystack = f"{name} {shrt} {category}".lower()
        for rule in profile_rules.values():
            if any(kw in haystack for kw in rule.get("keywords", [])):
                c_txt = rule.get("caution")
                m_txt = rule.get("mitigation")
                if c_txt and c_txt not in notes:
                    notes.append(c_txt)
                if m_txt and m_txt not in mitigations:
                    mitigations.append(m_txt)
                risk_score += 1
                break

        if not flags:
            if fiber >= 2.5 or prot >= 8.0 or kcal <= 90:
                flags.append("Balanced / Nutrient-Dense")
                notes.append(
                    f"Low metabolic strain ({int(round(kcal))} kcal, {prot:.1f}g protein, {fiber:.1f}g fiber). Supports steady satiety."
                )
            else:
                flags.append(f"Standard Intake ({int(round(kcal))} kcal)")
                notes.append(
                    f"Provides {int(round(kcal))} kcal ({carbs:.1f}g carbs, {fat:.1f}g fat, {prot:.1f}g protein). Monitor cumulative portions."
                )

        walk_mins = max(5, int(round(kcal / 4.8)))
        if not mitigations:
            mitigations.append(f"A {walk_mins}-minute brisk walk offsets the full {int(round(kcal))} kcal from this serving.")
        else:
            mitigations.append(f"Burn guide: ~{walk_mins} min brisk walk offsets {int(round(kcal))} kcal.")

        if risk_score >= 4:
            risk_level = "high"
        elif risk_score >= 2:
            risk_level = "moderate"
        else:
            risk_level = "low"

        item_cautions.append({
            "index": idx,
            "name": name,
            "category": category,
            "origin": origin,
            "servings": round(s, 2),
            "meals": sorted(list(meta["meals"])),
            "calories": int(round(kcal)),
            "risk_level": risk_level,
            "flags": flags[:4],
            "caution_note": " ".join(notes[:2]),
            "burn_tip": " ".join(mitigations[:2])
        })

    # Sort highest risk / calories first so most impactful cautions are at the top
    severity_rank = {"high": 3, "moderate": 2, "low": 1}
    item_cautions.sort(key=lambda x: (severity_rank.get(x["risk_level"], 0), x["calories"]), reverse=True)

    # Dynamic Recovery / Burn-Support Food Selection from Master Database (8,980 items)
    surplus = total_cal - target_cal
    is_over = surplus > 0

    # Determine dominant metabolic stressors from actual logged items
    high_fat_mode = total_logged_fat >= 65 or total_logged_sat_fat >= 20
    high_carb_mode = total_logged_sugar >= 35 or total_logged_carbs >= 220
    high_sodium_mode = total_logged_sodium >= 1500
    prefer_bd = bd_count >= global_count

    recovery_foods = []
    if df is not None and len(df) > 0:
        pool = df.copy()
        pool = pool[~pool["index"].isin(consumed_indices)]
        # Focus on genuinely low-calorie, low-fat, low-sugar recovery candidates
        pool = pool[
            (pool["Energ_Kcal"].fillna(999) > 0) &
            (pool["Energ_Kcal"].fillna(999) <= (65 if is_over else 120)) &
            (pool["Lipid_Tot_(g)"].fillna(99) <= 2.5) &
            (pool["Sugar_Tot_(g)"].fillna(0) <= 7.0) &
            (pool["Sodium_(mg)"].fillna(0) <= 180.0)
        ].copy()

        # Exclude condiments, raw peels/herbs/forage, baby food, alcohol, or baking items
        desc_lower = pool["Shrt_Desc"].str.lower()
        name_lower = pool["Clean_Name"].str.lower()
        exclude_kw = [
            "spice", "babyfood", "infant", "alcohol", "vinegar", "yeast", "baking",
            "gelatin", "gum", "seasoning", "sauce", "peel", "nettle", "spearmint",
            "peppermint", "parsley", "cilantro", "coriander", "chive", "dill",
            "thyme", "rosemary", "oregano", "basil", "sage", "mint", "novelt",
            "popsicle", "artificial", "sweetener", "topping", "syrup", "dressing",
            "mustard", "ketchup", "relish", "pickle", "northern plains", "navajo",
            "alaska native", "seaweed", "kelp", "agar", "pectin", "bran", "chaff",
            "chili", "pokeberry", "sweet potato leaves", "pepper, banana", "peppers (hot"
        ]
        exclude_pattern = "|".join(re.escape(k) for k in exclude_kw)
        allowed_cats = {
            "Vegetables & Legumes", "Vegetables & Shak", "Fruits",
            "Fish & Seafood", "Beverages", "Dairy & Eggs", "Eggs & Dairy",
            "Lentils & Dals", "Soups & Salads"
        }
        mask_keep = (
            pool["Category"].isin(allowed_cats) &
            ~(desc_lower.str.contains(exclude_pattern, na=False) | name_lower.str.contains(exclude_pattern, na=False))
        )
        pool = pool[mask_keep]

        if not pool.empty:
            # Score dynamically by what offsets the user's exact logged foods
            water = pool["Water_(g)"].fillna(0)
            fiber = pool["Fiber_TD_(g)"].fillna(0)
            potassium = pool["Potassium_(mg)"].fillna(0)
            protein = pool["Protein_(g)"].fillna(0)
            cals = pool["Energ_Kcal"].fillna(50)
            vit_c = pool["Vit_C_(mg)"].fillna(0)

            score = (water * 0.25) + (fiber * 6.0) + (protein * 1.8) - (cals * 0.35)
            if high_fat_mode:
                score = score + (fiber * 8.0) + (vit_c * 0.4)
            if high_carb_mode:
                score = score + (protein * 3.5) - (pool["Carbohydrt_(g)"].fillna(0) * 1.2)
            if high_sodium_mode:
                score = score + (potassium * 0.08) + (water * 0.4)
            if prefer_bd:
                score = score + pool["Origin"].eq("Bangladeshi Cuisine").astype(float) * 18.0
            else:
                score = score + pool["Origin"].eq("Global / International").astype(float) * 10.0

            pool["_rec_score"] = score
            top_pool = pool.sort_values(by="_rec_score", ascending=False).head(30)

            # Pick diverse categories (max 2 per category) up to 5 items
            seen_cats = {}
            for _, r in top_pool.iterrows():
                cat = str(r.get("Category", "Other Foods"))
                if seen_cats.get(cat, 0) >= 2:
                    continue
                seen_cats[cat] = seen_cats.get(cat, 0) + 1

                r_cal = int(round(_sf(r.get("Energ_Kcal", 0))))
                r_prot = round(_sf(r.get("Protein_(g)", 0)), 1)
                r_fat = round(_sf(r.get("Lipid_Tot_(g)", 0)), 1)
                r_carb = round(_sf(r.get("Carbohydrt_(g)", 0)), 1)
                r_fiber = round(_sf(r.get("Fiber_TD_(g)", 0)), 1)
                r_pot = int(round(_sf(r.get("Potassium_(mg)", 0))))
                r_water = int(round(_sf(r.get("Water_(g)", 0))))

                reasons = []
                if high_sodium_mode and r_pot >= 150:
                    reasons.append(f"{r_pot}mg potassium helps flush excess sodium")
                if high_fat_mode and r_fiber >= 1.5:
                    reasons.append(f"{r_fiber}g fiber aids lipid & cholesterol clearance")
                if high_carb_mode and r_carb <= 5.0:
                    reasons.append("ultra-low glycemic load stabilizes insulin")
                if r_water >= 85:
                    reasons.append(f"{r_water}% hydrating water content promotes satiety")
                if not reasons:
                    reasons.append(f"only {r_cal} kcal with {r_fiber}g fiber to keep daily calories controlled")

                recovery_foods.append({
                    "index": int(r["index"]),
                    "name": str(r["Clean_Name"]),
                    "calories": r_cal,
                    "serving": str(r.get("GmWt_Desc1", "100g standard") or "100g standard"),
                    "macros": f"{r_prot}g Protein | {r_fat}g Fat | {r_carb}g Carbs",
                    "origin": str(r.get("Origin", "")),
                    "category": cat,
                    "benefits": "; ".join(reasons).capitalize() + "."
                })
                if len(recovery_foods) >= 5:
                    break

    if not recovery_foods:
        recovery_foods = cautions_db.get("recovery_food_guidelines", [])

    # Build base surplus caution or within-budget summary
    base = get_calorie_caution_data(total_cal, target_cal)
    surplus_int = max(0, int(round(surplus)))
    walk_mins = max(15, int(round(surplus_int / 4.8))) if is_over else 20
    cycle_mins = max(10, int(round(surplus_int / 7.5))) if is_over else 15

    if base:
        rec_names = [f["name"] for f in recovery_foods[:4]]
        result = {
            "is_over": True,
            "surplus_kcal": base["surplus_kcal"],
            "level": base["severity"],
            "severity": base["severity"],
            "title": base["title"],
            "badge": base["badge"],
            "color": base["color"],
            "bg_color": base["bg_color"],
            "border_color": base["border_color"],
            "risk_summary": base["summary"],
            "summary": base["summary"],
            "physiological_effects": base["short_term_effects"],
            "clinical_risks": base["long_term_risks"],
            "immediate_guidance": base["actionable_remedies"],
            "item_cautions": item_cautions,
            "recovery_food_guidelines": recovery_foods,
            "burn_activity_plan": {
                "surplus_kcal": surplus_int,
                "brisk_walk_minutes": walk_mins,
                "cycling_minutes": cycle_mins
            },
            "next_meal_recommendation": {
                "recommended_foods": rec_names,
                "foods_to_avoid": ["Fried Items", "Heavy Carbohydrates", "Sweets & Desserts", "Full-Fat Dairy"],
                "action_plan": (
                    f"To offset +{surplus_int} kcal surplus, combine a {walk_mins}-min brisk walk "
                    f"with ultra-light, nutrient-dense recovery foods selected from your active database."
                )
            }
        }
    else:
        result = {
            "is_over": False,
            "surplus_kcal": 0,
            "level": "normal",
            "severity": "normal",
            "title": "Caloric Balance On Track — Per-Food Advisory",
            "badge": "Within Daily Budget",
            "color": "#059669",
            "bg_color": "#ecfdf5",
            "border_color": "#6ee7b7",
            "risk_summary": (
                f"Total intake ({int(round(total_cal))} kcal) is within your daily target ({int(round(target_cal))} kcal). "
                "Review individual food cautions and dynamic balancing suggestions below."
            ),
            "summary": "Your overall calorie intake is within budget.",
            "physiological_effects": [],
            "clinical_risks": [],
            "immediate_guidance": [
                "Maintain steady hydration across the day.",
                "Pair higher-carb or higher-fat items with fibrous vegetables."
            ],
            "item_cautions": item_cautions,
            "recovery_food_guidelines": recovery_foods,
            "burn_activity_plan": {
                "surplus_kcal": 0,
                "brisk_walk_minutes": 20,
                "cycling_minutes": 15
            },
            "next_meal_recommendation": {
                "recommended_foods": [f["name"] for f in recovery_foods[:4]],
                "foods_to_avoid": ["Excess Added Sugars", "Deep-Fried Snacks"],
                "action_plan": "Stay balanced with lean proteins and hydrating vegetables."
            }
        }
    return result


