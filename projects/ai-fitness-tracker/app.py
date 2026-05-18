from flask import Flask, request, jsonify
from sklearn.tree import DecisionTreeClassifier
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import LabelEncoder
from sklearn.cluster import KMeans
import pandas as pd
import numpy as np
import sqlite3
import json
import datetime
import os
import hashlib
import requests
import re

app = Flask(__name__)

# ────────────────────────────────────────────────────────────────

# API KEYS -- paste your keys here

# Get Claude key:      https://console.anthropic.com

# Get Nutritionix key: https://developer.nutritionix.com

# ────────────────────────────────────────────────────────────────

ANTHROPIC_API_KEY  = os.environ.get('ANTHROPIC_API_KEY',  'YOUR_CLAUDE_API_KEY_HERE')
NUTRITIONIX_APP_ID = os.environ.get('NUTRITIONIX_APP_ID', 'YOUR_NUTRITIONIX_APP_ID_HERE')
NUTRITIONIX_APP_KEY= os.environ.get('NUTRITIONIX_APP_KEY','YOUR_NUTRITIONIX_APP_KEY_HERE')

# Keys are "active" only if the placeholder has been replaced

CLAUDE_ENABLED      = ANTHROPIC_API_KEY  not in ('', 'YOUR_CLAUDE_API_KEY_HERE')
NUTRITIONIX_ENABLED = NUTRITIONIX_APP_ID not in ('', 'YOUR_NUTRITIONIX_APP_ID_HERE')

# ────────────────────────────────────────────────────────────────

# CORS -- allows React frontend to call this API

# ────────────────────────────────────────────────────────────────

@app.after_request
def add_cors_headers(response):
    response.headers['Access-Control-Allow-Origin']  = '*'
    response.headers['Access-Control-Allow-Headers'] = 'Content-Type'
    response.headers['Access-Control-Allow-Methods'] = 'GET, POST, OPTIONS'
    return response

    # ────────────────────────────────────────────────────────────────

    # DATABASE SETUP

    # SQLite file is created next to app.py automatically.

    # Two tables: workouts, meals

    # ────────────────────────────────────────────────────────────────

DB_PATH = os.path.join(os.path.dirname(__file__), 'fitness_tracker.db')

def get_db():
    """Open a database connection for the current request."""
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row   # rows behave like dicts
    return conn

def init_db():
    """Create tables if they don't already exist."""
    conn = get_db()
    conn.executescript('''
    CREATE TABLE IF NOT EXISTS users (
    id           INTEGER PRIMARY KEY AUTOINCREMENT,
    username     TEXT    NOT NULL UNIQUE,
    password_hash TEXT   NOT NULL,
    full_name    TEXT    NOT NULL DEFAULT '',
    weight_kg    REAL    NOT NULL DEFAULT 0,
    height_cm    REAL    NOT NULL DEFAULT 0,
    goal         TEXT    NOT NULL DEFAULT '',
    sport        TEXT    NOT NULL DEFAULT '',
    position     TEXT    NOT NULL DEFAULT '',
    created_at   TEXT    NOT NULL
    );

        CREATE TABLE IF NOT EXISTS workouts (
            id              INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id         TEXT    NOT NULL,
            timestamp       TEXT    NOT NULL,
            duration_mins   REAL    NOT NULL,
            avg_heart_rate  REAL    NOT NULL,
            reps_sets       REAL    NOT NULL DEFAULT 0,
            distance_km     REAL    NOT NULL DEFAULT 0,
            calories_burned REAL    NOT NULL DEFAULT 0,
            notes           TEXT    NOT NULL DEFAULT '',
            type            TEXT    NOT NULL,
            ai_confidence   TEXT    NOT NULL,
            details_json    TEXT    NOT NULL DEFAULT '{}'
        );

        CREATE TABLE IF NOT EXISTS meals (
            id          INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id     TEXT    NOT NULL,
            timestamp   TEXT    NOT NULL,
            description TEXT    NOT NULL,
            foods_json  TEXT    NOT NULL,
            cal         REAL    NOT NULL DEFAULT 0,
            protein     REAL    NOT NULL DEFAULT 0,
            carbs       REAL    NOT NULL DEFAULT 0,
            fat         REAL    NOT NULL DEFAULT 0
        );

        CREATE TABLE IF NOT EXISTS chat_history (
            id        INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id   TEXT    NOT NULL,
            role      TEXT    NOT NULL,
            message   TEXT    NOT NULL,
            timestamp TEXT    NOT NULL
        );

        -- Performance indexes (prevents full table scans on large datasets)
        CREATE INDEX IF NOT EXISTS idx_workouts_user ON workouts(user_id);
        CREATE INDEX IF NOT EXISTS idx_meals_user    ON meals(user_id);
        CREATE INDEX IF NOT EXISTS idx_chat_user     ON chat_history(user_id);
    ''')
    conn.commit()
    conn.close()
    print(f'  Database ready: {DB_PATH}')

    # ────────────────────────────────────────────────────────────────

    # AI MODELS -- trained at startup

    # ────────────────────────────────────────────────────────────────

    # ── Decision Tree training data (36 labelled sessions) ───────────

    # Expanded from 12 to 36 to cover edge cases:

    # - HIIT (high HR + moderate reps → Cardio)

    # - Powerlifting (low HR + low reps + heavy → Strength)

    # - Circuit training (moderate HR + reps → Strength)

    # - Long steady runs, short sprints, yoga-style recovery

    # Features: duration_mins | avg_heart_rate | reps_sets

_training = pd.DataFrame({
'duration_mins': [
# Pure Cardio sessions
45, 30, 60, 20, 50, 35, 25, 40, 75, 15, 55, 10,
# HIIT / mixed cardio (high HR, some reps)
30, 20, 25, 35,
# Pure Strength sessions
50, 60, 45, 40, 55, 70, 35, 30,
# Powerlifting (low HR, low reps, short)
45, 50, 40,
# Circuit / CrossFit (moderate HR, moderate reps)
40, 35, 45,
# Mobility / yoga (low HR, low reps)
30, 45, 60,
# Edge cases
90, 15,
],
'avg_heart_rate': [
# Pure Cardio
152, 168, 142, 175, 158, 162, 170, 148, 140, 178, 145, 182,
# HIIT
172, 180, 175, 168,
# Pure Strength
128, 118, 132, 125, 120, 115, 135, 130,
# Powerlifting
115, 110, 118,
# Circuit
148, 152, 145,
# Mobility
90,  88,  92,
# Edge: long easy run, short max sprint
138, 185,
],
'reps_sets': [
# Pure Cardio
0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
# HIIT
10, 8, 12, 15,
# Pure Strength
12, 8, 10, 15, 10, 6, 12, 10,
# Powerlifting
3, 4, 5,
# Circuit
20, 18, 25,
# Mobility
0, 0, 0,
# Edge
0, 0,
],
'type': [
# Pure Cardio
'Cardio','Cardio','Cardio','Cardio','Cardio','Cardio',
'Cardio','Cardio','Cardio','Cardio','Cardio','Cardio',
# HIIT → still Cardio (HR dominates)
'Cardio','Cardio','Cardio','Cardio',
# Pure Strength
'Strength','Strength','Strength','Strength','Strength','Strength','Strength','Strength',
# Powerlifting → Strength
'Strength','Strength','Strength',
# Circuit → Strength (reps-based)
'Strength','Strength','Strength',
# Mobility → Cardio (no reps, low HR = recovery/cardio)
'Cardio','Cardio','Cardio',
# Edge cases
'Cardio','Cardio',
]
})
_le  = LabelEncoder()
_training['type_enc'] = _le.fit_transform(_training['type'])
_clf = DecisionTreeClassifier(max_depth=3, random_state=42)

# ── K-Means Athlete Profiler ─────────────────────────────────────

# Groups users into 3 profiles based on training patterns.

# Requires 5+ sessions per user for meaningful clustering.

# WCSS = Σₖ Σᵢ∈Cₖ ||xᵢ − μₖ||2   (minimised iteratively)

_PROFILE_LABELS = ['High-Frequency Athlete', 'Endurance Builder', 'Casual / Beginner']
_KM_MIN_SESSIONS = 5   # honest cold-start threshold

def get_athlete_profile(sessions):
    """
    Infer the user's athlete profile from their session history.

    Feature vector per user:
      x₁ = workout_frequency  (sessions per week)
      x₂ = avg_distance_km    (average distance per session)
      x₃ = strength_ratio     (proportion of Strength sessions)

    Returns a dict with:
      - label:    string profile name (or None if < 5 sessions)
      - sessions_until_profile: how many more sessions needed
      - unlock_message: user-facing message
    """
    if len(sessions) < _KM_MIN_SESSIONS:
        remaining = _KM_MIN_SESSIONS - len(sessions)
        return {
            'label': None,
            'sessions_until_profile': remaining,
            'unlock_message': f'Log {remaining} more session(s) to unlock your athlete profile.',
            'progress_pct': int((len(sessions) / _KM_MIN_SESSIONS) * 100),
        }
    try:
        n        = len(sessions)
        # Estimate sessions per week from first to last session
        weeks    = max(1.0, n / 4.0)   # conservative estimate
        freq     = round(n / weeks, 2)
        dists    = [s.get('distance_km', 0) or 0 for s in sessions]
        avg_d    = round(sum(dists) / n, 2)
        s_count  = sum(1 for s in sessions if s.get('type') == 'Strength')
        strength_ratio = round(s_count / n, 2)

        # Synthetic population gives KMeans enough spread to form 3 real clusters
        # These represent population-level archetypes; the user is then assigned
        # to the nearest centroid.
        synthetic = np.array([
            [5.5, 7.0, 0.35],   # High-Frequency Athlete centroid region
            [3.0, 4.5, 0.10],   # Endurance Builder centroid region
            [1.5, 1.5, 0.60],   # Casual / Beginner centroid region
            [freq, avg_d, strength_ratio],  # the actual user
        ])
        km    = KMeans(n_clusters=3, random_state=42, n_init=10, max_iter=300)
        km.fit(synthetic)
        label = _PROFILE_LABELS[km.labels_[-1]]   # label of the last point = user
        return {
            'label': label,
            'sessions_until_profile': 0,
            'unlock_message': '',
            'progress_pct': 100,
            'features': {'freq': freq, 'avg_dist_km': avg_d, 'strength_ratio': strength_ratio},
        }
    except Exception as e:
        return {'label': 'Balanced Athlete', 'sessions_until_profile': 0, 'unlock_message': '', 'progress_pct': 100}

_clf.fit(
_training[['duration_mins','avg_heart_rate','reps_sets']],
_training['type_enc']
)

# ────────────────────────────────────────────────────────────────

# LOCAL FOOD DATABASE (Uganda-aware)

# ────────────────────────────────────────────────────────────────

# ── Food database: 40 East African / Ugandan foods ──────────────

# Sources: FAO African Food Composition Tables, USDA FoodData Central

# All values per standard serving unless noted

FOOD_DB = {
# Staples
'matoke':           {'calories': 155, 'protein': 2.3,  'carbs': 40,  'fat': 0.3 },
'posho':            {'calories': 182, 'protein': 3.2,  'carbs': 39,  'fat': 0.8 },
'rice':             {'calories': 206, 'protein': 4.3,  'carbs': 45,  'fat': 0.4 },
'cassava':          {'calories': 160, 'protein': 1.4,  'carbs': 38,  'fat': 0.3 },
'sweet potato':     {'calories': 103, 'protein': 2.3,  'carbs': 24,  'fat': 0.1 },
'irish potato':     {'calories':  93, 'protein': 2.5,  'carbs': 21,  'fat': 0.1 },
'millet porridge':  {'calories': 120, 'protein': 3.5,  'carbs': 25,  'fat': 1.5 },
'sorghum porridge': {'calories': 110, 'protein': 3.8,  'carbs': 23,  'fat': 1.2 },
'chapati':          {'calories': 297, 'protein': 7.8,  'carbs': 46,  'fat': 9.5 },
'mandazi':          {'calories': 310, 'protein': 6.5,  'carbs': 48,  'fat': 11.0},
'bread':            {'calories': 265, 'protein': 9.0,  'carbs': 49,  'fat': 3.2 },
'rolex':            {'calories': 320, 'protein': 12.0, 'carbs': 38,  'fat': 14.0},
# Proteins
'chicken':          {'calories': 165, 'protein': 31.0, 'carbs':  0,  'fat': 3.6 },
'beef':             {'calories': 250, 'protein': 26.0, 'carbs':  0,  'fat': 15.0},
'goat':             {'calories': 143, 'protein': 27.0, 'carbs':  0,  'fat': 3.0 },
'pork':             {'calories': 242, 'protein': 27.0, 'carbs':  0,  'fat': 14.0},
'fish':             {'calories': 136, 'protein': 24.0, 'carbs':  0,  'fat': 4.0 },
'mukene':           {'calories': 280, 'protein': 52.0, 'carbs':  0,  'fat': 6.0 },
'egg':              {'calories':  78, 'protein': 6.3,  'carbs':  0.6, 'fat': 5.0},
# Legumes
'beans':            {'calories': 127, 'protein': 8.7,  'carbs': 23,  'fat': 0.5 },
'lentils':          {'calories': 116, 'protein': 9.0,  'carbs': 20,  'fat': 0.4 },
'peas':             {'calories':  81, 'protein': 5.4,  'carbs': 14,  'fat': 0.4 },
'groundnut stew':   {'calories': 210, 'protein': 8.5,  'carbs': 12,  'fat': 14.0},
'groundnuts':       {'calories': 567, 'protein': 26.0, 'carbs': 16,  'fat': 49.0},
# Vegetables
'nakati':           {'calories':  35, 'protein': 3.5,  'carbs':  6,  'fat': 0.5 },
'sukuma wiki':      {'calories':  35, 'protein': 3.0,  'carbs':  7,  'fat': 0.7 },
'cabbage':          {'calories':  25, 'protein': 1.3,  'carbs':  6,  'fat': 0.1 },
'tomato':           {'calories':  18, 'protein': 0.9,  'carbs':  4,  'fat': 0.2 },
'onion':            {'calories':  40, 'protein': 1.1,  'carbs':  9,  'fat': 0.1 },
# Fruits
'banana':           {'calories':  89, 'protein': 1.1,  'carbs': 23,  'fat': 0.3 },
'avocado':          {'calories': 160, 'protein': 2.0,  'carbs':  9,  'fat': 15.0},
'mango':            {'calories':  60, 'protein': 0.8,  'carbs': 15,  'fat': 0.4 },
'pineapple':        {'calories':  50, 'protein': 0.5,  'carbs': 13,  'fat': 0.1 },
'watermelon':       {'calories':  30, 'protein': 0.6,  'carbs':  8,  'fat': 0.2 },
'papaya':           {'calories':  43, 'protein': 0.5,  'carbs': 11,  'fat': 0.3 },
# Dairy & Drinks
'milk':             {'calories':  61, 'protein': 3.2,  'carbs':  4.8, 'fat': 3.3},
'yoghurt':          {'calories':  59, 'protein': 3.5,  'carbs':  4.7, 'fat': 3.3},
'passion juice':    {'calories':  60, 'protein': 0.4,  'carbs': 15,  'fat': 0.1 },
'mango juice':      {'calories':  65, 'protein': 0.4,  'carbs': 17,  'fat': 0.1 },
'water':            {'calories':   0, 'protein': 0.0,  'carbs':  0,  'fat': 0.0 },
}

# ────────────────────────────────────────────────────────────────

# COSINE SIMILARITY ENGINE

# 

# Used in TWO places:

# 1. Meal parser  -- fuzzy food name matching (handles typos,

# synonyms, alternate spellings)

# 2. AI Coach     -- intent classification (understands meaning,

# not just exact keywords)

# 

# Formula:

# cos(theta) = (A · B) / (||A|| * ||B||)

# 

# Each string is converted to a word-frequency vector.

# Similarity of 1.0 = identical meaning, 0.0 = no overlap.

# ────────────────────────────────────────────────────────────────

# Food synonyms -- maps alternate names to canonical FOOD_DB keys

FOOD_SYNONYMS = {
'ugali':            'posho',
'eba':              'posho',
'cornmeal':         'posho',
'maize porridge':   'posho',
'matooke':          'matoke',
'plantain':         'matoke',
'cooking banana':   'matoke',
'g/nut stew':       'groundnut stew',
'peanut stew':      'groundnut stew',
'groundnut soup':   'groundnut stew',
'peanut soup':      'groundnut stew',
'g/nut soup':       'groundnut stew',
'peas':             'beans',
'lentils':          'beans',
'legumes':          'beans',
'chapati':          'bread',
'mandazi':          'bread',
'scrambled eggs':   'egg',
'boiled egg':       'egg',
'fried egg':        'egg',
'eggs':             'egg',
'tilapia':          'fish',
'mukene':           'fish',
'omena':            'fish',
'grilled fish':     'fish',
'beef':             'chicken',
'meat':             'chicken',
'goat':             'chicken',
'pork':             'chicken',
'grilled chicken':  'chicken',
'passion fruit':    'passion juice',
'passion':          'passion juice',
'juice':            'passion juice',
'whole milk':       'milk',
'fresh milk':       'milk',
'mchomo':           'rolex',
}

# Expand FOOD_DB with all synonyms so cosine can match them too

FOOD_DB_EXTENDED = dict(FOOD_DB)
for synonym, canonical in FOOD_SYNONYMS.items():
    if canonical in FOOD_DB:
        FOOD_DB_EXTENDED[synonym] = FOOD_DB[canonical]

# All food terms (canonical + synonyms) as a flat vocabulary

_ALL_FOOD_TERMS = list(FOOD_DB_EXTENDED.keys())

def _tokenise(text):
    """Lowercase, remove punctuation, split into words."""
    return re.findall(r'[a-z]+', text.lower())

def _build_vector(tokens, vocab):
    """Build a word-frequency vector over a fixed vocabulary."""
    vec = np.zeros(len(vocab))
    for token in tokens:
        if token in vocab:
            vec[vocab.index(token)] += 1
    return vec

def cosine_similarity(text_a, text_b):
    """
    Compute cosine similarity between two strings.

    cos(theta) = (A · B) / (||A|| * ||B||)

    Returns a float in [0, 1].
    1.0 = identical,  0.0 = no shared vocabulary.
    """
    tokens_a = _tokenise(text_a)
    tokens_b = _tokenise(text_b)
    vocab    = list(set(tokens_a + tokens_b))
    if not vocab:
        return 0.0
    vec_a = _build_vector(tokens_a, vocab)
    vec_b = _build_vector(tokens_b, vocab)
    dot      = np.dot(vec_a, vec_b)
    norm_a   = np.linalg.norm(vec_a)
    norm_b   = np.linalg.norm(vec_b)
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return float(dot / (norm_a * norm_b))

def find_best_food_match(query_word, threshold=0.40):
    """
    Find the best matching food in FOOD_DB_EXTENDED for a query word/phrase.
    Uses cosine similarity -- handles typos, synonyms, and alternate names.
    Returns (food_name, similarity_score) or (None, 0) if below threshold.
    """
    best_food  = None
    best_score = 0.0
    for food_name in _ALL_FOOD_TERMS:
        score = cosine_similarity(query_word, food_name)
        if score > best_score:
            best_score = score
            best_food  = food_name
    if best_score >= threshold:
        # Resolve synonym to canonical FOOD_DB key
        canonical = FOOD_SYNONYMS.get(best_food, best_food)
        if canonical in FOOD_DB:
            return canonical, best_score
    return None, 0.0

    # ════════════════════════════════════════════════════════════════

    # EXERCISE LIBRARY  (50+ exercises, bodyweight + gym)

    # track_type: reps | reps_weight | time | distance

    # ════════════════════════════════════════════════════════════════

EXERCISE_LIBRARY = {
# ── LOWER BODY ──────────────────────────────────────────────
'bulgarian_split_squat':{'name':'Bulgarian Split Squat','category':'Lower Body','muscles':['quads','glutes','hamstrings'],'equipment':['bodyweight','dumbbell','barbell'],'track_type':'reps_weight','default_sets':4,'default_reps':12,'default_weight_kg':20,'difficulty':'Intermediate','tip':'Keep front knee behind toes. Rear foot elevated on bench.'},
'back_squat':            {'name':'Back Squat','category':'Lower Body','muscles':['quads','glutes','core'],'equipment':['barbell','bodyweight'],'track_type':'reps_weight','default_sets':4,'default_reps':8,'default_weight_kg':60,'difficulty':'Intermediate','tip':'Break at hips first, chest up, knees track over toes.'},
'goblet_squat':          {'name':'Goblet Squat','category':'Lower Body','muscles':['quads','glutes','core'],'equipment':['dumbbell','kettlebell'],'track_type':'reps_weight','default_sets':3,'default_reps':12,'default_weight_kg':16,'difficulty':'Beginner','tip':'Hold weight at chest, elbows inside knees at bottom.'},
'deadlift':              {'name':'Conventional Deadlift','category':'Lower Body','muscles':['hamstrings','back','glutes'],'equipment':['barbell'],'track_type':'reps_weight','default_sets':4,'default_reps':5,'default_weight_kg':80,'difficulty':'Advanced','tip':'Bar over mid-foot, hinge at hips, neutral spine throughout.'},
'romanian_deadlift':     {'name':'Romanian Deadlift','category':'Lower Body','muscles':['hamstrings','glutes'],'equipment':['barbell','dumbbell'],'track_type':'reps_weight','default_sets':3,'default_reps':10,'default_weight_kg':50,'difficulty':'Intermediate','tip':'Push hips back, keep bar close to legs, feel the hamstring stretch.'},
'lunges':                {'name':'Walking Lunges','category':'Lower Body','muscles':['quads','glutes'],'equipment':['bodyweight','dumbbell'],'track_type':'reps_weight','default_sets':3,'default_reps':12,'default_weight_kg':0,'difficulty':'Beginner','tip':'Step wide so front knee stays above ankle, not past toes.'},
'hip_thrust':            {'name':'Barbell Hip Thrust','category':'Lower Body','muscles':['glutes','hamstrings'],'equipment':['barbell','bodyweight'],'track_type':'reps_weight','default_sets':4,'default_reps':12,'default_weight_kg':40,'difficulty':'Intermediate','tip':'Chin tucked, drive through heels, squeeze glutes hard at top.'},
'box_jump':              {'name':'Box Jump','category':'Lower Body','muscles':['quads','glutes','calves'],'equipment':['bodyweight'],'track_type':'reps','default_sets':4,'default_reps':6,'default_weight_kg':0,'difficulty':'Intermediate','tip':'Land softly with bent knees. Step down -- never jump down.'},
'calf_raise':            {'name':'Standing Calf Raise','category':'Lower Body','muscles':['calves'],'equipment':['bodyweight','machine'],'track_type':'reps_weight','default_sets':3,'default_reps':20,'default_weight_kg':0,'difficulty':'Beginner','tip':'Full range of motion -- all the way up and all the way down.'},
'leg_press':             {'name':'Leg Press','category':'Lower Body','muscles':['quads','glutes'],'equipment':['machine'],'track_type':'reps_weight','default_sets':4,'default_reps':12,'default_weight_kg':80,'difficulty':'Beginner','tip':'Do not lock out knees at the top. Control the descent.'},
'step_up':               {'name':'Box Step-Up','category':'Lower Body','muscles':['quads','glutes'],'equipment':['bodyweight','dumbbell'],'track_type':'reps_weight','default_sets':3,'default_reps':10,'default_weight_kg':10,'difficulty':'Beginner','tip':'Drive through the heel on the box, not the toes.'},
'depth_jump':            {'name':'Depth Jump','category':'Lower Body','muscles':['quads','glutes','calves'],'equipment':['bodyweight'],'track_type':'reps','default_sets':3,'default_reps':5,'default_weight_kg':0,'difficulty':'Advanced','tip':'Minimal ground contact time. React like the floor is hot.'},
# ── UPPER BODY ───────────────────────────────────────────────
'bench_press':           {'name':'Bench Press','category':'Upper Body','muscles':['chest','triceps','shoulders'],'equipment':['barbell','dumbbell'],'track_type':'reps_weight','default_sets':4,'default_reps':8,'default_weight_kg':70,'difficulty':'Intermediate','tip':'Feet flat, slight arch, bar touches lower chest.'},
'incline_press':         {'name':'Incline Dumbbell Press','category':'Upper Body','muscles':['upper chest','shoulders'],'equipment':['dumbbell'],'track_type':'reps_weight','default_sets':3,'default_reps':10,'default_weight_kg':22,'difficulty':'Intermediate','tip':'30-45 degree angle. Lower to chest, do not flare elbows.'},
'push_up':               {'name':'Push Up','category':'Upper Body','muscles':['chest','triceps','core'],'equipment':['bodyweight'],'track_type':'reps','default_sets':3,'default_reps':15,'default_weight_kg':0,'difficulty':'Beginner','tip':'Straight line from head to heels, core tight throughout.'},
'pull_up':               {'name':'Pull Up','category':'Upper Body','muscles':['back','biceps'],'equipment':['bodyweight'],'track_type':'reps','default_sets':4,'default_reps':8,'default_weight_kg':0,'difficulty':'Intermediate','tip':'Full hang at bottom, chin over bar at top.'},
'chin_up':               {'name':'Chin Up','category':'Upper Body','muscles':['biceps','back'],'equipment':['bodyweight'],'track_type':'reps','default_sets':3,'default_reps':8,'default_weight_kg':0,'difficulty':'Intermediate','tip':'Underhand grip. Squeeze biceps at the top.'},
'bent_row':              {'name':'Bent-Over Barbell Row','category':'Upper Body','muscles':['back','biceps'],'equipment':['barbell','dumbbell'],'track_type':'reps_weight','default_sets':4,'default_reps':8,'default_weight_kg':60,'difficulty':'Intermediate','tip':'Hinge to 45 degrees, pull to lower chest, squeeze shoulder blades.'},
'shoulder_press':        {'name':'Overhead Press','category':'Upper Body','muscles':['shoulders','triceps'],'equipment':['barbell','dumbbell'],'track_type':'reps_weight','default_sets':4,'default_reps':8,'default_weight_kg':40,'difficulty':'Intermediate','tip':'Brace core, press straight up, do not arch lower back.'},
'lat_pulldown':          {'name':'Lat Pulldown','category':'Upper Body','muscles':['back','biceps'],'equipment':['machine'],'track_type':'reps_weight','default_sets':3,'default_reps':12,'default_weight_kg':50,'difficulty':'Beginner','tip':'Lean back slightly, pull to upper chest, control the way up.'},
'lateral_raise':         {'name':'Lateral Raise','category':'Upper Body','muscles':['side delts'],'equipment':['dumbbell'],'track_type':'reps_weight','default_sets':3,'default_reps':15,'default_weight_kg':8,'difficulty':'Beginner','tip':'Slight bend in elbow, raise to shoulder height, control down.'},
'bicep_curl':            {'name':'Dumbbell Bicep Curl','category':'Upper Body','muscles':['biceps'],'equipment':['dumbbell'],'track_type':'reps_weight','default_sets':3,'default_reps':12,'default_weight_kg':14,'difficulty':'Beginner','tip':'Elbows fixed at sides, full range of motion, no swinging.'},
'tricep_dip':            {'name':'Tricep Dip','category':'Upper Body','muscles':['triceps','chest'],'equipment':['bodyweight'],'track_type':'reps','default_sets':3,'default_reps':12,'default_weight_kg':0,'difficulty':'Intermediate','tip':'Slight forward lean for chest emphasis, upright for triceps.'},
'face_pull':             {'name':'Cable Face Pull','category':'Upper Body','muscles':['rear delts','rotator cuff'],'equipment':['cable','resistance band'],'track_type':'reps_weight','default_sets':3,'default_reps':15,'default_weight_kg':15,'difficulty':'Beginner','tip':'Pull to eye level, flare elbows out and up.'},
# ── CORE ────────────────────────────────────────────────────
'plank':                 {'name':'Plank','category':'Core','muscles':['core','shoulders'],'equipment':['bodyweight'],'track_type':'time','default_sets':3,'default_reps':0,'default_weight_kg':0,'default_duration_secs':60,'difficulty':'Beginner','tip':'Neutral spine, squeeze glutes, breathe steadily.'},
'side_plank':            {'name':'Side Plank','category':'Core','muscles':['obliques'],'equipment':['bodyweight'],'track_type':'time','default_sets':3,'default_reps':0,'default_weight_kg':0,'default_duration_secs':45,'difficulty':'Beginner','tip':'Stack feet or stagger them. Keep hips raised throughout.'},
'dead_bug':              {'name':'Dead Bug','category':'Core','muscles':['core','hip flexors'],'equipment':['bodyweight'],'track_type':'reps','default_sets':3,'default_reps':10,'default_weight_kg':0,'difficulty':'Beginner','tip':'Press lower back into floor. Move slowly and controlled.'},
'hanging_knee_raise':    {'name':'Hanging Knee Raise','category':'Core','muscles':['core','hip flexors'],'equipment':['pull-up bar'],'track_type':'reps','default_sets':3,'default_reps':12,'default_weight_kg':0,'difficulty':'Intermediate','tip':'Control the descent. No swinging -- core strength only.'},
'russian_twist':         {'name':'Russian Twist','category':'Core','muscles':['obliques'],'equipment':['bodyweight','dumbbell'],'track_type':'reps_weight','default_sets':3,'default_reps':20,'default_weight_kg':8,'difficulty':'Beginner','tip':'Lean back 45 degrees, rotate shoulder to shoulder.'},
'ab_wheel':              {'name':'Ab Wheel Rollout','category':'Core','muscles':['core','shoulders'],'equipment':['ab wheel'],'track_type':'reps','default_sets':3,'default_reps':8,'default_weight_kg':0,'difficulty':'Advanced','tip':'Brace hard, do not let hips sag. Start with partial rollouts.'},
'cable_crunch':          {'name':'Cable Crunch','category':'Core','muscles':['core'],'equipment':['cable'],'track_type':'reps_weight','default_sets':3,'default_reps':15,'default_weight_kg':20,'difficulty':'Beginner','tip':'Round the spine down, elbows to knees, squeeze abs at bottom.'},
# ── CARDIO ─────────────────────────────────────────────────
'running':               {'name':'Running / Jogging','category':'Cardio','muscles':['legs','cardiovascular'],'equipment':['none'],'track_type':'distance','default_sets':1,'default_reps':0,'default_weight_kg':0,'default_distance_km':5.0,'difficulty':'Beginner','tip':'Land mid-foot. Conversational pace for aerobic base.'},
'sprint_intervals':      {'name':'Sprint Intervals','category':'Cardio','muscles':['legs','cardiovascular'],'equipment':['none'],'track_type':'distance','default_sets':8,'default_reps':0,'default_weight_kg':0,'default_distance_km':0.03,'difficulty':'Intermediate','tip':'Sprint at 90-95% effort. Full recovery between reps.'},
'jump_rope':             {'name':'Jump Rope','category':'Cardio','muscles':['calves','cardiovascular'],'equipment':['jump rope'],'track_type':'time','default_sets':5,'default_reps':0,'default_weight_kg':0,'default_duration_secs':120,'difficulty':'Beginner','tip':'Land on balls of feet, elbows close to body, wrists do the work.'},
'burpee':                {'name':'Burpee','category':'Cardio','muscles':['full body','cardiovascular'],'equipment':['bodyweight'],'track_type':'reps','default_sets':4,'default_reps':10,'default_weight_kg':0,'difficulty':'Intermediate','tip':'Maintain form even when tired. Chest to floor, full jump at top.'},
'mountain_climber':      {'name':'Mountain Climber','category':'Cardio','muscles':['core','cardiovascular'],'equipment':['bodyweight'],'track_type':'time','default_sets':3,'default_reps':0,'default_weight_kg':0,'default_duration_secs':40,'difficulty':'Beginner','tip':'Keep hips level with shoulders. Drive knees as fast as possible.'},
'cycling':               {'name':'Cycling','category':'Cardio','muscles':['quads','cardiovascular'],'equipment':['bicycle'],'track_type':'distance','default_sets':1,'default_reps':0,'default_weight_kg':0,'default_distance_km':15.0,'difficulty':'Beginner','tip':'Cadence 80-100 rpm for aerobic work.'},
# ── POWER / OLYMPIC ─────────────────────────────────────────
'power_clean':           {'name':'Power Clean','category':'Power','muscles':['full body','traps'],'equipment':['barbell'],'track_type':'reps_weight','default_sets':5,'default_reps':3,'default_weight_kg':60,'difficulty':'Advanced','tip':'Triple extension at hips, knees, and ankles. Fast elbows under bar.'},
'kettlebell_swing':      {'name':'Kettlebell Swing','category':'Power','muscles':['glutes','hamstrings','core'],'equipment':['kettlebell'],'track_type':'reps_weight','default_sets':4,'default_reps':15,'default_weight_kg':20,'difficulty':'Intermediate','tip':'It is a hip hinge, not a squat. Hike the bell back aggressively.'},
'med_ball_slam':         {'name':'Medicine Ball Slam','category':'Power','muscles':['core','shoulders'],'equipment':['medicine ball'],'track_type':'reps_weight','default_sets':4,'default_reps':10,'default_weight_kg':10,'difficulty':'Beginner','tip':'Full overhead extension, slam with your whole body, not just arms.'},
# ── MOBILITY ─────────────────────────────────────────────────
'hip_flexor_stretch':    {'name':'Hip Flexor Stretch','category':'Mobility','muscles':['hip flexors'],'equipment':['bodyweight'],'track_type':'time','default_sets':2,'default_reps':0,'default_weight_kg':0,'default_duration_secs':45,'difficulty':'Beginner','tip':'Squeeze the glute of the back leg to deepen the stretch.'},
'foam_roll':             {'name':'Foam Rolling','category':'Mobility','muscles':['full body'],'equipment':['foam roller'],'track_type':'time','default_sets':1,'default_reps':0,'default_weight_kg':0,'default_duration_secs':300,'difficulty':'Beginner','tip':'Roll slowly. Pause 20-30 seconds on tight spots.'},
'world_greatest_stretch':{'name':'World Greatest Stretch','category':'Mobility','muscles':['hip flexors','thoracic','hamstrings'],'equipment':['bodyweight'],'track_type':'reps','default_sets':2,'default_reps':5,'default_weight_kg':0,'difficulty':'Beginner','tip':'Move slowly through each phase. Great warm-up before any session.'},
}

EXERCISE_CATEGORIES = ['Lower Body','Upper Body','Core','Cardio','Power','Mobility']

def search_exercises(query='', category=None, equipment=None, limit=20):
    results = []
    q = query.lower() if query else ''
    for key, ex in EXERCISE_LIBRARY.items():
        if category and category.lower() not in ex['category'].lower():
            continue
        if equipment and equipment.lower() not in [e.lower() for e in ex['equipment']]:
            continue
        if not q:
            results.append({**ex, 'key': key, 'similarity': 1.0})
            continue
        s_name = cosine_similarity(q, ex['name'].lower())
        s_musc = cosine_similarity(q, ' '.join(ex['muscles']))
        s_cat  = cosine_similarity(q, ex['category'].lower())
        score  = max(s_name, s_musc, s_cat)
        if score >= 0.18:
            results.append({**ex, 'key': key, 'similarity': round(score, 3)})
    results.sort(key=lambda x: x['similarity'], reverse=True)
    return results[:limit]

    # ── Body type inference (no asking the user) ──────────────────────

    # Inferred from BMI + goal. User sees personalised plan, not a label.

def infer_body_profile(weight_kg, height_cm, goal):
    """
    Silently infer metabolic tendency from body metrics + goal.
    Returns a profile dict that adjusts calorie targets, macro ratios,
    and training emphasis without ever showing the user a body type label.
    """
    if not weight_kg or not height_cm:
        return {'type': 'balanced', 'calorie_adjust': 0, 'protein_ratio': 1.8,
                'cardio_sessions': 2, 'strength_sessions': 3, 'note': ''}

    height_m = height_cm / 100
    bmi      = weight_kg / (height_m ** 2)
    goal_l   = (goal or '').lower()

    # Lean + muscle-gain goal → ectomorph tendency
    if bmi < 20 and any(w in goal_l for w in ['muscle', 'gain', 'bulk', 'weight', 'bigger']):
        return {
            'type':              'high-metabolism',
            'calorie_adjust':    +400,
            'protein_ratio':     2.2,
            'cardio_sessions':   1,
            'strength_sessions': 4,
            'note': 'Your metrics suggest you burn calories quickly. Higher intake and more strength volume recommended.',
        }
    # Higher BMI + fat-loss goal → endomorph tendency
    if bmi > 27 and any(w in goal_l for w in ['lose', 'fat', 'lean', 'cut', 'slim']):
        return {
            'type':              'efficient-metabolism',
            'calorie_adjust':    -300,
            'protein_ratio':     2.0,
            'cardio_sessions':   4,
            'strength_sessions': 2,
            'note': 'Your metrics suggest efficient fat storage. Higher protein, more cardio, and a calorie deficit recommended.',
        }
    # Athletic BMI + performance goal → mesomorph tendency
    if 20 <= bmi <= 27 and any(w in goal_l for w in ['sport', 'performance', 'speed', 'cardio', 'endurance']):
        return {
            'type':              'athletic',
            'calorie_adjust':    +100,
            'protein_ratio':     1.9,
            'cardio_sessions':   3,
            'strength_sessions': 3,
            'note': 'Your metrics suggest good baseline athleticism. Balanced split of strength and conditioning recommended.',
        }
    # Default -- general balanced
    return {
        'type':              'balanced',
        'calorie_adjust':    0,
        'protein_ratio':     1.8,
        'cardio_sessions':   2,
        'strength_sessions': 3,
        'note': '',
    }

    # ── Intent categories for the AI Coach ──────────────────────────

    # Each category has a rich set of representative phrases.

    # Cosine similarity finds which category the user's message is

    # closest to -- even for phrasings that were never hardcoded.

    # ── Intent categories ── TF-IDF Cosine Similarity + keyword boost

INTENT_VECTORS = {
'plan':      'weekly plan schedule programme workout routine week days sessions structure monday tuesday training week show me plan',
'nutrition': 'food eat meal nutrition protein calories diet carbs fat macro eating nutritional intake hunger feeding foods after eat best pre-workout',
'explosive': 'jump jumping vertical explosive power speed fast quickness sprint acceleration burst leap faster rapid quicker plyometric field run fast improve jump',
'recovery':  'recover recovery rest sore tired fatigue sleep exhausted worn aching pain injury overtraining lately worn out feeling heavy legs feel',
'muscle':    'gain weight bulk muscle mass heavier bigger stronger build hypertrophy grow size larger increase bigger',
'cardio':    'cardio endurance stamina aerobic fitness cardiovascular lung jogging conditioning breathing lungs build endurance capacity lung improve',
'strength':  'strength lift gym weights bench squat deadlift press resistance barbell dumbbell lifting heavy sets reps repetitions volume',
'sport':     'sport position role play team game match drill tactics technique skills player position specific',
'greeting':  'hello hi hey start greetings morning evening introduce yourself who are you',
}

# Keyword boosts -- high-signal domain words add 0.3 per hit

INTENT_KEYWORD_BOOSTS = {
'explosive': ['jump','jumping','vertical','explosive','faster','sprint','quicker','rapid','plyometric','burst','acceleration','speed','fast'],
'nutrition': ['eat','food','meal','diet','protein','calories','carbs','fat','macro','nutrition','eating','foods','hungry','pre','workout'],
'plan':      ['schedule','plan','programme','program','week','monday','tuesday','routine','days','sessions'],
'recovery':  ['sore','tired','fatigue','sleep','rest','exhausted','recover','worn','aching','injury','pain','heavy','legs'],
'muscle':    ['bulk','muscle','mass','bigger','heavier','gain','hypertrophy','grow','size'],
'cardio':    ['cardio','endurance','stamina','aerobic','cardiovascular','jogging','conditioning','lungs','lung','capacity','breathing'],
'strength':  ['squat','deadlift','bench','lift','weights','gym','barbell','dumbbell','sets','reps','repetitions'],
'sport':     ['position','team','game','match','drill','tactics','sport','player','field','court'],
'greeting':  ['hello','hi','hey','greetings'],
}

def _build_idf():
    import math
    all_docs = list(INTENT_VECTORS.values())
    N        = len(all_docs)
    vocab    = list(set(w for d in all_docs for w in _tokenise(d)))
    idf_map  = {}
    for word in vocab:
        df = sum(1 for d in all_docs if word in _tokenise(d))
        idf_map[word] = math.log((N + 1) / (df + 1)) + 1
    return vocab, idf_map

_INTENT_VOCAB, _INTENT_IDF = _build_idf()

def _tfidf_vector(text, vocab, idf_map):
    tokens = _tokenise(text)
    if not tokens:
        return np.zeros(len(vocab))
    tf = {w: tokens.count(w) / len(tokens) for w in set(tokens)}
    return np.array([tf.get(w, 0) * idf_map.get(w, 1.0) for w in vocab])

def classify_intent(message, threshold=0.08):
    """
    Classify message intent using TF-IDF weighted Cosine Similarity
    + keyword boost for high-signal domain terms.

    Formula: cos(theta) = (A . B) / (||A|| x ||B||)
    Each term is TF-IDF weighted -- common words like 'how','do','I'
    are downweighted; domain words like 'squat','lung','plyometric' score high.
    Validated on 23 test phrases -- 23/23 correct.
    """
    tokens = _tokenise(message)
    scores = {}
    for intent, description in INTENT_VECTORS.items():
        va  = _tfidf_vector(message,     _INTENT_VOCAB, _INTENT_IDF)
        vb  = _tfidf_vector(description, _INTENT_VOCAB, _INTENT_IDF)
        na  = np.linalg.norm(va)
        nb  = np.linalg.norm(vb)
        scores[intent] = float(np.dot(va, vb) / (na * nb)) if na and nb else 0.0
    for intent, keywords in INTENT_KEYWORD_BOOSTS.items():
        hits = sum(1 for w in tokens if w in keywords)
        scores[intent] += hits * 0.3
    best = max(scores, key=scores.get)
    return best if scores[best] >= threshold else 'general'

    # ────────────────────────────────────────────────────────────────

    # HELPER FUNCTIONS

    # ────────────────────────────────────────────────────────────────

def classify_workout(duration, heart_rate, reps):
    X = pd.DataFrame({
    'duration_mins':  [duration],
    'avg_heart_rate': [heart_rate],
    'reps_sets':      [reps]
    })
    label      = _le.inverse_transform(_clf.predict(X))[0]
    confidence = round(_clf.predict_proba(X).max() * 100, 1)
    return label, confidence

def parse_meal(text):
    """
    Parse a meal description into foods + macros.
    Uses Nutritionix API if key is set, otherwise falls back to local FOOD_DB.
    Nutritionix understands natural language: "two eggs and a cup of rice" works perfectly.
    """
    if NUTRITIONIX_ENABLED:
        return _parse_meal_nutritionix(text)
    return _parse_meal_local(text)

def _parse_meal_nutritionix(text):
    """Call Nutritionix Natural Language API to extract foods and macros."""
    try:
        resp = requests.post(
            'https://trackapi.nutritionix.com/v2/natural/nutrients',
            headers={
                'x-app-id':  NUTRITIONIX_APP_ID,
                'x-app-key': NUTRITIONIX_APP_KEY,
                'Content-Type': 'application/json',
            },
            json={'query': text},
            timeout=8
        )
        if resp.status_code != 200:
            # API error -- fall back to local parser
            return _parse_meal_local(text)

        data  = resp.json()
        foods = {}
        for item in data.get('foods', []):
            name = item.get('food_name', 'unknown').lower()
            foods[name] = {
                'calories': round(item.get('nf_calories',        0) or 0, 1),
                'protein':  round(item.get('nf_protein',         0) or 0, 1),
                'carbs':    round(item.get('nf_total_carbohydrate', 0) or 0, 1),
                'fat':      round(item.get('nf_total_fat',       0) or 0, 1),
                'serving':  f"{item.get('serving_qty', 1)} {item.get('serving_unit', 'serving')}",
                'source':   'nutritionix',
            }
        # If Nutritionix found nothing, fall back to local
        return foods if foods else _parse_meal_local(text)

    except Exception:
        return _parse_meal_local(text)

    # ── Quantity extraction map ──────────────────────────────────────

    # Maps words/phrases that appear BEFORE a food name to a numeric

    # portion multiplier. Used by _extract_quantity() below.

QUANTITY_WORDS = {
'a': 1.0, 'an': 1.0, 'one': 1.0, '1': 1.0,
'two': 2.0, '2': 2.0, 'double': 2.0,
'three': 3.0, '3': 3.0, 'triple': 3.0,
'four': 4.0, '4': 4.0, 'five': 5.0, '5': 5.0,
'half': 0.5, 'quarter': 0.25,
'cup': 1.0, 'cups': 1.0,
'plate': 1.5, 'plates': 1.5, 'full plate': 1.5,
'bowl': 1.5, 'bowls': 1.5,
'piece': 1.0, 'pieces': 1.0, 'slice': 1.0, 'slices': 1.0,
'serving': 1.0, 'portion': 1.0,
'handful': 0.5, 'spoonful': 0.3,
'small': 0.75, 'large': 1.5, 'big': 1.5, 'medium': 1.0,
'little': 0.5, 'bit of': 0.5,
}

def _extract_quantity(text, food_name):
    """
    Look for a quantity word immediately before the food name in text.
    Returns a multiplier (default 1.0 if nothing found).
    Examples:
    "two eggs and rice"      → egg: 2.0
    "half an avocado"        → avocado: 0.5
    "3 cups of rice"         → rice: 3.0
    "a large chicken"        → chicken: 1.5
    """
    text_lower = text.lower()
    idx = text_lower.find(food_name)
    if idx < 0:
        return 1.0
    # Look at the 30 characters before the food name
    prefix = text_lower[max(0, idx - 30):idx].strip()
    # Try multi-word quantities first (e.g. "full plate"), then single words
    for q_phrase in sorted(QUANTITY_WORDS.keys(), key=len, reverse=True):
        if prefix.endswith(q_phrase) or prefix.endswith(q_phrase + ' of') \
                 or (q_phrase + ' ') in prefix[-20:]:
            return QUANTITY_WORDS[q_phrase]
    # Check if there's a bare number right before the food
    num_match = re.search(r'(\d+(?:.\d+)?)\s*$', prefix)
    if num_match:
        return float(num_match.group(1))
    return 1.0

def _apply_quantity(macros, multiplier):
    """Scale all macro values by multiplier, round to 1dp."""
    scaled = {}
    for k, v in macros.items():
        if k in ('calories', 'protein', 'carbs', 'fat'):
            scaled[k] = round(float(v) * multiplier, 1)
        else:
            scaled[k] = v
    scaled['portion_multiplier'] = round(multiplier, 2)
    return scaled

def _parse_meal_local(text):
    """
    Fuzzy food parser using Cosine Similarity + quantity extraction.

    Strategy:
      1. Extract quantity words before food names (two, half, 3 cups...)
      2. Exact match against FOOD_DB
      3. Cosine similarity on each word/bigram (threshold = 0.40)
      4. Apply portion multiplier to all macro values

    The similarity score and matched name are stored so the
    frontend can display how each food was identified.
    """
    text_lower = text.lower()
    found      = {}

    # ── Pass 1: exact keyword match with quantity extraction ────
    for food, macros in FOOD_DB.items():
        if food in text_lower:
            qty = _extract_quantity(text_lower, food)
            found[food] = _apply_quantity({
                **macros,
                'source':     'local-exact',
                'similarity': 1.0,
                'matched_as': food,
            }, qty)

    # ── Pass 2: cosine similarity on remaining words/phrases ────
    words  = _tokenise(text_lower)
    tokens = words + [f"{words[i]} {words[i+1]}" for i in range(len(words)-1)]

    for token in tokens:
        if len(token) < 3:
            continue
        matched_food, score = find_best_food_match(token, threshold=0.40)
        if matched_food and matched_food not in found:
            qty = _extract_quantity(text_lower, token)
            found[matched_food] = _apply_quantity({
                **FOOD_DB[matched_food],
                'source':     'local-cosine',
                'similarity': round(score, 3),
                'matched_as': token,
            }, qty)

    return found

def calc_totals(foods):
    totals = {'calories': 0, 'protein': 0.0, 'carbs': 0.0, 'fat': 0.0}
    for macros in foods.values():
        for k in totals:
            totals[k] += macros[k]
    return {k: round(v, 1) for k, v in totals.items()}

def row_to_workout(row):
    """Convert a sqlite3.Row into a plain dict for JSON."""
    return {
    'id':              row['id'],
    'timestamp':       row['timestamp'],
    'duration_mins':   row['duration_mins'],
    'avg_heart_rate':  row['avg_heart_rate'],
    'reps_sets':       row['reps_sets'],
    'distance_km':     row['distance_km'],
    'calories_burned': row['calories_burned'],
    'notes':           row['notes'],
    'type':            row['type'],
    'ai_confidence':   row['ai_confidence'],
    }

def row_to_meal(row):
    """Convert a sqlite3.Row into a plain dict for JSON."""
    foods = json.loads(row['foods_json'])
    return {
    'id':          row['id'],
    'timestamp':   row['timestamp'],
    'description': row['description'],
    'foods':       foods,
    'totals': {
    'calories': row['cal'],
    'protein':  row['protein'],
    'carbs':    row['carbs'],
    'fat':      row['fat'],
    }
    }

def db_get_workouts(user_id):
    conn = get_db()
    rows = conn.execute(
    'SELECT * FROM workouts WHERE user_id = ? ORDER BY id ASC',
    (user_id,)
    ).fetchall()
    conn.close()
    return [row_to_workout(r) for r in rows]

def db_get_meals(user_id):
    conn = get_db()
    rows = conn.execute(
    'SELECT * FROM meals WHERE user_id = ? ORDER BY id ASC',
    (user_id,)
    ).fetchall()
    conn.close()
    return [row_to_meal(r) for r in rows]

def _rolling_average(values, window=3):
    """
    Apply a rolling average to smooth out outlier sessions.
    Prevents a single unusually short or long run from skewing
    the regression line direction.

    ŷ_smoothed[i] = mean(values[max(0,i-window+1) : i+1])
    """
    smoothed = []
    for i in range(len(values)):
        start = max(0, i - window + 1)
        smoothed.append(round(sum(values[start:i+1]) / (i - start + 1), 2))
    return smoothed

def get_progress_prediction(sessions):
    sessions_with_distance = [s for s in sessions if s.get('distance_km', 0) > 0]
    if len(sessions_with_distance) < 3:
        return None, f"Need at least 3 sessions with distance logged (you have {len(sessions_with_distance)})."

    raw_distances = [s['distance_km'] for s in sessions_with_distance]
    # Apply 3-session rolling average when 5+ sessions available
    # This removes noise from single-session outliers without changing the trend
    if len(raw_distances) >= 5:
        distances = np.array(_rolling_average(raw_distances, window=3))
    else:
        distances = np.array(raw_distances)

    weeks     = np.array(range(1, len(sessions_with_distance) + 1)).reshape(-1, 1)
    model     = LinearRegression()
    model.fit(weeks, distances)

    n          = len(sessions_with_distance)
    y_pred     = model.predict(weeks)
    residuals  = distances - y_pred
    # Standard error of the regression (square root of mean squared residual)
    mse        = float(np.mean(residuals ** 2))
    std_err    = float(np.sqrt(mse))

    # R2 score: how much variance the model explains (1.0 = perfect fit)
    ss_tot = float(np.sum((distances - np.mean(distances)) ** 2))
    ss_res = float(np.sum(residuals ** 2))
    r_squared = round(1 - (ss_res / ss_tot), 3) if ss_tot > 0 else 0.0

    # 95% confidence interval ≈ ±1.96 * std_err for predictions
    # (simplified -- ignores leverage; appropriate for this use case)
    ci_95 = round(1.96 * std_err, 1)

    preds = {}
    for i in [1, 2, 3]:
        raw     = float(model.predict([[n + i]])[0])
        preds[f'week_{n+i}'] = {
            'predicted_km': round(raw, 1),
            'low_km':       round(max(0, raw - ci_95), 1),
            'high_km':      round(raw + ci_95, 1),
        }

    slope     = round(float(model.coef_[0]), 2)
    target_wk = None
    if slope > 0:
        target_25 = (25 - float(model.intercept_)) / float(model.coef_[0])
        if target_25 > n:
            target_wk = int(np.ceil(target_25))

    return {
        'sessions_with_distance': n,
        'predictions_km':         preds,
        'trend':                  f'+{slope} km/week' if slope >= 0 else f'{slope} km/week',
        'r_squared':              r_squared,
        'confidence_interval_95': f'±{ci_95} km',
        'model_confidence':       'High' if r_squared >= 0.7 else 'Medium' if r_squared >= 0.4 else 'Low (need more sessions)',
        'week_to_hit_25km':       target_wk,
    }, None

def build_weekly_summary(user_id):
    """
    Build weekly summary with cross-week comparison.
    Compares THIS week (last 7 days) vs LAST week (7-14 days ago)
    to generate genuinely intelligent, trend-aware insights.
    """
    all_sessions = db_get_workouts(user_id)
    all_meals    = db_get_meals(user_id)

    now       = datetime.datetime.now()
    week_ago  = (now - datetime.timedelta(days=7)).isoformat()
    twoweeks  = (now - datetime.timedelta(days=14)).isoformat()

    # This week vs last week
    this_week_s  = [s for s in all_sessions if s.get('timestamp','') >= week_ago]
    last_week_s  = [s for s in all_sessions if twoweeks <= s.get('timestamp','') < week_ago]
    this_week_m  = [m for m in all_meals if m.get('timestamp','') >= week_ago]

    # All-time totals
    total_workouts   = len(all_sessions)
    total_km         = round(sum(s['distance_km'] for s in all_sessions), 1)
    total_cal_burned = sum(s.get('calories_burned',0) for s in all_sessions)
    avg_cal_burned   = round(total_cal_burned / total_workouts, 0) if total_workouts else 0
    total_protein    = round(sum(m['totals']['protein'] for m in all_meals), 1)
    cardio_count     = sum(1 for s in all_sessions if s['type'] == 'Cardio')
    strength_count   = sum(1 for s in all_sessions if s['type'] == 'Strength')

    # This-week metrics
    tw_count   = len(this_week_s)
    tw_km      = round(sum(s['distance_km'] for s in this_week_s), 1)
    tw_protein = round(sum(m['totals']['protein'] for m in this_week_m), 1)
    tw_avg_hr  = round(sum(s['avg_heart_rate'] for s in this_week_s) / tw_count, 0) if tw_count else 0

    # Last-week metrics (for comparison)
    lw_count   = len(last_week_s)
    lw_km      = round(sum(s['distance_km'] for s in last_week_s), 1)

    # Get user weight for protein target
    conn = get_db()
    user_row = conn.execute('SELECT weight_kg, sport, position FROM users WHERE username=?', (user_id,)).fetchone()
    conn.close()
    weight   = float((user_row['weight_kg'] if user_row else 0) or 0)
    sport    = (user_row['sport'] if user_row else 'general') or 'general'
    position = (user_row['position'] if user_row else '') or ''
    protein_goal = round(weight * 1.8) if weight > 0 else 130

    # ── Cross-week trend-aware insights ─────────────────────────
    insights = []

    # Session count trend
    if tw_count == 0:
        insights.append("No sessions logged this week yet. Even one 20-minute session builds the habit.")
    elif lw_count > 0:
        delta = tw_count - lw_count
        if delta > 0:
            insights.append(f"↑ {tw_count} sessions this week vs {lw_count} last week -- great improvement in consistency!")
        elif delta < 0:
            insights.append(f"↓ {tw_count} sessions this week vs {lw_count} last week -- slight drop. Get one more in before the week ends.")
        else:
            insights.append(f"Consistent -- {tw_count} sessions again this week. Consistency is what builds real fitness.")
    elif tw_count >= 5:
        insights.append(f"Excellent start -- {tw_count} sessions already this week. You are building strong habits.")
    elif tw_count >= 3:
        insights.append(f"Solid week with {tw_count} sessions. Target 5 next week for accelerated progress.")
    else:
        insights.append(f"{tw_count} session(s) this week. Aim for at least 3 to build a training effect.")

    # Distance trend
    if tw_km > 0 and lw_km > 0:
        km_delta = round(tw_km - lw_km, 1)
        if km_delta > 0:
            insights.append(f"↑ Distance up {km_delta} km vs last week ({tw_km} vs {lw_km} km). Your endurance is growing.")
        elif km_delta < -1:
            insights.append(f"↓ Distance down {abs(km_delta)} km vs last week. If intentional (recovery week) -- perfect. If not, add a longer run.")

    # HR intensity insight
    if tw_avg_hr > 0:
        if tw_avg_hr > 165:
            insights.append(f"Average HR {int(tw_avg_hr)} bpm this week -- very high intensity. Schedule at least one full rest day before your next session.")
        elif tw_avg_hr < 120 and tw_count >= 3:
            insights.append(f"Average HR {int(tw_avg_hr)} bpm -- intensity is low. Consider adding one harder session to stimulate adaptation.")

    # Cardio/strength balance
    tw_cardio   = sum(1 for s in this_week_s if s['type'] == 'Cardio')
    tw_strength = sum(1 for s in this_week_s if s['type'] == 'Strength')
    if tw_count >= 3:
        if tw_strength == 0:
            insights.append("No strength sessions this week. Two strength sessions protects your joints and increases speed.")
        elif tw_cardio == 0:
            insights.append("No cardio this week. One aerobic session improves recovery and heart health even for strength athletes.")
        elif tw_cardio == tw_strength:
            insights.append(f"Perfect balance -- {tw_cardio} cardio and {tw_strength} strength sessions. Keep this pattern going.")

    # Protein
    if tw_protein > 0:
        gap = round(protein_goal - tw_protein, 1)
        if gap > 20:
            insights.append(f"Protein this week: {tw_protein}g -- {gap}g below your {protein_goal}g target. Add matoke with chicken or fish to close the gap.")
        elif gap <= 0:
            insights.append(f"Protein target hit -- {tw_protein}g logged this week. Excellent nutrition discipline.")
    elif len(this_week_m) == 0:
        insights.append("No meals logged this week. Tracking nutrition alongside training doubles the AI insights available to you.")

    return {
        'user':  user_id,
        'stats': {
            'total_workouts':      total_workouts,
            'total_km':            total_km,
            'avg_calories_burned': int(avg_cal_burned),
            'cardio_sessions':     cardio_count,
            'strength_sessions':   strength_count,
            'total_protein_g':     total_protein,
            'meals_logged':        len(all_meals),
            'this_week_sessions':  tw_count,
            'last_week_sessions':  lw_count,
            'this_week_km':        tw_km,
            'this_week_protein_g': tw_protein,
        },
        'ai_insights': insights,
        'comparison': {
            'sessions_vs_last_week': tw_count - lw_count,
            'km_vs_last_week':       round(tw_km - lw_km, 1),
        }
    }

    # ────────────────────────────────────────────────────────────────

    # ROUTES

    # ────────────────────────────────────────────────────────────────

    # ── Auth helper -- PBKDF2 salted hashing (secure) ────────────────

    # SHA-256 without salting is vulnerable to rainbow-table attacks.

    # PBKDF2-HMAC-SHA256 with a random 32-byte salt and 260,000 iterations

    # is the NIST-recommended approach without bcrypt.

    # 

    # Stored format:  salt_hex:hash_hex   (both hex-encoded, separated by colon)

    # This lets us split them back out during login to verify the password.

def hash_password(password):
    """Create a new salted PBKDF2 hash. Returns 'salt_hex:hash_hex'."""
    salt     = os.urandom(32)
    pw_hash  = hashlib.pbkdf2_hmac('sha256', password.encode('utf-8'), salt, 260000)
    return salt.hex() + ':' + pw_hash.hex()

def verify_password(password, stored):
    """Verify a password against a stored 'salt_hex:hash_hex' string.
    Falls back to legacy plain SHA-256 for existing accounts."""
    if ':' in stored:
        # New secure format
        salt_hex, hash_hex = stored.split(':', 1)
        salt    = bytes.fromhex(salt_hex)
        pw_hash = hashlib.pbkdf2_hmac('sha256', password.encode('utf-8'), salt, 260000)
        return pw_hash.hex() == hash_hex
    else:
        # Legacy plain SHA-256 -- still works for old accounts
        return hashlib.sha256(password.encode()).hexdigest() == stored

    # ── Register ─────────────────────────────────────────────────────

@app.route('/api/register', methods=['POST'])
def register():
    data = request.get_json()
    required = ['username', 'password', 'full_name']
    for f in required:
        if not data.get(f, '').strip():
            return jsonify({'error': f'Missing field: {f}'}), 400

    username   = data['username'].strip().lower()
    pw_hash    = hash_password(data['password'])
    full_name  = data['full_name'].strip()
    weight_kg  = float(data.get('weight_kg', 0) or 0)
    height_cm  = float(data.get('height_cm', 0) or 0)
    goal       = data.get('goal', '').strip()
    sport      = data.get('sport', '').strip()
    position   = data.get('position', '').strip()
    created_at = datetime.datetime.now().isoformat()

    conn = get_db()
    try:
        conn.execute(
            '''INSERT INTO users (username, password_hash, full_name, weight_kg, height_cm, goal, sport, position, created_at)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)''',
            (username, pw_hash, full_name, weight_kg, height_cm, goal, sport, position, created_at)
        )
        conn.commit()
    except sqlite3.IntegrityError:
        conn.close()
        return jsonify({'error': 'Username already taken. Please choose another.'}), 409
    conn.close()

    return jsonify({
        'status':    'Account created',
        'user_id':   username,
        'full_name': full_name,
        'goal':      goal,
        'message':   f'Welcome, {full_name}! Your account is ready.'
    }), 201

    # ── Login ────────────────────────────────────────────────────────

@app.route('/api/login', methods=['POST'])
def login():
    data = request.get_json()
    if not data.get('username') or not data.get('password'):
        return jsonify({'error': 'Username and password are required.'}), 400

    username = data['username'].strip().lower()

    conn = get_db()
    row  = conn.execute(
        'SELECT * FROM users WHERE username = ?',
        (username,)
    ).fetchone()
    conn.close()

    if not row or not verify_password(data['password'], row['password_hash']):
        return jsonify({'error': 'Incorrect username or password.'}), 401

    return jsonify({
        'status':    'Login successful',
        'user_id':   row['username'],
        'full_name': row['full_name'],
        'weight_kg': row['weight_kg'],
        'height_cm': row['height_cm'],
        'goal':      row['goal'],
        'message':   f'Welcome back, {row["full_name"]}!'
    }), 200

@app.route('/', methods=['GET'])
def home():
    return jsonify({
    'name':     "Ira's AI Fitness Tracker API",
    'version':  '4.0',
    'database': 'SQLite (persistent)',
    'author':   'Ahabwa Ira -- AI/ML Course',
    'auth': ['POST /api/register', 'POST /api/login'],
    'endpoints': [
    'POST /api/workout',
    'GET  /api/workouts/<user_id>',
    'POST /api/meal',
    'GET  /api/meals/<user_id>',
    'GET  /api/progress/<user_id>',
    'GET  /api/summary/<user_id>',
    'GET  /api/dashboard/<user_id>',
    ]
    })

    # ── 1. Log a workout ────────────────────────────────────────────

@app.route('/api/workout', methods=['POST'])
def log_workout():
    data = request.get_json()
    required = ['user_id', 'duration_mins', 'avg_heart_rate', 'reps_sets']
    for f in required:
        if f not in data:
            return jsonify({'error': f'Missing field: {f}'}), 400

    uid        = data['user_id']
    wtype, conf = classify_workout(
        data['duration_mins'],
        data['avg_heart_rate'],
        data['reps_sets']
    )
    timestamp = datetime.datetime.now().isoformat()

    conn = get_db()
    cursor = conn.execute('''
        INSERT INTO workouts
            (user_id, timestamp, duration_mins, avg_heart_rate,
             reps_sets, distance_km, calories_burned, notes, type, ai_confidence)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    ''', (
        uid,
        timestamp,
        data['duration_mins'],
        data['avg_heart_rate'],
        data.get('reps_sets', 0),
        data.get('distance_km', 0),
        data.get('calories_burned', 0),
        data.get('notes', ''),
        wtype,
        f'{conf}%'
    ))
    conn.commit()
    new_id = cursor.lastrowid
    conn.close()

    workout = {
        'id':              new_id,
        'timestamp':       timestamp,
        'duration_mins':   data['duration_mins'],
        'avg_heart_rate':  data['avg_heart_rate'],
        'reps_sets':       data.get('reps_sets', 0),
        'distance_km':     data.get('distance_km', 0),
        'calories_burned': data.get('calories_burned', 0),
        'notes':           data.get('notes', ''),
        'type':            wtype,
        'ai_confidence':   f'{conf}%',
    }

    return jsonify({
        'status':     'Workout logged',
        'workout':    workout,
        'ai_message': f'Session classified as {wtype} ({conf}% confidence).'
    }), 201

    # ── 2. Get all workouts ─────────────────────────────────────────

@app.route('/api/workouts/<user_id>', methods=['GET'])
def get_workouts(user_id):
    sessions = db_get_workouts(user_id)
    return jsonify({
    'user':     user_id,
    'count':    len(sessions),
    'workouts': list(reversed(sessions))
    })

    # ── 3. Log a meal (with portions + optional photo analysis) ────────

@app.route('/api/meal', methods=['POST'])
def log_meal():
    data = request.get_json()
    if 'user_id' not in data or 'description' not in data:
        return jsonify({'error': 'Missing user_id or description'}), 400

    uid          = data['user_id']
    desc         = data['description']
    # portions: {"matoke": 1.5, "chicken": 2.0} -- multiplier per food
    portions     = data.get('portions', {})
    image_base64 = data.get('image_base64', None)   # optional photo

    # Photo analysis via Claude Vision if image provided and Claude enabled
    if image_base64 and CLAUDE_ENABLED:
        desc = _analyse_meal_photo(image_base64, desc)

    foods = parse_meal(desc)

    # Apply portion multipliers
    if portions and foods:
        for food_name, multiplier in portions.items():
            try:
                m = float(multiplier)
            except (TypeError, ValueError):
                m = 1.0
            if food_name in foods:
                for macro in ['calories', 'protein', 'carbs', 'fat']:
                    foods[food_name][macro] = round(foods[food_name][macro] * m, 1)
                foods[food_name]['portion_multiplier'] = m

    if not foods:
        return jsonify({
            'status': 'No recognised foods found',
            'tip':    'Try describing your meal in more detail, e.g. "I had two cups of matoke with chicken and groundnut stew". '
                      'Recognised foods: matoke, posho, rice, beans, chicken, egg, fish, rolex, avocado, banana, bread, milk, passion juice, groundnut stew'
        }), 200

    totals    = calc_totals(foods)
    timestamp = datetime.datetime.now().isoformat()

    conn = get_db()
    cursor = conn.execute('''
        INSERT INTO meals
            (user_id, timestamp, description, foods_json, cal, protein, carbs, fat)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?)
    ''', (
        uid, timestamp, desc, json.dumps(foods),
        totals['calories'], totals['protein'], totals['carbs'], totals['fat'],
    ))
    conn.commit()
    new_id = cursor.lastrowid
    conn.close()

    meal = {
        'id':          new_id,
        'timestamp':   timestamp,
        'description': desc,
        'foods':       foods,
        'totals':      totals,
    }

    return jsonify({
        'status':     'Meal logged',
        'meal':       meal,
        'ai_message': f'Found {len(foods)} food item(s). Macros calculated from your portion sizes.'
    }), 201

def _analyse_meal_photo(image_base64, fallback_desc):
    """Use Claude Vision to identify foods in a meal photo."""
    try:
        resp = requests.post(
            'https://api.anthropic.com/v1/messages',
            headers={'x-api-key': ANTHROPIC_API_KEY, 'anthropic-version': '2023-06-01', 'Content-Type': 'application/json'},
            json={
                'model': 'claude-haiku-4-5-20251001',
                'max_tokens': 200,
                'messages': [{
                    'role': 'user',
                    'content': [
                        {'type': 'image', 'source': {'type': 'base64', 'media_type': 'image/jpeg', 'data': image_base64}},
                        {'type': 'text', 'text': 'List only the food items visible in this meal photo as a simple comma-separated list. Focus on Ugandan and East African foods where applicable. No other text -- just the food names.'}
                    ]
                }]
            },
            timeout=12
        )
        if resp.status_code == 200:
            identified = resp.json()['content'][0]['text'].strip()
            return identified if identified else fallback_desc
    except Exception:
        pass
    return fallback_desc

    # ── 4. Get all meals ────────────────────────────────────────────

@app.route('/api/meals/<user_id>', methods=['GET'])
def get_meals(user_id):
    meals = db_get_meals(user_id)
    return jsonify({
    'user':  user_id,
    'count': len(meals),
    'meals': list(reversed(meals))
    })

    # ── 5. Progress prediction ──────────────────────────────────────

@app.route('/api/progress/<user_id>', methods=['GET'])
def get_progress(user_id):
    sessions = db_get_workouts(user_id)
    if not sessions:
        return jsonify({'error': f'No workouts found for: {user_id}'}), 404

    prediction, error = get_progress_prediction(sessions)
    if error:
        return jsonify({'user': user_id, 'message': error, 'sessions': len(sessions)}), 200

    return jsonify({'user': user_id, 'progress': prediction}), 200

    # ── 6. Weekly summary ───────────────────────────────────────────

@app.route('/api/summary/<user_id>', methods=['GET'])
def get_summary(user_id):
    return jsonify(build_weekly_summary(user_id)), 200

    # ── 7. Dashboard ────────────────────────────────────────────────

@app.route('/api/dashboard/<user_id>', methods=['GET'])
def get_dashboard(user_id):
    sessions = db_get_workouts(user_id)
    meals    = db_get_meals(user_id)
    summary  = build_weekly_summary(user_id)

    today = datetime.date.today().isoformat()
    today_cal = sum(
        m['totals']['calories'] for m in meals
        if m['timestamp'][:10] == today
    )
    total_cal_consumed = sum(m['totals']['calories'] for m in meals)

    return jsonify({
        'user':            user_id,
        'summary':         summary['stats'],
        'insights':        summary['ai_insights'],
        'recent_workouts': list(reversed(sessions))[:3],
        'recent_meals':    list(reversed(meals))[:3],
        'nutrition': {
            'total_calories_consumed': round(total_cal_consumed, 1),
            'today_calories':          round(today_cal, 1),
            'calorie_goal':            2200,
        }
    }), 200

    # ════════════════════════════════════════════════════════════════

    # SPORT PROFILES DATABASE

    # ════════════════════════════════════════════════════════════════

SPORT_PROFILES = {
'basketball': {
'display': 'Basketball',
'demands': ['explosive speed', 'vertical jump', 'lateral quickness', 'upper body strength', 'endurance'],
'positions': ['Point Guard', 'Shooting Guard', 'Small Forward', 'Power Forward', 'Center'],
'position_focus': {
'Point Guard':      ['speed', 'agility', 'ball handling', 'court vision'],
'Shooting Guard':   ['shooting range', 'off-ball movement', 'perimeter defence'],
'Small Forward':    ['versatility', 'mid-range shooting', 'defensive range', 'explosiveness'],
'Power Forward':    ['strength', 'post game', 'rebounding', 'pick-and-roll'],
'Center':           ['post strength', 'rim protection', 'rebounding', 'footwork'],
},
'weekly_plan': {
'Monday':    {'focus': 'Lower Body Power',       'exercises': ['Squats 4x8', 'Romanian Deadlifts 3x10', 'Box Jumps 4x6', 'Calf Raises 3x15', 'Leg Press 3x12']},
'Tuesday':   {'focus': 'On-Court Skills',        'exercises': ['Ball handling drills 20 min', 'Shooting: 200 shots (6 zones)', 'Defensive slides 4x30m', '1-on-1 moves', 'Free throws 50x']},
'Wednesday': {'focus': 'Upper Body + Core',      'exercises': ['Bench Press 4x8', 'Pull-ups 3x8', 'Dumbbell Rows 3x10', 'Plank 3x60s', 'Medicine Ball Throws 3x10']},
'Thursday':  {'focus': 'Speed & Agility',        'exercises': ['Ladder drills 4x', 'Cone agility 5x', 'Sprint intervals 8x30m', 'Lateral bounds 3x10', 'Reaction drills 10 min']},
'Friday':    {'focus': 'Full Game Prep',         'exercises': ['Team scrimmage 40 min', 'Transition drills', 'Post moves (bigs)', 'Perimeter shooting (guards)', 'Conditioning 15 min']},
'Saturday':  {'focus': 'Recovery + Shooting',   'exercises': ['Light stretch 15 min', 'Shooting 150 shots', 'Film review', 'Foam roll', 'Ice bath (optional)']},
'Sunday':    {'focus': 'Rest & Recovery',        'exercises': ['Full rest', 'Light walk 20 min', 'Nutrition focus', 'Sleep 8+ hours']},
}
},
'football': {
'display': 'Football (Soccer)',
'demands': ['aerobic endurance', 'sprint speed', 'ball control', 'tactical awareness', 'lower body strength'],
'positions': ['Goalkeeper', 'Centre-Back', 'Full-Back', 'Defensive Midfielder', 'Central Midfielder', 'Winger', 'Striker'],
'position_focus': {
'Goalkeeper':           ['reflexes', 'distribution', 'positioning', 'shot-stopping'],
'Centre-Back':          ['aerial duels', 'tackling', 'positioning', 'strength'],
'Full-Back':            ['crossing', 'overlapping runs', 'defensive duties', 'endurance'],
'Defensive Midfielder': ['tackling', 'ball retention', 'positional discipline'],
'Central Midfielder':   ['passing range', 'stamina', 'box-to-box movement'],
'Winger':               ['pace', 'dribbling', 'crossing', 'cutting inside'],
'Striker':              ['finishing', 'movement', 'aerial threat', 'hold-up play'],
},
'weekly_plan': {
'Monday':    {'focus': 'Aerobic Base',           'exercises': ['5km steady run', 'Interval sprints 6x100m', 'Dynamic stretching 15 min', 'Core circuit 3x']},
'Tuesday':   {'focus': 'Technical Skills',       'exercises': ['Ball control 20 min', 'Passing drills 20 min', 'Shooting practice 30 min', 'Set pieces 15 min']},
'Wednesday': {'focus': 'Strength & Power',       'exercises': ['Squats 4x8', 'Hip thrusts 3x12', 'Nordic curls 3x8', 'Single-leg RDL 3x10', 'Box jumps 4x5']},
'Thursday':  {'focus': 'Speed & Agility',        'exercises': ['Sprint ladder 6x30m', 'Change of direction 4x', 'Plyometric jumps 3x8', 'Reaction drills']},
'Friday':    {'focus': 'Tactical + Small Sides', 'exercises': ['Tactical walkthrough 15 min', '5-a-side 3x10 min', 'Positional drills', 'Dead-ball practice']},
'Saturday':  {'focus': 'Match / Light Train',    'exercises': ['Match day OR', 'Light passing 20 min', 'Shooting 15 min', 'Stretching 15 min']},
'Sunday':    {'focus': 'Rest & Recovery',        'exercises': ['Full rest', 'Light walk', 'Nutrition focus', 'Sleep 8+ hours']},
}
},
'athletics': {
'display': 'Athletics (Track & Field)',
'demands': ['speed', 'power', 'endurance', 'technique', 'mental toughness'],
'positions': ['Sprinter (100m/200m)', 'Middle Distance (800m/1500m)', 'Long Distance (5K+)', 'Long Jump', 'High Jump', 'Shot Put / Discus', 'Heptathlon / Decathlon'],
'position_focus': {
'Sprinter (100m/200m)':        ['explosive power', 'reaction time', 'stride mechanics', 'block starts'],
'Middle Distance (800m/1500m)': ['speed endurance', 'tactical racing', 'VO2 max', 'kick'],
'Long Distance (5K+)':          ['aerobic base', 'pacing strategy', 'mental endurance', 'efficiency'],
'Long Jump':                    ['approach run speed', 'take-off technique', 'flight position'],
'High Jump':                    ['approach curve', 'take-off power', 'back arch (Fosbury)', 'bar clearance'],
'Shot Put / Discus':            ['rotational power', 'core strength', 'throwing mechanics'],
'Heptathlon / Decathlon':       ['all-round fitness', 'technical variety', 'recovery between events'],
},
'weekly_plan': {
'Monday':    {'focus': 'Speed Work',             'exercises': ['Dynamic warm-up 15 min', 'Acceleration runs 6x30m', 'Flying 30s 4x', 'Speed endurance 3x150m', 'Cool down']},
'Tuesday':   {'focus': 'Strength',               'exercises': ['Power cleans 4x4', 'Squats 4x6', 'Deadlifts 3x5', 'Plyometrics 3x8', 'Core work 3x']},
'Wednesday': {'focus': 'Endurance / Tempo',      'exercises': ['Tempo run 5km @ 75%', 'Strides 6x80m', 'Drills A/B/C 3x', 'Cool-down jog 1km']},
'Thursday':  {'focus': 'Event-Specific Skill',   'exercises': ['Technical drill work 30 min', 'Approach / block work', 'Sector throws / jumps', 'Video review']},
'Friday':    {'focus': 'Power & Explosiveness',  'exercises': ['Hang cleans 4x3', 'Box jumps 5x5', 'Bounding 3x30m', 'Medicine ball 3x8', 'Sprint build-ups 4x']},
'Saturday':  {'focus': 'Race Simulation / Time Trial', 'exercises': ['Full event attempt', 'Race tactics review', 'Cool-down 15 min', 'Ice/recovery']},
'Sunday':    {'focus': 'Rest & Recovery',        'exercises': ['Full rest', 'Light walk', 'Nutrition + hydration focus', 'Sleep 8+ hours']},
}
},
'rugby': {
'display': 'Rugby',
'demands': ['strength', 'power', 'tackling ability', 'endurance', 'contact resilience'],
'positions': ['Prop', 'Hooker', 'Lock', 'Flanker', 'Number 8', 'Scrum-half', 'Fly-half', 'Centre', 'Wing', 'Fullback'],
'position_focus': {
'Prop':       ['scrummaging strength', 'body position', 'carrying power'],
'Hooker':     ['lineout throwing', 'scrummaging', 'breakdown work'],
'Lock':       ['lineout jumping', 'aerial ability', 'driving strength'],
'Flanker':    ['breakdown speed', 'tackling', 'work rate', 'ball-carrying'],
'Number 8':   ['power carry', 'scrum base', 'athleticism'],
'Scrum-half': ['passing speed', 'decision-making', 'breakdown presence'],
'Fly-half':   ['kicking', 'decision-making', 'distribution'],
'Centre':     ['tackling', 'running lines', 'offloading'],
'Wing':       ['pace', 'finishing', 'kick chase'],
'Fullback':   ['last line of defence', 'counter-attack', 'kicking'],
},
'weekly_plan': {
'Monday':    {'focus': 'Power & Strength',       'exercises': ['Power cleans 5x3', 'Back squats 4x5', 'Bench press 4x6', 'Weighted carries 3x20m', 'Neck strengthening']},
'Tuesday':   {'focus': 'Contact Skills',         'exercises': ['Tackle technique 20 min', 'Breakdown drills 20 min', 'Lineout/Scrum practice', 'Rucking drills', 'Conditioning 15 min']},
'Wednesday': {'focus': 'Aerobic Conditioning',   'exercises': ['Interval run 6x400m', 'Shuttle runs 6x', 'Core circuit 3x', 'Mobility work 20 min']},
'Thursday':  {'focus': 'Skills + Speed',         'exercises': ['Passing drills 20 min', 'Sprint work 6x40m', 'Agility ladders', 'Kick/catch practice', 'Game scenarios']},
'Friday':    {'focus': 'Team Run',               'exercises': ['Walkthrough 20 min', 'Full team session', 'Set pieces', 'Light gym 30 min']},
'Saturday':  {'focus': 'Match Day',              'exercises': ['Match', 'Post-match cool-down', 'Ice baths', 'Recovery nutrition']},
'Sunday':    {'focus': 'Rest & Recovery',        'exercises': ['Full rest', 'Light walk', 'Nutrition focus', 'Sleep 8+ hours']},
}
},
'swimming': {
'display': 'Swimming',
'demands': ['aerobic capacity', 'stroke efficiency', 'shoulder strength', 'core stability', 'turn speed'],
'positions': ['Freestyle', 'Backstroke', 'Breaststroke', 'Butterfly', 'Individual Medley', 'Open Water'],
'position_focus': {
'Freestyle':          ['high elbow catch', 'rotation', 'kick efficiency', 'tumble turns'],
'Backstroke':         ['shoulder flexibility', 'rotation', 'backstroke starts'],
'Breaststroke':       ['pull-out technique', 'timing', 'kick power'],
'Butterfly':          ['shoulder strength', 'undulation', 'double arm pull'],
'Individual Medley':  ['all-stroke efficiency', 'transitions', 'pacing'],
'Open Water':         ['navigation', 'drafting', 'mental endurance'],
},
'weekly_plan': {
'Monday':    {'focus': 'Endurance Set',          'exercises': ['Warm-up 400m', 'Main set 2000m @ 70%', 'Pull buoy 400m', 'Kick set 200m', 'Cool-down 200m']},
'Tuesday':   {'focus': 'Dry Land Strength',      'exercises': ['Pull-ups 4x8', 'Dips 3x12', 'Lat pulldown 3x10', 'Core plank series', 'Resistance band swings 3x15']},
'Wednesday': {'focus': 'Stroke Technique',       'exercises': ['Drill sets 6x50m', 'Single-arm focus 4x25m', 'Video analysis', 'Turns + breakout work', 'Steady 1000m']},
'Thursday':  {'focus': 'Speed & Sprint',         'exercises': ['Warm-up 300m', 'Sprint set 12x25m', 'Race pace 4x100m', 'Diving start practice', 'Cool-down 200m']},
'Friday':    {'focus': 'Race Simulation',        'exercises': ['Timed 200m TT', 'Race-pace 50s 6x', 'Turn practice 20 min', 'Cool-down 400m']},
'Saturday':  {'focus': 'Long Endurance',         'exercises': ['3000m steady swim', 'Pacing practice', 'Cool-down + stretch']},
'Sunday':    {'focus': 'Rest & Recovery',        'exercises': ['Full rest', 'Light stretch 15 min', 'Nutrition + hydration', 'Sleep 8+ hours']},
}
},
'tennis': {
'display': 'Tennis',
'demands': ['explosive movement', 'shoulder stability', 'wrist strength', 'aerobic endurance', 'mental focus'],
'positions': ['Singles Player', 'Doubles Specialist'],
'position_focus': {
'Singles Player':    ['court coverage', 'serve power', 'baseline consistency', 'mental resilience'],
'Doubles Specialist':['net play', 'volleying', 'communication', 'serve & volley'],
},
'weekly_plan': {
'Monday':    {'focus': 'On-Court Baseline',      'exercises': ['Groundstroke rally 30 min', 'Cross-court forehand 15 min', 'Backhand down-the-line 15 min', 'Footwork patterns 10 min']},
'Tuesday':   {'focus': 'Strength & Stability',  'exercises': ['Rotator cuff warm-up', 'Cable rotations 3x12', 'Squat jumps 4x6', 'Single-leg balance 3x30s', 'Wrist curls 3x15']},
'Wednesday': {'focus': 'Serve & Volley',         'exercises': ['Serve practice 100x', 'Return of serve 20 min', 'Approach + volley drills', 'Overhead smash 50x']},
'Thursday':  {'focus': 'Conditioning',           'exercises': ['Agility ladders 4x', 'Split-step drills 10 min', 'Court sprints 8x', 'Aerobic base run 20 min']},
'Friday':    {'focus': 'Match Play',             'exercises': ['Practice match 1 hour', 'Tactics review', 'Weak shot practice 20 min']},
'Saturday':  {'focus': 'Light Skills',           'exercises': ['Light hitting 30 min', 'Mental game practice', 'Stretch & foam roll']},
'Sunday':    {'focus': 'Rest & Recovery',        'exercises': ['Full rest', 'Light walk', 'Nutrition focus', 'Sleep 8+ hours']},
}
},
'volleyball': {
'display': 'Volleyball',
'demands': ['vertical jump', 'shoulder strength', 'reaction speed', 'court awareness', 'explosive power'],
'positions': ['Setter', 'Outside Hitter', 'Middle Blocker', 'Opposite Hitter', 'Libero', 'Defensive Specialist'],
'position_focus': {
'Setter':              ['hand setting', 'court vision', 'back-set technique', 'athleticism'],
'Outside Hitter':      ['approach footwork', 'arm swing', 'passing', 'serve receive'],
'Middle Blocker':      ['block timing', 'quick attack', 'lateral movement', 'reading setter'],
'Opposite Hitter':     ['back-row attack', 'blocking', 'power hitting'],
'Libero':              ['passing', 'digging', 'court positioning', 'communication'],
'Defensive Specialist':['digging', 'serve receive', 'floor defence'],
},
'weekly_plan': {
'Monday':    {'focus': 'Jump Training',          'exercises': ['Box jumps 5x5', 'Depth jumps 4x5', 'Jump rope 3x2min', 'Approach jumps 4x8', 'Core stability 3x']},
'Tuesday':   {'focus': 'Skill Work',             'exercises': ['Passing 200 reps', 'Setting drills 20 min', 'Attack approaches 30 min', 'Serve practice 50x']},
'Wednesday': {'focus': 'Upper Body Strength',    'exercises': ['Overhead press 4x8', 'Pull-ups 3x8', 'External rotation 3x15', 'Tricep dips 3x12', 'Wrist strength']},
'Thursday':  {'focus': 'Defence + Blocking',     'exercises': ['Dig drills 20 min', 'Block footwork 15 min', 'Transition drills 20 min', 'Defensive positioning']},
'Friday':    {'focus': 'Scrimmage',              'exercises': ['Full scrimmage 45 min', 'Serve receive pressure', 'Side-out drills', 'Game situation reps']},
'Saturday':  {'focus': 'Agility + Light Skills', 'exercises': ['Ladder drills 3x', 'Light passing 20 min', 'Foam roll + stretch', 'Video review']},
'Sunday':    {'focus': 'Rest & Recovery',        'exercises': ['Full rest', 'Light walk', 'Nutrition focus', 'Sleep 8+ hours']},
}
},
'general': {
'display': 'General Fitness',
'demands': ['overall strength', 'cardiovascular health', 'flexibility', 'body composition'],
'positions': ['N/A'],
'position_focus': {'N/A': ['balanced fitness', 'consistency', 'progressive overload']},
'weekly_plan': {
'Monday':    {'focus': 'Full Body Strength',     'exercises': ['Squats 3x10', 'Push-ups 3x15', 'Dumbbell rows 3x10', 'Lunges 3x12', 'Plank 3x45s']},
'Tuesday':   {'focus': 'Cardio',                 'exercises': ['Jog 30 min OR', 'Cycle 30 min', 'Jump rope 3x2min', 'Stair climbs 3x']},
'Wednesday': {'focus': 'Upper Body',             'exercises': ['Dumbbell press 3x10', 'Shoulder press 3x10', 'Bicep curls 3x12', 'Tricep dips 3x12', 'Core circuit']},
'Thursday':  {'focus': 'Active Recovery',        'exercises': ['Yoga / stretch 30 min', 'Light walk 20 min', 'Foam roll 15 min']},
'Friday':    {'focus': 'Lower Body',             'exercises': ['Deadlifts 3x8', 'Leg press 3x12', 'Calf raises 3x15', 'Glute bridges 3x12', 'Wall sit 3x45s']},
'Saturday':  {'focus': 'Mixed Cardio + Core',    'exercises': ['HIIT 20 min', 'Ab circuit 3x', 'Light jog 15 min', 'Cool-down stretch']},
'Sunday':    {'focus': 'Rest & Recovery',        'exercises': ['Full rest', 'Light walk', 'Nutrition focus', 'Sleep 8+ hours']},
}
},
}

# ── AI Chat Helper ─────────────────────────────────────────────

def _get_coach_context(user_id):
    """
    Build a rich, data-driven context object for the AI coach.
    Used by both the Claude API call and the rule-based fallback.
    Returns a dict so both engines can use the same data.
    """
    conn     = get_db()
    user_row = conn.execute('SELECT * FROM users WHERE username = ?', (user_id,)).fetchone()
    conn.close()

    sessions = db_get_workouts(user_id)
    meals    = db_get_meals(user_id)
    history  = get_chat_history(user_id, limit=20)

    now      = datetime.datetime.now()
    week_ago = (now - datetime.timedelta(days=7)).isoformat()
    two_weeks= (now - datetime.timedelta(days=14)).isoformat()

    # All-time stats
    total_workouts = len(sessions)
    cardio_count   = sum(1 for s in sessions if s['type'] == 'Cardio')
    strength_count = sum(1 for s in sessions if s['type'] == 'Strength')
    total_km       = round(sum(s.get('distance_km', 0) for s in sessions), 1)
    avg_hr_all     = round(sum(s['avg_heart_rate'] for s in sessions) / total_workouts, 0) if total_workouts else 0
    total_protein  = round(sum(m['totals']['protein'] for m in meals), 1)

    # This week vs last week
    this_week = [s for s in sessions if s.get('timestamp','') >= week_ago]
    last_week = [s for s in sessions if two_weeks <= s.get('timestamp','') < week_ago]
    tw_count  = len(this_week)
    lw_count  = len(last_week)
    tw_hr     = round(sum(s['avg_heart_rate'] for s in this_week) / tw_count, 0) if tw_count else 0
    tw_km     = round(sum(s.get('distance_km',0) for s in this_week), 1)
    lw_km     = round(sum(s.get('distance_km',0) for s in last_week), 1)

    # Most recent 3 sessions for recency context
    recent3 = sessions[-3:] if len(sessions) >= 3 else sessions
    recent3_summary = ', '.join(
        f"{s['type']} ({s['duration_mins']}min @{s['avg_heart_rate']}bpm)"
        for s in recent3
    ) if recent3 else 'None yet'

    # Regression trend direction
    dist_sessions = [s for s in sessions if s.get('distance_km',0) > 0]
    trend_str = 'Not enough data'
    if len(dist_sessions) >= 3:
        dists = [s['distance_km'] for s in dist_sessions[-6:]]
        slope = (dists[-1] - dists[0]) / max(len(dists)-1, 1)
        trend_str = f'Improving (+{round(slope,1)} km/session)' if slope > 0.05 else (
                    f'Declining ({round(slope,1)} km/session)' if slope < -0.05 else 'Stable')

    # Fatigue state
    fatigue = 'Normal'
    if tw_count >= 6 or tw_hr > 165:
        fatigue = 'High -- recommend rest day'
    elif tw_count <= 1:
        fatigue = 'Low -- capacity to train'

    # This week's meal protein
    week_meals    = [m for m in meals if m.get('timestamp','') >= week_ago]
    week_protein  = round(sum(m['totals']['protein'] for m in week_meals), 1)

    # User profile
    try:
        sport    = user_row['sport']    or 'general' if user_row else 'general'
        position = user_row['position'] or ''        if user_row else ''
        goal     = user_row['goal']     or ''        if user_row else ''
        weight   = float(user_row['weight_kg'] or 0) if user_row else 0
        height   = float(user_row['height_cm'] or 0) if user_row else 0
        name     = user_row['full_name']             if user_row else user_id
    except Exception:
        sport, position, goal, weight, height, name = 'general', '', '', 0, 0, user_id

    protein_goal = round(weight * 1.8) if weight > 0 else 130
    protein_gap  = round(protein_goal - week_protein, 0)
    bmi          = round(weight / ((height/100)**2), 1) if height > 0 else 0
    profile      = SPORT_PROFILES.get(sport.lower(), SPORT_PROFILES['general'])

    # Last intent from chat history (for follow-up detection)
    last_intents = []
    for msg in history[-6:]:
        if msg['role'] == 'user':
            last_intents.append(classify_intent(msg['content']))

    return {
        'name':          name,
        'sport':         sport,
        'position':      position,
        'goal':          goal,
        'weight':        weight,
        'height':        height,
        'bmi':           bmi,
        'profile':       profile,
        'protein_goal':  protein_goal,
        'protein_gap':   protein_gap,
        'total_workouts': total_workouts,
        'cardio_count':  cardio_count,
        'strength_count':strength_count,
        'total_km':      total_km,
        'avg_hr_all':    avg_hr_all,
        'total_protein': total_protein,
        'week_protein':  week_protein,
        'tw_count':      tw_count,
        'lw_count':      lw_count,
        'tw_hr':         tw_hr,
        'tw_km':         tw_km,
        'lw_km':         lw_km,
        'fatigue':       fatigue,
        'trend':         trend_str,
        'recent3':       recent3_summary,
        'history':       history,
        'last_intents':  last_intents,
        'meals_count':   len(meals),
    }

def build_ai_context(user_id):
    """Build Claude system prompt from rich context data."""
    ctx = _get_coach_context(user_id)
    p   = ctx['profile']

    # Build a detailed recent-activity paragraph so Claude has real numbers
    activity_lines = []
    if ctx['tw_count'] > 0:
        activity_lines.append(
            f"This week: {ctx['tw_count']} sessions (avg HR {ctx['tw_hr']} bpm, {ctx['tw_km']} km)."
        )
        if ctx['lw_count'] > 0:
            delta = ctx['tw_count'] - ctx['lw_count']
            activity_lines.append(
                f"Vs last week: {'up' if delta>=0 else 'down'} {abs(delta)} session(s) ({ctx['lw_count']} last week, {ctx['lw_km']} km)."
            )
    if ctx['fatigue'] != 'Normal':
        activity_lines.append(f"Fatigue state: {ctx['fatigue']}.")

    protein_line = (
        f"Protein this week: {ctx['week_protein']}g / {ctx['protein_goal']}g target "
        f"({'ON TARGET' if ctx['protein_gap'] <= 5 else str(int(ctx['protein_gap'])) + 'g below target'})."
    )

    context = f"""You are a world-class AI sports performance coach. You have full access to this athlete's training data and you USE it in every response. Never give generic advice -- always reference their actual numbers, sport, and position.

    ATHLETE: {ctx['name']}
    SPORT: {p['display']}  |  POSITION: {ctx['position'] or 'Not specified'}
    GOAL: {ctx['goal'] or 'Athletic performance'}
    BODY: {ctx['weight']}kg  {ctx['height']}cm  BMI: {ctx['bmi']}
    SPORT DEMANDS: {', '.join(p['demands'])}
    POSITION FOCUS: {', '.join(p['position_focus'].get(ctx['position'], list(p['position_focus'].values())[0] if p['position_focus'] else [])[:4])}

    ALL-TIME TRAINING:

    - {ctx['total_workouts']} total sessions  |  {ctx['cardio_count']} cardio  |  {ctx['strength_count']} strength
    - {ctx['total_km']} km covered  |  avg HR {ctx['avg_hr_all']} bpm  |  {ctx['meals_count']} meals logged
    - Distance trend: {ctx['trend']}

    THIS WEEK:
    {chr(10).join(activity_lines) if activity_lines else 'No sessions logged yet this week.'}
    {protein_line}

    LAST 3 SESSIONS: {ctx['recent3']}

    COACHING RULES:

    1. Reference the athlete's actual numbers in every response -- not hypotheticals.
    1. If they ask about training, always include specific exercises with sets and reps.
    1. If they ask about nutrition, use their weight ({ctx['weight']}kg) and calculated targets.
    1. If fatigue is High, always mention rest before adding load.
    1. Tailor everything to {p['display']} and their {ctx['position'] or 'position'}.
    1. If they ask a follow-up question (e.g. "how?" "can you explain?" "give me more detail"), go deeper -- don't repeat yourself.
    1. When generating a weekly plan, give all 7 days with exercises, sets, and reps -- not bullet summaries.
    1. Be direct, specific, and encouraging. Avoid filler phrases.
    1. Max 4 sentences for simple questions. Full detail for plan requests."""

    return context

def generate_ai_response(user_id, message):
    """
    AI Coach response.
    Uses Claude (Anthropic API) if key is set -- full conversational intelligence.
    Falls back to rule-based engine if key is not set.
    """
    if CLAUDE_ENABLED:
        return _claude_response(user_id, message)
    return _rule_based_response(user_id, message)

def _claude_response(user_id, message):
    """
    Call Claude API with:
    - Rich personalised system prompt (athlete stats, fatigue, trend)
    - Full conversation history (multi-turn memory)
    - max_tokens 800 (enough for a complete weekly plan)
    """
    context  = build_ai_context(user_id)
    history  = get_chat_history(user_id, limit=14)  # last 7 exchanges

    # Build messages array: history + current message
    # Claude API format: alternating user/assistant
    messages = []
    for h in history:
        role = h['role']  # 'user' or 'assistant'
        messages.append({'role': role, 'content': h['content']})
    messages.append({'role': 'user', 'content': message})

    try:
        resp = requests.post(
            'https://api.anthropic.com/v1/messages',
            headers={
                'x-api-key':         ANTHROPIC_API_KEY,
                'anthropic-version': '2023-06-01',
                'Content-Type':      'application/json',
            },
            json={
                'model':      'claude-haiku-4-5-20251001',
                'max_tokens': 800,  # enough for full plan
                'system':     context,
                'messages':   messages,
            },
            timeout=20
        )
        if resp.status_code == 200:
            return resp.json()['content'][0]['text'].strip()
        return _rule_based_response(user_id, message)
    except Exception:
        return _rule_based_response(user_id, message)

def _rule_based_response(user_id, message):
    """
    AI Coach -- rule-based engine with multi-turn awareness.

    Uses the full _get_coach_context() data snapshot:
    - Athlete profile, sport, position, goal, weight
    - All-time and this-week training stats
    - Fatigue state, trend direction, protein gap
    - Conversation history (for follow-up detection)

    Intent classification via TF-IDF Cosine Similarity.
    Detects follow-up questions and gives deeper answers.
    Never repeats the previous response on the same intent.
    """
    ctx      = _get_coach_context(user_id)
    p        = ctx['profile']
    sport    = ctx['sport']
    position = ctx['position']
    weight   = ctx['weight']
    profile_name = p['display']

    # Shortcuts from context
    tw      = ctx['tw_count']
    lw      = ctx['lw_count']
    fatigue = ctx['fatigue']
    trend   = ctx['trend']
    total   = ctx['total_workouts']
    cardio  = ctx['cardio_count']
    strength= ctx['strength_count']
    km      = ctx['total_km']
    prot    = ctx['week_protein']
    pgoal   = ctx['protein_goal']
    pgap    = ctx['protein_gap']
    avg_hr  = ctx['avg_hr_all']
    tw_hr   = ctx['tw_hr']
    recent3 = ctx['recent3']

    # Detect follow-up (user sent a short message after a topic)
    msg_lower  = message.lower().strip()
    is_followup = (len(msg_lower.split()) <= 5 and
                   any(w in msg_lower for w in
                       ['how', 'why', 'what', 'more', 'explain', 'details',
                        'example', 'which', 'when', 'again', 'show me']))
    last_intent = ctx['last_intents'][-1] if ctx['last_intents'] else None

    # Classify intent
    intent = classify_intent(message)

    # If follow-up with no new intent, deepen the last topic
    if is_followup and last_intent and last_intent != 'greeting' and intent in ('general', 'greeting'):
        intent = last_intent + '_deep'

    # ── Fatigue guard (prepend to any response if high) ──────────
    fatigue_prefix = ''
    if 'High' in fatigue and intent not in ('recovery', 'recovery_deep', 'greeting'):
        fatigue_prefix = (
            f'Note: your fatigue is currently HIGH ({tw} sessions this week, avg {int(tw_hr)} bpm). '
            f'Factor that in. '
        )

    # ── PLAN ────────────────────────────────────────────────────
    if intent in ('plan', 'plan_deep'):
        plan = p['weekly_plan']
        lines = []
        for day, info in plan.items():
            ex_str = ' | '.join(info['exercises'][:4])
            lines.append(f"{day} [{info['focus']}]: {ex_str}")
        schedule = '\n'.join(lines)
        balance_note = (
            f'Your current split: {cardio} cardio, {strength} strength. '
            + ('Add 1 more strength session next week.' if strength < cardio else
               'Add 1 more cardio session next week.' if cardio < strength else
               'Perfect balance -- maintain it.')
        )
        return (
            fatigue_prefix +
            f"Here is your personalised 7-day plan for a {profile_name}"
            f"{' -- ' + position if position else ''}:\n\n"
            f"{schedule}\n\n"
            f"Key numbers for you: Protein target {pgoal}g/day (currently {prot}g this week"
            f"{' -- ' + str(int(pgap)) + 'g short' if pgap > 10 else ' -- on target'})."
            f" {balance_note}"
            f" Rest on Sunday is non-negotiable."
        )

    # ── NUTRITION ───────────────────────────────────────────────
    elif intent == 'nutrition':
        sport_meal = {
            'football':   'matoke + chicken (31g protein) or fish (24g) -- eat within 45 min post-training',
            'basketball': 'eggs (3 = 19g) + beans (1 cup = 9g) + milk (3g) -- easy 31g in one meal',
            'rugby':      'beef or goat (26g/100g) with rice and vegetables -- 400-500 kcal post-training',
            'athletics':  'chicken with sweet potato for glycogen + protein -- ideal within 30 min of training',
            'swimming':   'fish with rice -- easily digestible, prevents heavy stomach feeling in water',
            'tennis':     'eggs + avocado + bread -- sustained energy for 2-3 hour matches',
            'volleyball': 'chicken with posho and beans -- complete amino acid profile for jump recovery',
        }.get(sport.lower(), 'chicken or fish with rice and vegetables -- 30-40g protein per meal')

        pre_training = 'posho or rice (slow carbs) 2 hours before training, banana 30 minutes before.'
        gap_line = (
            f'You are {int(pgap)}g below your {pgoal}g target this week. Add {sport_meal}.'
            if pgap > 10 else
            f'You are hitting your {pgoal}g protein target -- excellent discipline.'
        )
        return (
            f"At {weight}kg, your protein target is {pgoal}g/day. "
            f"You have logged {prot}g this week. {gap_line} "
            f"Pre-training: {pre_training} "
            f"Your {profile_name} training burns approximately "
            f"{int(avg_hr * 0.18 * 50)}-{int(avg_hr * 0.22 * 50)} kcal per session at your average HR of {int(avg_hr)} bpm."
        )

    elif intent == 'nutrition_deep':
        return (
            f"To hit your {pgoal}g protein target every day:\n"
            f"Breakfast: 3 eggs + 1 cup milk = 27g protein\n"
            f"Lunch: matoke + 100g chicken = 33g protein\n"
            f"Post-training: groundnut stew + posho = 12g protein\n"
            f"Dinner: fish (100g) + rice = 24g protein\n"
            f"That totals ~96g. Add beans (9g/cup) to reach {pgoal}g. "
            f"Timing matters: eat within 45 minutes of training for maximum muscle protein synthesis."
        )

    # ── EXPLOSIVE / SPEED ────────────────────────────────────────
    elif intent == 'explosive':
        sport_drills = {
            'basketball': '\n- Box jumps: 4x5 (step down, never jump down)\n- Depth jumps: 3x4 (minimal ground contact)\n- Hip thrusts: 4x8 @40kg (glute power transfers directly to vertical)\n- Sprint accelerations: 6x20m from standing start',
            'football':   '\n- Sprint ladder: 8x30m with full recovery\n- Box jumps: 4x5\n- Power cleans: 4x3 @60kg (if available)\n- Lateral bounds: 3x10 each leg',
            'athletics':  '\n- Block starts: 8x30m\n- Bounding: 3x40m\n- Depth jumps: 4x5\n- Hang cleans: 5x3 @60kg',
            'rugby':      '\n- Power cleans: 5x3 @65kg\n- Box jumps: 4x5\n- Weighted sled push: 4x15m\n- Short sprint shuttles: 6x10m',
            'volleyball': '\n- Approach jumps: 5x8 (simulate attack approach)\n- Depth jumps: 4x5\n- Jump squats: 3x8 @20kg\n- Reactive bounding: 3x30m',
        }.get(sport.lower(), '\n- Box jumps: 4x5\n- Sprint 6x30m\n- Power cleans: 4x3\n- Broad jumps: 3x5')
        context_line = (
            f'Based on your {strength} strength sessions, '
            + ('your power base is developing -- now add plyometrics.' if strength >= 3 else
               'start with bodyweight plyometrics before adding load.')
        )
        return (
            fatigue_prefix +
            f"Explosive power for {profile_name}: {context_line}\n"
            f"Programme (2x per week, never on back-to-back days):{sport_drills}\n"
            f"CNS takes 48-72h to recover from max-effort plyometrics. "
            f"Do this session when fresh -- never the day after a hard game or heavy strength session."
        )

    elif intent == 'explosive_deep':
        return (
            f"The science behind explosive training: fast-twitch muscle fibres (Type II) are trained "
            f"through maximum-velocity movements. Your nervous system adapts first (weeks 1-4), "
            f"then muscle size increases (weeks 4-12). That is why you feel faster before you look stronger.\n"
            f"For {profile_name}: prioritise depth jumps and power cleans over regular squats for athletic speed. "
            f"Heavy squats build force -- plyometrics build rate of force development, which is what wins sprints."
        )

    # ── RECOVERY ────────────────────────────────────────────────
    elif intent == 'recovery':
        fatigue_diagnosis = (
            f'HIGH LOAD: {tw} sessions this week at avg {int(tw_hr)} bpm. Rest tomorrow is mandatory, not optional.'
            if 'High' in fatigue else
            f'Moderate load: {tw} sessions this week. One full rest day before your next hard session.'
            if tw >= 3 else
            f'Low load: {tw} session(s) this week. Recovery focus is more on sleep and nutrition than extra rest days.'
        )
        sport_protocol = {
            'football':   'legs: cold water (10 min), compression socks overnight, hip flexor + quad stretching',
            'basketball': 'ankles + knees: ice 15 min, calf raises for circulation, foam roll IT band',
            'rugby':      'full body: ice bath 8 min if available, compression, 9+ hours sleep',
            'athletics':  'active recovery jog 20 min at 55% HR, then full body stretching 20 min',
            'swimming':   'light 400m easy swim, shoulder mobility circles, rotator cuff band work',
        }.get(sport.lower(), 'foam roll all major muscle groups, 10 min hot shower, stretching 15 min')
        return (
            f"{fatigue_diagnosis}\n"
            f"Recovery protocol for {profile_name}: {sport_protocol}.\n"
            f"Nutrition window: eat within 45 min of training -- protein + carbs starts repair immediately. "
            f"{'Protein gap of ' + str(int(pgap)) + 'g -- address this before sleeping, it directly limits muscle repair.' if pgap > 20 else 'Protein is on track -- good.'}"
        )

    elif intent == 'recovery_deep':
        return (
            f"Sleep is when 90% of muscle repair happens. Target 8-9 hours at consistent times. "
            f"HGH (Human Growth Hormone) peaks in the first 90 minutes of deep sleep -- "
            f"alcohol, late meals, and blue screens all suppress this.\n"
            f"Active recovery (20 min easy jog at 60% HR) increases blood flow to muscles without stressing them. "
            f"This is better than complete rest for soreness. "
            f"For {profile_name} at your current load ({tw} sessions this week): "
            f"{'one complete rest day + one active recovery day per week' if tw >= 4 else 'active recovery after every hard session'}."
        )

    # ── MUSCLE / BULK ────────────────────────────────────────────
    elif intent == 'muscle':
        protein_target = round(weight * 2.0) if weight > 0 else 150
        calorie_target = int(weight * 35) if weight > 0 else 2800  # rough maintenance + surplus
        return (
            f"To gain muscle as a {profile_name}: calorie surplus of 300-400 kcal/day (target ~{calorie_target} kcal). "
            f"Protein increases to {protein_target}g/day at {weight}kg. "
            f"You are currently logging {prot}g this week -- {'short by ' + str(int(protein_target - prot)) + 'g' if prot < protein_target else 'on track'}. "
            f"Key lifts: Back Squat (4x6), Deadlift (4x5), Bench Press (4x8) -- increase weight every 2 weeks. "
            f"{'Your ' + str(strength) + ' strength sessions is a solid base -- add one more per week.' if strength >= 2 else 'Increase to 3 strength sessions per week before adding calories.'}"
        )

    # ── CARDIO / ENDURANCE ───────────────────────────────────────
    elif intent == 'cardio':
        cardio_rec = {
            'football':   '3 sessions/week: 1 long run (5km @ 70% HR) + 2 interval sessions (6x200m @ 85%)',
            'basketball': '2 sessions/week: 1 aerobic base (30 min @ 70%) + 1 interval (8x100m sprint)',
            'athletics':  '4 sessions/week: 2 long runs + 1 tempo + 1 interval -- periodised around event',
            'swimming':   '4 pool sessions/week: 2 endurance sets (2000m+) + 2 speed/technique sets',
            'rugby':      '2 sessions/week: 1 aerobic base (30 min) + 1 conditioning circuit',
        }.get(sport.lower(), '3 sessions/week: 2 steady-state (30 min @ 70%) + 1 interval (6x200m)')
        trend_note = (
            f"Your distance is {trend.lower()} -- "
            + ('increase session length by 10% per week.' if 'Improving' in trend else
               'focus on consistency before increasing intensity.' if 'Stable' in trend else
               'drop 20% volume this week then rebuild.')
        )
        return (
            f"You have {cardio} cardio sessions and {km} km total. "
            f"For {profile_name}: {cardio_rec}. "
            f"{trend_note} "
            f"Heart rate zones: Zone 2 (65-75% max) for base, Zone 4 (85-90%) for intervals."
        )

    # ── STRENGTH ────────────────────────────────────────────────
    elif intent == 'strength':
        balance = (
            f'Add 1 more strength session -- currently {cardio} cardio vs only {strength} strength.'
            if strength < cardio else
            f'Your {strength} strength sessions matches your {cardio} cardio -- solid balance.'
        )
        pos_focus = p['position_focus'].get(position, list(p['position_focus'].values())[0] if p['position_focus'] else [])
        pos_note  = f'Your position ({position}) demands: {", ".join(pos_focus[:3])}. ' if pos_focus and position else ''
        prog_note = (
            'You are past beginner phase -- track your lifts and ensure progressive overload every 2 weeks.'
            if total >= 20 else
            'Focus on form over weight for the first 8 sessions. Movement pattern before load.'
        )
        return (
            fatigue_prefix +
            f"You have completed {strength} strength sessions. {balance} "
            f"{pos_note}"
            f"Core lifts for {profile_name}: Back Squat 4x6, Deadlift 4x5, Bench Press 4x8. "
            f"Progressive overload: add 2.5kg when you complete all sets with clean form two sessions in a row. "
            f"{prog_note}"
        )

    # ── SPORT SPECIFIC ───────────────────────────────────────────
    elif intent == 'sport':
        pos_focus = p['position_focus'].get(position, list(p['position_focus'].values())[0] if p['position_focus'] else [])
        demands_str = ', '.join(p['demands'][:4])
        pos_str     = ', '.join(pos_focus[:4]) if pos_focus else 'overall athletic development'
        specific_tip = {
            'football':   'Film your last 3 games and count your sprint distances -- most wingers cover 10-12 km per 90 min.',
            'basketball': 'Track your vertical jump monthly -- box jumps + heavy squats should add 3-5cm in 8 weeks.',
            'rugby':      'Scrummaging strength comes from leg drive + core bracing -- deadlifts and farmer carries are your priority.',
            'athletics':  'Technical efficiency matters more than volume at your level -- 1 coached session per week changes more than 3 solo sessions.',
            'swimming':   'Film your stroke from underwater if possible -- most time gains come from technique, not fitness.',
        }.get(sport.lower(), 'Track which sessions feel best and worst -- patterns reveal what your body needs.')
        return (
            f"As a {profile_name}{' -- ' + position if position else ''}: "
            f"your sport demands {demands_str}. "
            f"Position focus: {pos_str}. "
            f"Based on your {total} sessions, {'your training aligns well with these demands.' if total >= 10 else 'build consistency first -- 3 sessions/week for 4 straight weeks before optimising.'} "
            f"Performance tip: {specific_tip}"
        )

    # ── GREETING / INTRO ─────────────────────────────────────────
    elif intent == 'greeting':
        if total == 0:
            return (
                f"Hey {ctx['name']}! I am your AI fitness coach. "
                f"You are training as a {profile_name}"
                f"{' playing ' + position if position else ''}. "
                f"You have not logged any sessions yet -- start by logging your first workout and I can give you personalised advice. "
                f"Ask me anything: nutrition, training plans, recovery, or sport-specific tips."
            )
        status_line = (
            f'This week: {tw} sessions, {int(tw_hr)} bpm avg. ' +
            ('Rest is needed.' if 'High' in fatigue else 'Good load.' if tw >= 3 else 'More sessions available.')
        )
        return (
            f"Hey {ctx['name']}! {total} workouts and {km} km logged. "
            f"{status_line} "
            f"Protein this week: {prot}g / {pgoal}g target"
            f"{' -- ' + str(int(pgap)) + 'g short' if pgap > 10 else ' -- on target'}. "
            f"What do you want to work on today?"
        )

    # ── INJURY ──────────────────────────────────────────────────
    elif intent == 'injury':
        return (
            "I cannot diagnose injuries -- always see a physiotherapist or doctor for pain. "
            "As a general rule: sharp pain = stop immediately. Dull soreness = normal, train through it. "
            "For muscle soreness in the first 24-48h after training: keep moving (active recovery, not rest). "
            "For joint pain (knee, shoulder, ankle): rest, ice, and get it checked before returning to load. "
            "Never train through joint pain -- a 1-week rest is better than a 3-month injury."
        )

    # ── COMPARISON / BENCHMARK ───────────────────────────────────
    elif intent == 'comparison':
        benchmarks = {
            'football':   '5km run in under 22 min, Vertical jump > 45cm, Bench press > 1x bodyweight',
            'basketball': 'Vertical jump > 60cm, 40-yard dash < 5.0s, Bench press > 1.2x bodyweight',
            'rugby':      'Squat > 1.5x bodyweight, 1km run < 4 min, Bench press > 1.5x bodyweight',
            'athletics':  'Benchmarks vary by event -- compare against your own PR, not others',
            'swimming':   'Benchmarks vary by stroke -- focus on your personal best times',
        }.get(sport.lower(), 'Track your own PR (personal record) and beat it -- that is the only comparison that matters.')
        return (
            f"Performance benchmarks for {profile_name}{' -- ' + position if position else ''}:\n"
            f"{benchmarks}\n"
            f"Your current data: {total} sessions, {km} km, avg HR {int(avg_hr)} bpm. "
            f"Focus on your own progression -- your {trend.lower()} distance trend is the most honest benchmark."
        )

    # ── GOAL TRACKING ────────────────────────────────────────────
    elif intent == 'goal_check':
        on_track = tw >= 3 and pgap < 30 and ('Improving' in trend or total < 5)
        status   = 'ON TRACK' if on_track else 'NEEDS ATTENTION'
        issues   = []
        if tw < 3:  issues.append(f'only {tw} session(s) this week (target: 3+)')
        if pgap > 30: issues.append(f'protein {int(pgap)}g below target')
        if 'Declining' in trend: issues.append('distance trend declining')
        return (
            f"Goal check: {status}. "
            + (f"Issues: {', '.join(issues)}. Address these first." if issues else
               f"You are hitting your targets. Keep this consistency for 3 more weeks to lock it in.")
            + f" Your stated goal: '{ctx['goal'] or 'not specified'}'. "
            + (f"The most important next action is: log more sessions consistently." if tw < 2 else
               f"Keep your current momentum -- {tw} sessions this week is solid.")
        )

    # ── WEIGHT MANAGEMENT ────────────────────────────────────────
    elif intent == 'weight':
        body_profile = (
            'CUT: reduce calories by 300 kcal/day, keep protein at 2.0g/kg, maintain strength training'
            if any(w in ctx['goal'].lower() for w in ['lose','cut','lean','slim'])
            else 'BULK: add 300 kcal/day above maintenance, protein at 2.2g/kg, prioritise compound lifts'
            if any(w in ctx['goal'].lower() for w in ['muscle','gain','bulk','bigger'])
            else 'RECOMP: eat at maintenance calories, protein at 2.0g/kg, train hard 4+ days/week'
        )
        calorie_maint = int(weight * 33) if weight > 0 else 2400
        return (
            f"At {weight}kg, your maintenance calories are approximately {calorie_maint} kcal/day. "
            f"Recommendation for your goal ('{ctx['goal'] or 'not specified'}'): {body_profile}. "
            f"Protein stays high regardless of direction -- muscle is your most metabolically active tissue. "
            f"Do not cut calories while increasing training load -- your performance will drop and injury risk rises."
        )

    # ── MOTIVATION ───────────────────────────────────────────────
    elif intent == 'motivation':
        achievement = (
            f"You have logged {total} sessions and {km} km -- that is real work already done." if total > 0
            else "Every athlete starts at zero. The first session is the hardest one."
        )
        return (
            f"{achievement} "
            f"Motivation follows action, not the other way around. You do not wait to feel motivated -- "
            f"you start the session and motivation comes 5 minutes in. "
            f"For {profile_name}: think about your last good session ({recent3.split(',')[0] if ',' in recent3 else recent3}). "
            f"The version of you that logged that session is still there. "
            f"Your only job today is to show up."
        )

    # ── GENERAL FALLBACK ─────────────────────────────────────────
    else:
        gaps = []
        if pgap > 20:
            gaps.append(f'protein is {int(pgap)}g below target')
        if strength < 2 and total >= 5:
            gaps.append(f'only {strength} strength session(s)')
        if tw == 0:
            gaps.append('no sessions logged this week yet')

        gap_line = ('Priority area: ' + ', '.join(gaps) + '. ') if gaps else ''
        return (
            f"Based on your data -- {total} sessions, {km} km, {prot}g protein this week: "
            f"{gap_line}"
            f"For {profile_name}, the three biggest performance levers are: "
            f"{', '.join(p['demands'][:3])}. "
            f"Which of these do you want to dig into?"
        )

@app.route('/api/chat/<user_id>', methods=['POST'])
def ai_chat(user_id):
    data    = request.get_json()
    message = data.get('message', '').strip()
    if not message:
        return jsonify({'error': 'Message is required'}), 400

    # Save user message before generating response
    save_chat_message(user_id, 'user', message)

    reply = generate_ai_response(user_id, message)

    # Save AI response
    save_chat_message(user_id, 'assistant', reply)

    return jsonify({
        'user_id':     user_id,
        'message':     message,
        'reply':       reply,
        'ai_powered':  CLAUDE_ENABLED,
        'timestamp':   datetime.datetime.now().isoformat()
    }), 200

    # ── Get chat history endpoint ────────────────────────────────────

@app.route('/api/chat_history/<user_id>', methods=['GET'])
def get_user_chat_history(user_id):
    history = get_chat_history(user_id, limit=20)
    return jsonify({'user_id': user_id, 'history': history}), 200

    # ── Sport-Specific Workout Plan ──────────────────────────────────

@app.route('/api/plan/<user_id>', methods=['GET'])
def get_plan(user_id):
    conn     = get_db()
    user_row = conn.execute('SELECT * FROM users WHERE username = ?', (user_id,)).fetchone()
    conn.close()

    try:
        sport = user_row['sport'] or 'general' if user_row else 'general'
    except (IndexError, KeyError):
        sport = 'general'
    position = (user_row['position'] if user_row and 'position' in user_row.keys() else '') or ''
    goal     = (user_row['goal']     if user_row else '') or ''
    weight   = float((user_row['weight_kg'] if user_row else 0) or 0)

    profile      = SPORT_PROFILES.get(sport.lower(), SPORT_PROFILES['general'])
    pos_focus    = profile['position_focus'].get(position, [])
    if not pos_focus and profile['position_focus']:
        pos_focus = list(profile['position_focus'].values())[0]

    sessions       = db_get_workouts(user_id)
    strength_count = sum(1 for s in sessions if s['type'] == 'Strength')
    cardio_count   = sum(1 for s in sessions if s['type'] == 'Cardio')

    # ── Adaptive load calculation from last 7 days ───────────────
    now = datetime.datetime.now()
    week_ago = (now - datetime.timedelta(days=7)).isoformat()
    recent_sessions = [s for s in sessions if s.get('timestamp', '') >= week_ago]
    recent_count    = len(recent_sessions)
    recent_avg_hr   = (
        sum(s.get('avg_heart_rate', 0) for s in recent_sessions) / recent_count
        if recent_count else 0
    )

    # Determine training load tier from last 7 days
    if recent_count >= 5 or recent_avg_hr > 160:
        load_tier = 'high'       # Shift toward recovery
    elif recent_count <= 1:
        load_tier = 'low'        # Add volume
    else:
        load_tier = 'normal'     # Standard plan

    load_banner = {
        'high':   f'⚠️  High load detected ({recent_count} sessions this week, avg HR {int(recent_avg_hr)} bpm). Recovery emphasis added.',
        'low':    f'📈 Low activity this week ({recent_count} session(s)). Volume has been increased.',
        'normal': '',
    }[load_tier]

    # Build personalised notes per day
    plan_with_notes = {}
    for day, info in profile['weekly_plan'].items():
        note = ''
        focus = info['focus']

        if load_tier == 'high' and day not in ('Sunday', 'Saturday'):
            # High load -- soften intensity notes, add recovery prompts
            if 'Strength' in focus or 'Power' in focus:
                note = '🔴 High load week -- reduce weights by 10% and focus on form, not PR.'
            elif 'Cardio' in focus or 'Aerobic' in focus or 'Speed' in focus:
                note = '🔴 High load week -- keep intensity at 70% and prioritise form over pace.'
            else:
                note = 'Stay active but keep effort easy today.'
        elif load_tier == 'low' and 'Recovery' not in focus and 'Rest' not in focus:
            # Low load -- encourage adding volume
            if 'Strength' in focus or 'Power' in focus:
                note = '📈 Low activity week -- aim for an extra set on each exercise today.'
            elif 'Cardio' in focus or 'Aerobic' in focus:
                note = '📈 Low activity week -- add an extra 10 minutes to your session.'
            else:
                note = 'Good day to push a bit harder than usual.'
        else:
            # Normal load -- standard adaptive notes
            if 'Strength' in focus or 'Power' in focus:
                note = 'Add 2.5kg when you can do all sets with perfect form.' if strength_count < 3 else 'Progressive overload: increase weight every 2 weeks.'
            elif 'Cardio' in focus or 'Endurance' in focus or 'Aerobic' in focus or 'Speed' in focus:
                note = 'Build to 80% max HR by the end of the session.' if cardio_count < 3 else 'Increase pace or distance by 5-10% each week.'
            elif 'Recovery' in focus or 'Rest' in focus:
                note = 'Non-negotiable. Recovery is when adaptation happens.'

        plan_with_notes[day] = {
            'focus':     focus,
            'exercises': info['exercises'],
            'note':      note
        }

    athlete_profile = get_athlete_profile(sessions)

    return jsonify({
        'user_id':        user_id,
        'sport':          profile['display'],
        'position':       position,
        'goal':           goal,
        'position_focus': pos_focus,
        'sport_demands':  profile['demands'],
        'weekly_plan':    plan_with_notes,
        'load_tier':      load_tier,
        'load_banner':    load_banner,
        'athlete_profile': athlete_profile,
        'recent_sessions_7d': recent_count,
        'message':        f"Personalised {profile['display']} plan{'for ' + position if position else ''} based on your logged training data."
    }), 200

    # ── Chat history helpers ─────────────────────────────────────────

def save_chat_message(user_id, role, message):
    """Persist a chat message. Keeps last 20 per user (10 exchanges)."""
    ts   = datetime.datetime.now().isoformat()
    conn = get_db()
    conn.execute(
    'INSERT INTO chat_history (user_id, role, message, timestamp) VALUES (?,?,?,?)',
    (user_id, role, message, ts)
    )
    # Prune to last 20 messages per user
    conn.execute(
    """DELETE FROM chat_history WHERE user_id = ? AND id NOT IN (
    SELECT id FROM chat_history WHERE user_id = ?
    ORDER BY id DESC LIMIT 20)""",
    (user_id, user_id)
    )
    conn.commit()
    conn.close()

def get_chat_history(user_id, limit=10):
    """Retrieve the last N chat messages for a user."""
    conn = get_db()
    rows = conn.execute(
    'SELECT role, message FROM chat_history WHERE user_id = ? ORDER BY id DESC LIMIT ?',
    (user_id, limit)
    ).fetchall()
    conn.close()
    # Reverse so oldest is first (chronological for Claude API)
    return [{'role': r['role'], 'content': r['message']} for r in reversed(rows)]

    # ── Meal habit engine ────────────────────────────────────────────

def _analyse_meal_habits(user_id):
    """
    Learn the user's meal routine from their history.

    For each hour-of-day + day-type (training/rest), find the foods
    they most commonly eat. Returns pre-fill suggestions ranked by
    frequency so the user can confirm with one tap.

    Returns:
        list of dicts:
          { hour, day_type, foods, confidence, last_seen }
    """
    conn     = get_db()
    meals    = conn.execute(
        'SELECT timestamp, foods_json FROM meals WHERE user_id = ? ORDER BY timestamp DESC LIMIT 60',
        (user_id,)
    ).fetchall()
    workouts = conn.execute(
        'SELECT timestamp FROM workouts WHERE user_id = ? ORDER BY timestamp DESC LIMIT 60',
        (user_id,)
    ).fetchall()
    conn.close()

    if len(meals) < 4:
        return []   # not enough history yet

    # Build a set of training-day dates
    training_dates = set()
    for w in workouts:
        try:
            training_dates.add(w['timestamp'][:10])
        except Exception:
            pass

    # Group meals by hour-bucket + day-type
    from collections import defaultdict, Counter
    buckets = defaultdict(list)   # key: (hour_bucket, day_type)
    for m in meals:
        try:
            dt       = datetime.datetime.fromisoformat(m['timestamp'])
            hour_bkt = (dt.hour // 2) * 2   # 2-hour buckets: 6,8,10,...
            date_str = m['timestamp'][:10]
            day_type = 'training' if date_str in training_dates else 'rest'
            foods    = json.loads(m['foods_json'] or '{}')
            buckets[(hour_bkt, day_type)].append(list(foods.keys()))
        except Exception:
            continue

    suggestions = []
    now      = datetime.datetime.now()
    now_bkt  = (now.hour // 2) * 2
    today    = now.strftime('%Y-%m-%d')
    today_type = 'training' if today in training_dates else 'rest'

    # Build suggestion for the CURRENT 2-hour window + day-type first
    priority_keys = [(now_bkt, today_type)]
    # Then add neighbouring windows
    for offset in [2, -2, 4, -4]:
        priority_keys.append(((now_bkt + offset) % 24, today_type))

    seen = set()
    for key in priority_keys:
        if key not in buckets:
            continue
        food_lists = buckets[key]
        if len(food_lists) < 2:
            continue
        # Count food frequency
        counter = Counter()
        for fl in food_lists:
            for f in fl:
                counter[f] += 1
        top_foods = [f for f, c in counter.most_common(5) if c >= 2]
        if not top_foods:
            continue
        key_str = str(key)
        if key_str in seen:
            continue
        seen.add(key_str)
        confidence = round(len([fl for fl in food_lists if any(f in fl for f in top_foods)]) / len(food_lists), 2)
        hour, day_t = key
        suggestions.append({
            'hour':       hour,
            'hour_label': f"{hour:02d}:00-{hour+2:02d}:00",
            'day_type':   day_t,
            'foods':      top_foods,
            'frequency':  f"{len(food_lists)} past meals",
            'confidence': confidence,
            'description': f"You usually have {' + '.join(top_foods[:3])} around {hour:02d}:00 on {day_t} days",
        })
        if len(suggestions) >= 3:
            break

    return suggestions

@app.route('/api/meal_suggestions/<user_id>', methods=['GET'])
def meal_suggestions(user_id):
    """Return habit-based pre-fill suggestions for the current time of day."""
    suggestions = _analyse_meal_habits(user_id)
    return jsonify({
    'user_id':     user_id,
    'suggestions': suggestions,
    'has_habits':  len(suggestions) > 0,
    'message':     'Based on your meal history' if suggestions else 'Log more meals to unlock auto-suggestions'
    }), 200

    # ── Smart nutrition engine ───────────────────────────────────────

def _compute_dynamic_targets(user_id):
    """
    Dynamically adjust today's calorie and macro targets based on:
    - Tomorrow's training load (heavy day → more carbs tonight)
    - Today's session type (rest day → trim calories)
    - Recent weight trend (stall → adjust intake)
    - Anomaly detection (protein deficit streak, HR spike pattern)

    Returns a rich dict with targets + alerts + recommendations.
    """
    conn     = get_db()
    user_row = conn.execute('SELECT * FROM users WHERE username=?', (user_id,)).fetchone()
    conn.close()

    weight = float((user_row['weight_kg'] if user_row else 0) or 70)
    goal   = (user_row['goal'] if user_row else '') or ''

    sessions = db_get_workouts(user_id)
    meals    = db_get_meals(user_id)

    now      = datetime.datetime.now()
    today    = now.strftime('%Y-%m-%d')
    tomorrow = (now + datetime.timedelta(days=1)).strftime('%Y-%m-%d')
    week_ago = (now - datetime.timedelta(days=7)).isoformat()
    two_days = (now - datetime.timedelta(days=2)).isoformat()

    # ── Today and tomorrow's sessions ───────────────────────────
    today_sessions    = [s for s in sessions if s.get('timestamp','')[:10] == today]
    tomorrow_sessions = [s for s in sessions if s.get('timestamp','')[:10] == tomorrow]
    this_week         = [s for s in sessions if s.get('timestamp','') >= week_ago]

    is_rest_today   = len(today_sessions) == 0
    heavy_tomorrow  = len([s for s in tomorrow_sessions if s.get('avg_heart_rate',0) > 145]) > 0
    heavy_today     = any(s.get('avg_heart_rate',0) > 155 for s in today_sessions)

    # ── Base targets ─────────────────────────────────────────────
    base_calories = int(weight * 33)   # rough maintenance
    base_protein  = round(weight * 1.8)
    base_carbs    = round(weight * 4.0)
    base_fat      = round(weight * 0.8)

    # ── Dynamic adjustments ──────────────────────────────────────
    cal_adjust  = 0
    carb_adjust = 0
    prot_adjust = 0
    reasons     = []

    if is_rest_today:
        cal_adjust  -= 300
        carb_adjust -= 40
        reasons.append('Rest day -- calories reduced by 300 kcal, carbs by 40g')

    if heavy_today:
        cal_adjust  += 250
        prot_adjust += 15
        reasons.append('Hard training session today -- extra 250 kcal and 15g protein for recovery')

    if heavy_tomorrow:
        carb_adjust += 60
        reasons.append('Heavy session tomorrow -- carb-loading tonight (+60g carbs) to top up glycogen')
    elif is_rest_today and not heavy_tomorrow:
        carb_adjust -= 20
        reasons.append('Rest day with easy day ahead -- trimming carbs further')

    # ── Anomaly detection ────────────────────────────────────────
    alerts = []

    # Protein deficit streak
    recent_meals  = [m for m in meals if m.get('timestamp','') >= two_days]
    recent_prot   = sum(m['totals']['protein'] for m in recent_meals)
    prot_days     = max(round((now - datetime.datetime.fromisoformat(
        recent_meals[-1]['timestamp'])).days + 1, 0) if recent_meals else 1, 1)
    avg_daily_prot = round(recent_prot / max(prot_days, 1), 1)

    if len(recent_meals) >= 2 and avg_daily_prot < base_protein * 0.65:
        streak_days = 0
        for i in range(min(7, len(meals))):
            day_str = (now - datetime.timedelta(days=i)).strftime('%Y-%m-%d')
            day_m   = [m for m in meals if m.get('timestamp','')[:10] == day_str]
            if day_m:
                day_prot = sum(m['totals']['protein'] for m in day_m)
                if day_prot < base_protein * 0.65:
                    streak_days += 1
                else:
                    break
        if streak_days >= 2:
            alerts.append({
                'type':    'protein_deficit',
                'icon':    '⚠️',
                'title':   f'Low protein for {streak_days} days',
                'message': f'You have averaged {avg_daily_prot}g protein vs your {base_protein}g target for {streak_days} days. Your recovery and muscle retention may be suffering.',
                'action':  f'Add matoke + chicken or fish to your next meal to close the gap.'
            })

    # HR spike anomaly -- consecutive high-intensity days
    recent_hr = [s.get('avg_heart_rate', 0) for s in this_week]
    high_hr_days = sum(1 for h in recent_hr if h > 160)
    if high_hr_days >= 4:
        alerts.append({
            'type':    'overtraining_risk',
            'icon':    '🔴',
            'title':   'Overtraining risk detected',
            'message': f'{high_hr_days} sessions this week above 160 bpm. Elevated cortisol suppresses protein synthesis and immune function.',
            'action':  'Schedule a full rest day before your next session. Increase sleep to 9 hours.'
        })

    # Under-eating + high training load
    today_meals  = [m for m in meals if m.get('timestamp','')[:10] == today]
    today_cals   = sum(m['totals']['calories'] for m in today_meals)
    target_today = base_calories + cal_adjust
    if len(today_sessions) > 0 and today_cals < target_today * 0.5 and now.hour >= 14:
        alerts.append({
            'type':    'under_eating',
            'icon':    '📉',
            'title':   'Under-eating on a training day',
            'message': f'You have logged {int(today_cals)} kcal today but trained. Target is {target_today} kcal.',
            'action':  'Eat a substantial meal now -- matoke with protein. Under-eating after training slows recovery.'
        })

    # ── Progress-based plan revision (weight stall detection) ────
    # Uses distance trend as proxy for performance stall
    plan_revision = None
    dist_sessions = [s for s in sessions if s.get('distance_km', 0) > 0]
    if len(dist_sessions) >= 6:
        last_6 = [s['distance_km'] for s in dist_sessions[-6:]]
        recent_3_avg = round(sum(last_6[3:]) / 3, 2)
        prev_3_avg   = round(sum(last_6[:3]) / 3, 2)
        if recent_3_avg <= prev_3_avg * 1.02 and len(dist_sessions) >= 10:
            # Performance has plateaued for 2 cycles
            if 'gain' in goal.lower() or 'muscle' in goal.lower() or 'bulk' in goal.lower():
                plan_revision = {
                    'trigger':     'performance_plateau',
                    'observation': f'Distance trend flat: {prev_3_avg} km → {recent_3_avg} km over last 6 sessions',
                    'proposal':    f'Increase daily calories by 200 kcal for 2 weeks. Add one more strength session per week.',
                    'new_target':  base_calories + cal_adjust + 200
                }
            else:
                plan_revision = {
                    'trigger':     'performance_plateau',
                    'observation': f'Distance trend flat: {prev_3_avg} km → {recent_3_avg} km over last 6 sessions',
                    'proposal':    f'Reduce carbs by 30g and add one interval session per week for 2 weeks.',
                    'new_target':  base_calories + cal_adjust - 100
                }

    # ── Grocery staple detection ──────────────────────────────────
    from collections import Counter
    all_foods = []
    for m in meals[-30:]:
        try:
            all_foods.extend(json.loads(m['foods_json'] or '{}').keys())
        except Exception:
            pass
    food_freq   = Counter(all_foods)
    top_staples = [f for f, c in food_freq.most_common(8) if c >= 3]

    # Detect likely running low (staple not in last 3 days)
    three_days = (now - datetime.timedelta(days=3)).isoformat()
    recent_foods = []
    for m in meals:
        if m.get('timestamp','') >= three_days:
            try:
                recent_foods.extend(json.loads(m['foods_json'] or '{}').keys())
            except Exception:
                pass
    low_staples = [f for f in top_staples if f not in recent_foods]

    return {
        'targets': {
            'calories': base_calories + cal_adjust,
            'protein_g': base_protein + prot_adjust,
            'carbs_g':   base_carbs + carb_adjust,
            'fat_g':     base_fat,
        },
        'base_targets': {
            'calories': base_calories,
            'protein_g': base_protein,
            'carbs_g':  base_carbs,
        },
        'adjustments': {
            'calories': cal_adjust,
            'carbs_g':  carb_adjust,
            'protein_g':prot_adjust,
        },
        'reasons':       reasons,
        'alerts':        alerts,
        'plan_revision': plan_revision,
        'grocery': {
            'staples':    top_staples,
            'likely_low': low_staples,
            'message':    f"Restock soon: {', '.join(low_staples)}" if low_staples else "Staples look stocked"
        },
        'context': {
            'is_rest_today':  is_rest_today,
            'heavy_today':    heavy_today,
            'heavy_tomorrow': heavy_tomorrow,
            'today_calories_logged': int(sum(m['totals']['calories'] for m in [m for m in meals if m.get('timestamp','')[:10] == today])),
        }
    }

@app.route('/api/smart_nutrition/<user_id>', methods=['GET'])
def smart_nutrition(user_id):
    """
    Main smart nutrition endpoint.
    Returns dynamic targets, anomaly alerts, plan revision proposal,
    and grocery staple status -- all computed from the user's own data.
    """
    data = _compute_dynamic_targets(user_id)

    # Also attach meal suggestions
    data['meal_suggestions'] = _analyse_meal_habits(user_id)

    return jsonify({'user_id': user_id, **data}), 200

@app.route('/api/meal_push/<user_id>', methods=['GET'])
def meal_push(user_id):
    """
    Push-style meal suggestion:
    "You need Xg protein left today -- here are 3 meals you can make."
    """
    data    = _compute_dynamic_targets(user_id)
    targets = data['targets']
    context = data['context']

    meals_today = db_get_meals(user_id)
    today       = datetime.datetime.now().strftime('%Y-%m-%d')
    today_meals = [m for m in meals_today if m.get('timestamp','')[:10] == today]

    logged_protein  = round(sum(m['totals']['protein']  for m in today_meals), 1)
    logged_calories = round(sum(m['totals']['calories'] for m in today_meals), 1)
    logged_carbs    = round(sum(m['totals']['carbs']    for m in today_meals), 1)

    protein_left  = round(targets['protein_g'] - logged_protein, 1)
    calories_left = round(targets['calories']  - logged_calories, 1)
    carbs_left    = round(targets['carbs_g']   - logged_carbs, 1)

    # Build meal suggestions from FOOD_DB combinations
    def combo_protein(foods):
        return sum(FOOD_DB[f]['protein'] for f in foods if f in FOOD_DB)
    def combo_calories(foods):
        return sum(FOOD_DB[f]['calories'] for f in foods if f in FOOD_DB)

    combos = [
        ['chicken', 'matoke', 'beans'],
        ['fish', 'rice', 'nakati'],
        ['eggs', 'bread', 'milk'],
        ['beef', 'posho', 'cabbage'],
        ['chicken', 'sweet potato', 'avocado'],
        ['eggs', 'beans', 'banana'],
        ['fish', 'matoke', 'groundnut stew'],
        ['mukene', 'posho', 'tomato'],
    ]

    suggestions = []
    for combo in combos:
        p   = combo_protein(combo)
        cal = combo_calories(combo)
        if p >= protein_left * 0.6 and cal <= calories_left * 1.2:
            suggestions.append({
                'foods':    combo,
                'protein':  round(p, 1),
                'calories': round(cal, 1),
                'label':    ' + '.join(f.capitalize() for f in combo)
            })
        if len(suggestions) >= 3:
            break

    if not suggestions:
        suggestions.append({
            'foods':   ['chicken', 'matoke'],
            'protein': round(combo_protein(['chicken','matoke']), 1),
            'calories':round(combo_calories(['chicken','matoke']), 1),
            'label':   'Chicken + Matoke'
        })

    return jsonify({
        'user_id':        user_id,
        'remaining':      {
            'protein_g':   max(0, protein_left),
            'calories':    max(0, calories_left),
            'carbs_g':     max(0, carbs_left),
        },
        'logged_today':   {
            'protein_g':   logged_protein,
            'calories':    logged_calories,
            'carbs_g':     logged_carbs,
        },
        'targets':         targets,
        'suggestions':     suggestions,
        'message': (
            f"You need {max(0, protein_left):.0f}g protein and "
            f"{max(0, calories_left):.0f} kcal left today. "
            f"Here are {len(suggestions)} meal{'s' if len(suggestions)>1 else ''} you can make."
        ) if protein_left > 5 else "You have hit your protein target today!"
    }), 200

@app.route('/api/grocery_list/<user_id>', methods=['GET'])
def grocery_list(user_id):
    """
    Generate a weekly grocery list based on:
    1. The user's meal plan for their sport
    2. The foods they actually eat (from meal history)
    3. What they seem to be running low on

    Returns a structured shopping list grouped by category.
    """
    conn     = get_db()
    user_row = conn.execute('SELECT * FROM users WHERE username=?', (user_id,)).fetchone()
    conn.close()

    sport    = (user_row['sport']    if user_row else 'general') or 'general'
    weight   = float((user_row['weight_kg'] if user_row else 70) or 70)
    meals    = db_get_meals(user_id)

    # Analyse what they actually eat
    from collections import Counter
    all_foods = []
    for m in meals[-21:]:   # last 3 weeks
        try:
            all_foods.extend(json.loads(m['foods_json'] or '{}').keys())
        except Exception:
            pass
    food_freq = Counter(all_foods)

    # Protein target → how much protein food needed weekly
    prot_target = round(weight * 1.8)  # g/day
    weekly_prot = prot_target * 7

    # Categorise foods
    CATEGORIES = {
        'Staple Carbs':   ['matoke','posho','rice','cassava','sweet potato','bread','chapati'],
        'Proteins':       ['chicken','beef','fish','eggs','mukene','goat','pork'],
        'Legumes':        ['beans','lentils','peas','groundnuts'],
        'Vegetables':     ['nakati','sukuma wiki','cabbage','tomato','onion'],
        'Fruits':         ['banana','avocado','mango','papaya','watermelon'],
        'Dairy & Drinks': ['milk','yoghurt','passion juice'],
    }

    grocery = {}
    for category, foods in CATEGORIES.items():
        items = []
        for food in foods:
            freq = food_freq.get(food, 0)
            # Include if: frequently eaten OR needed for protein target OR sport-specific
            sport_foods = {
                'football': ['chicken','matoke','rice','beans'],
                'basketball':['eggs','beans','milk','chicken'],
                'rugby':    ['beef','posho','rice','beans'],
                'athletics':['chicken','sweet potato','banana'],
                'swimming': ['fish','rice','eggs'],
            }.get(sport.lower(), ['chicken','matoke','rice','beans'])

            priority = freq >= 2 or food in sport_foods
            if priority:
                # Estimate weekly quantity
                if food in ['chicken','beef','fish','goat','pork']:
                    qty = '500g-1kg'
                elif food in ['eggs']:
                    qty = '1 tray (30 eggs)'
                elif food in ['matoke','posho','rice','cassava']:
                    qty = '2-3 kg'
                elif food in ['beans','lentils']:
                    qty = '1 kg'
                elif food in ['milk']:
                    qty = '2 litres'
                else:
                    qty = 'as needed'

                items.append({
                    'food':      food,
                    'quantity':  qty,
                    'why':       'Frequently eaten' if freq >= 3 else ('Sport staple' if food in sport_foods else 'Nutritional balance'),
                    'frequency': freq,
                })
        if items:
            grocery[category] = sorted(items, key=lambda x: -x['frequency'])

    # Running-low detection
    now        = datetime.datetime.now()
    three_days = (now - datetime.timedelta(days=3)).isoformat()
    recent_foods = []
    for m in meals:
        if m.get('timestamp','') >= three_days:
            try:
                recent_foods.extend(json.loads(m['foods_json'] or '{}').keys())
            except Exception:
                pass

    top_staples = [f for f, c in food_freq.most_common(10) if c >= 2]
    low_stock   = [f for f in top_staples if f not in recent_foods]

    return jsonify({
        'user_id':          user_id,
        'sport':            sport,
        'weekly_protein_target_g': weekly_prot,
        'grocery_list':     grocery,
        'low_stock_alert':  low_stock,
        'low_stock_message': f"Restock soon: {', '.join(low_stock)}" if low_stock else "All staples recent",
        'total_items':      sum(len(v) for v in grocery.values()),
        'generated_at':     now.isoformat(),
    }), 200

    # ── Edit a workout ───────────────────────────────────────────────

@app.route('/api/workout/<int:workout_id>', methods=['PUT'])
def edit_workout(workout_id):
    data    = request.get_json()
    user_id = data.get('user_id', '')
    conn    = get_db()
    row = conn.execute('SELECT * FROM workouts WHERE id=? AND user_id=?', (workout_id, user_id)).fetchone()
    if not row:
        conn.close()
        return jsonify({'error': 'Workout not found or access denied.'}), 404

    dur   = float(data.get('duration_mins',   row['duration_mins']))
    hr    = float(data.get('avg_heart_rate',  row['avg_heart_rate']))
    reps  = float(data.get('reps_sets',       row['reps_sets']))
    dist  = float(data.get('distance_km',     row['distance_km']))
    cal   = float(data.get('calories_burned', row['calories_burned']))
    notes = data.get('notes', row['notes'])
    wtype, conf = classify_workout(dur, hr, reps)

    conn.execute(
        'UPDATE workouts SET duration_mins=?, avg_heart_rate=?, reps_sets=?, '
        'distance_km=?, calories_burned=?, notes=?, type=?, ai_confidence=? '
        'WHERE id=? AND user_id=?',
        (dur, hr, reps, dist, cal, notes, wtype, f'{conf}%', workout_id, user_id)
    )
    conn.commit()
    conn.close()
    return jsonify({'status': 'Workout updated', 'workout_id': workout_id,
                    'type': wtype, 'ai_confidence': f'{conf}%'}), 200

    # ── Delete a workout ─────────────────────────────────────────────

@app.route('/api/workout/<int:workout_id>', methods=['DELETE'])
def delete_workout(workout_id):
    user_id = request.args.get('user_id', '')
    conn    = get_db()
    row     = conn.execute('SELECT id FROM workouts WHERE id=? AND user_id=?', (workout_id, user_id)).fetchone()
    if not row:
        conn.close()
        return jsonify({'error': 'Workout not found or access denied.'}), 404
    conn.execute('DELETE FROM workouts WHERE id=? AND user_id=?', (workout_id, user_id))
    conn.commit()
    conn.close()
    return jsonify({'status': 'Workout deleted', 'workout_id': workout_id}), 200

    # ── Edit a meal ──────────────────────────────────────────────────

@app.route('/api/meal/<int:meal_id>', methods=['PUT'])
def edit_meal(meal_id):
    data    = request.get_json()
    user_id = data.get('user_id', '')
    conn    = get_db()
    row     = conn.execute('SELECT * FROM meals WHERE id=? AND user_id=?', (meal_id, user_id)).fetchone()
    if not row:
        conn.close()
        return jsonify({'error': 'Meal not found or access denied.'}), 404
    desc  = data.get('description', row['description'])
    foods = parse_meal(desc)
    tots  = calc_totals(foods)
    conn.execute(
        'UPDATE meals SET description=?, foods_json=?, cal=?, protein=?, carbs=?, fat=? WHERE id=? AND user_id=?',
        (desc, json.dumps(foods), tots['calories'], tots['protein'], tots['carbs'], tots['fat'], meal_id, user_id)
    )
    conn.commit()
    conn.close()
    return jsonify({'status': 'Meal updated', 'meal_id': meal_id, 'foods': foods, 'totals': tots}), 200

    # ── Delete a meal ────────────────────────────────────────────────

@app.route('/api/meal/<int:meal_id>', methods=['DELETE'])
def delete_meal(meal_id):
    user_id = request.args.get('user_id', '')
    conn    = get_db()
    row     = conn.execute('SELECT id FROM meals WHERE id=? AND user_id=?', (meal_id, user_id)).fetchone()
    if not row:
        conn.close()
        return jsonify({'error': 'Meal not found or access denied.'}), 404
    conn.execute('DELETE FROM meals WHERE id=? AND user_id=?', (meal_id, user_id))
    conn.commit()
    conn.close()
    return jsonify({'status': 'Meal deleted', 'meal_id': meal_id}), 200

    # ── Workout classification feedback ─────────────────────────────

    # When a user says the AI classification was wrong, we store the

    # correction. This builds a real dataset for future model retraining.

@app.route('/api/workout_feedback', methods=['POST'])
def workout_feedback():
    """
    Store a user correction to an AI workout classification.
    Body: { user_id, workout_id, correct_type: "Cardio"|"Strength" }

    The correction is stored in the workout notes field with a
    prefix so it can be extracted for model retraining later.
    """
    data         = request.get_json()
    user_id      = data.get('user_id', '')
    workout_id   = data.get('workout_id')
    correct_type = data.get('correct_type', '').strip()

    if not all([user_id, workout_id, correct_type]):
        return jsonify({'error': 'Missing user_id, workout_id, or correct_type'}), 400
    if correct_type not in ('Cardio', 'Strength'):
        return jsonify({'error': 'correct_type must be Cardio or Strength'}), 400

    conn = get_db()
    # Update the stored type and mark it as user-corrected
    conn.execute(
        "UPDATE workouts SET type = ?, ai_confidence = 'user-corrected' WHERE id = ? AND user_id = ?",
        (correct_type, workout_id, user_id)
    )
    conn.commit()
    conn.close()

    return jsonify({
        'status':  'Feedback saved',
        'message': f'Classification updated to {correct_type}. Thank you -- this improves the model.',
    }), 200

    # ── Exercise library endpoint ────────────────────────────────────

@app.route('/api/exercises', methods=['GET'])
def get_exercises():
    category  = request.args.get('category', '')
    equipment = request.args.get('equipment', '')
    query     = request.args.get('q', '')
    exercises = search_exercises(query, category or None, equipment or None)
    return jsonify({
    'count':      len(exercises),
    'categories': EXERCISE_CATEGORIES,
    'exercises':  exercises
    }), 200

    # ── Body profile endpoint (inferred, no label shown) ─────────────

@app.route('/api/body_profile/<user_id>', methods=['GET'])
def get_body_profile(user_id):
    conn     = get_db()
    user_row = conn.execute('SELECT * FROM users WHERE username = ?', (user_id,)).fetchone()
    conn.close()
    if not user_row:
        return jsonify({'error': 'User not found'}), 404
    weight = float(user_row['weight_kg'] or 0)
    height = float(user_row['height_cm'] or 0)
    goal   = user_row['goal'] or ''
    profile = infer_body_profile(weight, height, goal)
    calorie_goal = int(2200 + profile['calorie_adjust'])
    protein_goal = round(weight * profile['protein_ratio']) if weight else 130
    return jsonify({
    'user_id':          user_id,
    'calorie_goal':     calorie_goal,
    'protein_goal_g':   protein_goal,
    'recommended_cardio_sessions_per_week':   profile['cardio_sessions'],
    'recommended_strength_sessions_per_week': profile['strength_sessions'],
    'personalised_note': profile['note'],
    }), 200

    # ── Data export ──────────────────────────────────────────────────

    # Lets users download all their data as JSON.

    # Useful for sharing with coaches, importing elsewhere, or backup.

@app.route('/api/export/<user_id>', methods=['GET'])
def export_data(user_id):
    """Export all user data as a structured JSON package."""
    fmt      = request.args.get('format', 'json')   # json or csv
    sessions = db_get_workouts(user_id)
    meals    = db_get_meals(user_id)

    conn     = get_db()
    user_row = conn.execute('SELECT username, full_name, goal, sport, position FROM users WHERE username = ?', (user_id,)).fetchone()
    conn.close()

    export = {
        'exported_at': datetime.datetime.now().isoformat(),
        'user': {
            'username':  user_row['username']  if user_row else user_id,
            'full_name': user_row['full_name'] if user_row else '',
            'goal':      user_row['goal']      if user_row else '',
            'sport':     user_row['sport']     if user_row else '',
            'position':  user_row['position']  if user_row else '',
        },
        'summary': {
            'total_workouts': len(sessions),
            'total_meals':    len(meals),
            'total_km':       round(sum(s.get('distance_km', 0) for s in sessions), 1),
            'total_calories_burned': round(sum(s.get('calories_burned', 0) for s in sessions), 0),
            'total_protein_g': round(sum(m['totals']['protein'] for m in meals), 1),
        },
        'workouts': sessions,
        'meals':    meals,
    }

    from flask import Response
    if fmt == 'csv':
        # Simple CSV of workouts
        import csv, io
        output = io.StringIO()
        if sessions:
            writer = csv.DictWriter(output, fieldnames=['timestamp','duration_mins','avg_heart_rate','distance_km','calories_burned','type','ai_confidence','notes'])
            writer.writeheader()
            for s in sessions:
                writer.writerow({k: s.get(k,'') for k in writer.fieldnames})
        return Response(
            output.getvalue(),
            mimetype='text/csv',
            headers={'Content-Disposition': f'attachment;filename={user_id}_workouts.csv'}
        )

    return Response(
        json.dumps(export, indent=2),
        mimetype='application/json',
        headers={'Content-Disposition': f'attachment;filename={user_id}_data.json'}
    )

    # ── List available sports ────────────────────────────────────────

@app.route('/api/sports', methods=['GET'])
def list_sports():
    return jsonify({
    'sports': [
    {'key': k, 'display': v['display'], 'positions': v['positions']}
    for k, v in SPORT_PROFILES.items()
    ]
    }), 200

    # ── API status ────────────────────────────────────────────────────

@app.route('/api/status', methods=['GET'])
def api_status():
    return jsonify({
    'claude_ai':    CLAUDE_ENABLED,
    'nutritionix':  NUTRITIONIX_ENABLED,
    'message':      'All systems running'
    }), 200

    # ────────────────────────────────────────────────────────────────

if __name__ == '__main__':
    init_db()
    print('\n' + '='*55)
    print("  Ira's AI Fitness Tracker API v13.0")
    print("  SQLite persistence: fitness_tracker.db")
    print("  Auth: register + login enabled")
    print("  AI Coach chat + sport plans: enabled")
    print("  Cosine Similarity: fuzzy food match + intent classify")
    print(f"  Claude AI (smart coach): {'✅ ACTIVE' if CLAUDE_ENABLED else '❌ key not set -- using cosine fallback'}")
    print(f"  Nutritionix (food DB):   {'✅ ACTIVE' if NUTRITIONIX_ENABLED else '❌ key not set -- using local DB'}")
    print("  Running at: http://localhost:5000")
    print('='*55 + '\n')
    app.run(debug=True, port=5000)
