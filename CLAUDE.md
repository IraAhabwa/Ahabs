# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

**Ahabs** is a collection of projects built with Claude AI. Each project lives under `projects/<project-name>/`.

## Projects

### AI Fitness Tracker (`projects/ai-fitness-tracker/`)

A Flask REST API backend for a fitness tracking app with AI coaching, targeted at East African / Ugandan users.

**Stack:** Python 3, Flask, SQLite, scikit-learn, Anthropic API (Claude), Nutritionix API

**Run:**
```bash
cd projects/ai-fitness-tracker
pip install -r requirements.txt
python app.py          # starts on http://localhost:5000
```

**Environment variables (optional — app runs with local fallbacks if unset):**
```
ANTHROPIC_API_KEY      # enables Claude AI coach
NUTRITIONIX_APP_ID     # enables Nutritionix food parsing
NUTRITIONIX_APP_KEY
```

**Key features:**
- User auth with PBKDF2-HMAC-SHA256 password hashing
- Workout logging + Decision Tree classification (Cardio / Strength)
- K-Means athlete profiling (requires 5+ sessions)
- Meal logging with NLP parsing (Nutritionix API or local 40-food Uganda/East Africa DB)
- Cosine-similarity fuzzy food matching + TF-IDF intent classification
- AI Coach chat (`POST /api/chat/<user_id>`) backed by Claude or rule-based fallback
- Sport-specific workout plans (8 sports including football, basketball, athletics)
- Smart nutrition engine: dynamic macro targets, anomaly detection, grocery lists
- Linear regression performance prediction
- Full CRUD for workouts and meals; CSV/JSON data export

**Database:** SQLite file `fitness_tracker.db` created next to `app.py` on first run. Tables: `users`, `workouts`, `meals`, `chat_history`.

**API base URL:** `http://localhost:5000`

Notable endpoints:
| Method | Path | Purpose |
|--------|------|---------|
| POST | `/api/register` | Create account |
| POST | `/api/login` | Authenticate |
| POST | `/api/workout` | Log + classify workout |
| POST | `/api/meal` | Log meal via NLP |
| POST | `/api/chat/<user_id>` | AI Coach conversation |
| GET | `/api/dashboard/<user_id>` | Full dashboard stats |
| GET | `/api/smart_nutrition/<user_id>` | Dynamic macro targets |
| GET | `/api/plan/<user_id>` | Sport-specific plan |
| GET | `/api/export/<user_id>` | Export data (JSON/CSV) |
| GET | `/api/status` | API health check |

**ML models** are trained at startup from hardcoded labelled data (no external model files needed).
