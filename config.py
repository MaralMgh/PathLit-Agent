GEMINI_MODEL = "gemini-2.0-flash"
APP_NAME = "pathlit_app"
USER_ID  = "demo_user"
SESSION_ID  = "session_main"
DB_PATH = "pathlit_memory.db"

import os

GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")

if not GOOGLE_API_KEY:
    raise ValueError("GOOGLE_API_KEY not set — export it before running the app")
