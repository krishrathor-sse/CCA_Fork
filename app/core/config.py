# app/core/config.py

import os
import configparser
from pathlib import Path
from dotenv import load_dotenv

# Base directory of the application
APP_DIR = Path(__file__).resolve().parent.parent
ROOT_DIR = APP_DIR.parent

# Load environment variables from .env file in the root directory
load_dotenv(ROOT_DIR / ".env")

# --- LangSmith Configuration ---
os.environ["LANGCHAIN_TRACING_V2"] = os.getenv("LANGCHAIN_TRACING_V2", "true")
os.environ["LANGCHAIN_ENDPOINT"] = os.getenv("LANGCHAIN_ENDPOINT", "https://api.smith.langchain.com")
os.environ["LANGCHAIN_API_KEY"] = os.getenv("LANGCHAIN_API_KEY")
os.environ["LANGCHAIN_PROJECT"] = os.getenv("LANGCHAIN_PROJECT", "Contact Center Analytics")

# --- General Configuration from config.ini ---
_config_ini = configparser.ConfigParser()
_config_ini.read(ROOT_DIR / "config.ini")

# --- Path Settings ---
TEMP_DIR = ROOT_DIR / _config_ini.get("PATH", "temp_dir")
TEMP_CHUNK_DIR = ROOT_DIR / _config_ini.get("PATH", "temp_chunk_file")
TEMP_JSON_DIR = ROOT_DIR / _config_ini.get("PATH", "temp_json_file")
LOGS_DIR = ROOT_DIR / "logs"

# --- File Settings ---
# Note: These paths are relative to the root directory where you run the app
PROMPT_FILE = ROOT_DIR / _config_ini.get("FILE", "prompt_file")
SOP_FILE = ROOT_DIR / _config_ini.get("FILE", "sop_file")
SOP_PDF_FILE = ROOT_DIR / _config_ini.get("FILE", "sop_pdf_file")
QUESTIONNAIRE_FILE = ROOT_DIR / _config_ini.get("FILE", "questionans_file")
PERSONA_QUESTIONNAIRE_FILE = ROOT_DIR / _config_ini.get("FILE", "persona_questionnaire_file")
SOP_SCHEDULING_FILE = ROOT_DIR / _config_ini.get("FILE", "sop_scheduling_file")
PINCODE_FILE = ROOT_DIR / _config_ini.get("FILE", "pincode_json_file")

# The path to your dynamically-loaded rubrics
LEAD_SCORING_RUBRIC_FILE = ROOT_DIR / _config_ini.get("FILE", "lead_scoring")
CX_PERSONA_RUBRIC_FILE = ROOT_DIR / _config_ini.get("FILE", "customer_persona")
PITCH_SOP_RUBRIC_FILE = ROOT_DIR / _config_ini.get("FILE", "pitch_sop")
AGENT_COACHING_RUBRIC_FILE = ROOT_DIR / _config_ini.get("FILE", "agent_coaching_rubric")
REVIEWER_NUDGES_RUBRIC_FILE = ROOT_DIR / _config_ini.get("FILE", "reviewer_nudges_rubric")

# --- Model Settings ---
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")
GEMINI_FLASH_MODEL = os.getenv("FLASH_MODEL", "gemini-1.5-flash-latest")
GEMINI_PRO_MODEL = os.getenv("PRO_MODEL", "gemini-1.5-pro-latest")

# --- Database Settings ---
MONGO_URI = os.getenv("MONGO_URI")
MONGO_DB_NAME = os.getenv("MONGO_DB_NAME")
MONGO_COLLECTION = os.getenv("MONGO_COLLECTION")
MONGO_METADATA_COLLECTION = os.getenv("MONGO_METADATA_COLLECTION")
MONGODB_USERNAME = os.getenv("MONGODB_USERNAME")
MONGODB_PASSWORD = os.getenv("MONGODB_PASSWORD")
MONGODB_CLUSTER_URI = os.getenv("MONGODB_CLUSTER_URI")

# --- AWS Settings ---
AWS_ACCESS_KEY_ID = os.getenv("AWS_ACCESS_KEY_ID")
AWS_SECRET_ACCESS_KEY = os.getenv("AWS_SECRET_ACCESS_KEY")
AWS_REGION = os.getenv("AWS_REGION")
S3_BUCKET_NAME = os.getenv("S3_BUCKET_NAME")

# --- Email Settings ---
MAIL_USERNAME = os.getenv("MAIL_USERNAME")
MAIL_PASSWORD = os.getenv("MAIL_PASSWORD")
AWS_MAIL_REGION = os.getenv("AWS_MAIL_REGION")
MAIL_FROM = os.getenv("MAIL_FROM")
MAIL_PORT = int(os.getenv("MAIL_PORT", 587))
MAIL_SERVER = os.getenv("MAIL_SERVER")
MAIL_STARTTLS = os.getenv("MAIL_STARTTLS", "True").lower() in ('true', '1', 't')
MAIL_SSL_TLS = os.getenv("MAIL_SSL_TLS", "False").lower() in ('true', '1', 't')
MAIL_FROM_NAME = os.getenv("MAIL_FROM_NAME")

DASHBOARD_BASE_URL = os.getenv("DASHBOARD_BASE_URL", "https://dialogiq-qa.solarsquare.in/")


def initialize_directories():
    """Create necessary directories on startup if they don't exist."""
    TEMP_DIR.mkdir(exist_ok=True)
    TEMP_CHUNK_DIR.mkdir(exist_ok=True)
    TEMP_JSON_DIR.mkdir(exist_ok=True)
    LOGS_DIR.mkdir(exist_ok=True)