"""Central configuration: env vars, constants, theme. No secrets are hard-coded here."""
import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
LOGS_DIR = BASE_DIR / "logs"
SAMPLE_DATA_PATH = DATA_DIR / "sample_hr_data.csv"
AUDIT_LOG_PATH = LOGS_DIR / "audit.log"

OLLAMA_HOST = os.environ.get("OLLAMA_HOST", "http://localhost:11434")
MODEL_NAME = os.environ.get("HR_ANALYTICS_MODEL", "llama3.2:3b")

APP_TITLE = "HR Analytics AI"
MAX_UPLOAD_MB = 50
ALLOWED_EXTENSIONS = {".csv", ".xlsx"}

# Column names the analytics engine looks for; datasets missing these degrade gracefully.
ATTRITION_COLUMN_CANDIDATES = ["Attrition", "attrition", "Left", "left", "Churn"]

# Direct identifiers that must never reach the LLM or be displayed to non-admin roles.
PII_COLUMNS = ["EmployeeName", "Name", "Email", "PhoneNumber", "SSN", "Address"]

ROLES = ["HR Admin", "Manager", "Employee"]

LOGS_DIR.mkdir(parents=True, exist_ok=True)
