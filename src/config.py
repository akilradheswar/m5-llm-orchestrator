import os

from dotenv import load_dotenv

# Load environment variables from .env
load_dotenv()

# LLM provider settings
PRIMARY_PROVIDER = os.getenv("PRIMARY_PROVIDER", "openai")
SECONDARY_PROVIDER = os.getenv("SECONDARY_PROVIDER", "groq")

# API keys
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
GROQ_API_KEY = os.getenv("GROQ_API_KEY")
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")

# Model settings
OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
GROQ_MODEL = os.getenv(
    "GROQ_MODEL",
    "llama-3.3-70b-versatile"
)
GEMINI_MODEL = os.getenv(
    "GEMINI_MODEL",
    "gemini-2.5-flash"
)

# Retry and timeout settings
MAX_REPAIR_ATTEMPTS = 1
REQUEST_TIMEOUT = 20

# Evaluation thresholds
MIN_ACCURACY = 85.0
MIN_SCHEMA_VALIDITY = 98.0
MAX_COST_USD = 1.0
# API rate-limit retry settings
MAX_RATE_LIMIT_RETRIES = 2
RATE_LIMIT_BASE_DELAY = 1