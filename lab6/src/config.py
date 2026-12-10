# Настройки клиента.

BASE_URL = "http://localhost:8000/v1"
API_KEY = "dummy"
MODEL = "Qwen/Qwen3-8B-FP8"

TEMPERATURE = 0.0
MAX_TOKENS = 2048
TIMEOUT = 1800

# Qwen3 по умолчанию уходит в режим рассуждений, поэтому отключаем
ENABLE_THINKING = False

MAX_STEPS = 12
MAX_HISTORY = 20

# Ограничение текста страницы, чтобы не переполнить контекст
FETCH_TIMEOUT = 20
FETCH_MAX_CHARS = 6000
FETCH_TOTAL_CHARS = 12000
