from datasets import load_from_disk

## grab all the vars from .env

from dotenv import load_dotenv
import os

load_dotenv()

ollama_url = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
chunk_size = int(os.getenv("CHUNK_SIZE", "800"))
model_name = os.getenv("LLM_MODEL", "llama3.2")

load_from_disk("./data/cnn_dailymail")
