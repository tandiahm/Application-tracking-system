import os
from dotenv import load_dotenv
import google.generativeai as genai

load_dotenv()
api_key = os.getenv("GOOGLE_API_KEY")
if not api_key:
    raise SystemExit("Set GOOGLE_API_KEY in your environment or .env file")

genai.configure(api_key=api_key)

try:
    models = genai.list_models()
    print("Available models:")
    for m in models:
        try:
            name = getattr(m, "name", None) or str(m)
        except Exception:
            name = str(m)
        # print basic metadata if available
        meta = getattr(m, "metadata", None)
        print(f"- {name}  metadata: {meta if meta else 'N/A'}")
except Exception as e:
    print(f"Error listing models: {e}")