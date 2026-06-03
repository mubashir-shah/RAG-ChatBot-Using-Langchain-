import os
from openai import OpenAI
from dotenv import load_dotenv

load_dotenv()

client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

try:
    print("Testing OpenAI API connectivity and quota...")
    response = client.embeddings.create(
        input="Hello world",
        model="text-embedding-3-large"
    )
    print("Success! Your API key and quota are working.")
except Exception as e:
    print(f"Error detected: {e}")
