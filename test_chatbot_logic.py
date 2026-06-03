import sys
import os

# Set up the same environment as chatbot.py
__import__('pysqlite3')
import sys
sys.modules['sqlite3'] = sys.modules.pop('pysqlite3')

from chatbot import stream_response

print("Testing Chatbot response...")
message = "What is the Transformer encoder?"
history = []

try:
    for response in stream_response(message, history):
        print(f"Bot: {response}")
    print("\nTest completed successfully!")
except Exception as e:
    print(f"\nTest failed with error: {e}")
