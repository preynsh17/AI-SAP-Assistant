import sys
print(f"Python executable: {sys.executable}")
print(f"Python path: {sys.path}")
print("Hello, T-code assistant!")
try:
    from langchain_community.llms import Ollama
    print("Import successful")
except ImportError as e:
    print(f"Import failed: {e}")