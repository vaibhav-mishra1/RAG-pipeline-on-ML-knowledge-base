import os
import requests
from dotenv import load_dotenv

load_dotenv()

OPENROUTER_API_URL = "https://openrouter.ai/api/v1/chat/completions"


def call_llm(prompt: str, context: str, question: str) -> str:

    api_key = os.getenv("OPENROUTER_API_KEY")
    model = os.getenv("OPENROUTER_MODEL", "google/gemini-2.0-flash-001")
    app_name = os.getenv("OPENROUTER_APP_NAME", "RAG-Project")

    if not api_key:
        return (
            "[ERROR] OPENROUTER_API_KEY not found. "
            "Please set it in your .env file. "
            "See .env.example for instructions."
        )

    system_message = (
        "You are a helpful assistant that answers questions based on provided context. "
        "Always base your answers strictly on the given context. "
        "If the context does not contain enough information to answer the question, "
        "say so clearly. Do not make up information."
    )

    user_message = f"""Use the following context to answer the question below.

Context:
{context}

Question: {question}

Answer:"""

    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": system_message},
            {"role": "user", "content": user_message}
        ],
        "temperature": 0.1,   # Low temperature = more deterministic, factual answers
        "max_tokens": 512    
    }

    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
        "HTTP-Referer": "https://github.com/rag-project",  # Can be anything
        "X-Title": app_name  # Shows up in OpenRouter dashboard
    }

    try:
        print(f"[LLM] Calling model: {model} via OpenRouter...")

        response = requests.post(
            OPENROUTER_API_URL,
            json=payload,
            headers=headers,
            timeout=60  # Wait up to 60 seconds for a response
        )

        response.raise_for_status()

        data = response.json()

        answer = data["choices"][0]["message"]["content"]
        print(f"[LLM] ✓ Response received ({len(answer)} chars)")
        return answer.strip()

    except requests.exceptions.Timeout:
        return "[ERROR] Request timed out. The model took too long to respond."

    except requests.exceptions.HTTPError as e:
        status = e.response.status_code
        if status == 401:
            return "[ERROR 401] Invalid API key. Check your OPENROUTER_API_KEY in .env"
        elif status == 429:
            return "[ERROR 429] Rate limit hit. Wait a moment and try again."
        else:
            return f"[ERROR {status}] HTTP error: {e.response.text}"

    except Exception as e:
        return f"[ERROR] Unexpected error: {str(e)}"


def test_connection() -> bool:

    print("[TEST] Testing OpenRouter connection...")
    answer = call_llm("", "The sky is blue.", "What color is the sky?")

    if answer.startswith("[ERROR"):
        print(f"[TEST] ✗ Connection failed: {answer}")
        return False
    else:
        print(f"[TEST] ✓ Connection works! Sample response: {answer[:100]}")
        return True

if __name__ == "__main__":
    test_connection()
