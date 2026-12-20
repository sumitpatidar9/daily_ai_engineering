
import os
import time
import hashlib
import threading
from collections import deque
from functools import wraps

from google import genai
from dotenv import load_dotenv

load_dotenv()


class LLMClient:

    def __init__(self, model="gemini-2.5-flash",
                 requests_per_minute=15):

        self.client = genai.Client(
            api_key=os.getenv("GEMINI_API_KEY")
        )

        self.model = model
        self.cache = {}
        self.request_times = deque()
        self.lock = threading.Lock()

        self.total_requests = 0
        self.total_latency = 0

        self.requests_per_minute = requests_per_minute

    def _rate_limit(self):

        with self.lock:
            now = time.time()

            while self.request_times and now - self.request_times[0] >= 60:
                self.request_times.popleft()

            if len(self.request_times) >= self.requests_per_minute:
                wait_time = 60 - (now - self.request_times[0])
                time.sleep(wait_time)

            self.request_times.append(time.time())

    def _cache_key(self, prompt):

        return hashlib.sha256(
            f"{self.model}:{prompt}".encode()
        ).hexdigest()

    def generate(self, prompt, max_retries=3):

        key = self._cache_key(prompt)

        if key in self.cache:
            print("[CACHE HIT]")
            return self.cache[key]

        self._rate_limit()

        for attempt in range(max_retries):

            try:
                start = time.time()

                response = self.client.models.generate_content(
                    model=self.model,
                    contents=prompt
                )

                latency = time.time() - start

                result = {
                    "response": response.text,
                    "latency": round(latency, 3),
                    "cached": False
                }

                self.cache[key] = result

                self.total_requests += 1
                self.total_latency += latency

                print(f"[SUCCESS] Latency: {latency:.3f}s")

                return result

            except Exception as error:

                if attempt == max_retries - 1:
                    raise error

                wait = 2 ** attempt

                print(f"[RETRY] Attempt {attempt + 1}, waiting {wait}s")
                time.sleep(wait)

    def get_metrics(self):

        return {
            "total_requests": self.total_requests,
            "average_latency": (
                round(self.total_latency / self.total_requests, 3)
                if self.total_requests else 0
            ),
            "cache_entries": len(self.cache)
        }


if __name__ == "__main__":

    llm = LLMClient()

    response = llm.generate(
        "Explain how transformer attention works."
    )

    print("\nResponse:", response["response"])

    print("\nMetrics:", llm.get_metrics())
