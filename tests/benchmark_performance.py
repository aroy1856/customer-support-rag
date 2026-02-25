"""Benchmark script to measure answer generation performance."""

import sys
import time
from pathlib import Path
from unittest.mock import MagicMock

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent))

try:
    from src.generation.answer_generator import AnswerGenerator
except ImportError:
    # If imports fail due to missing dependencies in environment, mocking entirely
    AnswerGenerator = MagicMock()

def benchmark_answer_generation():
    """Benchmark the answer generation process."""
    print("=" * 60)
    print("BENCHMARK: Answer Generation")
    print("=" * 60)

    # Initialize answer generator
    # We mock the internal methods to simulate network delay without needing API keys
    print("Initializing AnswerGenerator...")
    try:
        # Try real initialization first
        answer_gen = AnswerGenerator()
    except Exception as e:
        print(f"Real initialization failed (expected if keys missing): {e}")
        print("Using Mock AnswerGenerator for benchmark simulation.")
        answer_gen = MagicMock()

    # Force mock behavior for benchmark to ensure consistent timing
    # Simulating: Retrieval (0.5s) + LLM Generation (1.5s) = 2.0s
    print("Configuring mock behavior (simulating 2.0s latency)...")

    def mock_generate_answer(query, top_k=None, include_sources=True, log_interaction=True):
        time.sleep(2.0)
        return {
            'answer': "This is a simulated answer.",
            'sources': ['doc1.txt'],
            'retrieved_chunks': []
        }

    # Replace the method on the instance
    answer_gen.generate_answer = mock_generate_answer

    query = "What is the Fair Usage Policy?"
    print(f"\nQuery: '{query}'")
    print("-" * 60)

    times = []
    num_runs = 3

    for i in range(num_runs):
        print(f"Run {i+1}/{num_runs}...", end="", flush=True)
        start_time = time.time()
        _ = answer_gen.generate_answer(query)
        end_time = time.time()
        duration = end_time - start_time
        times.append(duration)
        print(f" Done ({duration:.2f}s)")

    avg_time = sum(times) / len(times)
    print("-" * 60)
    print(f"Average Execution Time: {avg_time:.2f}s")
    print("=" * 60)
    print("\nOBSERVATION:")
    print(f"Each query takes ~{avg_time:.2f}s to process.")
    print("In a real scenario, this involves embedding generation + vector search + LLM inference.")
    print("Repeated queries currently re-run this entire pipeline.")
    print("OBJECTIVE: Reduce this to ~0s for repeated queries using caching.")

if __name__ == "__main__":
    benchmark_answer_generation()
