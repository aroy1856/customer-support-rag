import time
import tiktoken
from src.generation.answer_generator import AnswerGenerator

print("Timing AnswerGenerator initialization...")

start = time.time()
ag1 = AnswerGenerator()
end = time.time()
print(f"Init 1 took: {end - start:.4f}s")

start = time.time()
ag2 = AnswerGenerator()
end = time.time()
print(f"Init 2 took: {end - start:.4f}s")
