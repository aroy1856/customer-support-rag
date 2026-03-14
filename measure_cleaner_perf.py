import time
from src.data_preparation.text_cleaner import TextCleaner
import re

cleaner = TextCleaner()
def generate_large_text(num_sentences=1000):
    return ("Page 1 of 10\n" + "="*50 + "\nHeader\n" + "-"*50 + "\n" +
            "This is some text with   spaces. and ____ underscores. and ||||| pipes. and \n\n\n\n newlines.\n"*50) * num_sentences

text = generate_large_text(100)

start = time.time()
cleaned = cleaner.clean_text(text)
end = time.time()
print(f"Original cleaner took: {end - start:.4f}s")
