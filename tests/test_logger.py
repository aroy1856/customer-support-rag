
import unittest
from unittest.mock import MagicMock
from src.utils.logger import InteractionLogger
import json
import os
from pathlib import Path

class TestLoggerBug(unittest.TestCase):
    def test_log_format(self):
        # Setup
        log_file = Path("test_interaction.log")
        if log_file.exists():
            log_file.unlink()

        logger = InteractionLogger(log_file)
        logger.logger = MagicMock() # Mock the internal logger to capture output

        # Simulate retrieved chunks from retriever.py
        retrieved_chunks = [
            {
                'content': "Test content",
                'metadata': {'source': "Test Source"},
                'distance': 0.5
            }
        ]

        # Call log_interaction
        logger.log_interaction(
            query="test query",
            retrieved_chunks=retrieved_chunks,
            generated_response="response",
            metadata={}
        )

        # Check what was logged
        args, _ = logger.logger.info.call_args
        logged_json = json.loads(args[0])

        logged_chunk = logged_json['retrieved_chunks'][0]
        print(f"Logged chunk: {logged_chunk}")

        # Check if source is captured
        if logged_chunk.get('source') == "Test Source":
            print("Source was correctly logged.")
        else:
            print(f"Source was NOT logged correctly. Got: '{logged_chunk.get('source')}'")

        # Check if score is captured
        if 'distance' in retrieved_chunks[0]:
             # Logger expects 'score', retriever provides 'distance'
             if logged_chunk.get('score') == 0.5:
                 print("Score was correctly logged.")
             else:
                 print(f"Score was NOT logged correctly. Got: {logged_chunk.get('score')}")

if __name__ == "__main__":
    unittest.main()
