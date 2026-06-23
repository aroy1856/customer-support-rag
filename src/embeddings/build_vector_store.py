"""Simplified vector store builder using LangChain's Chroma."""

import json
import logging
import uuid
from typing import List
from langchain_chroma import Chroma
from langchain_core.embeddings import Embeddings

from src.utils.config import Config

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class NoOpEmbeddings(Embeddings):
    """No-op embeddings for building vector store from pre-computed embeddings.
    """

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        raise NotImplementedError("Embeddings should be pre-computed")

    def embed_query(self, text: str) -> List[float]:
        raise NotImplementedError("Embeddings should be pre-computed")


def build_vector_store():
    """Build the vector store from processed chunks."""

    logger.info("=" * 60)
    logger.info("Building Vector Store with LangChain Chroma")
    logger.info("=" * 60)

    # Load chunks with embeddings
    chunks_file = Config.CHUNKS_DATA_DIR / "chunks_with_embeddings.json"
    logger.info(f"\nLoading chunks from {chunks_file}...")

    with open(chunks_file, 'r', encoding='utf-8') as f:
        chunks = json.load(f)

    logger.info(f"Loaded {len(chunks)} chunks")

    # Initialize No-Op embeddings (we use pre-computed embeddings)
    # This avoids OpenAI API requirement and costs during build
    embeddings = NoOpEmbeddings()

    # Create Chroma vector store
    logger.info(
        f"\nCreating Chroma vector store at {Config.VECTOR_STORE_PATH}..."
    )

    # Initialize Chroma client
    vectorstore = Chroma(
        collection_name=Config.COLLECTION_NAME,
        embedding_function=embeddings,
        persist_directory=str(Config.VECTOR_STORE_PATH)
    )

    # Clear existing data to ensure a fresh build
    try:
        # Get all IDs from the collection
        existing_ids = vectorstore.get()['ids']
        if existing_ids:
            logger.info(
                f"Clearing {len(existing_ids)} existing documents "
                "from vector store..."
            )
            # split into batches of 40k if needed, simple delete is fine
            vectorstore.delete(ids=existing_ids)
            logger.info("Vector store cleared.")
    except Exception as e:
        logger.warning(f"Could not clear existing collection: {e}")

    # Prepare data for batch insertion
    logger.info("Preparing data for vector store insertion...")
    ids = []
    documents = []
    metadatas = []
    embedding_vectors = []

    for chunk in chunks:
        # Generate unique ID
        chunk_id = str(uuid.uuid4())
        ids.append(chunk_id)

        # Add content
        documents.append(chunk['content'])

        # Add embedding
        if 'embedding' in chunk:
            embedding_vectors.append(chunk['embedding'])
        else:
            logger.warning("Chunk missing embedding! This will cause errors.")
            raise ValueError("Chunk missing embedding")

        # Convert metadata values to strings
        metadata = {}
        for key, value in chunk['metadata'].items():
            metadata[key] = str(value)
        metadatas.append(metadata)

    logger.info(f"Adding {len(documents)} documents to vector store...")

    # Use underlying collection to add pre-computed embeddings
    # Bypasses re-computation of embeddings which is slow and expensive
    vectorstore._collection.add(
        ids=ids,
        embeddings=embedding_vectors,
        metadatas=metadatas,
        documents=documents
    )

    logger.info("[OK] Vector store created successfully!")
    logger.info(f"Collection: {Config.COLLECTION_NAME}")
    logger.info(f"Location: {Config.VECTOR_STORE_PATH}")
    logger.info(f"Total documents: {vectorstore._collection.count()}")

    logger.info("\n" + "=" * 60)
    logger.info("[SUCCESS] Vector store build complete!")
    logger.info("=" * 60)

    return vectorstore


if __name__ == "__main__":
    try:
        build_vector_store()
    except Exception as e:
        logger.error(f"[ERROR] Failed to build vector store: {e}")
        import traceback
        traceback.print_exc()
        exit(1)
