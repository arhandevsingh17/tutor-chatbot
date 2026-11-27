from chunk_document import create_chunks
from chatbot import run_chatbot
from clean_document import clean_document
from evaluation import hit_rate_at_k, test_dataset
from load_document import load_document
from vector_database import store_vectors


def main():
    """Run the full PDF RAG pipeline: ingestion, indexing, evaluation, and chat."""
    print("1. Loading PDF document...")
    load_document()

    print("2. Cleaning extracted text...")
    clean_document()

    print("3. Creating text chunks...")
    create_chunks()

    print("4. Generating embeddings and storing vectors in ChromaDB...")
    store_vectors()

    print("\n5. Evaluating retrieval with Hit Rate@5...")
    hit_rate_at_k(test_dataset, k=5)

    print("\n6. Starting chatbot...")
    run_chatbot()


if __name__ == "__main__":
    main()
