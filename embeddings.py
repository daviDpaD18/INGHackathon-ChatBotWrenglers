"""
Embeddings generation and vector index management.
- Embed document chunks using all-mpnet-base-v2 (with GPU support).
- Build and persist FAISS index for fast retrieval.
- Embed employees separately for colleague recommendations.
"""

import json
import numpy as np
from pathlib import Path
from typing import List, Dict, Any, Optional, Tuple
import time

try:
    from sentence_transformers import SentenceTransformer
    import faiss
except ImportError:
    raise ImportError(
        "Required packages missing. Install with:\n"
        "pip install sentence-transformers faiss-cpu\n"
        "For GPU support: pip install faiss-gpu"
    )


# Paths
WORKSPACE = Path(r"c:\Users\david\Desktop\hackathonING")
CHUNKS_PATH = WORKSPACE / "chunks.jsonl"
EMPLOYEES_PATH = WORKSPACE / "employees.json"
EMBEDDINGS_DIR = WORKSPACE / "embeddings"

EMBEDDINGS_DIR.mkdir(exist_ok=True)

CHUNK_EMBEDDINGS_PATH = EMBEDDINGS_DIR / "chunks_embeddings.npy"
CHUNK_METADATA_PATH = EMBEDDINGS_DIR / "chunks_metadata.jsonl"
FAISS_INDEX_PATH = EMBEDDINGS_DIR / "faiss_chunks.index"

EMPLOYEE_EMBEDDINGS_PATH = EMBEDDINGS_DIR / "employees_embeddings.npy"
EMPLOYEE_METADATA_PATH = EMBEDDINGS_DIR / "employees_metadata.jsonl"


class EmbeddingsManager:
    """Handle embedding generation, FAISS indexing, and persistence."""
    
    def __init__(self, model_name: str = "all-mpnet-base-v2"):
        """
        Initialize embedding model (auto-detects GPU).
        
        Args:
            model_name: HuggingFace model identifier.
        """
        self.model_name = model_name
        print(f"Loading {model_name}...", end=" ", flush=True)
        self.model = SentenceTransformer(model_name)
        print("✓")
        
        # Detect device
        self.device = self.model.device
        print(f"Using device: {self.device}")
        self.embedding_dim = self.model.get_sentence_embedding_dimension()
        print(f"Embedding dimension: {self.embedding_dim}")
    
    def embed_texts(
        self,
        texts: List[str],
        batch_size: int = 32,
        show_progress: bool = True
    ) -> np.ndarray:
        """
        Embed a list of texts in batches.
        
        Args:
            texts: List of text strings.
            batch_size: Batch size for encoding (tune for your hardware).
            show_progress: Print progress.
        
        Returns:
            numpy array of shape (len(texts), embedding_dim).
        """
        if show_progress:
            print(f"Embedding {len(texts)} texts in batches of {batch_size}...")
        
        embeddings = self.model.encode(
            texts,
            batch_size=batch_size,
            show_progress_bar=show_progress,
            convert_to_numpy=True
        )
        return embeddings
    
    def build_faiss_index(self, embeddings: np.ndarray) -> faiss.IndexFlatL2:
        """
        Build FAISS index (L2 distance).
        
        Args:
            embeddings: numpy array of shape (n, dim).
        
        Returns:
            FAISS index object.
        """
        print(f"Building FAISS index ({embeddings.shape[0]} vectors)...", end=" ", flush=True)
        index = faiss.IndexFlatL2(embeddings.shape[1])
        index.add(embeddings.astype('float32'))
        print("✓")
        return index
    
    def save_index(self, index: faiss.IndexFlatL2, path: Path):
        """Save FAISS index to disk."""
        faiss.write_index(index, str(path))
        print(f"Saved index to {path}")
    
    def load_index(self, path: Path) -> faiss.IndexFlatL2:
        """Load FAISS index from disk."""
        if not path.exists():
            raise FileNotFoundError(f"Index not found: {path}")
        return faiss.read_index(str(path))
    
    @staticmethod
    def save_embeddings(embeddings: np.ndarray, path: Path):
        """Save embeddings as numpy binary."""
        np.save(path, embeddings)
        print(f"Saved embeddings to {path}")
    
    @staticmethod
    def load_embeddings(path: Path) -> np.ndarray:
        """Load embeddings from numpy binary."""
        if not path.exists():
            raise FileNotFoundError(f"Embeddings not found: {path}")
        return np.load(path)
    
    @staticmethod
    def save_metadata(metadata: List[Dict[str, Any]], path: Path):
        """Save metadata as JSONL."""
        with path.open('w', encoding='utf-8') as f:
            for item in metadata:
                f.write(json.dumps(item, ensure_ascii=False) + "\n")
        print(f"Saved metadata to {path}")
    
    @staticmethod
    def load_metadata(path: Path) -> List[Dict[str, Any]]:
        """Load metadata from JSONL."""
        if not path.exists():
            return []
        metadata = []
        with path.open('r', encoding='utf-8') as f:
            for line in f:
                if line.strip():
                    metadata.append(json.loads(line))
        return metadata


def embed_chunks():
    """Load chunks.jsonl, embed, build FAISS index, and save artifacts."""
    if not CHUNKS_PATH.exists():
        raise FileNotFoundError(f"chunks.jsonl not found at {CHUNKS_PATH}")
    
    # Load chunks
    print(f"Loading chunks from {CHUNKS_PATH}...")
    chunks = []
    metadata = []
    
    with CHUNKS_PATH.open('r', encoding='utf-8') as f:
        for i, line in enumerate(f):
            if line.strip():
                record = json.loads(line)
                chunks.append(record["text"])
                # Keep essential metadata for retrieval
                metadata.append({
                    "index": i,
                    "doc_name": record["doc_name"],
                    "file_path": record["file_path"],
                    "chunk_id": record["chunk_id"],
                    "chunk_index": record.get("chunk_index", 0),
                    "chunk_len": len(record["text"])
                })
    
    print(f"Loaded {len(chunks)} chunks")
    
    # Embed
    manager = EmbeddingsManager()
    start = time.time()
    embeddings = manager.embed_texts(chunks, batch_size=32, show_progress=True)
    elapsed = time.time() - start
    print(f"Embedding took {elapsed:.1f}s ({len(chunks)/elapsed:.0f} chunks/sec)")
    
    # Build and save index
    index = manager.build_faiss_index(embeddings)
    manager.save_index(index, FAISS_INDEX_PATH)
    
    # Save embeddings and metadata
    manager.save_embeddings(embeddings, CHUNK_EMBEDDINGS_PATH)
    manager.save_metadata(metadata, CHUNK_METADATA_PATH)
    
    print(f"\n✓ Chunk embedding pipeline complete!")
    print(f"  - Embeddings: {CHUNK_EMBEDDINGS_PATH}")
    print(f"  - Index: {FAISS_INDEX_PATH}")
    print(f"  - Metadata: {CHUNK_METADATA_PATH}")
    
    return len(chunks)


def embed_employees():
    """Load employees.json, embed, and save for colleague recommendations."""
    if not EMPLOYEES_PATH.exists():
        raise FileNotFoundError(f"employees.json not found at {EMPLOYEES_PATH}")
    
    import sys
    sys.path.insert(0, str(WORKSPACE))
    from employees import load_employees, _employee_to_text
    
    print(f"Loading employees from {EMPLOYEES_PATH}...")
    employees = load_employees()
    print(f"Loaded {len(employees)} employees")
    
    # Convert to text
    texts = [_employee_to_text(e) for e in employees]
    
    # Embed
    manager = EmbeddingsManager()
    embeddings = manager.embed_texts(texts, batch_size=8, show_progress=False)
    
    # Save embeddings and metadata
    metadata = [
        {
            "index": i,
            "id": e["id"],
            "name": e["name"],
            "role": e["role"],
            "contact": e["contact"]
        }
        for i, e in enumerate(employees)
    ]
    
    manager.save_embeddings(embeddings, EMPLOYEE_EMBEDDINGS_PATH)
    manager.save_metadata(metadata, EMPLOYEE_METADATA_PATH)
    
    print(f"\n✓ Employee embedding complete!")
    print(f"  - Embeddings: {EMPLOYEE_EMBEDDINGS_PATH}")
    print(f"  - Metadata: {EMPLOYEE_METADATA_PATH}")
    
    return len(employees)


def retrieve_chunks(
    query: str,
    top_k: int = 5,
    threshold: Optional[float] = None
) -> List[Dict[str, Any]]:
    """
    Retrieve top-k most similar chunks for a query.
    
    Args:
        query: User query string.
        top_k: Number of results.
        threshold: Optional max distance threshold (lower = more similar).
    
    Returns:
        List of dicts: {metadata, distance, text}
    """
    manager = EmbeddingsManager()
    
    # Embed query
    query_embedding = manager.embed_texts([query], batch_size=1, show_progress=False)
    
    # Load index and metadata
    index = manager.load_index(FAISS_INDEX_PATH)
    metadata = manager.load_metadata(CHUNK_METADATA_PATH)
    
    # Search
    distances, indices = index.search(query_embedding.astype('float32'), top_k)
    distances = distances[0]
    indices = indices[0]
    
    # Reconstruct results
    results = []
    for dist, idx in zip(distances, indices):
        if idx >= 0:  # valid index
            if threshold is not None and dist > threshold:
                continue
            
            meta = metadata[idx]
            
            # Load chunk text from chunks.jsonl (slow but preserves exact text)
            with CHUNKS_PATH.open('r', encoding='utf-8') as f:
                for i, line in enumerate(f):
                    if i == meta["index"]:
                        chunk_text = json.loads(line)["text"]
                        break
            
            results.append({
                "metadata": meta,
                "distance": float(dist),
                "text": chunk_text
            })
    
    return results


if __name__ == "__main__":
    import sys
    
    if len(sys.argv) > 1 and sys.argv[1] == "employees":
        embed_employees()
    else:
        # Default: embed chunks
        embed_chunks()
        # Also embed employees
        embed_employees()
