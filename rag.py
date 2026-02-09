"""
RAG Pipeline: Orchestrates document retrieval, colleague matching, and LLM generation.
Supports Gemini (primary) and OpenAI (fallback).
"""

import json
import os
import sys
from abc import ABC, abstractmethod
from pathlib import Path
from typing import List, Dict, Any, Optional, Tuple
from datetime import datetime

import numpy as np
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# Try to import sentence transformers for query embedding
try:
    from sentence_transformers import SentenceTransformer
except ImportError:
    raise ImportError("sentence-transformers required. Install with: pip install sentence-transformers")

# Try to import FAISS
try:
    import faiss
except ImportError:
    raise ImportError("faiss-cpu required. Install with: pip install faiss-cpu")

# LLM imports
try:
    import google.generativeai as genai
    GEMINI_AVAILABLE = True
except ImportError:
    GEMINI_AVAILABLE = False

try:
    import openai
    OPENAI_AVAILABLE = True
except ImportError:
    OPENAI_AVAILABLE = False

try:
    from rank_bm25 import BM25Okapi
    BM25_AVAILABLE = True
except ImportError:
    BM25_AVAILABLE = False


# Paths
WORKSPACE = Path(__file__).parent
EMBEDDINGS_DIR = WORKSPACE / "embeddings"
CHUNKS_PATH = WORKSPACE / "chunks.jsonl"

# Import modules
sys.path.insert(0, str(WORKSPACE))
from employees import recommend_colleagues, list_employees
from links import recommend_links, list_links
from incidents import recommend_incidents, list_incidents


class LLMAdapter(ABC):
    """Abstract base for LLM providers."""
    
    @abstractmethod
    def generate(self, prompt: str, temperature: float = 0.2) -> str:
        """Generate text from prompt."""
        pass

class GeminiAdapter(LLMAdapter):
    """Google Gemini API adapter."""
    
    def __init__(self, api_key: Optional[str] = None, model: str = "gemini-2.5-flash"):
        if not GEMINI_AVAILABLE:
            raise ImportError("google-generativeai not installed. Install with: pip install google-generativeai")
        
        api_key = api_key or os.getenv("GEMINI_API_KEY")
        if not api_key:
            raise ValueError("GEMINI_API_KEY not found in environment or .env file")
        
        genai.configure(api_key=api_key)
        self.model_name = model
        
        # Only try gemini-2.5-flash (the one that works)
        try:
            self.model = genai.GenerativeModel(model)
            print(f"✓ Gemini adapter initialized with {model}")
        except Exception as e:
            print(f"  Failed to initialize {model}: {e}")
            raise RuntimeError(f"Could not initialize Gemini model {model}")
    
    def generate(self, prompt: str, temperature: float = 0.2) -> str:
        """Call Gemini API with timeout and token limit."""
        import time
        
        try:
            print(f"  [Gemini] Sending request (temp={temperature})...")
            start_time = time.time()
            
            # Call Gemini with limits
            response = self.model.generate_content(
                prompt,
                generation_config={
                    "temperature": temperature,
                    "top_p": 0.95,
                    "top_k": 40,
                    "max_output_tokens": 800,  # Limit response length
                },
                request_options={'timeout': 30}  # 30 second timeout
            )
            
            elapsed = time.time() - start_time
            print(f"  [Gemini] ✓ Response in {elapsed:.1f}s")
            
            # Check if response is valid
            if not response or not hasattr(response, 'text') or not response.text:
                raise RuntimeError("Gemini returned empty response")
            
            return response.text
            
        except Exception as e:
            print(f"  [Gemini] ✗ Error: {str(e)[:100]}")
            raise RuntimeError(f"Gemini API error: {e}")

class OpenAIAdapter(LLMAdapter):
    """OpenAI API adapter (fallback)."""
    
    def __init__(self, api_key: Optional[str] = None, model: str = "gpt-4o-mini"):
        if not OPENAI_AVAILABLE:
            raise ImportError("openai not installed. Install with: pip install openai")
        
        api_key = api_key or os.getenv("OPENAI_API_KEY")
        if not api_key:
            raise ValueError("OPENAI_API_KEY not found in environment or .env file")
        
        openai.api_key = api_key
        self.model = model
        self.client = openai.OpenAI(api_key=api_key)
        print(f"✓ OpenAI adapter initialized ({model})")
    
    def generate(self, prompt: str, temperature: float = 0.2) -> str:
        """Call OpenAI API."""
        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[{"role": "user", "content": prompt}],
                temperature=temperature,
                max_tokens=2000
            )
            return response.choices[0].message.content
        except Exception as e:
            raise RuntimeError(f"OpenAI API error: {e}")


class RAGPipeline:
    """
    RAG Pipeline: Retrieves documents and colleagues, generates answers.
    
    Usage:
        pipeline = RAGPipeline(llm_provider="openai")
        response = pipeline.generate_answer("How do I set up PostgreSQL replication?")
        print(response["answer"])
        print(response["sources"])
        print(response["colleagues"])
    """
    
    def __init__(
        self,
        llm_provider: str = "openai",
        embedding_model: str = "all-mpnet-base-v2",
        chunk_top_k: int = 5,
        colleague_top_k: int = 3
    ):
        """
        Initialize RAG pipeline.
        
        Args:
            llm_provider: "openai" or "gemini"
            embedding_model: HuggingFace model name
            chunk_top_k: Number of document chunks to retrieve
            colleague_top_k: Number of colleagues to recommend
        """
        self.chunk_top_k = chunk_top_k
        self.colleague_top_k = colleague_top_k
        
        # Load embedding model
        print(f"Loading embedding model: {embedding_model}...", end=" ", flush=True)
        self.embedding_model = SentenceTransformer(embedding_model)
        print("✓")
        
        # Load FAISS index and metadata
        print("Loading FAISS index...", end=" ", flush=True)
        self.faiss_index = self._load_faiss_index()
        self.chunk_metadata = self._load_chunk_metadata()
        print(f"✓ ({len(self.chunk_metadata)} chunks)")
        
        # Build BM25 index for keyword search
        print("Building BM25 index...", end=" ", flush=True)
        self.bm25_index = self._build_bm25_index()
        print("✓")
        
        # Initialize LLM
        if llm_provider.lower() == "openai":
            self.llm = OpenAIAdapter()
        elif llm_provider.lower() == "gemini":
            self.llm = GeminiAdapter()
        else:
            raise ValueError(f"Unknown LLM provider: {llm_provider}")
        
        self.llm_provider = llm_provider.lower()
    
    def _load_faiss_index(self) -> faiss.IndexFlatL2:
        """Load FAISS index from disk."""
        index_path = EMBEDDINGS_DIR / "faiss_chunks.index"
        if not index_path.exists():
            raise FileNotFoundError(f"FAISS index not found at {index_path}")
        return faiss.read_index(str(index_path))
    
    def _load_chunk_metadata(self) -> List[Dict[str, Any]]:
        """Load chunk metadata from JSONL."""
        metadata_path = EMBEDDINGS_DIR / "chunks_metadata.jsonl"
        if not metadata_path.exists():
            raise FileNotFoundError(f"Chunk metadata not found at {metadata_path}")
        
        metadata = []
        with metadata_path.open('r', encoding='utf-8') as f:
            for line in f:
                if line.strip():
                    metadata.append(json.loads(line))
        return metadata
    
    def _build_bm25_index(self) -> BM25Okapi:
        """Build BM25 index from chunk corpus."""
        if not BM25_AVAILABLE:
            print("(rank-bm25 not available, skipping BM25)")
            return None
        
        # Load all chunk texts
        corpus = []
        with CHUNKS_PATH.open('r', encoding='utf-8') as f:
            for line in f:
                if line.strip():
                    chunk = json.loads(line)
                    text = chunk["text"]
                    # Tokenize: simple split + lowercase
                    tokens = text.lower().split()
                    corpus.append(tokens)
        
        # Build BM25 index
        return BM25Okapi(corpus)
    
    def _get_chunk_text(self, chunk_index: int) -> str:
        """Retrieve chunk text from chunks.jsonl by index."""
        with CHUNKS_PATH.open('r', encoding='utf-8') as f:
            for i, line in enumerate(f):
                if i == chunk_index:
                    return json.loads(line)["text"]
        return ""
    
    def _retrieve_chunks_bm25(self, query: str, top_k: int = 10) -> List[Tuple[int, float]]:
        """
        BM25 keyword search.
        Returns list of (chunk_index, bm25_score) tuples.
        """
        if not self.bm25_index:
            return []
        
        # Tokenize query
        query_tokens = query.lower().split()
        
        # Get BM25 scores for all chunks
        scores = self.bm25_index.get_scores(query_tokens)
        
        # Get top-k indices
        top_indices = np.argsort(-scores)[:top_k]
        
        # Return (index, score) for non-zero scores
        results = []
        for idx in top_indices:
            if scores[idx] > 0:
                results.append((int(idx), float(scores[idx])))
        
        return results
    
    def retrieve_chunks_hybrid(
        self,
        query: str,
        top_k: Optional[int] = None,
        semantic_weight: float = 0.7,
        keyword_weight: float = 0.3
    ) -> List[Dict[str, Any]]:
        """
        Hybrid retrieval: combine semantic (FAISS) + keyword (BM25) search.
        
        Args:
            query: User query string
            top_k: Number of results
            semantic_weight: Weight for semantic similarity (0-1)
            keyword_weight: Weight for keyword match (0-1)
        
        Returns:
            List of chunks sorted by combined score
        """
        top_k = top_k or self.chunk_top_k
        
        # Normalize weights
        total_weight = semantic_weight + keyword_weight
        semantic_weight = semantic_weight / total_weight
        keyword_weight = keyword_weight / total_weight
        
        # 1. Semantic search (FAISS)
        query_embedding = self.embedding_model.encode([query], convert_to_numpy=True)
        distances, indices = self.faiss_index.search(query_embedding.astype('float32'), top_k * 2)  # get 2x to account for missing BM25
        
        semantic_scores = {}
        for idx, dist in zip(indices[0], distances[0]):
            if idx >= 0:
                # Convert L2 distance to similarity (inverse)
                similarity = 1.0 / (1.0 + float(dist))
                semantic_scores[int(idx)] = similarity
        
        # Normalize semantic scores to 0-1
        if semantic_scores:
            max_semantic = max(semantic_scores.values())
            semantic_scores = {k: v / max_semantic for k, v in semantic_scores.items()}
        
        # 2. Keyword search (BM25)
        bm25_results = self._retrieve_chunks_bm25(query, top_k=top_k * 2)
        keyword_scores = {}
        for idx, score in bm25_results:
            keyword_scores[idx] = score
        
        # Normalize keyword scores to 0-1
        if keyword_scores:
            max_keyword = max(keyword_scores.values())
            if max_keyword > 0:
                keyword_scores = {k: v / max_keyword for k, v in keyword_scores.items()}
        
        # 3. Combine scores
        combined_scores = {}
        all_indices = set(semantic_scores.keys()) | set(keyword_scores.keys())
        
        for idx in all_indices:
            sem_score = semantic_scores.get(idx, 0.0) * semantic_weight
            kw_score = keyword_scores.get(idx, 0.0) * keyword_weight
            combined_scores[idx] = sem_score + kw_score
        
        # Sort by combined score
        sorted_indices = sorted(combined_scores.items(), key=lambda x: -x[1])[:top_k]
        
        # Build results
        results = []
        for rank, (idx, combined_score) in enumerate(sorted_indices, 1):
            meta = self.chunk_metadata[idx]
            text = self._get_chunk_text(meta["index"])
            
            results.append({
                "rank": rank,
                "metadata": meta,
                "combined_score": float(combined_score),
                "semantic_score": float(semantic_scores.get(idx, 0.0)),
                "keyword_score": float(keyword_scores.get(idx, 0.0)),
                "text": text[:500] + "..." if len(text) > 500 else text
            })
        
        return results
    
    def retrieve_chunks(self, query: str, top_k: Optional[int] = None) -> List[Dict[str, Any]]:
        """
        Retrieve most similar chunks using hybrid retrieval (semantic + keyword).
        
        Args:
            query: User query string
            top_k: Override default top_k
        
        Returns:
            List of dicts: {metadata, distance, text, rank}
        """
        # Use hybrid retrieval by default
        return self.retrieve_chunks_hybrid(query, top_k=top_k)
    
    def retrieve_colleagues(self, query: str, top_k: Optional[int] = None) -> List[Dict[str, Any]]:
        """
        Retrieve recommended colleagues using TF-IDF.
        
        Args:
            query: User query string
            top_k: Override default top_k
        
        Returns:
            List of dicts: {employee, score, matched_skills}
        """
        top_k = top_k or self.colleague_top_k
        
        try:
            results = recommend_colleagues(query, top_k=top_k, min_score=0.0)
            return results
        except Exception as e:
            print(f"Warning: Failed to retrieve colleagues: {e}")
            return []
    
    def format_prompt(
        self,
        query: str,
        chunks: List[Dict[str, Any]],
        colleagues: List[Dict[str, Any]]
    ) -> str:
        """Enhanced prompt with better structure and examples."""
        
        # Organize context by document
        docs_grouped = {}
        for chunk in chunks:
            doc_name = chunk["metadata"]["doc_name"]
            if doc_name not in docs_grouped:
                docs_grouped[doc_name] = []
            docs_grouped[doc_name].append(chunk)
        
        context_text = "=== DOCUMENTATION CONTEXT ===\n\n"
        for doc_name, doc_chunks in docs_grouped.items():
            context_text += f"📄 {doc_name}\n"
            for chunk in doc_chunks:
                chunk_id = chunk["metadata"]["chunk_id"]
                text = chunk["text"]
                context_text += f"  [{chunk_id}] {text}\n\n"
        
        # Format colleagues
        colleague_text = ""
        if colleagues:
            colleague_text = "\n=== EXPERT COLLEAGUES ===\n"
            for col in colleagues:
                emp = col["employee"]
                skills = ", ".join(col.get("matched_skills", [])[:3])
                colleague_text += f"• {emp['name']} ({emp['role']}) - {skills}\n"
                colleague_text += f"  📧 {emp['contact']}\n"
        
        # Detect query type
        query_lower = query.lower()
        response_hint = ""
        if any(word in query_lower for word in ["how", "setup", "configure"]):
            response_hint = "Provide step-by-step instructions with commands when available."
        elif "troubleshoot" in query_lower or "error" in query_lower:
            response_hint = "Focus on diagnostics and solutions."
        
        prompt = f"""You are a technical documentation assistant helping employees find answers from internal IT documentation.

    {context_text}

    {colleague_text}

    TASK:
    Answer the user's question using ONLY the documentation above. {response_hint}

    GUIDELINES:
    ✓ Be specific: include commands, paths, or configurations from the docs
    ✓ Cite sources: use [doc_name - chunk_id] format
    ✓ Structure your answer clearly with sections if it's complex
    ✓ If docs are incomplete, explicitly state what's missing
    ✓ Mention relevant colleagues naturally if human help would be valuable
    ✗ Never invent information not in the documentation
    ✗ Never combine conflicting information from different sources

    QUESTION: {query}

    ANSWER:"""
        
        return prompt
    
    def generate_answer(
        self,
        query: str,
        return_intermediate: bool = False
    ) -> Dict[str, Any]:
        """
        Full RAG pipeline: retrieve chunks, colleagues, generate answer.
        
        Args:
            query: User question
            return_intermediate: Include retrieved chunks/colleagues in response
        
        Returns:
            Structured response dict
        """
        print(f"\n🔍 Processing query: {query}\n")
        
        # Retrieve chunks and colleagues
        print("  Retrieving documentation...", end=" ", flush=True)
        chunks = self.retrieve_chunks(query)
        print(f"✓ ({len(chunks)} chunks)")
        
        print("  Retrieving colleagues...", end=" ", flush=True)
        colleagues = self.retrieve_colleagues(query)
        print(f"✓ ({len(colleagues)} colleagues)")
        
        print("  Retrieving useful links...", end=" ", flush=True)
        links = recommend_links(query, top_k=3, min_score=0.05)
        print(f"✓ ({len(links)} links)")
        
        print("  Retrieving related incidents...", end=" ", flush=True)
        incidents = recommend_incidents(query, top_k=3, min_score=0.05)
        print(f"✓ ({len(incidents)} incidents)")
        
        # Format prompt
        print("  Formatting prompt...", end=" ", flush=True)
        prompt = self.format_prompt(query, chunks, colleagues)
        print("✓")
        
        # Generate answer
        print(f"  Calling {self.llm_provider.upper()} API...", end=" ", flush=True)
        answer_text = self.llm.generate(prompt, temperature=0.2)
        print("✓")
        
        # Extract sources from answer (chunks mentioned)
        sources = [
            {
                "rank": chunk["rank"],
                "doc_name": chunk["metadata"]["doc_name"],
                "chunk_id": chunk["metadata"]["chunk_id"],
                "relevance_score": chunk.get("combined_score", chunk.get("distance", 0.0)),
                "semantic_score": chunk.get("semantic_score", 0.0),
                "keyword_score": chunk.get("keyword_score", 0.0),
                "excerpt": chunk["text"][:200] + "..." if len(chunk["text"]) > 200 else chunk["text"]
            }
            for chunk in chunks
        ]
        
        # Extract colleague info
        colleague_info = [
            {
                "name": c["employee"]["name"],
                "role": c["employee"]["role"],
                "contact": c["employee"]["contact"],
                "matched_skills": c.get("matched_skills", []),
                "relevance_score": c["score"],
                "on_call": c.get("on_call", False)
            }
            for c in colleagues
        ]
        
        # Extract link info
        link_info = [
            {
                "name": l["link"]["name"],
                "description": l["link"].get("description", ""),
                "url": l["link"]["link"],
                "relevance_score": l["score"]
            }
            for l in links
        ]
        
        # Extract incident info
        incident_info = [
            {
                "id": i["incident"]["id"],
                "description": i["incident"]["description"],
                "assignTo": i["incident"].get("assignTo", "Unassigned"),
                "incidentState": i["incident"].get("incidentState", "Unknown"),
                "relevance_score": i["score"]
            }
            for i in incidents
        ]
        
        response = {
            "query": query,
            "answer": answer_text,
            "sources": sources,
            "colleagues": colleague_info,
            "links": link_info,
            "incidents": incident_info,
            "timestamp": datetime.now().isoformat(),
            "llm_provider": self.llm_provider
        }
        
        if return_intermediate:
            response["retrieved_chunks"] = chunks
            response["retrieved_colleagues"] = colleagues
            response["retrieved_links"] = links
            response["retrieved_incidents"] = incidents
        
        return response
    
    def save_response(self, response: Dict[str, Any], output_path: Optional[Path] = None):
        """Save response to JSON file."""
        if output_path is None:
            output_path = WORKSPACE / "rag_responses.jsonl"
        
        with output_path.open('a', encoding='utf-8') as f:
            f.write(json.dumps(response, ensure_ascii=False) + "\n")
        
        print(f"Saved response to {output_path}")


def demo():
    """Demo the RAG pipeline with sample queries."""
    pipeline = RAGPipeline(llm_provider="openai", chunk_top_k=7, colleague_top_k=1)
    
    queries = [
        "How do I set up replication?",
        "What are the best practices for UNIX system administration?",
        "How do I create a gtm backup?",
    ]
    
    for query in queries:
        response = pipeline.generate_answer(query)
        
        print("\n" + "="*80)
        print(f"Q: {response['query']}")
        print("="*80)
        print(f"\nA: {response['answer']}")
        
        if response['sources']:
            print("\n📚 Sources (with hybrid retrieval scores):")
            for src in response['sources']:
                relevance = src.get('relevance_score', src.get('similarity_score', 0))
                semantic = src.get('semantic_score', 'N/A')
                keyword = src.get('keyword_score', 'N/A')
                print(f"  [{src['rank']}] {src['doc_name']} [{src['chunk_id']}]")
                if isinstance(semantic, float) and isinstance(keyword, float):
                    print(f"      Relevance: {relevance:.2%} | Semantic: {semantic:.2%} | Keyword: {keyword:.2%}")
                else:
                    print(f"      Relevance: {relevance:.2%}")
        
        if response['colleagues']:
            print("\n🧑‍💼 Recommended Colleagues:")
            for col in response['colleagues']:
                skills = f" ({', '.join(col['matched_skills'])})" if col['matched_skills'] else ""
                print(f"  - {col['name']} - {col['role']}{skills}")
                print(f"    📧 {col['contact']}")
        
        pipeline.save_response(response)


if __name__ == "__main__":
    demo()
