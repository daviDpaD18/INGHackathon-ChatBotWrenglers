"""
Document preprocessing: clean, chunk, deduplicate, and save to JSONL.
Output: chunks.jsonl with metadata (doc_name, file_path, chunk_id, text, char positions)
"""

import re
import json
from pathlib import Path
from hashlib import sha1

DOCS_DIR = Path(r"c:\Users\david\Desktop\hackathonING\Docs")
OUT_PATH = Path(r"c:\Users\david\Desktop\hackathonING\chunks.jsonl")

# tunable parameters
CHUNK_TARGET_CHARS = 2400   # ~600 tokens
CHUNK_OVERLAP_CHARS = 400   # overlap for context


def clean_text(text: str) -> str:
    """Normalize whitespace, remove non-ASCII, control chars."""
    if not text:
        return ""
    t = re.sub(r'\s+', ' ', text)  # normalize spaces
    t = re.sub(r'[^\x20-\x7E\n\t]', ' ', t)  # remove non-printable
    return t.strip()


def split_into_chunks(text: str, target=CHUNK_TARGET_CHARS, overlap=CHUNK_OVERLAP_CHARS):
    """
    Split text into semantic chunks using sentence boundaries.
    Chunks target `target` chars with `overlap` char overlap between adjacent chunks.
    """
    if not text or len(text) < target // 2:
        return [text] if text else []
    
    # split by sentence-like boundaries
    sentences = re.split(r'(?<=[.!?])\s+', text)
    chunks = []
    current_chunk = ""
    
    for sentence in sentences:
        sentence = sentence.strip()
        if not sentence:
            continue
        
        # if adding sentence keeps us under target, accumulate
        test_str = (current_chunk + " " + sentence).strip() if current_chunk else sentence
        
        if len(test_str) <= target:
            current_chunk = test_str
        else:
            # flush current chunk
            if current_chunk:
                chunks.append(current_chunk)
            
            # if sentence itself is longer than target, split it
            if len(sentence) > target:
                start = 0
                while start < len(sentence):
                    end = min(start + target, len(sentence))
                    chunks.append(sentence[start:end].strip())
                    start = end - overlap if end < len(sentence) else end
                current_chunk = ""
            else:
                current_chunk = sentence
    
    if current_chunk:
        chunks.append(current_chunk)
    
    # apply overlap: reconstruct so adjacent chunks share tail/head
    if overlap > 0 and len(chunks) > 1:
        overlapped = [chunks[0]]
        for i in range(1, len(chunks)):
            prev = overlapped[-1]
            curr = chunks[i]
            # extract overlap snippet from end of previous chunk
            overlap_text = prev[-overlap:] if len(prev) >= overlap else prev
            # prepend to current chunk for context
            combined = (overlap_text + " " + curr).strip()
            overlapped.append(combined)
        return overlapped
    
    return chunks


def extract_text_from_file(path: Path) -> str:
    """Extract text from .txt or .pdf files."""
    if path.suffix.lower() == ".txt":
        return path.read_text(encoding='utf-8', errors='ignore')
    
    if path.suffix.lower() == ".pdf":
        try:
            import pdfplumber
            with pdfplumber.open(path) as pdf:
                pages = [p.extract_text() or "" for p in pdf.pages]
                return "\n".join(pages)
        except Exception as e:
            print(f"  Warning: pdfplumber failed on {path.name}: {e}")
            # fallback: try binary read
            try:
                return path.read_text(encoding='latin-1', errors='ignore')
            except Exception:
                return ""
    
    # unknown format, try binary fallback
    try:
        return path.read_text(encoding='utf-8', errors='ignore')
    except Exception:
        return ""


def chunk_documents(deduplicate=True):
    """Extract, clean, chunk all docs, optionally deduplicate, and save as JSONL."""
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    
    seen_hashes = set()
    chunk_count = 0
    skipped = 0
    
    with OUT_PATH.open('w', encoding='utf-8') as f_out:
        for file_path in sorted(DOCS_DIR.glob('*')):
            if not file_path.is_file():
                continue
            
            print(f"Processing {file_path.name}...", end=" ", flush=True)
            
            raw_text = extract_text_from_file(file_path)
            if not raw_text:
                print("(no text extracted)")
                continue
            
            clean = clean_text(raw_text)
            if not clean:
                print("(empty after cleaning)")
                continue
            
            chunks = split_into_chunks(clean)
            
            for chunk_idx, chunk_text in enumerate(chunks):
                if not chunk_text.strip():
                    continue
                
                # simple deduplication by SHA1
                chunk_hash = sha1(chunk_text.encode('utf-8')).hexdigest()
                if deduplicate and chunk_hash in seen_hashes:
                    skipped += 1
                    continue
                
                seen_hashes.add(chunk_hash)
                
                # find position in original text (approximate)
                try:
                    start_pos = clean.find(chunk_text)
                    if start_pos == -1:
                        start_pos = 0
                    end_pos = start_pos + len(chunk_text)
                except Exception:
                    start_pos, end_pos = 0, 0
                
                record = {
                    "doc_name": file_path.name,
                    "file_path": str(file_path.absolute()),
                    "chunk_id": f"{file_path.stem}__{chunk_idx}",
                    "chunk_index": chunk_idx,
                    "text": chunk_text,
                    "char_start": start_pos,
                    "char_end": end_pos,
                    "chunk_len": len(chunk_text)
                }
                
                f_out.write(json.dumps(record, ensure_ascii=False) + "\n")
                chunk_count += 1
    
    print(f"\n✓ Saved {chunk_count} chunks to {OUT_PATH}")
    if deduplicate:
        print(f"  (skipped {skipped} near-duplicates)")
    
    return chunk_count


if __name__ == "__main__":
    chunk_documents(deduplicate=True)
