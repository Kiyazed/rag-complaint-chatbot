import pandas as pd
import numpy as np
import json
from pathlib import Path


print("\n Loading filtered data...")
try:
    df = pd.read_csv(r'data\filtered_complaints.csv')
    print(f" Loaded {len(df):,} records")
except Exception as e:
    print(f"❌ ERROR: {e}")
    exit()

# SAMPLE 12,000 RECORDS
print("\n Sampling 12,000 records...")
sample_size = min(12000, len(df))
df_sample = df.sample(n=sample_size, random_state=42)
print(f" Sampled {len(df_sample):,} records")

#  CHUNK TEXT
print("\nChunking narratives (500 chars each)...")

def chunk_text(text, chunk_size=500, overlap=50):
    """Split text into overlapping chunks"""
    if pd.isna(text) or len(str(text)) < chunk_size:
        return [str(text)]
    
    text = str(text)
    chunks = []
    step = chunk_size - overlap
    
    for i in range(0, len(text), step):
        chunk = text[i:i+chunk_size]
        chunks.append(chunk)
        if i + chunk_size >= len(text):
            break
    
    return chunks

all_chunks = []
chunk_metadata = []

for idx, row in df_sample.iterrows():
    narrative = row['narrative']
    
    if pd.isna(narrative) or str(narrative).strip() == '':
        continue
    
    chunks = chunk_text(narrative)
    
    for chunk_idx, chunk_text_content in enumerate(chunks):
        all_chunks.append(chunk_text_content)
        
        metadata = {
            'complaint_id': str(idx),
            'product': row['product'],
            'issue': row.get('issue', ''),
            'chunk_index': chunk_idx,
            'total_chunks': len(chunks),
            'chunk_text': chunk_text_content[:200]
        }
        chunk_metadata.append(metadata)

print(f" Created {len(all_chunks):,} chunks")
if len(all_chunks) > 0:
    print(f"   Average {len(all_chunks)/len(df_sample):.1f} chunks per complaint")

#  LOAD EMBEDDING MODEL 
print("\n Loading embedding model...")

try:
    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer('all-MiniLM-L6-v2')
    print(" Model loaded!")
except Exception as e:
    print(f"❌ ERROR: {e}")
    print("   Try: pip install sentence-transformers torch")
    exit()

#  GENERATE EMBEDDINGS 
print("\n Generating embeddings (this takes 5-15 minutes)...")
print("   ⏳ Don't close this window!\n")

try:
    embeddings = model.encode(all_chunks, batch_size=32, show_progress_bar=True)
    print(f"\n Generated {len(embeddings):,} embeddings")
    print(f"   Dimensions: {embeddings.shape}")
except Exception as e:
    print(f"❌ ERROR: {e}")
    exit()

# CREATE FAISS INDEX 
print("\n[STEP 6] Creating FAISS vector store...")

try:
    import faiss
except ImportError:
    print("❌ FAISS not installed")
    print("   Try: pip install faiss-cpu")
    exit()

embedding_dim = embeddings.shape[1]
index = faiss.IndexFlatL2(embedding_dim)
index.add(embeddings.astype(np.float32))

print(f" Vector store created")
print(f"   Vectors: {index.ntotal:,}")
print(f"   Dimensions: {embedding_dim}")

#  SAVE TO DISK
print("\n Saving to disk...")

Path('vector_store').mkdir(exist_ok=True)

# Save FAISS index
faiss.write_index(index, r'vector_store\faiss_index.index')
print("Saved: vector_store\\faiss_index.index")

# Save metadata
with open(r'vector_store\faiss_index.metadata.json', 'w') as f:
    json.dump(chunk_metadata, f)
print(" Saved: vector_store\\faiss_index.metadata.json")


print(f"\nResults:")
print(f"  • Sampled complaints: {len(df_sample):,}")
print(f"  • Total chunks: {len(all_chunks):,}")
print(f"  • Embeddings created: {len(embeddings):,}")
print(f"  • Vector dimensions: {embedding_dim}")
