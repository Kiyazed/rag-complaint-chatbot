import json
import numpy as np
import faiss
import os
from pathlib import Path

print("TASK 3: RAG CHATBOT WITH AI")


# STEP 1: LOAD VECTOR STORE
print("\n[STEP 1] Loading vector store...")
try:
    index = faiss.read_index(r'vector_store\faiss_index.index')
    with open(r'vector_store\faiss_index.metadata.json', 'r') as f:
        metadata = json.load(f)
    print(f"✅ Loaded {index.ntotal:,} vectors")
except Exception as e:
    print(f"❌ ERROR: {e}")
    exit()

# ===== STEP 2: LOAD EMBEDDING MODEL =====
print("\n[STEP 2] Loading embedding model...")
try:
    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer('all-MiniLM-L6-v2')
    print("✅ Model loaded!")
except Exception as e:
    print(f"❌ ERROR: {e}")
    exit()

# ===== STEP 3: LOAD LLM =====
print("\n[STEP 3] Loading LLM (AI model)...")

# Get Mistral API key
mistral_api_key = os.getenv('MISTRAL_API_KEY')

if not mistral_api_key:
    print("\n⚠️  MISTRAL_API_KEY not found!")
    print("\nYou need to set your API key. Do one of these:")
    print("\n1. Set environment variable (one-time):")
    print('   setx MISTRAL_API_KEY "your-api-key-here"')
    print("   (Then restart PowerShell)")
    print("\n2. OR enter it here:")
    mistral_api_key = input("Enter your Mistral API key: ").strip()

try:
    from mistralai.client import MistralClient
    from mistralai.models.chat_message import ChatMessage
    
    client = MistralClient(api_key=mistral_api_key)
    print("✅ Mistral LLM loaded!")
except Exception as e:
    print(f"❌ ERROR loading Mistral: {e}")
    print("   Try: pip install mistral-client")
    exit()

# ===== STEP 4: SEARCH FUNCTION =====
def search_complaints(question, k=5):
    """Search for similar complaints"""
    question_vector = model.encode([question])
    distances, indices = index.search(question_vector.astype(np.float32), k)
    
    results = []
    for idx in indices[0]:
        if idx < len(metadata):
            results.append(metadata[idx])
    
    return results

# ===== STEP 5: GENERATE ANSWER WITH AI =====
def generate_answer(question, complaints):
    """Generate answer using Mistral AI"""
    
    # Format complaints for the AI
    complaint_text = ""
    for i, complaint in enumerate(complaints, 1):
        complaint_text += f"\n{i}. Product: {complaint['product']}\n"
        complaint_text += f"   Issue: {complaint.get('issue', 'N/A')}\n"
        complaint_text += f"   Complaint: {complaint['chunk_text']}\n"
    
    # Create prompt
    prompt = f"""You are a financial analyst. Based on the following customer complaints, 
answer the user's question. Be concise and cite the complaints.

CUSTOMER COMPLAINTS:
{complaint_text}

USER QUESTION: {question}

ANSWER:"""
    
    try:
        # Call Mistral API
        message = ChatMessage(role="user", content=prompt)
        response = client.chat(model="mistral-small-latest", messages=[message])
        return response.choices[0].message.content
    except Exception as e:
        return f"❌ Error generating answer: {e}"

# ===== STEP 6: INTERACTIVE CHATBOT =====

print("RAG CHATBOT READY!")

print("\nAsk questions about complaints!")
print("Examples:")
print("  • Why do people complain about credit cards?")
print("  • What are common issues with money transfers?")
print("  • Why do people unhappy with their banks?")
print("\n(Type 'quit' to exit)\n")

while True:
    question = input("Q: ").strip()
    
    if question.lower() == 'quit':
        break
    
    if not question:
        continue
    
    print("\n⏳ Searching complaints...")
    
    # Search vector store
    complaints = search_complaints(question, k=5)
    
    print(f"Found {len(complaints)} related complaints")
    print("\n⏳ Generating answer with AI...\n")
    
    # Generate answer
    answer = generate_answer(question, complaints)
    
    # Show answer
    print("="*80)
    print("ANSWER:")
    print("="*80)
    print(answer)
    print("\n" + "="*80)
    print("SOURCES (Top 5 Related Complaints):")
    print("="*80)
    
    for i, complaint in enumerate(complaints, 1):
        print(f"\n{i}. Product: {complaint['product']}")
        print(f"   Issue: {complaint.get('issue', 'N/A')}")
        print(f"   Excerpt: {complaint['chunk_text'][:200]}...")
    
