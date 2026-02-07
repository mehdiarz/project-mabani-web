from sentence_transformers import SentenceTransformer
import chromadb
from chromadb.config import Settings
import numpy as np
import json

class SimpleRAG:
    def __init__(self, model_name='paraphrase-multilingual-MiniLM-L12-v2'):
        # مدل embedding
        print("📥 در حال بارگذاری مدل embedding...")
        self.model = SentenceTransformer(model_name)
        
        # پایگاه داده برداری
        print("📊 در حال راه‌اندازی ChromaDB...")
        self.chroma_client = chromadb.PersistentClient(path="./chroma_db")
        
        # ایجاد collection
        self.collection = self.chroma_client.get_or_create_collection(
            name="wikipedia_articles",
            metadata={"description": "مقالات ویکی‌پدیا فارسی"}
        )
    
    def add_documents(self, documents):
        """اضافه کردن اسناد به پایگاه دانش"""
        ids = []
        texts = []
        embeddings = []
        metadatas = []
        
        for i, doc in enumerate(documents):
            # متن اصلی
            text = doc.get('text', doc.get('summary', ''))
            if len(text) < 50:  # متن خیلی کوتاه
                continue
            
            # ایجاد embedding
            embedding = self.model.encode(text).tolist()
            
            # آماده‌سازی داده‌ها
            ids.append(f"doc_{i}")
            texts.append(text)
            embeddings.append(embedding)
            metadatas.append({
                'title': doc['title'],
                'category': doc.get('category', 'unknown'),
                'url': doc['url']
            })
        
        # اضافه کردن به collection
        self.collection.add(
            embeddings=embeddings,
            documents=texts,
            metadatas=metadatas,
            ids=ids
        )
        
        print(f"✅ {len(ids)} سند اضافه شد.")
    
    def search(self, query, top_k=5):
        """جستجوی معنایی"""
        # ایجاد embedding برای query
        query_embedding = self.model.encode(query).tolist()
        
        # جستجو در پایگاه داده
        results = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=top_k,
            include=["documents", "metadatas", "distances"]
        )
        
        # فرمت‌دهی نتایج
        formatted_results = []
        for i in range(len(results['documents'][0])):
            formatted_results.append({
                'rank': i + 1,
                'title': results['metadatas'][0][i]['title'],
                'category': results['metadatas'][0][i]['category'],
                'text_preview': results['documents'][0][i][:300] + "...",
                'url': results['metadatas'][0][i]['url'],
                'similarity': 1 - results['distances'][0][i]
            })
        
        return formatted_results