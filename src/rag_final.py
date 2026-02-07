#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
سیستم RAG نهایی - پروژه پایه‌های وب
"""

import wikipedia
import pandas as pd
import json
from sentence_transformers import SentenceTransformer
import numpy as np
from datetime import datetime
import os
import time
import subprocess

# تنظیم ویکی‌پدیا فارسی
wikipedia.set_lang("fa")

print("=" * 70)
print("🚀 سیستم RAG ویکی‌پدیا فارسی + Ollama")
print("=" * 70)

# ============================================================================
# بخش 1: بهبود Ollama با پشتیبانی فارسی بهتر
# ============================================================================

class PersianOllamaManager:
    def __init__(self, model_name="llama2"):
        self.available = False
        self.model_name = model_name
        self.check_ollama()
    
    def check_ollama(self):
        """بررسی نصب و اجرای Ollama"""
        print("🤖 بررسی وضعیت Ollama...")
        
        try:
            result = subprocess.run(['which', 'ollama'], 
                                  capture_output=True, text=True)
            
            if result.returncode != 0:
                print("❌ Ollama نصب نیست.")
                return False
            
            try:
                subprocess.run(['ollama', 'list'], 
                             capture_output=True, timeout=5)
                print("✅ Ollama در حال اجراست.")
                self.available = True
                
                # بررسی مدل
                result = subprocess.run(['ollama', 'list'], 
                                      capture_output=True, text=True)
                if self.model_name not in result.stdout:
                    print(f"⚠️  مدل {self.model_name} دانلود نشده.")
                    print(f"   در حال دانلود مدل {self.model_name}...")
                    self.download_model()
                    
            except subprocess.TimeoutExpired:
                print("⚠️  Ollama در حال اجرا نیست.")
                return False
            
            return self.available
            
        except Exception as e:
            print(f"⚠️  خطا در بررسی Ollama: {e}")
            return False
    
    def download_model(self):
        """دانلود مدل"""
        try:
            print(f"📥 در حال دانلود مدل {self.model_name}...")
            result = subprocess.run(['ollama', 'pull', self.model_name], 
                                  capture_output=True, text=True)
            if result.returncode == 0:
                print(f"✅ مدل {self.model_name} دانلود شد.")
                return True
            else:
                print(f"❌ خطا در دانلود: {result.stderr}")
                return False
        except Exception as e:
            print(f"❌ خطا: {e}")
            return False
    
    def generate_persian_response(self, context, question):
        """تولید پاسخ فارسی"""
        if not self.available:
            return "⚠️ Ollama در دسترس نیست."
        
        # Prompt بهینه برای فارسی
        prompt = f"""شما یک دستیار هوشمند فارسی هستید. لطفا فقط به فارسی پاسخ دهید.

اطلاعات مرجع از ویکی‌پدیا:
{context[:1500]}

سوال: {question}

پاسخ فارسی کامل و مفید:"""
        
        try:
            cmd = ['ollama', 'run', self.model_name]
            result = subprocess.run(
                cmd,
                input=prompt,
                capture_output=True,
                text=True,
                encoding='utf-8',
                timeout=30
            )
            
            if result.returncode == 0:
                response = result.stdout.strip()
                
                # پاکسازی پاسخ
                if prompt[:100] in response:
                    response = response.replace(prompt[:100], '')
                
                # اگر پاسخ خیلی کوتاه است
                if len(response.split()) < 20:
                    response = self._generate_fallback_response(context, question)
                
                return response[:1000]  # محدودیت طول
            else:
                return f"خطا: {result.stderr[:100]}"
                
        except subprocess.TimeoutExpired:
            return "⏰ زمان پاسخ‌دهی به پایان رسید."
        except Exception as e:
            return f"خطا: {str(e)[:100]}"
    
    def _generate_fallback_response(self, context, question):
        """پاسخ جایگزین"""
        return f"""
        بر اساس اطلاعات ویکی‌پدیا:
        
        {context[:300]}...
        
        برای اطلاعات بیشتر به لینک‌های بالا مراجعه کنید.
        
        سوال شما: {question}
        """
    
    def chat_mode(self):
        """حالت چت"""
        if not self.available:
            print("❌ Ollama در دسترس نیست.")
            return
        
        print("\n💬 حالت چت فعال شد. برای خروج 'exit' بنویسید.")
        print("-" * 50)
        
        while True:
            user_input = input("\n👤 شما: ").strip()
            
            if user_input.lower() in ['exit', 'خروج', 'quit']:
                print("🔙 بازگشت به منوی اصلی...")
                break
            
            if not user_input:
                continue
            
            print("🤖 در حال پردازش...")
            
            try:
                response = self.generate_persian_response("", user_input)
                print(f"\n🤖 Ollama: {response}")
            except Exception as e:
                print(f"⚠️ خطا: {e}")

# ============================================================================
# بخش 2: سیستم اصلی RAG
# ============================================================================

class WikipediaRAG:
    def __init__(self):
        print("📡 راه‌اندازی سیستم...")
        self.articles = []
        self.model = None
        self.embeddings = None
        self.ollama = PersianOllamaManager("llama2")
    
    def collect_data(self, topics=None, articles_per_topic=3):
        """جمع‌آوری داده"""
        if topics is None:
            topics = [
                "گیاهان دارویی",
                "طب سنتی ایران",
                "خودروسازی ایران",
                "الکترونیک",
                "شعر فارسی",
                "تاریخ ایران",
                "فناوری اطلاعات",
                "پزشکی",
                "کشاورزی",
                "هنر ایرانی"
            ]
        
        print(f"\n📥 جمع‌آوری داده از {len(topics)} موضوع...")
        
        all_articles = []
        for i, topic in enumerate(topics, 1):
            print(f"\n[{i}/{len(topics)}] 📂 {topic}")
            articles = self._fetch_articles(topic, articles_per_topic)
            all_articles.extend(articles)
            time.sleep(0.5)
        
        self.articles = all_articles
        print(f"\n✅ {len(all_articles)} مقاله جمع‌آوری شد.")
        self._save_raw_data()
        
        return all_articles
    
    def _fetch_articles(self, query, max_results=3):
        """دریافت مقالات"""
        articles = []
        
        try:
            search_results = wikipedia.search(query, results=max_results)
            
            for title in search_results:
                try:
                    page = wikipedia.page(title, auto_suggest=False)
                    
                    articles.append({
                        'id': len(articles),
                        'title': page.title,
                        'summary': page.summary[:1000],
                        'content': self._get_page_content(page),
                        'url': page.url,
                        'query': query,
                        'timestamp': datetime.now().isoformat()
                    })
                    
                    print(f"  ✓ {page.title}")
                    time.sleep(0.2)
                    
                except Exception as e:
                    print(f"  ⚠️  خطا در '{title}': {type(e).__name__}")
                    continue
                    
        except Exception as e:
            print(f"  ❌ خطا: {e}")
        
        return articles
    
    def _get_page_content(self, page):
        """دریافت محتوای صفحه"""
        try:
            if hasattr(page, 'content'):
                return page.content[:2000]
            return page.summary[:2000]
        except:
            return page.summary[:1000]
    
    def _save_raw_data(self):
        """ذخیره داده خام"""
        if self.articles:
            df = pd.DataFrame(self.articles)
            os.makedirs('data', exist_ok=True)
            df.to_csv('data/articles.csv', index=False, encoding='utf-8-sig')
            print("💾 داده‌ها در 'data/articles.csv' ذخیره شد.")
    
    def setup_semantic_search(self):
        """راه‌اندازی جستجوی معنایی"""
        if not self.articles:
            print("⚠️  داده‌ای برای پردازش وجود ندارد.")
            return False
        
        print("\n🔧 راه‌اندازی جستجوی معنایی...")
        print("🤖 در حال بارگذاری مدل embedding...")
        
        try:
            self.model = SentenceTransformer('paraphrase-multilingual-MiniLM-L12-v2')
            
            # ایجاد embeddings
            texts = [f"{a['title']}. {a['summary']}" for a in self.articles]
            print(f"📊 ایجاد embeddings برای {len(texts)} سند...")
            self.embeddings = self.model.encode(texts)
            
            print("✅ جستجوی معنایی آماده است.")
            return True
            
        except Exception as e:
            print(f"❌ خطا در راه‌اندازی: {e}")
            return False
    
    def semantic_search(self, query, top_k=5):
        """جستجوی معنایی"""
        if self.embeddings is None:
            return []
        
        print(f"🔍 جستجو برای: '{query}'")
        
        # ایجاد embedding
        query_embedding = self.model.encode(query)
        
        # محاسبه شباهت
        similarities = np.dot(self.embeddings, query_embedding) / (
            np.linalg.norm(self.embeddings, axis=1) * np.linalg.norm(query_embedding)
        )
        
        # انتخاب بهترین نتایج
        top_indices = np.argsort(similarities)[-top_k:][::-1]
        
        # فرمت نتایج
        results = []
        for idx in top_indices:
            if similarities[idx] < 0.15:  # حداقل شباهت
                continue
                
            article = self.articles[idx]
            results.append({
                'rank': len(results) + 1,
                'title': article['title'],
                'similarity': float(similarities[idx]),
                'summary': article['summary'][:200] + "...",
                'content': article['content'][:500],
                'url': article['url'],
                'query': article.get('query', 'unknown')
            })
        
        return results

# ============================================================================
# بخش 3: رابط کاربری
# ============================================================================

class RAGInterface:
    def __init__(self, rag_system):
        self.rag = rag_system
    
    def show_menu(self):
        """نمایش منو"""
        print("\n" + "=" * 70)
        print("📋 منوی اصلی")
        print("=" * 70)
        print("1. 🔍 جستجوی معنایی")
        print("2. 💬 چت با Ollama")
        print("3. 🤝 ترکیبی (جستجو + Ollama)")
        print("4. 📊 آمار سیستم")
        print("5. 📥 جمع‌آوری داده جدید")
        print("6. 🚪 خروج")
        print("=" * 70)
    
    def display_results(self, results, query):
        """نمایش نتایج"""
        if not results:
            print("\n❌ نتیجه‌ای یافت نشد.")
            return None
        
        print("\n" + "=" * 100)
        print(f"📊 نتایج برای: '{query}'")
        print("=" * 100)
        
        df_data = []
        for result in results:
            print(f"\n🏆 رتبه {result['rank']} (شباهت: {result['similarity']:.3f})")
            print(f"   📌 {result['title']}")
            print(f"   📝 {result['summary']}")
            print(f"   🔗 {result['url']}")
            print("-" * 80)
            
            df_data.append({
                'رتبه': result['rank'],
                'عنوان': result['title'],
                'شباهت': result['similarity'],
                'خلاصه': result['summary'],
                'لینک': result['url'],
                'موضوع': result['query']
            })
        
        return pd.DataFrame(df_data)
    
    def get_ollama_answer(self, results, query):
        """دریافت پاسخ از Ollama"""
        if not results:
            return "⚠️ نتیجه‌ای برای پاسخ‌گویی وجود ندارد."
        
        # ترکیب نتایج برای context
        context = "\n".join([f"{r['title']}: {r['content']}" for r in results[:2]])
        
        print("\n🤖 در حال تولید پاسخ...")
        answer = self.rag.ollama.generate_persian_response(context, query)
        
        print("\n" + "=" * 100)
        print("💡 پاسخ:")
        print("=" * 100)
        print(answer)
        print("=" * 100)
        
        return answer
    
    def save_results(self, results_df, query, answer=None):
        """ذخیره نتایج"""
        if results_df is None or len(results_df) == 0:
            return
        
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        query_safe = query.replace(' ', '_')[:30]
        
        os.makedirs('results', exist_ok=True)
        
        # CSV
        csv_file = f"results/search_{query_safe}_{timestamp}.csv"
        results_df.to_csv(csv_file, index=False, encoding='utf-8-sig')
        
        # JSON
        json_data = {
            'query': query,
            'timestamp': timestamp,
            'results': results_df.to_dict('records'),
            'ollama_answer': answer if answer else "بدون پاسخ"
        }
        
        json_file = f"results/search_{query_safe}_{timestamp}.json"
        with open(json_file, 'w', encoding='utf-8') as f:
            json.dump(json_data, f, ensure_ascii=False, indent=2)
        
        print(f"\n💾 ذخیره شد:")
        print(f"   📄 {csv_file}")
        print(f"   📊 {json_file}")
    
    def run(self):
        """اجرای رابط کاربری"""
        print("\n🎯 سیستم آماده است!")
        
        while True:
            self.show_menu()
            
            try:
                choice = input("\n🔢 انتخاب کنید (1-6): ").strip()
                
                if choice == '1':  # جستجو
                    query = input("\n🎯 عبارت جستجو: ").strip()
                    if query:
                        results = self.rag.semantic_search(query)
                        results_df = self.display_results(results, query)
                        
                        if results_df is not None:
                            if input("\n💾 ذخیره شود؟ (y/n): ").lower() in ['y', 'بله']:
                                self.save_results(results_df, query)
                
                elif choice == '2':  # چت
                    self.rag.ollama.chat_mode()
                
                elif choice == '3':  # ترکیبی
                    query = input("\n🎯 سوال شما: ").strip()
                    if query:
                        results = self.rag.semantic_search(query)
                        results_df = self.display_results(results, query)
                        
                        if results_df is not None:
                            answer = self.get_ollama_answer(results, query)
                            
                            if input("\n💾 ذخیره شود؟ (y/n): ").lower() in ['y', 'بله']:
                                self.save_results(results_df, query, answer)
                
                elif choice == '4':  # آمار
                    self.show_stats()
                
                elif choice == '5':  # داده جدید
                    topics = input("\n📝 موضوعات جدید (با کاما جدا کنید): ").strip()
                    if topics:
                        topic_list = [t.strip() for t in topics.split(',')]
                        self.rag.collect_data(topic_list)
                        self.rag.setup_semantic_search()
                
                elif choice == '6':  # خروج
                    print("\n👋 با تشکر!")
                    break
                
                else:
                    print("⚠️  انتخاب نامعتبر.")
                    
            except KeyboardInterrupt:
                print("\n\n⚠️  متوقف شد.")
                break
            except Exception as e:
                print(f"\n❌ خطا: {e}")
    
    def show_stats(self):
        """نمایش آمار"""
        print("\n" + "=" * 70)
        print("📊 آمار سیستم")
        print("=" * 70)
        print(f"مقالات: {len(self.rag.articles)}")
        print(f"Ollama: {'فعال' if self.rag.ollama.available else 'غیرفعال'}")
        print(f"مدل: {self.rag.ollama.model_name}")
        
        if self.rag.articles:
            topics = {}
            for article in self.rag.articles:
                topic = article.get('query', 'نامشخص')
                topics[topic] = topics.get(topic, 0) + 1
            
            print("\n📋 موضوعات:")
            for topic, count in topics.items():
                print(f"  • {topic}: {count}")
        
        print("=" * 70)

# ============================================================================
# اجرای اصلی
# ============================================================================

def main():
    print("\n" + "=" * 70)
    print("🎯 پروژه پایه‌های وب - سیستم RAG")
    print("=" * 70)
    
    # ایجاد دایرکتوری‌ها
    os.makedirs('data', exist_ok=True)
    os.makedirs('results', exist_ok=True)
    
    try:
        # راه‌اندازی سیستم
        print("\n🔧 راه‌اندازی...")
        rag = WikipediaRAG()
        
        # بارگذاری یا جمع‌آوری داده
        if os.path.exists('data/articles.csv'):
            use_existing = input("\n📂 از داده موجود استفاده کنیم؟ (y/n): ").lower()
            if use_existing in ['y', 'بله']:
                df = pd.read_csv('data/articles.csv', encoding='utf-8-sig')
                rag.articles = df.to_dict('records')
                print(f"✅ {len(rag.articles)} مقاله بارگذاری شد.")
            else:
                rag.collect_data()
        else:
            rag.collect_data()
        
        # راه‌اندازی جستجو
        if rag.articles:
            rag.setup_semantic_search()
        
        # اجرای رابط کاربری
        interface = RAGInterface(rag)
        interface.run()
        
        # گزارش نهایی
        print("\n" + "=" * 70)
        print("📈 گزارش نهایی")
        print("=" * 70)
        print(f"تاریخ: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        print(f"مقالات: {len(rag.articles)}")
        print(f"مدل Ollama: {rag.ollama.model_name}")
        print("=" * 70)
        
    except KeyboardInterrupt:
        print("\n\n⚠️  متوقف شد.")
    except Exception as e:
        print(f"\n❌ خطا: {e}")
        import traceback
        traceback.print_exc()

# ============================================================================

if __name__ == "__main__":
    main()