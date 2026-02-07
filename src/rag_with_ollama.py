#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
پروژه RAG کامل با ویکی‌پدیا فارسی و Ollama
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
import sys

# تنظیم ویکی‌پدیا فارسی
wikipedia.set_lang("fa")

print("=" * 70)
print("🚀 سیستم RAG ویکی‌پدیا فارسی + Ollama")
print("=" * 70)

# ============================================================================
# بخش 1: بررسی و راه‌اندازی Ollama
# ============================================================================

class OllamaManager:
    def __init__(self):
        self.available = False
        self.model_name = "llama2"
        self.check_ollama()
    
    def check_ollama(self):
        """بررسی نصب و اجرای Ollama"""
        print("🤖 بررسی وضعیت Ollama...")
        
        try:
            # بررسی وجود ollama command
            result = subprocess.run(['which', 'ollama'], 
                                  capture_output=True, text=True)
            
            if result.returncode != 0:
                print("❌ Ollama نصب نیست. دستورات نصب:")
                print("   brew install ollama")
                print("   brew services start ollama")
                print("   ollama pull llama2")
                return False
            
            # بررسی اجرای سرویس
            try:
                subprocess.run(['ollama', 'list'], 
                             capture_output=True, timeout=5)
                print("✅ Ollama در حال اجراست.")
                self.available = True
                
                # بررسی مدل‌های موجود
                result = subprocess.run(['ollama', 'list'], 
                                      capture_output=True, text=True)
                if 'llama2' not in result.stdout:
                    print("⚠️  مدل llama2 دانلود نشده. در حال دانلود...")
                    self.download_model()
                    
            except subprocess.TimeoutExpired:
                print("⚠️  Ollama در حال اجرا نیست. شروع سرویس...")
                self.start_ollama()
            
            return self.available
            
        except Exception as e:
            print(f"⚠️  خطا در بررسی Ollama: {e}")
            return False
    
    def start_ollama(self):
        """شروع سرویس Ollama"""
        try:
            print("🔄 در حال شروع Ollama...")
            subprocess.Popen(['ollama', 'serve'])
            time.sleep(10)  # صبر برای بالا آمدن سرویس
            self.available = True
            print("✅ Ollama راه‌اندازی شد.")
            return True
        except Exception as e:
            print(f"❌ خطا در شروع Ollama: {e}")
            return False
    
    def download_model(self):
        """دانلود مدل llama2"""
        try:
            print("📥 در حال دانلود مدل llama2... (ممکن است چند دقیقه طول بکشد)")
            result = subprocess.run(['ollama', 'pull', 'llama2'], 
                                  capture_output=True, text=True)
            if result.returncode == 0:
                print("✅ مدل llama2 دانلود شد.")
                return True
            else:
                print(f"❌ خطا در دانلود مدل: {result.stderr}")
                return False
        except Exception as e:
            print(f"❌ خطا در دانلود: {e}")
            return False
    
    def generate_response(self, context, question, max_tokens=500):
        """تولید پاسخ با Ollama"""
        if not self.available:
            return "⚠️ Ollama در دسترس نیست."
        
        prompt = f"""
        شما یک دستیار هوشمند فارسی هستید که بر اساس اطلاعات ویکی‌پدیا پاسخ می‌دهید.
        
        اطلاعات زمینه‌ای از ویکی‌پدیا فارسی:
        {context}
        
        سوال کاربر: {question}
        
        لطفاً با توجه به اطلاعات بالا به سوال پاسخ دهید. اگر اطلاعات کافی نیست، صادقانه بگویید.
        پاسخ را به فارسی روان و کامل ارائه دهید:
        """
        
        try:
            # اجرای دستور ollama
            cmd = ['ollama', 'run', self.model_name]
            process = subprocess.Popen(cmd, 
                                     stdin=subprocess.PIPE,
                                     stdout=subprocess.PIPE,
                                     stderr=subprocess.PIPE,
                                     text=True)
            
            # ارسال prompt و دریافت پاسخ
            stdout, stderr = process.communicate(input=prompt, timeout=60)
            
            if process.returncode == 0 and stdout:
                # حذف prompt از پاسخ
                response = stdout.replace(prompt, '').strip()
                return response
            else:
                return f"⚠️ خطا در تولید پاسخ: {stderr[:200]}"
                
        except subprocess.TimeoutExpired:
            return "⏰ زمان تولید پاسخ به پایان رسید."
        except Exception as e:
            return f"⚠️ خطا: {str(e)[:100]}"
    
    def chat_mode(self):
        """حالت چت تعاملی با Ollama"""
        if not self.available:
            print("❌ Ollama در دسترس نیست.")
            return
        
        print("\n💬 وارد حالت چت شدید. برای خروج 'exit' تایپ کنید.")
        print("-" * 50)
        
        while True:
            user_input = input("\n👤 شما: ").strip()
            
            if user_input.lower() in ['exit', 'خروج', 'quit']:
                print("🔙 بازگشت به منوی اصلی...")
                break
            
            if not user_input:
                continue
            
            print("🤖 Ollama در حال فکر کردن...")
            
            try:
                # پاسخ سریع با Ollama
                response = self.generate_response("", user_input, max_tokens=300)
                print(f"\n🤖 Ollama: {response}")
            except Exception as e:
                print(f"⚠️ خطا: {e}")

# ============================================================================
# بخش 2: سیستم ویکی‌پدیا و جستجوی معنایی
# ============================================================================

class WikipediaRAGSystem:
    def __init__(self):
        print("📡 راه‌اندازی سیستم ویکی‌پدیا...")
        self.articles = []
        self.model = None
        self.embeddings = None
        self.ollama = OllamaManager()
    
    def collect_data(self, topics=None):
        """جمع‌آوری داده از ویکی‌پدیا"""
        if topics is None:
            topics = [
                "طب سنتی ایران",
                "گیاهان دارویی",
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
            print(f"\n[{i}/{len(topics)}] 📂 موضوع: {topic}")
            articles = self.search_wikipedia(topic, max_results=3)
            all_articles.extend(articles)
            time.sleep(1)  # استراحت بین درخواست‌ها
        
        self.articles = all_articles
        print(f"\n✅ {len(all_articles)} مقاله جمع‌آوری شد.")
        
        # ذخیره داده‌ها
        self.save_raw_data()
        return all_articles
    
    def search_wikipedia(self, query, max_results=5):
        """جستجو در ویکی‌پدیا"""
        articles = []
        
        try:
            search_results = wikipedia.search(query, results=max_results)
            
            for title in search_results:
                try:
                    page = wikipedia.page(title, auto_suggest=False)
                    
                    articles.append({
                        'id': len(articles),
                        'title': page.title,
                        'summary': page.summary[:1500],
                        'content': self.get_page_content(page),
                        'url': page.url,
                        'query': query,
                        'timestamp': datetime.now().isoformat()
                    })
                    
                    print(f"  ✓ {page.title}")
                    time.sleep(0.3)  # تأخیر کوچک
                    
                except (wikipedia.exceptions.DisambiguationError, 
                       wikipedia.exceptions.PageError) as e:
                    print(f"  ⚠️  خطا در '{title}': {type(e).__name__}")
                    continue
                    
        except Exception as e:
            print(f"  ❌ خطا در جستجو: {e}")
        
        return articles
    
    def get_page_content(self, page):
        """دریافت محتوای صفحه"""
        try:
            if hasattr(page, 'content'):
                return page.content[:3000]
            else:
                return page.summary[:3000]
        except:
            return page.summary[:3000]
    
    def save_raw_data(self):
        """ذخیره داده‌های خام"""
        if self.articles:
            df = pd.DataFrame(self.articles)
            df.to_csv('data/wikipedia_fa.csv', index=False, encoding='utf-8-sig')
            print("💾 داده‌ها در 'data/wikipedia_fa.csv' ذخیره شد.")
    
    def setup_semantic_search(self):
        """راه‌اندازی جستجوی معنایی"""
        print("\n🔧 راه‌اندازی جستجوی معنایی...")
        
        if not self.articles:
            print("⚠️  هیچ داده‌ای برای پردازش وجود ندارد.")
            return False
        
        print("🤖 در حال بارگذاری مدل embedding...")
        self.model = SentenceTransformer('paraphrase-multilingual-MiniLM-L12-v2')
        
        # آماده‌سازی متون
        texts = []
        for article in self.articles:
            text = f"{article['title']}. {article['summary']}"
            texts.append(text)
        
        # ایجاد embeddings
        print(f"📊 ایجاد embeddings برای {len(texts)} سند...")
        self.embeddings = self.model.encode(texts, show_progress_bar=True)
        
        print("✅ جستجوی معنایی آماده است.")
        return True
    
    def semantic_search(self, query, top_k=5):
        """جستجوی معنایی"""
        if self.embeddings is None or len(self.articles) == 0:
            return []
        
        print(f"🔍 جستجو برای: '{query}'")
        
        # ایجاد embedding برای query
        query_embedding = self.model.encode(query)
        
        # محاسبه شباهت
        similarities = np.dot(self.embeddings, query_embedding) / (
            np.linalg.norm(self.embeddings, axis=1) * np.linalg.norm(query_embedding)
        )
        
        # یافتن بهترین نتایج
        top_indices = np.argsort(similarities)[-top_k:][::-1]
        
        # فرمت نتایج
        results = []
        for idx in top_indices:
            if similarities[idx] < 0.1:
                continue
                
            article = self.articles[idx]
            results.append({
                'rank': len(results) + 1,
                'title': article['title'],
                'similarity': float(similarities[idx]),
                'summary': article['summary'][:300] + "...",
                'content': article['content'][:1000],
                'url': article['url'],
                'query': article.get('query', 'unknown')
            })
        
        return results

# ============================================================================
# بخش 3: رابط کاربری و نمایش نتایج
# ============================================================================

class RAGInterface:
    def __init__(self, rag_system):
        self.rag = rag_system
        self.results_history = []
    
    def display_menu(self):
        """نمایش منوی اصلی"""
        print("\n" + "=" * 70)
        print("📋 منوی اصلی سیستم RAG")
        print("=" * 70)
        print("1. 🔍 جستجوی معنایی در مقالات")
        print("2. 💬 چت با Ollama (پاسخ‌های عمومی)")
        print("3. 🤝 جستجو + پاسخ Ollama (ترکیبی)")
        print("4. 📊 نمایش آمار و اطلاعات")
        print("5. 📥 جمع‌آوری داده‌های جدید")
        print("6. 💾 ذخیره نتایج جستجو")
        print("7. 🚪 خروج")
        print("=" * 70)
    
    def display_results(self, results, query):
        """نمایش نتایج جستجو"""
        if not results:
            print("\n❌ هیچ نتیجه‌ای یافت نشد.")
            return None
        
        print("\n" + "=" * 100)
        print(f"📊 نتایج جستجو برای: '{query}'")
        print("=" * 100)
        
        df_data = []
        for result in results:
            print(f"\n🏆 رتبه {result['rank']} (شباهت: {result['similarity']:.3f})")
            print(f"   📌 عنوان: {result['title']}")
            print(f"   🔍 موضوع: {result['query']}")
            print(f"   📝 خلاصه: {result['summary']}")
            print(f"   🔗 لینک: {result['url']}")
            print("-" * 80)
            
            df_data.append({
                'رتبه': result['rank'],
                'عنوان': result['title'],
                'شباهت': result['similarity'],
                'خلاصه': result['summary'],
                'لینک': result['url'],
                'موضوع': result['query']
            })
        
        # ذخیره در تاریخچه
        self.results_history.append({
            'query': query,
            'results': results,
            'timestamp': datetime.now().isoformat()
        })
        
        return pd.DataFrame(df_data)
    
    def get_ollama_answer(self, results, query):
        """دریافت پاسخ از Ollama بر اساس نتایج"""
        if not results or not self.rag.ollama.available:
            return "⚠️ امکان پاسخ‌دهی وجود ندارد."
        
        # ترکیب 3 نتیجه برتر برای context
        context = ""
        for i, result in enumerate(results[:3]):
            context += f"\n[{i+1}] {result['title']}:\n{result['content']}\n"
        
        print("\n🤖 Ollama در حال تولید پاسخ...")
        answer = self.rag.ollama.generate_response(context, query)
        
        print("\n" + "=" * 100)
        print("💡 پاسخ Ollama:")
        print("=" * 100)
        print(answer)
        print("=" * 100)
        
        return answer
    
    def save_search_results(self, results_df, query, answer=None):
        """ذخیره نتایج جستجو"""
        if results_df is None or len(results_df) == 0:
            print("⚠️  هیچ نتیجه‌ای برای ذخیره وجود ندارد.")
            return
        
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        query_safe = ''.join(c for c in query if c.isalnum() or c in (' ', '_', '-'))[:50]
        query_safe = query_safe.replace(' ', '_')
        
        os.makedirs('results', exist_ok=True)
        
        # ذخیره CSV
        csv_file = f"results/search_{query_safe}_{timestamp}.csv"
        results_df.to_csv(csv_file, index=False, encoding='utf-8-sig')
        
        # ذخیره JSON (با پاسخ Ollama اگر وجود دارد)
        json_data = {
            'query': query,
            'timestamp': timestamp,
            'results_count': len(results_df),
            'results': results_df.to_dict('records'),
            'ollama_answer': answer if answer else "بدون پاسخ Ollama"
        }
        
        json_file = f"results/search_{query_safe}_{timestamp}.json"
        with open(json_file, 'w', encoding='utf-8') as f:
            json.dump(json_data, f, ensure_ascii=False, indent=2)
        
        print(f"\n💾 نتایج ذخیره شد:")
        print(f"   📄 CSV: {csv_file}")
        print(f"   📊 JSON: {json_file}")
    
    def run(self):
        """اجرای رابط کاربری"""
        print("\n🎯 سیستم RAG با Ollama آماده است!")
        
        while True:
            self.display_menu()
            
            try:
                choice = input("\n🔢 لطفاً گزینه مورد نظر را انتخاب کنید (1-7): ").strip()
                
                if choice == '1':  # جستجوی معنایی
                    query = input("\n🎯 عبارت جستجو: ").strip()
                    if query:
                        results = self.rag.semantic_search(query)
                        results_df = self.display_results(results, query)
                        
                        if results_df is not None:
                            save_choice = input("\n💾 آیا نتایج را ذخیره کنید؟ (y/n): ").lower()
                            if save_choice in ['y', 'yes', 'بله']:
                                self.save_search_results(results_df, query)
                
                elif choice == '2':  # چت با Ollama
                    self.rag.ollama.chat_mode()
                
                elif choice == '3':  # ترکیبی
                    query = input("\n🎯 سوال خود را بپرسید: ").strip()
                    if query:
                        # جستجوی معنایی
                        results = self.rag.semantic_search(query)
                        results_df = self.display_results(results, query)
                        
                        if results and results_df is not None:
                            # دریافت پاسخ از Ollama
                            answer = self.get_ollama_answer(results, query)
                            
                            # ذخیره نتایج
                            save_choice = input("\n💾 آیا نتایج را ذخیره کنید؟ (y/n): ").lower()
                            if save_choice in ['y', 'yes', 'بله']:
                                self.save_search_results(results_df, query, answer)
                
                elif choice == '4':  # آمار
                    self.show_stats()
                
                elif choice == '5':  # جمع‌آوری داده جدید
                    topics_input = input("\n📝 موضوعات جدید (با کاما جدا کنید): ").strip()
                    if topics_input:
                        topics = [t.strip() for t in topics_input.split(',')]
                        self.rag.collect_data(topics)
                        self.rag.setup_semantic_search()
                
                elif choice == '6':  # ذخیره
                    if self.results_history:
                        print("\n📋 تاریخچه جستجوها:")
                        for i, item in enumerate(self.results_history[-5:], 1):
                            print(f"{i}. '{item['query']}' - {item['timestamp']}")
                    else:
                        print("⚠️  هیچ تاریخچه‌ای وجود ندارد.")
                
                elif choice == '7':  # خروج
                    print("\n👋 با تشکر! خدانگهدار.")
                    break
                
                else:
                    print("⚠️  گزینه نامعتبر. لطفاً عدد 1 تا 7 وارد کنید.")
                    
            except KeyboardInterrupt:
                print("\n\n⚠️  برنامه توسط کاربر متوقف شد.")
                break
            except Exception as e:
                print(f"\n❌ خطا: {e}")
    
    def show_stats(self):
        """نمایش آمار سیستم"""
        print("\n" + "=" * 70)
        print("📊 آمار سیستم")
        print("=" * 70)
        print(f"• تعداد مقالات: {len(self.rag.articles)}")
        print(f"• Ollama فعال: {'✅' if self.rag.ollama.available else '❌'}")
        print(f"• مدل embedding: paraphrase-multilingual-MiniLM-L12-v2")
        print(f"• جستجوهای انجام شده: {len(self.results_history)}")
        
        if self.rag.articles:
            # تحلیل موضوعات
            topics = {}
            for article in self.rag.articles:
                topic = article.get('query', 'unknown')
                topics[topic] = topics.get(topic, 0) + 1
            
            print("\n📋 موضوعات موجود:")
            for topic, count in sorted(topics.items(), key=lambda x: x[1], reverse=True):
                print(f"  • {topic}: {count} مقاله")
        
        print("=" * 70)

# ============================================================================
# اجرای اصلی برنامه
# ============================================================================

def main():
    print("\n" + "=" * 70)
    print("🚀 پروژه پایه‌های وب: سیستم RAG پیشرفته")
    print("=" * 70)
    
    # ایجاد دایرکتوری‌های لازم
    os.makedirs('data', exist_ok=True)
    os.makedirs('results', exist_ok=True)
    
    try:
        # 1. راه‌اندازی سیستم
        print("\n🔧 در حال راه‌اندازی سیستم...")
        rag_system = WikipediaRAGSystem()
        
        # 2. جمع‌آوری داده (یا بارگذاری از قبلی)
        load_existing = input("\n📂 آیا از داده‌های موجود استفاده کنیم؟ (y/n): ").lower()
        
        if load_existing in ['y', 'yes', 'بله'] and os.path.exists('data/wikipedia_fa.csv'):
            print("📖 در حال بارگذاری داده‌های موجود...")
            df = pd.read_csv('data/wikipedia_fa.csv', encoding='utf-8-sig')
            rag_system.articles = df.to_dict('records')
            print(f"✅ {len(rag_system.articles)} مقاله بارگذاری شد.")
        else:
            print("🔄 در حال جمع‌آوری داده‌های جدید...")
            rag_system.collect_data()
        
        # 3. راه‌اندازی جستجوی معنایی
        if rag_system.articles:
            rag_system.setup_semantic_search()
        
        # 4. راه‌اندازی رابط کاربری
        interface = RAGInterface(rag_system)
        interface.run()
        
        # 5. گزارش نهایی
        print("\n" + "=" * 70)
        print("📈 گزارش نهایی پروژه")
        print("=" * 70)
        print(f"تاریخ اجرا: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        print(f"مقالات جمع‌آوری شده: {len(rag_system.articles)}")
        print(f"Ollama فعال: {'بله' if rag_system.ollama.available else 'خیر'}")
        print("=" * 70)
        
    except KeyboardInterrupt:
        print("\n\n⚠️  برنامه توسط کاربر متوقف شد.")
    except Exception as e:
        print(f"\n❌ خطای غیرمنتظره: {e}")
        import traceback
        traceback.print_exc()

# ============================================================================

if __name__ == "__main__":
    main()