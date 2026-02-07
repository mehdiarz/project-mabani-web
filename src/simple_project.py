#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
پروژه RAG کامل برای ویکی‌پدیا فارسی - نسخه اصلاح شده
"""

import wikipedia
import pandas as pd
import json
from sentence_transformers import SentenceTransformer
import numpy as np
from datetime import datetime
import os
import time

# تنظیم ویکی‌پدیا فارسی
wikipedia.set_lang("fa")

print("=" * 70)
print("🚀 سیستم RAG ویکی‌پدیا فارسی - نسخه اصلاح شده")
print("=" * 70)

# ============================================================================
# بخش 1: دریافت داده از ویکی‌پدیا
# ============================================================================

class WikipediaFetcher:
    def __init__(self):
        print("📡 در حال اتصال به ویکی‌پدیا فارسی...")
    
    def search_topic(self, topic, max_results=10):
        """جستجوی یک موضوع در ویکی‌پدیا"""
        print(f"🔍 جستجو برای: {topic}")
        articles = []
        
        try:
            # جستجوی صفحات
            search_results = wikipedia.search(topic, results=max_results)
            
            for i, title in enumerate(search_results):
                try:
                    print(f"  📄 دریافت مقاله {i+1}: {title}")
                    
                    # دریافت صفحه
                    page = wikipedia.page(title, auto_suggest=False)
                    
                    # اضافه کردن به لیست
                    articles.append({
                        'id': len(articles),
                        'title': page.title,
                        'summary': page.summary[:2000],
                        'content': page.content[:5000] if hasattr(page, 'content') else page.summary[:5000],
                        'url': page.url,
                        'query': topic,
                        'timestamp': datetime.now().isoformat()
                    })
                    
                    # تأخیر برای احترام به سرور
                    time.sleep(0.5)
                    
                except wikipedia.exceptions.DisambiguationError as e:
                    print(f"  ⚠️  ابهام در '{title}': {e.options[:3]}...")
                    continue
                    
                except wikipedia.exceptions.PageError:
                    print(f"  ❌ صفحه '{title}' یافت نشد.")
                    continue
                    
                except Exception as e:
                    print(f"  ⚠️  خطا در دریافت '{title}': {str(e)[:50]}...")
                    continue
        
        except Exception as e:
            print(f"❌ خطا در جستجو: {e}")
        
        return articles
    
    def get_page(self, title):
        """دریافت مستقیم یک صفحه"""
        try:
            page = wikipedia.page(title, auto_suggest=False)
            return {
                'title': page.title,
                'summary': page.summary,
                'content': page.content if hasattr(page, 'content') else page.summary,
                'url': page.url
            }
        except:
            return None

# ============================================================================
# بخش 2: سیستم جستجوی معنایی
# ============================================================================

class SimpleSemanticSearch:
    def __init__(self):
        print("🤖 در حال بارگذاری مدل embedding...")
        # استفاده از مدلی که قبلاً دانلود شده
        self.model = SentenceTransformer('paraphrase-multilingual-MiniLM-L12-v2')
        self.documents = []
        self.embeddings = None
    
    def add_documents(self, documents):
        """اضافه کردن اسناد و ایجاد embeddings"""
        print(f"📝 اضافه کردن {len(documents)} سند...")
        self.documents = documents
        
        # استخراج متون (ترکیب عنوان و خلاصه)
        texts = []
        for doc in documents:
            # ترکیب عنوان و متن برای embedding بهتر
            text = f"{doc['title']}. {doc['summary']}"
            texts.append(text)
        
        # ایجاد embeddings
        print("  در حال ایجاد embeddings... این ممکن است چند لحظه طول بکشد.")
        self.embeddings = self.model.encode(texts, show_progress_bar=True)
        print(f"✅ {len(documents)} سند با موفقیت پردازش شد.")
    
    def search(self, query, top_k=5):
        """جستجوی معنایی"""
        if self.embeddings is None or len(self.documents) == 0:
            print("⚠️  هیچ سندی برای جستجو وجود ندارد.")
            return []
        
        print(f"🔎 در حال جستجو برای: '{query}'")
        
        # ایجاد embedding برای query
        query_embedding = self.model.encode(query)
        
        # محاسبه شباهت کسینوسی
        similarities = np.dot(self.embeddings, query_embedding) / (
            np.linalg.norm(self.embeddings, axis=1) * np.linalg.norm(query_embedding)
        )
        
        # یافتن بهترین نتایج
        top_indices = np.argsort(similarities)[-top_k:][::-1]
        
        # فرمت‌دهی نتایج
        results = []
        for idx in top_indices:
            if similarities[idx] < 0.1:  # حداقل شباهت
                continue
                
            doc = self.documents[idx]
            results.append({
                'rank': len(results) + 1,
                'title': doc['title'],
                'query': doc.get('query', 'unknown'),
                'text_preview': doc['summary'][:300] + "...",
                'url': doc['url'],
                'similarity': float(similarities[idx]),
                'source': 'wikipedia_fa',
                'full_content': doc['content'][:1000] if len(doc['content']) > 1000 else doc['content']
            })
        
        return results

# ============================================================================
# بخش 3: نمایش و ذخیره نتایج
# ============================================================================

def display_results_table(results):
    """نمایش نتایج در قالب جدول زیبا"""
    if not results:
        print("\n❌ هیچ نتیجه‌ای یافت نشد.")
        return None
    
    print("\n" + "=" * 100)
    print("📊 نتایج جستجو:")
    print("=" * 100)
    
    for result in results:
        print(f"\n🏆 رتبه {result['rank']}")
        print(f"   📌 عنوان: {result['title']}")
        print(f"   🔍 شباهت: {result['similarity']:.3f}")
        print(f"   📝 پیش‌نمایش: {result['text_preview']}")
        print(f"   🔗 لینک منبع: {result['url']}")
        print(f"   📂 منبع: {result['source']}")
        print("-" * 80)
    
    # ایجاد DataFrame برای ذخیره
    df = pd.DataFrame(results)
    return df

def save_results(results_df, query, format='csv'):
    """ذخیره نتایج در فایل‌های مختلف"""
    if results_df is None or len(results_df) == 0:
        print("⚠️  هیچ نتیجه‌ای برای ذخیره وجود ندارد.")
        return
    
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    query_safe = ''.join(c for c in query if c.isalnum() or c in (' ', '_', '-'))[:50]
    query_safe = query_safe.replace(' ', '_')
    
    os.makedirs('results', exist_ok=True)
    
    if format == 'csv' or format == 'all':
        csv_file = f"results/search_{query_safe}_{timestamp}.csv"
        results_df.to_csv(csv_file, index=False, encoding='utf-8-sig')
        print(f"✅ نتایج در {csv_file} ذخیره شد.")
    
    if format == 'json' or format == 'all':
        json_file = f"results/search_{query_safe}_{timestamp}.json"
        results_df.to_json(json_file, orient='records', force_ascii=False, indent=2)
        print(f"✅ نتایج در {json_file} ذخیره شد.")
    
    if format == 'excel' or format == 'all':
        excel_file = f"results/search_{query_safe}_{timestamp}.xlsx"
        results_df.to_excel(excel_file, index=False)
        print(f"✅ نتایج در {excel_file} ذخیره شد.")

# ============================================================================
# بخش 4: رابط تعاملی اصلی
# ============================================================================

def collect_base_data():
    """جمع‌آوری داده‌های پایه"""
    print("\n📥 در حال جمع‌آوری داده‌های پایه از ویکی‌پدیا...")
    
    fetcher = WikipediaFetcher()
    all_articles = []
    
    # موضوعات مختلف برای جمع‌آوری
    search_topics = [
        "طب سنتی ایران",
        "گیاهان دارویی",
        "خودرو سازی ایران", 
        "الکترونیک",
        "شعر فارسی",
        "تاریخ ایران",
        "فناوری اطلاعات",
        "پزشکی",
        "کشاورزی",
        "هنر ایرانی"
    ]
    
    for topic in search_topics:
        print(f"\n📂 موضوع: {topic}")
        articles = fetcher.search_topic(topic, max_results=5)
        all_articles.extend(articles)
        print(f"  ✅ {len(articles)} مقاله دریافت شد")
        time.sleep(1)  # استراحت بین جستجوها
    
    print(f"\n🎉 در مجموع {len(all_articles)} مقاله جمع‌آوری شد.")
    
    # ذخیره داده‌های خام
    if all_articles:
        df_raw = pd.DataFrame(all_articles)
        df_raw.to_csv('wikipedia_articles_fa.csv', index=False, encoding='utf-8-sig')
        print("✅ داده‌های خام در 'wikipedia_articles_fa.csv' ذخیره شد.")
    
    return all_articles

def interactive_search(search_engine):
    """جستجوی تعاملی"""
    print("\n" + "=" * 70)
    print("🔍 سیستم آماده است! می‌توانید جستجو کنید.")
    print("دستورات ویژه:")
    print("  'list' - نمایش موضوعات موجود")
    print("  'stats' - آمار پایگاه دانش")
    print("  'exit' - خروج")
    print("=" * 70)
    
    while True:
        query = input("\n🎯 لطفاً سوال یا موضوع جستجو را وارد کنید: ").strip()
        
        if query.lower() in ['exit', 'خروج', 'quit', 'q']:
            print("\n👋 با تشکر! خدانگهدار.")
            break
        
        elif query.lower() == 'list':
            print("\n📋 موضوعات موجود در پایگاه دانش:")
            # می‌توانید موضوعات را از داده‌ها استخراج کنید
            print("- طب سنتی و گیاهان دارویی")
            print("- خودرو و صنعت")
            print("- الکترونیک و فناوری")
            print("- شعر و ادبیات فارسی")
            print("- تاریخ و فرهنگ ایران")
            print("- پزشکی و سلامت")
            print("- کشاورزی و محیط زیست")
            print("- هنر و معماری ایرانی")
            continue
        
        elif query.lower() == 'stats':
            print(f"\n📊 آمار پایگاه دانش:")
            print(f"  • تعداد اسناد: {len(search_engine.documents)}")
            print(f"  • بعد embeddings: {search_engine.embeddings.shape[1] if search_engine.embeddings is not None else 0}")
            continue
        
        if not query:
            print("⚠️ لطفاً یک عبارت وارد کنید.")
            continue
        
        print(f"\n{'='*50}")
        print(f"🔎 جستجو برای: '{query}'")
        print('='*50)
        
        # انجام جستجو
        results = search_engine.search(query, top_k=5)
        
        if results:
            # نمایش نتایج
            results_df = display_results_table(results)
            
            # ذخیره نتایج
            save_option = input("\n💾 آیا می‌خواهید نتایج را ذخیره کنید؟ (y/n): ").strip().lower()
            if save_option in ['y', 'yes', 'بله', 'y']:
                save_results(results_df, query, format='all')
            
            # نمایش خلاصه
            print("\n📋 خلاصه نتایج:")
            print(f"   • تعداد نتایج: {len(results)}")
            print(f"   • بهترین شباهت: {results[0]['similarity']:.3f}")
            
            # پیشنهاد جستجوهای مرتبط
            print("\n💡 پیشنهاد جستجوهای مرتبط:")
            related_terms = [
                f"{query} در ایران",
                f"تاریخچه {query}",
                f"انواع {query}",
                f"کاربردهای {query}"
            ]
            for term in related_terms[:3]:
                print(f"   • {term}")
                
        else:
            print("❌ هیچ نتیجه‌ای برای جستجوی شما یافت نشد.")
            
            # پیشنهاد جستجوی جدید
            suggestion = input("🔍 آیا می‌خواهید عبارت دیگری جستجو کنید؟ (y/n): ").strip().lower()
            if suggestion not in ['y', 'yes', 'بله', 'y']:
                print("\n👋 خدانگهدار!")
                break

# ============================================================================
# اجرای برنامه اصلی
# ============================================================================

def main():
    print("\n" + "=" * 70)
    print("🎯 پروژه پایه‌های وب - سیستم RAG ویکی‌پدیا فارسی")
    print("=" * 70)
    
    try:
        # 1. جمع‌آوری داده‌های پایه
        articles = collect_base_data()
        
        if not articles:
            print("❌ هیچ داده‌ای جمع‌آوری نشد. برنامه متوقف می‌شود.")
            return
        
        # 2. راه‌اندازی موتور جستجو
        print("\n🔧 در حال راه‌اندازی موتور جستجوی معنایی...")
        search_engine = SimpleSemanticSearch()
        search_engine.add_documents(articles)
        
        # 3. جستجوی تعاملی
        interactive_search(search_engine)
        
        # 4. گزارش نهایی
        print("\n" + "=" * 70)
        print("📊 گزارش نهایی پروژه:")
        print("=" * 70)
        print(f"• تعداد مقالات جمع‌آوری شده: {len(articles)}")
        print(f"• تاریخ اجرا: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        print(f"• مدل استفاده شده: paraphrase-multilingual-MiniLM-L12-v2")
        
        # ایجاد فایل گزارش
        report = {
            'project_name': 'سیستم RAG ویکی‌پدیا فارسی',
            'execution_date': datetime.now().isoformat(),
            'total_articles': len(articles),
            'topics': list(set([a.get('query', 'unknown') for a in articles])),
            'model': 'paraphrase-multilingual-MiniLM-L12-v2'
        }
        
        with open('project_report_fa.json', 'w', encoding='utf-8') as f:
            json.dump(report, f, ensure_ascii=False, indent=2)
        
        print("✅ گزارش در 'project_report_fa.json' ذخیره شد.")
        print("=" * 70)
        
    except KeyboardInterrupt:
        print("\n\n⚠️ برنامه توسط کاربر متوقف شد.")
    except Exception as e:
        print(f"\n❌ خطای غیرمنتظره: {e}")
        import traceback
        traceback.print_exc()

# ============================================================================
# نقطه ورود برنامه
# ============================================================================

if __name__ == "__main__":
    # ایجاد دایرکتوری‌های لازم
    os.makedirs('results', exist_ok=True)
    os.makedirs('data', exist_ok=True)
    
    # نصب کتابخانه wikipedia اگر نیاز باشد
    try:
        import wikipedia
    except ImportError:
        print("📦 در حال نصب کتابخانه wikipedia...")
        os.system("pip3 install wikipedia")
        import wikipedia
    
    # تنظیم زبان فارسی
    wikipedia.set_lang("fa")
    
    # اجرای برنامه اصلی
    main()