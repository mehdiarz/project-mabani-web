import pandas as pd
import json
from wikipedia_crawler import WikipediaCrawler
from rag_system import SimpleRAG
import ollama

def display_results_table(results):
    """نمایش نتایج در قالب جدول"""
    if not results:
        print("❌ هیچ نتیجه‌ای یافت نشد.")
        return
    
    df = pd.DataFrame(results)
    print("\n" + "="*100)
    print("نتایج جستجو:")
    print("="*100)
    
    # نمایش جدول زیبا
    for _, row in df.iterrows():
        print(f"\n🏆 رتبه {row['rank']} (شباهت: {row['similarity']:.3f})")
        print(f"📌 عنوان: {row['title']}")
        print(f"🏷️  دسته: {row['category']}")
        print(f"📝 پیش‌نمایش: {row['text_preview']}")
        print(f"🔗 لینک: {row['url']}")
        print("-" * 80)

def ask_llm(context, question):
    """پرسش از مدل زبانی"""
    try:
        prompt = f"""
        با توجه به متن زیر، به سوال پاسخ دهید:
        
        متن زمینه:
        {context}
        
        سوال: {question}
        
        پاسخ دقیق و کامل:
        """
        
        response = ollama.generate(
            model='llama2',
            prompt=prompt,
            options={'temperature': 0.3}
        )
        
        return response['response']
    except Exception as e:
        return f"خطا در ارتباط با مدل: {str(e)}"

def main():
    print("🚀 سیستم RAG برای ویکی‌پدیا فارسی")
    print("="*50)
    
    # مرحله 1: دریافت داده از ویکی‌پدیا
    print("\n📥 مرحله 1: دریافت داده از ویکی‌پدیا...")
    crawler = WikipediaCrawler('fa')
    
    # تعریف دسته‌بندی‌های مورد نظر
    categories = [
        "طب_سنتی",
        "گیاهان_دارویی",
        "خودرو",
        "الکترونیک",
        "شعر_فارسی"
    ]
    
    all_articles = []
    for category in categories[:3]:  # فقط 3 دسته‌بندی اول برای تست
        print(f"  📂 دریافت {category}...")
        articles = crawler.get_articles_by_category(category, max_articles=3)
        all_articles.extend(articles)
    
    # ذخیره داده‌ها
    pd.DataFrame(all_articles).to_csv(
        'data/articles.csv', 
        index=False, 
        encoding='utf-8-sig'
    )
    print(f"✅ {len(all_articles)} مقاله دریافت و ذخیره شد.")
    
    # مرحله 2: راه‌اندازی RAG
    print("\n🔧 مرحله 2: راه‌اندازی سیستم RAG...")
    rag = SimpleRAG()
    rag.add_documents(all_articles)
    
    # مرحله 3: جستجوی تعاملی
    print("\n🔍 مرحله 3: جستجوی تعاملی")
    print("برای خروج 'exit' را وارد کنید.")
    print("="*50)
    
    while True:
        query = input("\n🎯 سوال خود را وارد کنید: ").strip()
        
        if query.lower() == 'exit':
            print("👋 خدانگهدار!")
            break
        
        if not query:
            continue
        
        # جستجوی معنایی
        print(f"\n🔎 در حال جستجو برای: '{query}'")
        results = rag.search(query, top_k=3)
        
        # نمایش نتایج
        display_results_table(results)
        
        # استفاده از LLM برای پاسخ دقیق‌تر
        if results:
            # ترکیب 2 نتیجه اول برای context
            context = "\n".join([r['text_preview'] for r in results[:2]])
            
            print("\n🤖 در حال تولید پاسخ با مدل زبانی...")
            llm_response = ask_llm(context, query)
            
            print("\n💡 پاسخ هوش مصنوعی:")
            print("-" * 50)
            print(llm_response)
            print("-" * 50)
            
            # ذخیره نتایج
            output_data = {
                'query': query,
                'results': results,
                'llm_response': llm_response
            }
            
            with open(f'outputs/search_{len(results)}.json', 'w', encoding='utf-8') as f:
                json.dump(output_data, f, ensure_ascii=False, indent=2)
            
            print(f"📁 نتایج در 'outputs/search_{len(results)}.json' ذخیره شد.")

if __name__ == "__main__":
    main()