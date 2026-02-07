import wikipediaapi
import pandas as pd
import time

class WikipediaCrawler:
    def __init__(self, language='fa'):
        self.wiki = wikipediaapi.Wikipedia(
            language=language,
            extract_format=wikipediaapi.ExtractFormat.WIKI,
            user_agent='MabaniWebProject/1.0'
        )
    
    def get_articles_by_category(self, category_name, max_articles=20):
        """دریافت مقالات یک دسته‌بندی"""
        category = self.wiki.page(f"رده:{category_name}")
        articles = []
        
        if category.exists():
            for i, (page_title, page) in enumerate(category.categorymembers.items()):
                if i >= max_articles:
                    break
                
                if page.ns == 0:  # فقط مقالات اصلی
                    articles.append({
                        'title': page_title,
                        'summary': page.summary[:1000] if page.summary else "",
                        'text': page.text[:5000] if page.text else "",
                        'url': page.fullurl,
                        'category': category_name
                    })
                time.sleep(0.1)  # احترام به rate limit
        
        return articles
    
    def search_articles(self, query, max_results=10):
        """جستجوی مقالات"""
        search_results = self.wiki.search(query)
        articles = []
        
        for i, title in enumerate(search_results[:max_results]):
            page = self.wiki.page(title)
            if page.exists():
                articles.append({
                    'title': title,
                    'summary': page.summary[:1000] if page.summary else "",
                    'text': page.text[:5000] if page.text else "",
                    'url': page.fullurl,
                    'category': 'search_result'
                })
            time.sleep(0.1)
        
        return articles

# تست سریع
if __name__ == "__main__":
    crawler = WikipediaCrawler('fa')
    
    # تست با چند دسته‌بندی
    categories = ["طب_سنتی", "خودرو", "الکترونیک"]
    
    all_articles = []
    for category in categories:
        print(f"دریافت مقالات از: {category}")
        articles = crawler.get_articles_by_category(category, max_articles=5)
        all_articles.extend(articles)
        print(f"  → {len(articles)} مقاله دریافت شد")
    
    # ذخیره در CSV
    df = pd.DataFrame(all_articles)
    df.to_csv('data/wikipedia_articles.csv', index=False, encoding='utf-8-sig')
    print(f"\n✅ در مجموع {len(all_articles)} مقاله ذخیره شد.")