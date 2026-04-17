from googlesearch import search

def test_google():
    res = search("coronavirus originated in lab fact check", num_results=3, advanced=True)
    for r in res:
        print(f"Title: {r.title}")
        print(f"URL: {r.url}")
        print(f"Desc: {r.description}\n")

if __name__ == "__main__":
    test_google()
