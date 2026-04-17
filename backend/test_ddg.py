from duckduckgo_search import DDGS

def test_search():
    results = DDGS().text("A new study shows eating apples cures cancer completely.", max_results=5)
    print(results)

test_search()
