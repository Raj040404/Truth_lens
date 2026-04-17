from googlesearch import search

def test_google():
    try:
        urls = list(search("is the sky blue fact check?", num_results=3))
        print(urls)
    except Exception as e:
        print(f"Error: {e}")

if __name__ == "__main__":
    test_google()
