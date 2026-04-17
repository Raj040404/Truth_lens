import urllib.request
import urllib.parse
import xml.etree.ElementTree as ET

def test_rss():
    query = "coronavirus originated in lab"
    url = f"https://news.google.com/rss/search?q={urllib.parse.quote(query)}"
    try:
        req = urllib.request.Request(url, headers={'User-Agent': 'Mozilla/5.0'})
        with urllib.request.urlopen(req) as response:
            xml_data = response.read()
            root = ET.fromstring(xml_data)
            items = root.findall('.//item')
            for item in items[:3]:
                title = item.find('title').text
                link = item.find('link').text
                print(f"Title: {title}\nLink: {link}\n")
    except Exception as e:
        print(f"Error: {e}")

if __name__ == "__main__":
    test_rss()
