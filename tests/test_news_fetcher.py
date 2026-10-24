import unittest
from unittest.mock import patch

from news_fetcher import extract_article_text, fetch_article_details, fetch_article_text


class TestNewsFetcher(unittest.TestCase):
    def test_extracts_article_and_skips_navigation(self):
        html = b"<html><head><title>Local Council Approves Housing Plan</title></head><body><nav>Menu links</nav><main><article><h1>Local Council Approves Housing Plan</h1><p>The council approved a detailed housing plan after a public meeting. The project will add homes over the next two years.</p></article></main><script>ignored script content</script></body></html>"
        text = extract_article_text(html, "text/html; charset=utf-8")
        self.assertIn("Local Council Approves Housing Plan", text)
        self.assertNotIn("Menu links", text)
        self.assertNotIn("ignored script content", text)

    def test_rejects_private_network_urls(self):
        with patch("news_fetcher.socket.getaddrinfo", return_value=[(2, 1, 6, "", ("127.0.0.1", 80))]):
            with self.assertRaisesRegex(ValueError, "Private and local network"):
                fetch_article_text("http://localhost/article")

    def test_explains_publishers_that_deny_article_requests(self):
        with patch("news_fetcher._request_once", return_value=(401, None, b"", "text/html")):
            with self.assertRaisesRegex(ValueError, r"HTTP 401.*Paste the article text"):
                fetch_article_details("https://news.example/story")

    def test_fetches_source_metadata_from_article_markup(self):
        html = (
            b'<html><head><title>Local News Report</title>'
            b'<meta property="og:site_name" content="Daily News">'
            b'<meta name="author" content="A. Reporter">'
            b'<meta property="article:published_time" content="2026-09-30">'
            b'<link rel="canonical" href="https://news.example/story"></head>'
            b'<body><article><p>This report contains enough readable article text to pass extraction.</p></article></body></html>'
        )
        with patch("news_fetcher._request_once", return_value=(200, None, html, "text/html; charset=utf-8")):
            result = fetch_article_details("https://news.example/story")

        self.assertEqual(result["metadata"]["title"], "Local News Report")
        self.assertEqual(result["metadata"]["site_name"], "Daily News")
        self.assertEqual(result["metadata"]["author"], "A. Reporter")
        self.assertEqual(result["metadata"]["published_at"], "2026-09-30")
        self.assertEqual(result["metadata"]["canonical_url"], "https://news.example/story")


if __name__ == "__main__":
    unittest.main()