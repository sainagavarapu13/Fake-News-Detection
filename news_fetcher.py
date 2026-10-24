import codecs
import http.client
import ipaddress
import re
import socket
from html.parser import HTMLParser
from urllib.parse import urljoin, urlsplit

MAX_RESPONSE_BYTES = 2 * 1024 * 1024
MAX_ARTICLE_CHARS = 20000
MAX_REDIRECTS = 3
ALLOWED_PORTS = {"http": 80, "https": 443}


class _ArticleParser(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.text_parts = []
        self.article_parts = []
        self.title_parts = []
        self.metadata = {}
        self.skip_depth = 0
        self.article_depth = 0
        self.in_title = False

    def handle_starttag(self, tag, attrs):
        attributes = dict(attrs)
        if tag == "meta":
            key = (attributes.get("property") or attributes.get("name") or "").lower()
            content = (attributes.get("content") or "").strip()
            metadata_keys = {
                "author": "author",
                "article:author": "author",
                "parsely-author": "author",
                "article:published_time": "published_at",
                "datepublished": "published_at",
                "date": "published_at",
                "pubdate": "published_at",
                "parsely-pub-date": "published_at",
                "og:site_name": "site_name",
                "application-name": "site_name",
            }
            field = metadata_keys.get(key)
            if field and content:
                self.metadata.setdefault(field, content)
        elif tag == "link" and "canonical" in attributes.get("rel", "").lower():
            self.metadata.setdefault("canonical_url", attributes.get("href", "").strip())
        elif tag == "time" and attributes.get("datetime"):
            self.metadata.setdefault("published_at", attributes["datetime"].strip())

        if tag in {"script", "style", "noscript", "svg", "nav", "footer", "aside", "form"}:
            self.skip_depth += 1
        elif self.skip_depth == 0 and tag in {"main", "article"}:
            self.article_depth += 1
        elif tag == "title":
            self.in_title = True

    def handle_endtag(self, tag):
        if tag in {"script", "style", "noscript", "svg", "nav", "footer", "aside", "form"} and self.skip_depth:
            self.skip_depth -= 1
        elif self.skip_depth == 0 and tag in {"main", "article"} and self.article_depth:
            self.article_depth -= 1
        elif tag == "title":
            self.in_title = False

    def handle_data(self, data):
        text = " ".join(data.split())
        if not text:
            return
        if self.in_title:
            self.title_parts.append(text)
        if not self.skip_depth:
            self.text_parts.append(text)
            if self.article_depth:
                self.article_parts.append(text)


def extract_article_text(body, content_type):
    content_type = content_type.lower()
    if not any(kind in content_type for kind in ("text/html", "application/xhtml+xml", "text/plain")):
        raise ValueError("This URL does not return an HTML or plain-text article.")

    charset_match = re.search(r"charset\s*=\s*[\"']?([\w.-]+)", content_type)
    encoding = charset_match.group(1) if charset_match else "utf-8"
    try:
        codecs.lookup(encoding)
    except LookupError:
        encoding = "utf-8"
    text = body.decode(encoding, errors="replace")

    if "text/plain" in content_type:
        article_text = " ".join(text.split())
    else:
        parser = _ArticleParser()
        parser.feed(text)
        body_parts = parser.article_parts if parser.article_parts else parser.text_parts
        article_text = " ".join([*parser.title_parts, *body_parts])
        article_text = " ".join(article_text.split())

    article_text = article_text[:MAX_ARTICLE_CHARS].strip()
    if len(article_text) < 50:
        raise ValueError("Not enough readable article text was found at that URL.")
    return article_text


def _resolve_public_address(host, port):
    try:
        records = socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)
    except socket.gaierror as exc:
        raise ValueError("The article host could not be resolved.") from exc
    addresses = list(dict.fromkeys(record[4][0] for record in records))
    if not addresses or any(not ipaddress.ip_address(address).is_global for address in addresses):
        raise ValueError("Private and local network URLs are not allowed.")
    return addresses[0]


class _PinnedHTTPConnection(http.client.HTTPConnection):
    def __init__(self, host, port, address, timeout):
        super().__init__(host, port, timeout=timeout)
        self.address = address

    def connect(self):
        self.sock = socket.create_connection((self.address, self.port), self.timeout)


class _PinnedHTTPSConnection(http.client.HTTPSConnection):
    def __init__(self, host, port, address, timeout):
        super().__init__(host, port, timeout=timeout)
        self.address = address

    def connect(self):
        sock = socket.create_connection((self.address, self.port), self.timeout)
        self.sock = self._context.wrap_socket(sock, server_hostname=self.host)


def _request_once(url):
    parsed = urlsplit(url)
    scheme = parsed.scheme.lower()
    if scheme not in ALLOWED_PORTS or not parsed.hostname or parsed.username or parsed.password:
        raise ValueError("Enter a public http or https article URL without login details.")
    try:
        port = parsed.port or ALLOWED_PORTS[scheme]
    except ValueError as exc:
        raise ValueError("The article URL has an invalid port.") from exc
    if port != ALLOWED_PORTS[scheme]:
        raise ValueError("Only standard HTTP and HTTPS ports are allowed.")

    host = parsed.hostname.encode("idna").decode("ascii")
    address = _resolve_public_address(host, port)
    path = parsed.path or "/"
    if parsed.query:
        path = f"{path}?{parsed.query}"
    connection_type = _PinnedHTTPSConnection if scheme == "https" else _PinnedHTTPConnection
    connection = connection_type(host, port, address, timeout=8)
    try:
        connection.request("GET", path, headers={
            "User-Agent": "FactCheck AI article reader/1.0",
            "Accept": "text/html,application/xhtml+xml,text/plain",
            "Accept-Encoding": "identity",
            "Connection": "close",
        })
        response = connection.getresponse()
        if response.status in {301, 302, 303, 307, 308}:
            return response.status, response.getheader("Location"), b"", ""
        if response.status in {401, 403}:
            return response.status, None, b"", response.getheader("Content-Type", "")
        if response.status != 200:
            raise ValueError(f"The article server returned HTTP {response.status}.")
        body = response.read(MAX_RESPONSE_BYTES + 1)
        if len(body) > MAX_RESPONSE_BYTES:
            raise ValueError("The article page is larger than the 2 MB limit.")
        return response.status, None, body, response.getheader("Content-Type", "")
    finally:
        connection.close()


def fetch_article_text(url):
    return fetch_article_details(url)["text"]


def fetch_article_details(url):
    if not isinstance(url, str) or not url.strip() or len(url) > 2048:
        raise ValueError("Enter a valid article URL under 2,048 characters.")

    current_url = url.strip()
    for redirect_count in range(MAX_REDIRECTS + 1):
        status, location, body, content_type = _request_once(current_url)
        if status in {401, 403}:
            raise ValueError(
                "This publisher denied the article request (HTTP "
                f"{status}). It may require sign-in or block automated access. "
                "Paste the article text or upload a .txt, .md, or .html file instead."
            )
        if status == 200:
            text = extract_article_text(body, content_type)
            metadata = {}
            if "html" in content_type.lower() or "xhtml" in content_type.lower():
                parser = _ArticleParser()
                parser.feed(body.decode("utf-8", errors="replace"))
                metadata = parser.metadata
                metadata.setdefault("title", " ".join(parser.title_parts).strip())
            metadata.setdefault("site_name", urlsplit(current_url).hostname or "")
            metadata.setdefault("canonical_url", current_url)
            return {"text": text, "url": current_url, "metadata": metadata}
        if not location or redirect_count == MAX_REDIRECTS:
            raise ValueError("The article URL redirected too many times or had no destination.")
        current_url = urljoin(current_url, location)
    raise ValueError("The article URL could not be loaded.")