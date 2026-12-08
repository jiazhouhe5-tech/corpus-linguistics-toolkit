"""Bounded harvesting of public web documents, with a candidate audit trail."""
import ipaddress
import json
import re
import socket
import time
import urllib.error
import urllib.parse
import urllib.request
import urllib.robotparser
from collections import deque
from xml.etree import ElementTree

AGENT = "CorpusResearchBot"
BODY_LIMIT = 8_000_000


def address(url):
    parts = urllib.parse.urlsplit(url)
    if parts.scheme not in {"http", "https"} or not parts.hostname or parts.username is not None:
        raise ValueError("Expected a public HTTP(S) URL")
    return parts


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


class Fetcher:
    def __init__(self, delay):
        self.delay = max(1.0, float(delay))
        self.opener = urllib.request.build_opener(NoRedirect)
        self.last = {}
        self.robots = {}

    def _request(self, url, delay):
        parts = address(url)
        host = parts.hostname
        for info in socket.getaddrinfo(host, parts.port or (443 if parts.scheme == "https" else 80)):
            if not ipaddress.ip_address(info[4][0]).is_global:
                raise ValueError("Non-public destination")
        time.sleep(max(0, self.last.get(host, 0) + delay - time.monotonic()))
        self.last[host] = time.monotonic()
        request = urllib.request.Request(url, headers={"User-Agent": AGENT})
        with self.opener.open(request, timeout=15) as response:
            body = response.read(BODY_LIMIT + 1)
            if len(body) > BODY_LIMIT:
                raise ValueError("Response too large")
            return body

    def _robots(self, url):
        parts = address(url)
        origin = f"{parts.scheme}://{parts.netloc}"
        if origin not in self.robots:
            robot = urllib.robotparser.RobotFileParser()
            robots_url = origin + "/robots.txt"
            try:
                data = self._request(robots_url, self.delay)
            except urllib.error.HTTPError as error:
                if error.code in {404, 410}:
                    robot.allow_all = True
                    data = b""
                elif error.code in {301, 302, 307, 308} and error.headers.get("Location"):
                    target = urllib.parse.urljoin(robots_url, error.headers["Location"])
                    if address(target).hostname != parts.hostname:
                        raise PermissionError("Unverified redirected robots.txt") from error
                    data = self._request(target, self.delay)
                else:
                    raise
            robot.parse(data.decode("utf-8", "replace").splitlines())
            self.robots[origin] = robot
        return self.robots[origin]

    def fetch(self, url, allowed):
        for _ in range(6):
            if not allowed(url):
                raise PermissionError("Redirect outside source scope")
            robot = self._robots(url)
            if not robot.can_fetch(AGENT, url):
                raise PermissionError("robots.txt disallows access")
            rate = robot.request_rate(AGENT)
            delay = max(self.delay, robot.crawl_delay(AGENT) or 0,
                        rate.seconds / rate.requests if rate and rate.requests else 0)
            try:
                return url, self._request(url, delay)
            except urllib.error.HTTPError as error:
                if error.code not in {301, 302, 303, 307, 308} or not error.headers.get("Location"):
                    raise
                url = urllib.parse.urljoin(url, error.headers["Location"])
        raise ValueError("Redirect limit reached")


def extract_html(soup, raw, selector):
    def meta(*names):
        for name in names:
            tag = soup.find("meta", attrs={"property": name}) or soup.find("meta", attrs={"name": name})
            if tag and tag.get("content"):
                return tag["content"]
        return ""

    title = meta("og:title")
    if not title and soup.title:
        title = soup.title.get_text(" ", strip=True)
    date = meta("article:published_time", "datePublished", "date", "pubdate")
    stamp = soup.select_one("article time[datetime]")
    if not date and stamp:
        date = stamp["datetime"]
    language = soup.html.get("lang", "") if soup.html else ""
    metadata = {}
    for tag in soup.select('script[type="application/ld+json"]'):
        try:
            data = json.loads(tag.string or tag.get_text())
        except (TypeError, ValueError):
            continue
        candidates = data if isinstance(data, list) else data.get("@graph", [data]) if isinstance(data, dict) else []
        for candidate in candidates:
            if isinstance(candidate, dict) and any(
                kind in str(candidate.get("@type", "")) for kind in ("Article", "BlogPosting", "Report")
            ):
                metadata = candidate
                break
    date = date or metadata.get("datePublished", "")
    title = title or metadata.get("headline", "")
    language = language or metadata.get("inLanguage", "")
    articles = soup.select(selector or "article")
    article = articles[0] if articles else None
    identified = bool(metadata) or len(articles) == 1 or meta("og:type").lower() == "article"
    if selector and not article:
        return None
    if not identified:
        return None
    text = metadata.get("articleBody", "") if not selector else ""
    if not selector and not text:
        try:
            from trafilatura import bare_extraction
        except ImportError:
            pass
        else:
            data = bare_extraction(raw, include_comments=False, include_tables=False, favor_precision=True)
            if data is not None:
                text = data.text or ""
                date = date or data.date or ""
                title = title or data.title or ""
    if not text:
        article = article or soup.select_one("main")
        if article:
            for noise in article.select("nav, footer, aside, script, style, form, [role=navigation]"):
                noise.decompose()
            text = "\n\n".join(part.get_text(" ", strip=True)
                               for part in article.select("p, blockquote, li")
                               if not part.find(["p", "blockquote", "li"]))
    try:
        import langid
    except ImportError:
        pass
    else:
        if len(text) >= 300:
            language = langid.classify(text[:6000])[0]
    return {"title": str(title or ""), "date": str(date or ""), "language": str(language or ""), "text": text}


def feed_links(raw):
    root = ElementTree.fromstring(raw)
    for tag in root.iter():
        name = tag.tag.rsplit("}", 1)[-1]
        if name == "loc" and tag.text:
            yield tag.text.strip()
        if name == "link" and tag.attrib.get("rel", "alternate") in {"alternate", "next"}:
            url = tag.attrib.get("href") or (tag.text or "").strip()
            if url:
                yield url


def collect(source, config, audit):
    from bs4 import BeautifulSoup

    options = config.get("crawl", {})
    fetcher = Fetcher(options.get("delay_seconds", 1.0))
    seeds = [urllib.parse.urldefrag(url)[0] for url in source["urls"]]
    hosts = {address(url).hostname for url in seeds}
    prefix = source.get("path_prefix", "")
    group = source.get("group") or "corpus"

    def allowed(url):
        parts = address(url)
        return parts.hostname in hosts and (url in seeds or not prefix or
            parts.path == prefix.rstrip("/") or parts.path.startswith(prefix.rstrip("/") + "/"))

    queue = deque(seeds)
    visited = set()
    budget = int(options.get("max_pages", 60))
    while queue and len(visited) < budget:
        url = queue.popleft()
        if url in visited:
            continue
        visited.add(url)
        entry = {"group": group, "location": url}
        try:
            final, raw = fetcher.fetch(url, allowed)
        except (OSError, ValueError) as error:
            audit.append({**entry, "status": "fetch_failed", "detail": str(error)})
            if isinstance(error, urllib.error.HTTPError) and error.code in {429, 503}:
                break
            continue
        if re.search(rb"<(?:rss|feed|urlset|sitemapindex)\b", raw[:1024], re.I):
            try:
                links = list(feed_links(raw))
            except ElementTree.ParseError as error:
                audit.append({**entry, "status": "invalid_feed", "detail": str(error)})
                continue
            data = None
        else:
            soup = BeautifulSoup(raw, "html.parser")
            anchors = soup.select("main a[href], article a[href], a[rel=next][href], link[rel=next][href]")
            if not anchors:
                anchors = soup.select("a[href]")
            links = [tag["href"] for tag in anchors]
            data = extract_html(soup, raw, source.get("article_selector"))
        candidates = []
        for link in links:
            candidate = urllib.parse.urldefrag(urllib.parse.urljoin(final, link))[0]
            try:
                parts = address(candidate)
            except ValueError:
                continue
            if (candidate not in visited and allowed(candidate) and not
                re.search(r"\.(?:jpg|jpeg|png|svg|pdf|mp4|zip|css|js)$", parts.path, re.I)):
                candidates.append(candidate)
        queued = set(queue)
        for candidate in dict.fromkeys(candidates):
            if candidate not in queued and len(queue) < budget * 4:
                queue.append(candidate)
        if data is not None:
            yield {**data, "url": final}
        else:
            audit.append({**entry, "status": "index_or_unidentified_article"})
    if queue:
        audit.append({"group": group, "location": "", "status": "page_cap_or_throttle",
                      "detail": str(len(queue))})
