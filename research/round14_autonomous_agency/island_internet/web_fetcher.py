"""Read-only public HTTPS/RSS/HTML fetcher and no-login isolated reader.

Strict boundaries:
- Read-only GET only: no accounts, no cookies, no Authorization, no POST, no JS execution.
- Public allowlisted hosts only (plus resolved-IP SSRF guard on every redirect hop).
- Honors robots.txt and logs Content-Signal headers/directives.
- Never treats cached offline search as live search.
"""
from __future__ import annotations

from dataclasses import dataclass
import difflib
import hashlib
import html
from html.parser import HTMLParser
import ipaddress
import re
import socket
import time
from typing import Any, Callable
import urllib.error
import urllib.parse
import urllib.request
import urllib.robotparser
import xml.etree.ElementTree as ET

USER_AGENT = "ZeroBot02PublicReadOnly/0.1 (no-login; no-cookies; read-only)"
DEFAULT_TIMEOUT_SEC = 12.0
DEFAULT_MAX_BYTES = 2 * 1024 * 1024
DEFAULT_MAX_REDIRECTS = 3
DEFAULT_MIN_HOST_INTERVAL_SEC = 1.0
DEFAULT_VIEWPORT_CHARS = 700


@dataclass(frozen=True)
class PublicSource:
    source_id: str
    name: str
    kind: str  # rss_articles | rss_comments
    feed_url: str
    host: str
    notes: str


PUBLIC_SOURCES: tuple[PublicSource, ...] = (
    PublicSource(
        source_id="chinanews_scroll",
        name="中国新闻网滚动新闻",
        kind="rss_articles",
        feed_url="https://www.chinanews.com.cn/rss/scroll-news.xml",
        host="www.chinanews.com.cn",
        notes="公开新闻 RSS 源",
    ),
    PublicSource(
        source_id="gcores_rss",
        name="机核网 GCORES",
        kind="rss_articles",
        feed_url="https://www.gcores.com/rss",
        host="www.gcores.com",
        notes="公开游戏/文化/生活长文 RSS 源",
    ),
    PublicSource(
        source_id="tangshuang_posts",
        name="唐霜博客文章",
        kind="rss_articles",
        feed_url="https://www.tangshuang.net/feed",
        host="www.tangshuang.net",
        notes="公开个人博客文章 RSS 源",
    ),
    PublicSource(
        source_id="tangshuang_comments",
        name="唐霜博客评论",
        kind="rss_comments",
        feed_url="https://www.tangshuang.net/comments/feed",
        host="www.tangshuang.net",
        notes="公开个人博客评论 RSS 源",
    ),
)

KNOWN_UNREACHABLE_SOURCES: tuple[dict[str, str], ...] = (
    {
        "source_id": "zh_wikipedia",
        "name": "中文维基百科",
        "url": "https://zh.wikipedia.org/",
        "status": "timed_out_not_retried",
        "reason": "前期连通性探测超时，按规则不围攻、不绕限制。",
    },
    {
        "source_id": "v2ex",
        "name": "V2EX",
        "url": "https://www.v2ex.com/",
        "status": "timed_out_not_retried",
        "reason": "前期连通性探测超时，按规则不围攻、不绕限制。",
    },
)

ALLOWED_HOSTS: frozenset[str] = frozenset(s.host for s in PUBLIC_SOURCES)
ALLOWED_CONTENT_TYPE_PREFIXES: tuple[str, ...] = (
    "text/html",
    "text/plain",
    "text/xml",
    "application/xml",
    "application/rss+xml",
    "application/atom+xml",
    "application/xhtml+xml",
)


class FetchBlockedError(RuntimeError):
    """Raised when a URL violates read-only, host, IP/SSRF, robots, size, or scheme rules."""


def _utc_now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _is_public_ip(addr_str: str) -> bool:
    ip = ipaddress.ip_address(addr_str)
    if ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_multicast or ip.is_reserved or ip.is_unspecified:
        return False
    return True


def validate_public_url(
    url: str,
    *,
    allowed_hosts: frozenset[str] = ALLOWED_HOSTS,
    resolve_dns: bool = True,
) -> urllib.parse.SplitResult:
    """Strictly validate HTTPS public URL against host allowlist and SSRF IP blocks."""
    raw = str(url or "").strip()
    if not raw or len(raw) > 2048:
        raise FetchBlockedError("URL 为空或过长。")
    parsed = urllib.parse.urlsplit(raw)
    if parsed.scheme.lower() != "https":
        raise FetchBlockedError(f"仅允许 HTTPS 只读访问：{parsed.scheme!r}")
    if parsed.username or parsed.password:
        raise FetchBlockedError("禁止在 URL 中携带凭据。")
    host = (parsed.hostname or "").lower().rstrip(".")
    if not host:
        raise FetchBlockedError("URL 缺少主机名。")
    if host not in allowed_hosts:
        raise FetchBlockedError(f"主机不在允许的公开源白名单内：{host}")
    port = parsed.port
    if port is not None and port != 443:
        raise FetchBlockedError(f"仅允许默认 HTTPS 端口 443：{port}")
    # Direct IP literal check
    try:
        ipaddress.ip_address(host)
        raise FetchBlockedError("禁止直接访问 IP 字面量。")
    except ValueError:
        pass
    if resolve_dns:
        try:
            infos = socket.getaddrinfo(host, 443, type=socket.SOCK_STREAM)
        except socket.gaierror as exc:
            raise FetchBlockedError(f"DNS 解析失败（{host}）：{exc}") from exc
        if not infos:
            raise FetchBlockedError(f"DNS 未返回可用地址：{host}")
        for info in infos:
            sockaddr = info[4]
            if not sockaddr:
                continue
            if not _is_public_ip(str(sockaddr[0])):
                raise FetchBlockedError(f"拒绝访问非公网地址：{host} -> {sockaddr[0]}")
    return parsed


def _decode_bytes(data: bytes, content_type: str) -> str:
    """Decode HTML/XML bytes respecting charset header, XML/meta decl, UTF-8, then GB18030."""
    m = re.search(r"charset=([A-Za-z0-9_.\-]+)", content_type or "", re.I)
    candidates: list[str] = []
    if m:
        candidates.append(m.group(1).strip().strip('"').strip("'"))
    head = data[:1024].decode("ascii", errors="ignore")
    mx = re.search(r'encoding=["\']([A-Za-z0-9_.\-]+)["\']', head, re.I)
    if mx:
        candidates.append(mx.group(1))
    mm = re.search(r'charset=["\']?([A-Za-z0-9_.\-]+)', head, re.I)
    if mm:
        candidates.append(mm.group(1))
    candidates.extend(["utf-8", "gb18030"])
    seen: set[str] = set()
    for enc in candidates:
        k = enc.lower()
        if k in seen:
            continue
        seen.add(k)
        try:
            return data.decode(enc)
        except (LookupError, UnicodeDecodeError):
            continue
    return data.decode("utf-8", errors="replace")


def _clean_text(text: str) -> str:
    s = html.unescape(text or "")
    s = re.sub(r"[ \t\r\f\v]+", " ", s)
    s = re.sub(r"\n{3,}", "\n\n", s)
    lines = [ln.strip() for ln in s.splitlines()]
    return "\n".join(ln for ln in lines if ln).strip()


def _normalize_link(href: str, base_url: str, allowed_hosts: frozenset[str]) -> str | None:
    if not href:
        return None
    h = href.strip()
    if h.startswith(("#", "javascript:", "mailto:", "tel:", "data:")):
        return None
    joined = urllib.parse.urljoin(base_url, h)
    # Strip fragment only for fetch URL, keep canonical readable link when needed
    sp = urllib.parse.urlsplit(joined)
    if sp.scheme.lower() != "https":
        return None
    host = (sp.hostname or "").lower().rstrip(".")
    if host not in allowed_hosts:
        return None
    if sp.username or sp.password or (sp.port not in (None, 443)):
        return None
    if re.search(r"\.(?:jpg|jpeg|png|gif|webp|svg|ico|css|js|woff2?|mp4|mp3|zip|pdf)$", sp.path, re.I):
        return None
    return urllib.parse.urlunsplit(("https", host, sp.path or "/", sp.query, sp.fragment))


class _PageHTMLParser(HTMLParser):
    """Extracts readable main text, title, links, pagination hints, and comments (no JS)."""

    def __init__(self, base_url: str, allowed_hosts: frozenset[str]) -> None:
        super().__init__(convert_charrefs=True)
        self.base_url = base_url
        self.allowed_hosts = allowed_hosts
        self.skip_depth = 0
        self.in_title = False
        self.title_parts: list[str] = []
        self.main_depth = 0
        self.main_tag: str | None = None
        self.main_parts: list[str] = []
        self.body_parts: list[str] = []
        self.links: list[dict[str, str]] = []
        self.pagination_links: list[dict[str, str]] = []
        self.comments_raw: list[dict[str, Any]] = []
        self._cur_anchor_href: str | None = None
        self._cur_anchor_rel: str = ""
        self._cur_anchor_text: list[str] = []
        self._in_comment_depth = 0
        self._cur_comment: dict[str, Any] | None = None

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        t = tag.lower()
        ad = {k.lower(): (v or "") for k, v in attrs}
        if t in ("script", "style", "noscript", "svg", "iframe", "form", "nav", "footer", "aside"):
            # Keep nav/footer out of body copy; still skip script/style completely.
            self.skip_depth += 1
            return
        if self.skip_depth > 0:
            return
        if t == "title" and not self.title_parts:
            self.in_title = True

        cid = ad.get("id", "")
        cls = ad.get("class", "")
        if self.main_tag is None and (
            t in ("article", "main")
            or cid in ("main", "article", "content", "post-content")
            or any(tok in cls.split() for tok in ("post-content", "article-content", "entry-content", "left_zw", "story_content"))
        ):
            self.main_tag = t
            self.main_depth = 1
        elif self.main_tag is not None:
            self.main_depth += 1

        if self._cur_comment is None and re.fullmatch(r"comment-\d+", cid):
            self._cur_comment = {"id": cid, "parts": []}
            self._in_comment_depth = 1
        elif self._cur_comment is not None:
            self._in_comment_depth += 1

        if t == "a":
            href = _normalize_link(ad.get("href", ""), self.base_url, self.allowed_hosts)
            if href:
                self._cur_anchor_href = href
                self._cur_anchor_rel = ad.get("rel", "")
                self._cur_anchor_text = []

        if t in ("p", "br", "li", "h1", "h2", "h3", "h4", "blockquote", "tr", "div"):
            self.body_parts.append("\n")
            if self.main_tag is not None:
                self.main_parts.append("\n")
            if self._cur_comment is not None:
                self._cur_comment["parts"].append("\n")

    def handle_endtag(self, tag: str) -> None:
        t = tag.lower()
        if t in ("script", "style", "noscript", "svg", "iframe", "form", "nav", "footer", "aside"):
            if self.skip_depth > 0:
                self.skip_depth -= 1
            return
        if self.skip_depth > 0:
            return
        if t == "title":
            self.in_title = False
        if t == "a" and self._cur_anchor_href is not None:
            label = _clean_text("".join(self._cur_anchor_text))[:100]
            item = {"url": self._cur_anchor_href, "label": label or self._cur_anchor_href}
            self.links.append(item)
            if (
                "next" in self._cur_anchor_rel.lower()
                or "prev" in self._cur_anchor_rel.lower()
                or re.search(r"下一页|上一页|下页|上页|next|older|newer|comment-page", label + " " + self._cur_anchor_href, re.I)
            ):
                self.pagination_links.append(item)
            self._cur_anchor_href = None
            self._cur_anchor_rel = ""
            self._cur_anchor_text = []
        if self._cur_comment is not None:
            self._in_comment_depth -= 1
            if self._in_comment_depth <= 0:
                txt = _clean_text("".join(self._cur_comment["parts"]))
                if txt:
                    self.comments_raw.append({"id": self._cur_comment["id"], "text": txt[:600]})
                self._cur_comment = None
        if self.main_tag is not None:
            self.main_depth -= 1
            if self.main_depth <= 0:
                self.main_tag = None

    def handle_data(self, data: str) -> None:
        if self.skip_depth > 0:
            return
        if self.in_title:
            self.title_parts.append(data)
        self.body_parts.append(data)
        if self.main_tag is not None:
            self.main_parts.append(data)
        if self._cur_anchor_href is not None:
            self._cur_anchor_text.append(data)
        if self._cur_comment is not None:
            self._cur_comment["parts"].append(data)


def parse_html_page(
    raw_bytes: bytes,
    *,
    content_type: str,
    final_url: str,
    allowed_hosts: frozenset[str] = ALLOWED_HOSTS,
) -> dict[str, Any]:
    """Parse HTML bytes into readable text, links, pagination links, and comments."""
    raw_text = _decode_bytes(raw_bytes, content_type)
    if "text/plain" in (content_type or "").lower():
        clean = _clean_text(raw_text)
        return {
            "title": final_url,
            "text": clean,
            "links": [],
            "pagination_links": [],
            "comments": [],
        }
    parser = _PageHTMLParser(final_url, allowed_hosts)
    parser.feed(raw_text)
    title = _clean_text("".join(parser.title_parts)) or final_url
    main_text = _clean_text("".join(parser.main_parts))
    body_text = _clean_text("".join(parser.body_parts))
    text = main_text if len(main_text) >= 80 else body_text

    # Deduplicate links while preserving order
    seen_u: set[str] = set()
    uniq_links: list[dict[str, str]] = []
    for ln in parser.links:
        u = ln["url"]
        if u not in seen_u and u != final_url:
            seen_u.add(u)
            uniq_links.append(ln)
        if len(uniq_links) >= 40:
            break

    seen_p: set[str] = set()
    uniq_pag: list[dict[str, str]] = []
    for ln in parser.pagination_links:
        u = ln["url"]
        if u not in seen_p and u != final_url:
            seen_p.add(u)
            uniq_pag.append(ln)
        if len(uniq_pag) >= 12:
            break

    return {
        "title": title[:240],
        "text": text,
        "links": uniq_links,
        "pagination_links": uniq_pag,
        "comments": parser.comments_raw[:30],
    }


def parse_rss_or_atom(raw_bytes: bytes, *, content_type: str, source_url: str, allowed_hosts: frozenset[str] = ALLOWED_HOSTS) -> list[dict[str, Any]]:
    """Parse RSS 2.0 or Atom feed into structured entries."""
    text = _decode_bytes(raw_bytes, content_type)
    # Strip stray control chars before XML parse
    text = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f]", "", text)
    root = ET.fromstring(text)
    ns = {
        "content": "http://purl.org/rss/1.0/modules/content/",
        "dc": "http://purl.org/dc/elements/1.1/",
        "atom": "http://www.w3.org/2005/Atom",
    }
    items: list[dict[str, Any]] = []
    rss_items = root.findall("./channel/item")
    if rss_items:
        for it in rss_items[:50]:
            title = _clean_text(it.findtext("title") or "")
            raw_link = (it.findtext("link") or it.findtext("guid") or "").strip()
            link = _normalize_link(raw_link, source_url, allowed_hosts) or ""
            pub = (it.findtext("pubDate") or "").strip()
            author = _clean_text(it.findtext("dc:creator", namespaces=ns) or it.findtext("author") or "")
            desc_raw = it.findtext("description") or ""
            cont_raw = it.findtext("content:encoded", namespaces=ns) or ""
            # Strip HTML tags inside description/content:encoded cleanly
            body_html = cont_raw if len(cont_raw) > len(desc_raw) else desc_raw
            body_plain = _clean_text(re.sub(r"<[^>]+>", "\n", body_html))
            items.append({
                "title": title[:240],
                "url": link,
                "pub_date": pub,
                "author": author[:80],
                "summary": body_plain[:1200],
            })
        return items

    for ent in root.findall("./atom:entry", namespaces=ns)[:50]:
        title = _clean_text(ent.findtext("atom:title", namespaces=ns) or "")
        href = ""
        for ln in ent.findall("atom:link", namespaces=ns):
            if ln.attrib.get("href"):
                href = _normalize_link(ln.attrib["href"], source_url, allowed_hosts) or ""
                if href:
                    break
        pub = (ent.findtext("atom:updated", namespaces=ns) or ent.findtext("atom:published", namespaces=ns) or "").strip()
        summary_raw = ent.findtext("atom:content", namespaces=ns) or ent.findtext("atom:summary", namespaces=ns) or ""
        summary = _clean_text(re.sub(r"<[^>]+>", "\n", summary_raw))
        items.append({
            "title": title[:240],
            "url": href,
            "pub_date": pub,
            "author": "",
            "summary": summary[:1200],
        })
    return items


def slice_viewport(text: str, offset: int = 0, viewport_chars: int = DEFAULT_VIEWPORT_CHARS) -> dict[str, Any]:
    """Slice readable page text into an isolated no-login browser viewport."""
    full = text or ""
    total = len(full)
    vp = max(100, min(4000, int(viewport_chars)))
    off = max(0, min(int(offset), max(0, total - 1))) if total > 0 else 0
    end = min(total, off + vp)
    return {
        "visible_text": full[off:end],
        "scroll_offset": off,
        "viewport_chars": vp,
        "end_offset": end,
        "total_chars": total,
        "has_more": end < total,
        "next_offset": end if end < total else None,
        "prev_offset": max(0, off - vp) if off > 0 else None,
    }


def merge_intervals(intervals: list[tuple[int, int]] | list[list[int]], total_chars: int) -> list[list[int]]:
    """Return sorted, merged, clamped non-empty [start, end) character intervals."""
    tc = max(0, int(total_chars))
    cleaned: list[tuple[int, int]] = []
    for pair in intervals:
        if len(pair) != 2:
            continue
        s = max(0, min(tc, int(pair[0])))
        e = max(0, min(tc, int(pair[1])))
        if e > s:
            cleaned.append((s, e))
    if not cleaned:
        return []
    cleaned.sort()
    merged: list[list[int]] = [[cleaned[0][0], cleaned[0][1]]]
    for s, e in cleaned[1:]:
        if s <= merged[-1][1]:
            if e > merged[-1][1]:
                merged[-1][1] = e
        else:
            merged.append([s, e])
    return merged


def compute_unseen_intervals(total_chars: int, seen_intervals: list[tuple[int, int]] | list[list[int]]) -> list[list[int]]:
    """Compute exact remaining unseen [start, end) intervals within [0, total_chars)."""
    tc = max(0, int(total_chars))
    if tc == 0:
        return []
    merged = merge_intervals(seen_intervals, tc)
    if not merged:
        return [[0, tc]]
    unseen: list[list[int]] = []
    cur = 0
    for s, e in merged:
        if s > cur:
            unseen.append([cur, s])
        cur = max(cur, e)
    if cur < tc:
        unseen.append([cur, tc])
    return unseen


def slice_exact_segment(text: str, offset: int = 0, segment_chars: int = DEFAULT_VIEWPORT_CHARS) -> dict[str, Any]:
    """Slice exact [offset, end) segment strictly respecting caller context budget without dropping tails."""
    full = text or ""
    total = len(full)
    if total == 0:
        return {
            "visible_text": "",
            "start_char": 0,
            "end_char": 0,
            "scroll_offset": 0,
            "viewport_chars": 0,
            "total_chars": 0,
            "has_more": False,
            "next_cursor_char": None,
            "unseen_intervals_this_slice": [],
        }
    seg = max(1, int(segment_chars))
    off = max(0, int(offset))
    if off >= total:
        raise ValueError(f"reading_offset_out_of_range:{off}>={total}")
    end = min(total, off + seg)
    return {
        "visible_text": full[off:end],
        "start_char": off,
        "end_char": end,
        "scroll_offset": off,
        "viewport_chars": end - off,
        "total_chars": total,
        "has_more": end < total,
        "next_cursor_char": end if end < total else None,
        "unseen_intervals_this_slice": compute_unseen_intervals(total, [[off, end]]),
    }


def compute_text_diff(old_text: str | None, new_text: str) -> tuple[str, str]:
    """Return ('first_visit'|'unchanged'|'changed', concise_diff_summary)."""
    if old_text is None:
        return "first_visit", "首次访问，无历史对照。"
    if old_text == new_text:
        return "unchanged", "与上次快照完全一致。"
    old_lines = old_text.splitlines()
    new_lines = new_text.splitlines()
    diff = list(difflib.unified_diff(old_lines, new_lines, lineterm="", n=0))
    added = sum(1 for ln in diff if ln.startswith("+") and not ln.startswith("+++"))
    removed = sum(1 for ln in diff if ln.startswith("-") and not ln.startswith("---"))
    sample = " | ".join(ln[:80] for ln in diff if (ln.startswith("+") and not ln.startswith("+++")) or (ln.startswith("-") and not ln.startswith("---")))
    return "changed", f"内容发生变化（新增 {added} 行，移除 {removed} 行）；片段：{sample[:240]}"


class _NoRedirectHandler(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req: Any, fp: Any, code: int, msg: str, headers: Any, newurl: str) -> Any:
        return None


@dataclass
class FetchResult:
    requested_url: str
    final_url: str
    status: int
    content_type: str
    raw_bytes: bytes
    sha256: str
    fetched_utc: str
    robots_allowed: bool
    content_signals: list[str]
    redirects: list[str]


class PublicWebFetcher:
    """Strict read-only public HTTPS client honoring robots.txt, rate limits, and SSRF guards."""

    def __init__(
        self,
        *,
        allowed_hosts: frozenset[str] = ALLOWED_HOSTS,
        timeout_sec: float = DEFAULT_TIMEOUT_SEC,
        max_bytes: int = DEFAULT_MAX_BYTES,
        max_redirects: int = DEFAULT_MAX_REDIRECTS,
        min_host_interval_sec: float = DEFAULT_MIN_HOST_INTERVAL_SEC,
        resolve_dns: bool = True,
        transport: Callable[[str, dict[str, str], float, int], tuple[int, dict[str, str], bytes]] | None = None,
    ) -> None:
        self.allowed_hosts = allowed_hosts
        self.timeout_sec = float(timeout_sec)
        self.max_bytes = int(max_bytes)
        self.max_redirects = int(max_redirects)
        self.min_host_interval_sec = float(min_host_interval_sec)
        self.resolve_dns = bool(resolve_dns)
        self._transport = transport
        self._last_host_ts: dict[str, float] = {}
        self._robots_cache: dict[str, tuple[urllib.robotparser.RobotFileParser, list[str], str]] = {}
        self._opener = urllib.request.build_opener(_NoRedirectHandler())

    def _rate_limit(self, host: str) -> None:
        if self.min_host_interval_sec <= 0:
            return
        now = time.monotonic()
        prev = self._last_host_ts.get(host, 0.0)
        wait = self.min_host_interval_sec - (now - prev)
        if wait > 0:
            time.sleep(min(wait, 5.0))
        self._last_host_ts[host] = time.monotonic()

    def _raw_get_once(self, url: str) -> tuple[int, dict[str, str], bytes]:
        if self._transport is not None:
            return self._transport(
                url,
                {"User-Agent": USER_AGENT, "Accept": "text/html,application/xml,application/rss+xml,text/plain;q=0.8"},
                self.timeout_sec,
                self.max_bytes,
            )
        req = urllib.request.Request(
            url,
            method="GET",
            headers={
                "User-Agent": USER_AGENT,
                "Accept": "text/html,application/xhtml+xml,application/rss+xml,application/xml,text/plain;q=0.8",
            },
        )
        try:
            with self._opener.open(req, timeout=self.timeout_sec) as resp:
                hdrs = {k.lower(): v for k, v in resp.headers.items()}
                data = resp.read(self.max_bytes + 1)
                if len(data) > self.max_bytes:
                    raise FetchBlockedError(f"响应体超过上限 {self.max_bytes} 字节。")
                return int(resp.status), hdrs, data
        except urllib.error.HTTPError as exc:
            hdrs = {k.lower(): v for k, v in exc.headers.items()} if exc.headers else {}
            if exc.code in (301, 302, 303, 307, 308):
                return int(exc.code), hdrs, b""
            body = exc.read(min(4096, self.max_bytes)) if exc.fp else b""
            return int(exc.code), hdrs, body

    def _get_robots(self, host: str) -> tuple[urllib.robotparser.RobotFileParser, list[str], str]:
        if host in self._robots_cache:
            return self._robots_cache[host]
        robots_url = f"https://{host}/robots.txt"
        rp = urllib.robotparser.RobotFileParser()
        signals: list[str] = []
        status_note = "unavailable"
        try:
            validate_public_url(robots_url, allowed_hosts=self.allowed_hosts, resolve_dns=self.resolve_dns)
            self._rate_limit(host)
            code, hdrs, data = self._raw_get_once(robots_url)
            if code == 200:
                txt = _decode_bytes(data, hdrs.get("content-type", "text/plain"))
                rp.parse(txt.splitlines())
                signals = [ln.strip() for ln in txt.splitlines() if ln.strip().lower().startswith("content-signal:")]
                status_note = "ok_200"
            elif code in (404, 410):
                rp.parse([])
                status_note = f"absent_{code}"
            else:
                # Conservative: if robots endpoint returns 401/403/5xx, record explicitly and allow?
                # No: fail closed on 401/403, treat transient 5xx cautiously as disallowed.
                rp.parse(["User-agent: *", "Disallow: /"])
                status_note = f"closed_{code}"
        except Exception as exc:
            rp.parse(["User-agent: *", "Disallow: /"])
            status_note = f"error:{type(exc).__name__}"
        self._robots_cache[host] = (rp, signals, status_note)
        return self._robots_cache[host]

    def fetch(self, url: str, *, check_robots: bool = True) -> FetchResult:
        cur_url = str(url or "").strip()
        # Strip fragment when issuing HTTP GET
        sp0 = urllib.parse.urlsplit(cur_url)
        fetch_url = urllib.parse.urlunsplit((sp0.scheme, sp0.netloc, sp0.path, sp0.query, ""))
        redirects: list[str] = []
        signals: list[str] = []
        robots_allowed = True

        for hop in range(self.max_redirects + 1):
            sp = validate_public_url(fetch_url, allowed_hosts=self.allowed_hosts, resolve_dns=self.resolve_dns)
            host = (sp.hostname or "").lower()
            if check_robots:
                rp, sigs, rstatus = self._get_robots(host)
                signals = sigs
                if not rp.can_fetch(USER_AGENT, fetch_url):
                    raise FetchBlockedError(f"robots.txt 拒绝抓取该路径（{rstatus}）：{fetch_url}")
            self._rate_limit(host)
            code, hdrs, data = self._raw_get_once(fetch_url)
            if code in (301, 302, 303, 307, 308):
                loc = hdrs.get("location", "")
                if not loc:
                    raise FetchBlockedError(f"重定向响应缺少 Location：{fetch_url}")
                if hop >= self.max_redirects:
                    raise FetchBlockedError(f"超过最大重定向次数 {self.max_redirects}：{url}")
                next_url = urllib.parse.urljoin(fetch_url, loc)
                nsp = urllib.parse.urlsplit(next_url)
                next_no_frag = urllib.parse.urlunsplit((nsp.scheme, nsp.netloc, nsp.path, nsp.query, ""))
                redirects.append(next_no_frag)
                fetch_url = next_no_frag
                continue
            ctype = hdrs.get("content-type", "")
            ct_low = ctype.split(";", 1)[0].strip().lower()
            if code == 200 and ct_low and not any(ct_low.startswith(p) for p in ALLOWED_CONTENT_TYPE_PREFIXES):
                raise FetchBlockedError(f"拒绝非文本/网页响应类型：{ctype}")
            if len(data) > self.max_bytes:
                raise FetchBlockedError(f"响应体超过上限 {self.max_bytes} 字节。")
            if code != 200:
                raise RuntimeError(f"HTTP {code} 读取失败：{fetch_url}")
            return FetchResult(
                requested_url=url,
                final_url=fetch_url,
                status=code,
                content_type=ctype,
                raw_bytes=data,
                sha256=_sha256_bytes(data),
                fetched_utc=_utc_now(),
                robots_allowed=robots_allowed,
                content_signals=signals,
                redirects=redirects,
            )
        raise FetchBlockedError(f"未能完成读取：{url}")
