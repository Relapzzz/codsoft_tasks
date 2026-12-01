"""Lexical URL features for PhishGuard.

Every URL is normalised first (scheme and a leading "www." removed) because in the
dataset almost no benign URL carries these prefixes - a model trained on the raw
strings would learn that artefact instead of real phishing indicators.
"""
import math
import re
from collections import Counter

import pandas as pd

_SCHEME_RE = re.compile(r"^\s*[a-z][a-z0-9+.\-]*://", re.IGNORECASE)
_WWW_RE = re.compile(r"^www\.", re.IGNORECASE)
_IP_RE = re.compile(r"^(\d{1,3}\.){3}\d{1,3}$|^0x[0-9a-f]+$", re.IGNORECASE)
_TOKEN_RE = re.compile(r"[/\-_.?=&%:~+]")

RISKY_TLDS = {
    "tk", "ml", "ga", "cf", "gq", "xyz", "top", "club", "online", "site", "info", "biz",
    "ru", "cn", "work", "click", "link", "buzz", "rest", "fit", "loan", "win", "date",
    "review", "country", "kim", "science", "party", "gdn", "men", "stream", "download",
    "racing", "cricket", "accountant", "faith", "bid", "trade", "webcam", "icu", "cyou",
    "su", "pw", "cc", "ws",
}
SHORTENERS = {
    "bit.ly", "bitly.com", "goo.gl", "tinyurl.com", "ow.ly", "t.co", "is.gd", "buff.ly",
    "adf.ly", "cutt.ly", "rebrand.ly", "shorturl.at", "tiny.cc", "rb.gy", "x.co", "lnkd.in",
    "db.tt", "qr.ae", "cur.lv", "bc.vc", "po.st", "v.gd", "tr.im", "j.mp", "shorte.st",
    "1url.com", "u.to", "tinyurl.at", "s.id", "clck.ru",
}
SUSPICIOUS_WORDS = (
    "login", "signin", "logon", "verify", "secure", "account", "update", "bank", "confirm",
    "password", "webscr", "ebayisapi", "paypal", "suspend", "unlock", "billing", "wallet",
    "authenticate", "validation", "support", "free", "bonus", "lucky",
)
EXECUTABLE_EXT = (".exe", ".apk", ".msi", ".scr", ".bat", ".jar", ".dll", ".bin", ".zip", ".rar")

# Human-readable names used by the dashboard and the SHAP charts.
FEATURE_LABELS = {
    "url_length": "length of the URL",
    "host_length": "length of the domain name",
    "path_length": "length of the path",
    "query_length": "length of the query string",
    "n_dots": "number of dots",
    "n_hyphens": "number of hyphens",
    "n_underscores": "number of underscores",
    "n_slashes": "number of slashes",
    "n_question": "number of '?'",
    "n_equals": "number of '='",
    "n_at": "number of '@' symbols",
    "n_ampersand": "number of '&'",
    "n_percent": "number of '%' escapes",
    "n_tilde": "number of '~'",
    "n_digits": "number of digits",
    "digit_ratio": "share of digits",
    "upper_ratio": "share of UPPER-case letters",
    "special_ratio": "share of special characters",
    "n_subdomains": "number of sub-domains",
    "has_ip_host": "raw IP address instead of a domain",
    "has_port": "explicit port number",
    "host_digits": "digits inside the domain",
    "host_hyphens": "hyphens inside the domain",
    "tld_length": "length of the TLD",
    "is_shortener": "URL-shortener service",
    "risky_tld": "high-risk top-level domain",
    "n_suspicious_words": "phishing keywords (login, verify, secure...)",
    "has_php": "points to a .php script",
    "has_html": "points to a .html page",
    "has_executable": "downloads an executable / archive",
    "http_in_url": "'http' hidden inside the URL",
    "has_double_slash": "'//' redirect inside the URL",
    "url_entropy": "randomness of the URL",
    "host_entropy": "randomness of the domain",
    "path_entropy": "randomness of the path",
    "longest_token": "longest word/token",
    "avg_token_length": "average token length",
    "n_tokens": "number of tokens",
    "path_depth": "depth of the path",
    "n_query_params": "number of query parameters",
    "ngram_score": "URL character patterns",
}
BINARY_FEATURES = {"has_ip_host", "has_port", "is_shortener", "risky_tld", "has_php",
                   "has_html", "has_executable", "has_double_slash"}


def normalize_url(url: str) -> str:
    u = _SCHEME_RE.sub("", str(url).strip())      # drop http:// https://
    return _WWW_RE.sub("", u)                      # drop leading www.


def _split(u: str):
    """Tolerant URL splitter - urllib raises on many malformed malicious URLs."""
    m = re.search(r"[/?#]", u)
    netloc, rest = (u[:m.start()], u[m.start():]) if m else (u, "")
    if "@" in netloc:                              # user@host -> host
        netloc = netloc.rsplit("@", 1)[1]
    host, has_port = netloc, 0
    if ":" in netloc:
        h, _, p = netloc.rpartition(":")
        if p.isdigit() or p == "":
            host, has_port = h, int(p.isdigit())
    host = host.lower().strip(".")
    path, query = rest, ""
    if "?" in rest:
        path, query = rest.split("?", 1)
    path = path.split("#", 1)[0]
    return host, has_port, path, query


def split_url(url: str):
    """Return (host, rest) of a normalised URL - used by the reputation layer."""
    u = normalize_url(url)
    host, _, _, _ = _split(u)
    m = re.search(r"[/?#]", u)
    return host, (u[m.start():] if m else "")


def _entropy(s: str) -> float:
    if not s:
        return 0.0
    n = len(s)
    return -sum(c / n * math.log2(c / n) for c in Counter(s).values())


def extract_features(url: str) -> dict:
    u = normalize_url(url); ul = u.lower()
    host, has_port, path, query = _split(u)        # tolerant parser
    tokens = [t for t in _TOKEN_RE.split(ul) if t]
    tld = host.rsplit(".", 1)[-1] if "." in host else ""
    is_ip = bool(_IP_RE.match(host))
    n = max(len(u), 1)
    n_digits = sum(c.isdigit() for c in u)
    pl = path.lower()
    return {
        "url_length": len(u), "host_length": len(host),
        "path_length": len(path), "query_length": len(query),
        "n_dots": u.count("."), "n_hyphens": u.count("-"),
        "n_underscores": u.count("_"), "n_slashes": u.count("/"),
        "n_question": u.count("?"), "n_equals": u.count("="),
        "n_at": u.count("@"), "n_ampersand": u.count("&"),
        "n_percent": u.count("%"), "n_tilde": u.count("~"),
        "n_digits": n_digits,
        "digit_ratio": n_digits / n,
        "upper_ratio": sum(c.isupper() for c in u) / n,
        "special_ratio": sum(not c.isalnum() for c in u) / n,
        "n_subdomains": 0 if is_ip else max(host.count(".") - 1, 0),
        "has_ip_host": int(is_ip),
        "has_port": has_port,
        "host_digits": sum(c.isdigit() for c in host),
        "host_hyphens": host.count("-"),
        "tld_length": 0 if is_ip else len(tld),
        "is_shortener": int(host in SHORTENERS),
        "risky_tld": int(tld in RISKY_TLDS),
        "n_suspicious_words": sum(w in ul for w in SUSPICIOUS_WORDS),
        "has_php": int(".php" in pl),
        "has_html": int(".htm" in pl),
        "has_executable": int(pl.endswith(EXECUTABLE_EXT)),
        "http_in_url": ul.count("http"),
        "has_double_slash": int("//" in u),
        "url_entropy": _entropy(ul),
        "host_entropy": _entropy(host),
        "path_entropy": _entropy(pl),
        "longest_token": max((len(t) for t in tokens), default=0),
        "avg_token_length": sum(map(len, tokens)) / len(tokens) if tokens else 0.0,
        "n_tokens": len(tokens),
        "path_depth": sum(1 for p in path.split("/") if p),
        "n_query_params": query.count("&") + 1 if query else 0,
    }


FEATURE_NAMES = list(extract_features("example.com").keys())
assert len(FEATURE_NAMES) == 40


def featurize(urls) -> pd.DataFrame:
    """Lexical features for a list / Series of URLs (40 columns)."""
    return pd.DataFrame([extract_features(u) for u in urls], columns=FEATURE_NAMES)
