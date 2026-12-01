"""Domain-reputation layer for PhishGuard.

A URL whose registered domain is a popular, established website is trusted unless it
embeds another link (open-redirect abuse). Institutional suffixes (.edu, .ac.in, .gov ...)
are issued only to vetted organisations, so they are trusted unless the model is very sure.
User-content platforms are never trusted - anyone can publish a phishing page on them.
"""
import re

import pandas as pd
import tldextract

# Bundled Public Suffix List snapshot - no network access needed.
_EXTRACT = tldextract.TLDExtract(suffix_list_urls=(), cache_dir=None)

USER_CONTENT_DOMAINS = {
    # site builders, blogs and document / file sharing
    "blogspot.com", "blogger.com", "sites.google.com", "docs.google.com", "drive.google.com",
    "forms.gle", "storage.googleapis.com", "googleusercontent.com", "firebaseapp.com",
    "web.app", "appspot.com", "dropbox.com", "dropboxusercontent.com", "github.io",
    "githubusercontent.com", "gitlab.io", "wordpress.com", "wixsite.com", "wix.com",
    "weebly.com", "webflow.io", "squarespace.com", "jimdo.com", "jimdofree.com",
    "tumblr.com", "medium.com", "notion.site", "onedrive.live.com", "1drv.ms",
    "sharepoint.com", "box.com", "mediafire.com", "wetransfer.com", "4shared.com",
    "telegra.ph", "pastebin.com", "glitch.me", "repl.co", "replit.app",
    # cloud / free web hosting
    "000webhostapp.com", "000webhost.com", "byethost.com", "freehostia.com", "x10host.com",
    "herokuapp.com", "netlify.app", "vercel.app", "pages.dev", "workers.dev",
    "azurewebsites.net", "cloudfront.net", "amazonaws.com", "ngrok.io", "ngrok-free.app",
    "duckdns.org", "no-ip.com", "ddns.net", "hopto.org", "zapto.org",
    # URL shorteners
    "bit.ly", "bitly.com", "goo.gl", "tinyurl.com", "ow.ly", "t.co", "is.gd", "buff.ly",
    "cutt.ly", "rebrand.ly", "shorturl.at", "tiny.cc", "rb.gy", "lnkd.in", "t.ly", "s.id",
    # ad networks and trackers
    "doubleclick.net", "googlesyndication.com", "googleadservices.com", "adnxs.com",
    "taboola.com", "outbrain.com", "criteo.com", "adsrvr.org", "rubiconproject.com",
    "pubmatic.com", "popads.net", "propellerads.com", "adf.ly",
}
RESTRICTED_SUFFIXES = {
    "edu", "gov", "mil", "int", "edu.in", "ac.in", "gov.in", "nic.in", "res.in", "mil.in",
    "ac.uk", "gov.uk", "nhs.uk", "edu.au", "gov.au", "ac.jp", "go.jp", "edu.cn", "gov.cn",
    "ac.nz", "govt.nz", "gc.ca", "edu.sg", "gov.sg", "ac.za", "gov.za", "edu.pk", "gov.pk",
}
# an embedded link in the path / query = possible open redirect
_REDIRECT = re.compile(r"(https?:|https?%3a|www\.|%2f%2f|=//)", re.IGNORECASE)


def registered_domain(host: str):
    """('mail.google.com') -> ('google.com', 'com')"""
    ext = _EXTRACT(host)
    return ext.top_domain_under_public_suffix, ext.suffix


def build_allowlist(top_domains_csv) -> set:
    """Registered domains of the most popular websites, minus user-content platforms."""
    df = pd.read_csv(top_domains_csv, header=None, names=["rank", "domain"])
    allow = set()
    for d in df["domain"].astype(str):
        reg, _ = registered_domain(d.lower())
        if reg and reg not in USER_CONTENT_DOMAINS and d not in USER_CONTENT_DOMAINS:
            allow.add(reg)
    return allow


def check(host, allowlist, rest=""):
    reg, suffix = registered_domain(host)          # tldextract, offline
    if host in USER_CONTENT_DOMAINS or reg in USER_CONTENT_DOMAINS or _REDIRECT.search(rest):
        return False, None                          # rely on the model
    if reg in allowlist:
        return True, f"'{reg}' is a well-known, established website"
    if suffix in RESTRICTED_SUFFIXES:              # edu, ac.in, gov ...
        return "restricted", f"'.{suffix}' domains are only issued to institutions"
    return False, None
