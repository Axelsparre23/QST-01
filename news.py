"""News and event-risk overlay for QST-01.

Fetches public Google News RSS results without an API key. Sentiment is a
heuristic context flag, never a standalone trade signal.
"""
from pathlib import Path
from datetime import datetime, timedelta, timezone
from urllib.parse import quote
from urllib.request import Request, urlopen
from xml.etree import ElementTree as ET
from email.utils import parsedate_to_datetime
import re
from concurrent.futures import ThreadPoolExecutor, as_completed
import pandas as pd
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "output"
OUT.mkdir(exist_ok=True)
ANALYZER = SentimentIntensityAnalyzer()
LOOKBACK_DAYS = 5
MAX_PER_COMPANY = 8
TIMEOUT = 15

EVENT_TERMS = {
    "earnings": ["earnings", "quarterly results", "annual results", "revenue", "profit warning", "trading update"],
    "guidance": ["guidance", "outlook", "forecast", "raises forecast", "cuts forecast"],
    "corporate_action": ["merger", "acquisition", "takeover", "buyout", "divestment", "spin-off"],
    "regulatory": ["investigation", "regulator", "antitrust", "fine", "lawsuit", "sanction", "recall"],
    "capital": ["capital raise", "share issue", "buyback", "dividend cut", "rights issue"],
    "management": ["ceo resigns", "chief executive", "cfo resigns", "management change"],
}
POSITIVE = {"beats", "raises", "upgrade", "record", "wins contract", "strong demand"}
NEGATIVE = {"misses", "cuts", "downgrade", "warning", "probe", "recall", "layoffs", "weak demand"}

def fetch_rss(query):
    url = "https://news.google.com/rss/search?q=" + quote(query + " when:" + str(LOOKBACK_DAYS) + "d") + "&hl=en&gl=GB&ceid=GB:en"
    req = Request(url, headers={"User-Agent": "Mozilla/5.0 QST-01 research bot"})
    with urlopen(req, timeout=TIMEOUT) as response:
        payload = response.read()
    root = ET.fromstring(payload)
    items = []
    for item in root.findall(".//item"):
        title = (item.findtext("title") or "").strip()
        link = (item.findtext("link") or "").strip()
        pub = (item.findtext("pubDate") or "").strip()
        source_node = item.find("source")
        source = (source_node.text or "").strip() if source_node is not None else ""
        try:
            published = parsedate_to_datetime(pub).astimezone(timezone.utc)
        except Exception:
            published = None
        if title and link:
            items.append({"title": title, "url": link, "published": published, "source": source, "query": query})
    return items

def has_term(text, terms):
    """Whole-word match, so that 'fine' does not match 'refine'."""
    return any(re.search(r"\b" + re.escape(t) + r"(?:s|d)?\b", text) for t in terms)

def classify(text):
    lower = text.lower()
    tags = [name for name, terms in EVENT_TERMS.items() if has_term(lower, terms)]
    score = ANALYZER.polarity_scores(text)["compound"]
    # Small finance-specific lexical adjustment; keep the raw VADER score visible.
    if has_term(lower, POSITIVE):
        score = min(1.0, score + 0.15)
    if has_term(lower, NEGATIVE):
        score = max(-1.0, score - 0.20)
    sentiment = "positive" if score >= 0.20 else "negative" if score <= -0.20 else "neutral"
    return score, sentiment, ";".join(tags) if tags else "none"

def main():
    universe = pd.read_csv(ROOT / "universe.csv")
    articles, errors = [], []
    def fetch_company(row):
        company = str(row.name)
        query = '"' + company + '" stock'
        results = fetch_rss(query)
        import unicodedata
        def norm(value):
            value = unicodedata.normalize("NFKD", value).encode("ascii", "ignore").decode("ascii").lower()
            return " ".join(re.findall(r"[a-z0-9]+", value))
        company_terms = norm(company).split()
        if company_terms and company_terms[-1] in {"a", "b"}:
            company_terms = company_terms[:-1]
        company_phrase = " ".join(company_terms)
        excluded = ("stock price", "quote & history", "interactive stock chart",
                    "option chain", "put stock", "call stock", "investment report",
                    "price prediction", "share price history")
        relevant = []
        for article in results:
            title = norm(article["title"])
            if company_phrase and company_phrase in title and not any(x in title for x in excluded):
                relevant.append(article)
        relevant.sort(key=lambda a: a["published"] or datetime.min.replace(tzinfo=timezone.utc), reverse=True)
        return company, relevant[:MAX_PER_COMPANY]

    # Parallel RSS retrieval reduces worst-case latency from N*TIMEOUT to
    # approximately ceil(N/workers)*TIMEOUT, while retaining per-company errors.
    with ThreadPoolExecutor(max_workers=8) as pool:
        futures = {pool.submit(fetch_company, row): str(row.name) for row in universe.itertuples()}
        for future in as_completed(futures):
            company = futures[future]
            try:
                _, relevant = future.result()
                articles.extend(relevant)
            except Exception as exc:
                errors.append(f"{company}: {type(exc).__name__}: {exc}")
    # Separate macro feed, filtered to European policy/index/rates themes and capped.
    try:
        macro_terms = ("european stocks", "european shares", "european markets", "eurozone",
                       "ecb", "euro area", "stoxx", "dax", "ftse", "eurozone inflation",
                       "europe inflation", "europe interest rates", "bank of england",
                       "bund yields", "european central bank")
        macro = fetch_rss("European stocks ECB Eurozone inflation interest rates")
        macro = [a for a in macro if any(t in a["title"].lower() for t in macro_terms)]
        macro.sort(key=lambda a: a["published"] or datetime.min.replace(tzinfo=timezone.utc), reverse=True)
        articles.extend(macro[:15])
    except Exception as exc:
        errors.append(f"European macro: {type(exc).__name__}: {exc}")

    cutoff = datetime.now(timezone.utc) - timedelta(days=LOOKBACK_DAYS)
    unique = {}
    for article in articles:
        if article["published"] and article["published"] < cutoff:
            continue
        key = re.sub(r"\W+", "", article["title"].lower())
        if key and key not in unique:
            unique[key] = article

    rows = []
    for article in unique.values():
        score, sentiment, event = classify(article["title"])
        rows.append({
            "published_utc": article["published"].isoformat() if article["published"] else "",
            "source": article["source"], "query": article["query"],
            "title": article["title"], "sentiment": sentiment,
            "sentiment_score": round(score, 3), "event_flags": event,
            "url": article["url"],
        })
    df = pd.DataFrame(rows, columns=["published_utc","source","query","title","sentiment","sentiment_score","event_flags","url"])
    if not df.empty:
        df = df.sort_values("published_utc", ascending=False)
    df.to_csv(OUT / "news.csv", index=False)

    lines = ["", "## News and event-risk overlay",
             f"Collected: {datetime.now(timezone.utc).isoformat()}",
             f"Lookback: {LOOKBACK_DAYS} days. Headlines found: {len(df)}.",
             "Source: Google News RSS. Sentiment is automated headline-level triage, not verified financial analysis."]
    if df.empty:
        lines.append("No usable headlines were retrieved. This is a data-availability result, not evidence that no material news exists.")
    else:
        for _, r in df.head(30).iterrows():
            flags = "" if r.event_flags == "none" else f" | event: {r.event_flags}"
            lines.append(f"- [{r.sentiment.upper()} {r.sentiment_score:+.2f}] {r.title} ({r.source}){flags} — {r.url}")
    if errors:
        lines += ["", "News retrieval warnings:"] + [f"- {e}" for e in errors]
    lines += ["", "Interpretation rules:",
              "- News does not increase a technical score or create a trade by itself.",
              "- Negative headlines and event flags require manual verification before entry.",
              "- RSS coverage can be incomplete, duplicated, delayed, or misclassified; open the source article.",
              "- Earnings, regulatory, M&A and guidance headlines are event-risk warnings, not automatic sell signals."]
    plan_file = OUT / "next_session_plan.csv"
    if plan_file.exists():
        for p in pd.read_csv(plan_file).to_dict("records"):
            hits = df[df["query"] == '"' + str(p.get("company")) + '" stock'].head(5)
            lines += ["", f"### News for candidate {p['ticker']}"]
            lines += [f"- {r.published_utc} [{r.sentiment}] {r.title} ({r.source}) {r.url}"
                      for r in hits.itertuples()] or ["- None retrieved; check company releases manually."]
    report = OUT / "report.md"
    with report.open("a", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))

if __name__ == "__main__":
    main()
