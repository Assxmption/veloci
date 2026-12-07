"""
VELOCI — Trend Intelligence Engine
config.py

All env vars loaded from .env file via python-dotenv.
Env vars take precedence over hardcoded defaults.
"""

import os
from pathlib import Path
from dotenv import load_dotenv

# Load .env from project root
_env_path = Path(__file__).parent / ".env"
load_dotenv(_env_path)

# ─── API CREDENTIALS ──────────────────────────────────────────────────────────
# Reddit  →  reddit.com/prefs/apps → create app (script type)
REDDIT_CLIENT_ID     = os.getenv("REDDIT_CLIENT_ID", "")
REDDIT_CLIENT_SECRET = os.getenv("REDDIT_CLIENT_SECRET", "")
REDDIT_USER_AGENT    = os.getenv("REDDIT_USER_AGENT", "summarizer/1.0 by u/One-Location-2228")

# YouTube  →  console.cloud.google.com → enable YouTube Data API v3 → create key
YOUTUBE_API_KEY = os.getenv("YOUTUBE_API_KEY", "")

# Twitter/X  →  developer.twitter.com → create app → bearer token (free tier)
TWITTER_BEARER_TOKEN = os.getenv("TWITTER_BEARER_TOKEN", "")

# X/Twitter without the paid API: open-source `twscrape` driven by the cookies
# of a THROWAWAY X account (not your main one — scraping breaks X's terms and
# can get the account suspended). In a logged-in browser: DevTools →
# Application → Cookies → x.com, copy auth_token and ct0, then set
#   X_COOKIES="auth_token=...; ct0=..."
X_COOKIES      = os.getenv("X_COOKIES", "")
X_ACCOUNT_NAME = os.getenv("X_ACCOUNT_NAME", "veloci_x")   # just a label for the pool
X_ACCOUNTS_DB  = os.getenv("X_ACCOUNTS_DB", str(Path(__file__).parent / "x_accounts.db"))

# NewsAPI  →  newsapi.org → free tier (100 req/day)
NEWS_API_KEY = os.getenv("NEWS_API_KEY", "")

# Instagram/Apify → console.apify.com → Account → Integrations → API token
# Free tier = ~$5/mo credits = ~5000 reels/mo
APIFY_TOKEN = os.getenv("APIFY_TOKEN", "")

# Organic Instagram Scraper required fields
IG_USERNAME = os.getenv("IG_USERNAME", "")
IG_PASSWORD = os.getenv("IG_PASSWORD", "")

# Database
DATABASE_PATH = os.getenv("DATABASE_PATH", str(Path(__file__).parent / "veloci.db"))

# ─── LOG SANITIZATION ─────────────────────────────────────────────────────────
# Strip API keys from ALL log output — production security requirement.
import re as _re
from loguru import logger as _logger

_SENSITIVE_VALUES = [
    v for v in [YOUTUBE_API_KEY, TWITTER_BEARER_TOKEN, NEWS_API_KEY,
                REDDIT_CLIENT_SECRET, REDDIT_CLIENT_ID, APIFY_TOKEN, X_COOKIES,
                IG_USERNAME, IG_PASSWORD]
    if v and len(v) > 4
]

def _sanitize_log(message: str) -> str:
    """Replace API keys with [REDACTED] in log messages."""
    for secret in _SENSITIVE_VALUES:
        message = message.replace(secret, "[REDACTED]")
    return message

class _SanitizeFilter:
    def __call__(self, record):
        record["message"] = _sanitize_log(record["message"])
        return True

# Apply sanitizer globally — no key ever leaks to stdout/file
_logger.configure(patcher=lambda record: record.update(
    message=_sanitize_log(record["message"])
))
# ─── NICHE CONFIG ─────────────────────────────────────────────────────────────
# 3 niches × 4 channels each = 12 channels
# Channel roles: broad, deep-dive, reaction, data
NICHES: dict = {
    "tech_ai": {
        "display_name": "Tech & AI",
        "channel_count": 4,
        "channel_angles": ["broad", "deep_dive", "reaction", "data"],
        "subreddits": [
            "technology", "artificial", "MachineLearning", "singularity",
            "futurology", "OpenAI", "ChatGPT", "LocalLLaMA", "programming",
            "startups", "hardware", "gadgets", "cybersecurity",
        ],
        "subreddits_rising": [  # Prioritise RISING (not hot) for early signal
            "technology", "artificial", "singularity", "futurology", "startups",
        ],
        "youtube_categories": ["28"],            # Science & Technology
        "youtube_region_codes": ["US", "IN", "GB"],
        "youtube_search_terms": [
            "AI news", "ChatGPT update", "tech startup", "machine learning",
        ],
        "twitter_queries": [
            "AI", "ChatGPT", "OpenAI", "tech startup", "LLM", "Anthropic",
        ],
        "seed_keywords": [
            "AI", "tech", "GPT", "automation", "robot", "startup", "ML",
            "LLM", "neural", "algorithm", "data", "cloud", "chip", "quantum",
        ],
        "rss_feeds": [
            "https://feeds.feedburner.com/TechCrunch",
            "https://www.wired.com/feed/rss",
            "https://feeds.arstechnica.com/arstechnica/index",
            "https://www.theverge.com/rss/index.xml",
            "https://venturebeat.com/feed/",
            "https://technode.com/feed/",
        ],
        "posting_windows_utc": ["07:00", "12:00", "18:00", "21:00"],
    },

    "finance": {
        "display_name": "Finance & Markets",
        "channel_count": 4,
        "channel_angles": ["broad", "deep_dive", "reaction", "data"],
        "subreddits": [
            "investing", "wallstreetbets", "stocks", "CryptoCurrency",
            "personalfinance", "economy", "financialindependence",
            "options", "SecurityAnalysis", "dividends", "Economics",
        ],
        "subreddits_rising": [
            "wallstreetbets", "CryptoCurrency", "stocks", "investing",
        ],
        "youtube_categories": ["25"],
        "youtube_region_codes": ["US", "GB", "IN"],
        "youtube_search_terms": [
            "stock market today", "crypto news", "investing", "market crash",
        ],
        "twitter_queries": [
            "stock market", "crypto", "inflation", "Fed rate", "earnings",
            "bull run", "recession", "IPO",
        ],
        "seed_keywords": [
            "stock", "market", "crypto", "economy", "invest", "bull", "bear",
            "interest rate", "Fed", "inflation", "earnings", "IPO", "ETF",
        ],
        "rss_feeds": [
            "https://www.cnbc.com/id/100003114/device/rss/rss.html",
            "https://rss.nytimes.com/services/xml/rss/nyt/Business.xml",
            "https://www.marketwatch.com/rss/topstories",
        ],
        "posting_windows_utc": ["06:00", "09:30", "16:00", "20:00"],
    },

    "entertainment": {
        "display_name": "Entertainment & Viral",
        "channel_count": 5,
        "channel_angles": ["broad", "deep_dive", "reaction", "data", "shorts"],
        "subreddits": [
            # Mainstream entertainment
            "movies", "television", "Music", "gaming", "sports",
            "popculturechat", "boxoffice", "NetflixBestOf", "esports",
            "HipHopHeads", "popheads", "MovieDetails",
            # Viral / Memes / Internet culture (KEY for reels/shorts)
            "memes", "dankmemes", "funny", "Unexpected", "nextfuckinglevel",
            "MadeMeSmile", "Satisfying", "oddlysatisfying", "facepalm",
            "therewasanattempt", "interestingasfuck", "BeAmazed",
            "PublicFreakout", "holdmybeer", "WatchPeopleDieInside",
            # Bollywood / India entertainment
            "BollyBlindsNGossip", "bollywood", "IndianGaming",
            "IndiaSpeaks", "india", "CricketShitpost",
            # K-pop & anime (massive shorts audience)
            "kpop", "anime", "manga",
            # Influencer / creator economy
            "youtube", "TikTokCringe", "Instagramreality",
        ],
        "subreddits_rising": [
            "memes", "funny", "nextfuckinglevel", "Unexpected",
            "MadeMeSmile", "interestingasfuck", "movies", "gaming",
            "BollyBlindsNGossip", "TikTokCringe",
        ],
        "youtube_categories": [
            "24",   # Entertainment
            "23",   # Comedy
            "20",   # Gaming
            "10",   # Music
            "17",   # Sports
            "1",    # Film & Animation
            "22",   # People & Blogs (where most viral content lives)
        ],
        "youtube_region_codes": ["US", "IN", "GB", "AU", "BR", "KR", "JP"],
        "youtube_search_terms": [
            "viral video", "funny moments", "movie review",
            "new music video", "gaming highlights", "sports highlights",
            "meme compilation", "satisfying video", "Bollywood trailer",
            "K-pop comeback", "anime moments", "prank video",
            "challenge accepted", "life hack", "street food",
        ],
        "twitter_queries": [
            "viral video", "new movie", "music release", "gaming",
            "sports score", "celebrity", "trailer", "Netflix", "review",
            "meme", "Bollywood", "K-pop", "anime", "trending sound",
            "challenge", "funny",
        ],
        "seed_keywords": [
            "movie", "TV", "music", "game", "sports", "celebrity", "trailer",
            "review", "sequel", "album", "championship", "viral",
            "meme", "funny", "prank", "challenge", "satisfying", "compilation",
            "reaction", "Bollywood", "K-pop", "anime", "influencer",
            "shorts", "reels", "hack", "unboxing", "transformation",
            "before after", "street food", "ASMR", "dance",
        ],
        "rss_feeds": [
            "https://deadline.com/feed/",
            "https://variety.com/feed/",
            "https://kotaku.com/rss",
            "https://www.ign.com/articles.rss",
            "https://comicbook.com/feed/",
            "https://www.bollywoodhungama.com/rss/news.xml",
        ],
        "posting_windows_utc": ["10:00", "14:00", "18:00", "21:00", "23:00"],
    },

    # India's delimitation of Lok Sabha / state assembly constituencies (the
    # post-census redrawing of seats, and the North-South representation debate).
    "delimitation_bill": {
        "display_name": "Delimitation Bill (India)",
        "channel_count": 4,
        "channel_angles": ["broad", "deep_dive", "reaction", "data"],
        "subreddits": [
            "india", "IndiaSpeaks", "IndianPublicPolicy", "unitedstatesofindia",
            "IndianPolitics", "Kerala", "tamilnadu", "karnataka", "Telangana",
        ],
        "subreddits_rising": ["india", "IndiaSpeaks", "unitedstatesofindia", "IndianPublicPolicy"],
        "youtube_categories": ["25"],            # News & Politics
        "youtube_region_codes": ["IN"],
        "youtube_search_terms": [
            "delimitation bill", "delimitation explained", "Lok Sabha seats south India",
        ],
        "twitter_queries": [
            "delimitation", "delimitation bill", "Lok Sabha seats", "constituency delimitation",
            "south India seats",
        ],
        # Used both as search seeds and as the niche filter: a trend is kept only
        # if its keywords / topic words / entities / hashtags overlap this set.
        "seed_keywords": [
            "delimitation", "delimitation bill", "constituencies", "constituency",
            "lok sabha", "census", "women's reservation", "parliament",
            "north-south", "southern states", "representation",
        ],
        # Opt-in topic filter for the "fastest-growing posts" lists. A post counts
        # as on-topic if it is in a kept trend cluster, contains one of
        # relevance_keywords (unambiguous words only), or is at least
        # RELEVANCE_MIN_SIMILARITY close in meaning to a relevance_phrase.
        # Phrases are written in the languages the posts use, because the
        # multilingual embedder scores a native-language phrase far closer to a
        # native-language post than an English one. Niches without these keys
        # are not filtered.
        "relevance_phrases": [
            "delimitation of Lok Sabha constituencies and seat redistribution",
            "southern states losing parliament seats after delimitation",
            "परिसीमन लोकसभा सीटें दक्षिण भारत",
            "డీలిమిటేషన్ లోక్ సభ స్థానాలు దక్షిణ రాష్ట్రాలు",
            "தொகுதி மறுவரையறை மக்களவை இடங்கள் தென் மாநிலங்கள்",
        ],
        "relevance_keywords": [
            "delimitation", "परिसीमन", "డీలిమిటేషన్", "தொகுதி மறுவரையறை",
            "seat redistribution", "lok sabha seats",
        ],
        "rss_feeds": [],  # GLOBAL_RSS_FEEDS already carries the major Indian outlets
        "posting_windows_utc": ["02:30", "07:30", "12:30", "15:30"],
    },
}

# Minimum cosine similarity between a post and a niche's relevance_phrases for
# the post to count as on-topic (uncalibrated; 0.5 separated on-topic from
# off-topic in a first multilingual sample).
RELEVANCE_MIN_SIMILARITY = 0.5

# "Established" topics: clusters too big to ignore that are not accelerating, so
# they fail the trend score. Reported separately, never mixed into trends.
ESTABLISHED_MIN_AUTHORS = 3
ESTABLISHED_MIN_SIGNALS = 3
ESTABLISHED_MIN_ENGAGEMENT = 0.6

# ─── PIPELINE SETTINGS ────────────────────────────────────────────────────────
SCRAPE_INTERVAL_MINUTES   = 30    # Full scrape cycle frequency
TREND_HISTORY_HOURS       = 48    # Window for velocity calculation
MIN_COMPOSITE_SCORE       = 0.35  # Threshold to be considered a valid trend
MAX_TRENDS_PER_NICHE      = 15    # Top N trends output per niche per cycle
NOVELTY_LOOKBACK_DAYS     = 7     # Don't resurface trends from last N days
CONTENT_VARIATION_SEED    = True  # Randomise script angle per channel

# Composite score weights (must sum to 1.0)
WEIGHTS = {
    "velocity":            0.35,  # Rate of growth in mentions
    "cross_platform":      0.25,  # Confirmed across multiple platforms
    "novelty":             0.20,  # Distance from recently published content
    "sentiment":           0.10,  # Positive sentiment = higher shareability
    "engagement_potential": 0.10, # Historical engagement for similar topics
}

# Per-platform trust weights for cross-platform scoring
PLATFORM_TRUST = {
    "google_trends_rising":  1.00,  # Best early signal, verified intent
    "reddit_rising":         0.92,  # Rising posts = 6-24h ahead of mainstream
    "twitter_velocity":      0.87,  # Real-time but noisy
    "news_rss":              0.83,  # Breaking news = early social signal
    "news_api":              0.78,
    "youtube_trending":      0.75,  # Slight lag but high-engagement validation
    "youtube_search":        0.64,  # Fresh videos on niche terms (not a chart)
    "instagram_reels":       0.73,  # Engagement validation — confirms virality
    "reddit_hot":            0.65,  # Already established, lower novelty
    "gdelt":                 0.68,  # Global events, useful for context
}

# Platforms that are one real-world source seen through several feeds. Cross-
# platform confirmation counts each FAMILY once, so Reddit "hot" + "rising", or
# RSS + NewsAPI + GDELT, can't pose as several independent confirmations.
PLATFORM_FAMILY = {
    "reddit_rising": "reddit", "reddit_hot": "reddit",
    "news_rss": "news", "news_api": "news", "gdelt": "news",
    "youtube_trending": "youtube", "youtube_search": "youtube",
}

# Tier classification by composite score
TREND_TIERS = {
    "early":    (0.70, 1.00),  # Catch it NOW — 12-48h before mainstream
    "emerging": (0.50, 0.70),  # Good window — act within 24h
    "trending": (0.35, 0.50),  # Still viable but saturating
    "saturated": (0.00, 0.35), # Discard
}

# ─── NLP SETTINGS ─────────────────────────────────────────────────────────────
# Default is English-only. For Hindi / regional-language niches set
# EMBEDDING_MODEL=paraphrase-multilingual-MiniLM-L12-v2 in .env (~470MB download).
EMBEDDING_MODEL      = os.getenv("EMBEDDING_MODEL", "all-MiniLM-L6-v2")  # Lightweight, 384-dim, fast
CLUSTERING_EPS       = 0.28   # DBSCAN cosine distance — lower = tighter clusters
CLUSTERING_MIN_SAMPLES = 2
MIN_CROSS_SOURCE_MENTIONS = 3  # Ignore topics with fewer cross-source hits
MAX_KEYWORDS_PER_TREND = 10

# ─── GLOBAL RSS (scraped every cycle regardless of niche) ─────────────────────
GLOBAL_RSS_FEEDS = [
    # International (working from India)
    "https://rss.nytimes.com/services/xml/rss/nyt/HomePage.xml",
    "https://feeds.skynews.com/feeds/rss/world.xml",
    "https://www.aljazeera.com/xml/rss/all.xml",
    "https://rss.cnn.com/rss/edition.rss",
    "https://feeds.washingtonpost.com/rss/world",
    # Indian news (accessible from India)
    "https://www.ndtv.com/rss/top-stories",
    "https://timesofindia.indiatimes.com/rssfeeds/296589292.cms",
    "https://www.thehindu.com/news/national/feeder/default.rss",
    "https://www.livemint.com/rss/news",
    "https://indianexpress.com/section/india/feed/",
    "https://economictimes.indiatimes.com/rssfeedstopstories.cms",
    "https://www.hindustantimes.com/feeds/rss/india-news/rssfeed.xml",
]

# ─── INSTAGRAM (Apify, live-only — no fallback data) ──────────────────────────
# Apify's free credits cover ~50 actor runs/month. 3 niches refreshed every 48h
# = ~45 runs/month, which fits. Lower this only if you have paid Apify credits.
INSTAGRAM_REFRESH_HOURS      = 48   # Min hours between Apify runs per niche
# Apify's Instagram scraper bills PER RESULT, not per run, so spend is tracked in
# dollars. Check the current price on the actor's page in the Apify console and
# adjust APIFY_PRICE_PER_RESULT_USD if it differs. Free plan credit is $5/month.
APIFY_MONTHLY_BUDGET_USD       = float(os.getenv("APIFY_MONTHLY_BUDGET_USD", "5.0"))
APIFY_PRICE_PER_RESULT_USD     = float(os.getenv("APIFY_PRICE_PER_RESULT_USD", "0.0023"))
# After a run that failed or returned nothing (billed or not), wait this long
# before trying again instead of burning credit every 30-minute cycle.
INSTAGRAM_FAILURE_COOLDOWN_HOURS = 6
# The actor returns a hashtag's TOP reels, which are typically 2-9 days old
# (checked live), so Instagram gets a 7-day window instead of the global 24h.
# Old reels aren't mistaken for "trending now": the report ranks by
# interactions+views per hour since posting, so a fast-growing recent reel
# outranks a bigger old one. Tighten once you've seen real ages in the
# "dropped: stale" log line.
INSTAGRAM_MAX_POST_AGE_HOURS = 168

# Caption/hashtag noise filters (all uncalibrated — tune on real Apify output).
INSTAGRAM_MAX_TRUSTED_HASHTAGS    = 8     # More tags than this = stuffing; its hashtags are ignored
INSTAGRAM_MIN_POST_QUALITY        = 0.25  # Posts scoring below this are dropped at scrape time
INSTAGRAM_MIN_CONFIRMING_ACCOUNTS = 3     # Distinct accounts needed before Instagram confirms a trend
INSTAGRAM_MIN_RELEVANCE           = 0.35  # Min similarity of a post to its cluster to count as confirming

# Per-platform override of the aggregator's global 24h signal age limit.
PLATFORM_MAX_AGE_HOURS = {
    "instagram_reels": INSTAGRAM_MAX_POST_AGE_HOURS,
    # The YouTube "most popular" chart is made of videos that are typically
    # 1-3 days old; the global 24h limit would discard nearly all of it.
    "youtube_trending": 72,
    "youtube_search": 48,
}

# ─── GOOGLE TRENDS ────────────────────────────────────────────────────────────
GOOGLE_TRENDS_GEO      = ""          # "" = worldwide
GOOGLE_TRENDS_TIMEFRAME = "now 1-d"  # Last 24h for maximum recency
GOOGLE_TRENDS_CATEGORIES = [0, 5, 7, 8, 16, 17]
# 0=All, 5=Autos, 7=Finance, 8=Food, 16=News, 17=Sports

# ─── YOUTUBE ──────────────────────────────────────────────────────────────────
YOUTUBE_MAX_RESULTS       = 50     # Per region per category
YOUTUBE_TRENDING_REGIONS  = ["US", "IN", "GB", "CA", "AU"]

# ─── TWITTER/X ────────────────────────────────────────────────────────────────
TWITTER_MAX_RESULTS     = 100      # Per query
TWITTER_LOOKBACK_HOURS  = 6        # Recent tweets only

# ─── DATABASE ────────────────────────────────────────────────────────────────
# DATABASE_PATH defined above (loads from .env with fallback to veloci.db)

# ─── LOGGING ─────────────────────────────────────────────────────────────────
LOG_LEVEL = "INFO"
LOG_FILE  = "veloci_scraper.log"
