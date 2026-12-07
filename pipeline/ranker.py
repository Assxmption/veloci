"""
pipeline/ranker.py

Trend ranking engine.

Takes TrendCluster objects from NLPProcessor and computes:
  1. Velocity score — rate of mention growth over the last window
  2. Cross-platform score — weighted confirmation across platforms
  3. Novelty score — already computed by NLPProcessor
  4. Sentiment score — already computed by NLPProcessor
  5. Engagement potential — historical engagement proxy
  6. Composite score — weighted sum of above → final rank

Then classifies each cluster into a tier:
  early     → act NOW, 12-48h before mainstream
  emerging  → good window, act within 24h
  trending  → still viable, saturating
  saturated → discard

The velocity calculation is the most important. It uses each signal's REAL
publish time (never the time we scraped it): mentions in the last few hours
against the rate over the rest of the day. A trend that's accelerating is more
valuable than one that's just popular. Signals with no publish time (e.g. a
search-interest reading) never count towards velocity.
"""

from __future__ import annotations

import math
from datetime import datetime, timedelta
from datetime import timezone
from typing import List, Optional, Dict
from loguru import logger

from config import (
    WEIGHTS, PLATFORM_TRUST, PLATFORM_FAMILY, TREND_TIERS,
    MIN_COMPOSITE_SCORE, MAX_TRENDS_PER_NICHE,
    INSTAGRAM_MIN_CONFIRMING_ACCOUNTS, INSTAGRAM_MIN_POST_QUALITY,
    INSTAGRAM_MIN_RELEVANCE,
    ESTABLISHED_MIN_AUTHORS, ESTABLISHED_MIN_SIGNALS, ESTABLISHED_MIN_ENGAGEMENT,
)
from pipeline.nlp_processor import TrendCluster
from scrapers.post_quality import confirming_accounts


class TrendRanker:
    """
    Scores and ranks TrendCluster objects.
    Stateless — can be called repeatedly without side effects.
    """

    def rank(
        self,
        clusters: List[TrendCluster],
        historical_clusters: Optional[List[TrendCluster]] = None,
        top_n: int = MAX_TRENDS_PER_NICHE,
    ) -> List[TrendCluster]:
        """
        Score all clusters, filter by min threshold, return top N.

        Args:
            clusters: Current cycle's TrendClusters
            historical_clusters: Previous cycles' clusters for velocity calculation
            top_n: Maximum trends to return

        Returns:
            Ranked list of TrendClusters with scores filled in, best first.
        """
        if not clusters:
            return []

        logger.info(f"[Ranker] Scoring {len(clusters)} clusters...")

        for cluster in clusters:
            self._score_cluster(cluster, historical_clusters or [])

        # Filter by minimum composite score
        valid = [c for c in clusters if c.composite_score >= MIN_COMPOSITE_SCORE]

        # Sort by composite score descending
        valid.sort(key=lambda c: c.composite_score, reverse=True)

        # Classify into tiers
        for cluster in valid:
            cluster.tier = self._classify_tier(cluster.composite_score)

        logger.info(
            f"[Ranker] {len(valid)} valid trends after filtering. "
            f"Top score: {valid[0].composite_score:.3f}" if valid else ""
        )
        return valid[:top_n]

    def select_established(
        self,
        clusters: List[TrendCluster],
        trends: List[TrendCluster],
        top_n: int = MAX_TRENDS_PER_NICHE,
    ) -> List[TrendCluster]:
        """
        Topics that are big but not accelerating: scored clusters that did NOT
        become trends, yet have several independent authors, several posts and
        high engagement. Reported separately ("established"), never given a
        trend tier, never fed to script generation.

        Call after rank(), which scores every cluster in place.
        """
        taken = {id(c) for c in trends}
        found = []
        for c in clusters:
            if id(c) in taken or c.composite_score >= MIN_COMPOSITE_SCORE:
                continue
            authors = {
                str(s.raw_data.get("owner") or s.raw_data.get("channel")
                    or s.raw_data.get("author") or s.source_id)
                for s in c.sources
            }
            if (len(c.sources) >= ESTABLISHED_MIN_SIGNALS
                    and len(authors) >= ESTABLISHED_MIN_AUTHORS
                    and c.engagement_potential >= ESTABLISHED_MIN_ENGAGEMENT):
                c.tier = "established"
                found.append(c)
        found.sort(key=lambda c: c.engagement_potential, reverse=True)
        return found[:top_n]

    def _score_cluster(
        self,
        cluster: TrendCluster,
        historical: List[TrendCluster],
    ) -> None:
        """Compute all sub-scores and composite score for a cluster."""

        # 1. Velocity score
        cluster.velocity_score = self._compute_velocity(cluster, historical)

        # 2. Cross-platform score
        cluster.cross_platform_score = self._compute_cross_platform(cluster)

        # 3. Novelty = similarity-to-covered-content (NLPProcessor) x freshness
        cluster.novelty_score = round(
            max(0.0, min(1.0, cluster.novelty_score)) * self._compute_freshness(cluster), 4
        )

        # 4. Sentiment — already set by NLPProcessor
        cluster.sentiment_score = max(0.0, min(1.0, cluster.sentiment_score))

        # 5. Engagement potential
        cluster.engagement_potential = self._compute_engagement_potential(cluster)

        # 6. Composite weighted sum
        cluster.composite_score = (
            WEIGHTS["velocity"]            * cluster.velocity_score +
            WEIGHTS["cross_platform"]      * cluster.cross_platform_score +
            WEIGHTS["novelty"]             * cluster.novelty_score +
            WEIGHTS["sentiment"]           * cluster.sentiment_score +
            WEIGHTS["engagement_potential"]* cluster.engagement_potential
        )
        cluster.composite_score = round(min(cluster.composite_score, 1.0), 4)

    # Velocity windows (hours). "Recent" is compared with the rate over the
    # rest of the 24h the aggregator keeps.
    VELOCITY_RECENT_H = 3.0
    VELOCITY_WINDOW_H = 24.0

    @staticmethod
    def _signal_ages_hours(cluster: TrendCluster, now: datetime) -> List[float]:
        """Ages (hours) of the cluster's signals that have a real publish time."""
        ages: List[float] = []
        for s in cluster.sources:
            t = s.published_at
            if t is None:
                continue
            if t.tzinfo is None:
                t = t.replace(tzinfo=timezone.utc)
            ages.append(max((now - t).total_seconds() / 3600.0, 0.0))
        return ages

    def _compute_velocity(
        self,
        cluster: TrendCluster,
        historical: List[TrendCluster],
        now: Optional[datetime] = None,
    ) -> float:
        """
        Velocity = how much faster the topic is being talked about now than
        earlier in the day, weighted by how much evidence there is.

          recent_rate  = signals published in the last 3h / 3
          earlier_rate = signals published 3-24h ago / 21
          acceleration = log(1 + recent_rate / earlier_rate) / log(11)   (0-1)
          evidence     = log(1 + recent) / log(6)                        (0-1)
          velocity     = acceleration x evidence

        A steady topic (same rate all day) scores low however big it is; a topic
        with several brand-new signals and little before them scores high; a
        topic that has gone quiet scores ~0.1.
        """
        now = now or datetime.now(timezone.utc)
        ages = self._signal_ages_hours(cluster, now)
        if not ages:
            return 0.0  # no timing information, so no evidence of acceleration

        recent = sum(1 for a in ages if a <= self.VELOCITY_RECENT_H)
        earlier = sum(1 for a in ages if self.VELOCITY_RECENT_H < a <= self.VELOCITY_WINDOW_H)
        earlier_window = self.VELOCITY_WINDOW_H - self.VELOCITY_RECENT_H

        if recent == 0:
            velocity = 0.1
        else:
            recent_rate = recent / self.VELOCITY_RECENT_H
            earlier_rate = max(earlier / earlier_window, 1.0 / earlier_window)
            acceleration = min(math.log1p(recent_rate / earlier_rate) / math.log(11), 1.0)
            evidence = min(math.log1p(recent) / math.log(6), 1.0)
            velocity = acceleration * evidence

        # Growth since the previous cycle for the same topic
        if historical:
            prev_cluster = self._find_matching_cluster(cluster, historical)
            if prev_cluster:
                growth = len(cluster.sources) - len(prev_cluster.sources)
                velocity = min(velocity + max(min(growth / 10, 0.3), 0.0), 1.0)

        return round(velocity, 4)

    def _compute_freshness(
        self, cluster: TrendCluster, now: Optional[datetime] = None
    ) -> float:
        """
        How early in its life the topic is: 1.0 when the median signal is under
        3h old, falling linearly to 0.1 at 24h. Unknown timing = 0.5.
        """
        now = now or datetime.now(timezone.utc)
        ages = sorted(self._signal_ages_hours(cluster, now))
        if not ages:
            return 0.5
        median = ages[len(ages) // 2]
        if median <= self.VELOCITY_RECENT_H:
            return 1.0
        span = self.VELOCITY_WINDOW_H - self.VELOCITY_RECENT_H
        return round(max(0.1, 1.0 - 0.9 * (median - self.VELOCITY_RECENT_H) / span), 4)

    def _compute_cross_platform(self, cluster: TrendCluster) -> float:
        """
        Cross-platform score = weighted count of distinct platform FAMILIES
        confirming the topic.

        More independent sources = higher confidence it's a real trend (not just
        Reddit noise). Reddit hot+rising, or RSS+NewsAPI+GDELT, are one family
        each (config.PLATFORM_FAMILY) and count once, at their best trust weight.
        """
        family_trust: Dict[str, float] = {}
        for p, trust in PLATFORM_TRUST.items():
            fam = PLATFORM_FAMILY.get(p, p)
            family_trust[fam] = max(family_trust.get(fam, 0.0), trust)
        max_possible = sum(sorted(family_trust.values(), reverse=True)[:4])

        # Instagram only confirms a topic when several DISTINCT accounts have
        # trustworthy, on-topic posts in the cluster. One account — or a few
        # stuffed or off-topic posts — earns no cross-platform credit.
        instagram_confirmed = confirming_accounts(
            [s for s in cluster.sources if s.platform == "instagram_reels"],
            min_quality=INSTAGRAM_MIN_POST_QUALITY,
            min_relevance=INSTAGRAM_MIN_RELEVANCE,
        ) >= INSTAGRAM_MIN_CONFIRMING_ACCOUNTS

        best: Dict[str, float] = {}
        for signal in cluster.sources:
            platform = signal.platform
            if platform == "instagram_reels" and not instagram_confirmed:
                continue
            fam = PLATFORM_FAMILY.get(platform, platform)
            trust = PLATFORM_TRUST.get(platform, 0.65)
            best[fam] = max(best.get(fam, 0.0), trust)

        score = sum(best.values()) / max_possible
        return round(min(score, 1.0), 4)

    def _compute_engagement_potential(self, cluster: TrendCluster) -> float:
        """
        Engagement potential = log-scaled aggregate engagement across all signals.

        We can't know the exact future engagement, but high existing engagement
        on sources (upvotes, views, shares) is a proxy for topic interest.

        Additionally: positive sentiment boosts this score (shareable content).
        """
        if not cluster.sources:
            return 0.0

        total_engagement = sum(s.engagement_score for s in cluster.sources)
        # Log scale: 50 signals with 1 each = similar to 1 signal with 1000
        base = math.log1p(total_engagement) / math.log1p(1000)
        base = min(base, 1.0)

        # Sentiment multiplier: positive content is more shareable
        # 0.5 = neutral (no boost), 1.0 = max positive (30% boost)
        sentiment_boost = 1.0 + (cluster.sentiment_score - 0.5) * 0.3
        return round(min(base * sentiment_boost, 1.0), 4)

    def _classify_tier(self, score: float) -> str:
        """Map composite score to trend tier."""
        for tier, (low, high) in TREND_TIERS.items():
            if low <= score < high:
                return tier
        return "saturated"

    def _find_matching_cluster(
        self,
        cluster: TrendCluster,
        historical: List[TrendCluster],
    ) -> Optional[TrendCluster]:
        """
        Find the best-matching cluster from a previous cycle.
        Uses keyword overlap as a simple matching heuristic.
        """
        if not historical or not cluster.keywords:
            return None

        cluster_kws = set(cluster.keywords[:5])
        best_overlap = 0.0
        best_match = None

        for hc in historical:
            hc_kws = set(hc.keywords[:5])
            if not hc_kws:
                continue
            overlap = len(cluster_kws & hc_kws) / len(cluster_kws | hc_kws)
            if overlap > best_overlap and overlap >= 0.3:
                best_overlap = overlap
                best_match = hc

        return best_match
