# Budget Review Agent & Evaluator — Architecture

## 1. Overview
This service helps a marketing agency allocate fixed budgets across **30 client campaigns** during budget review day. Each campaign contains multiple ads, each ad has creative versions (copy, image, or video), and performance is tracked across markets.

Each client defines:
- `budget_usd`: Fixed budget available for the review period.
- `primary_goal`: Metric to improve (`lower_cpo`, `higher_qualified_downloads`, `higher_roas`).
- `protected_metric` & `protected_limit`: Secondary metric and threshold (`<=` or `>=`, e.g., `return_rate <= 0.08`).

## 2. Domain Model
- **ClientBrief**: `campaign_id`, `client_name`, `vertical` (`retail`, `software`, `services`, etc.), `budget_usd`, `primary_goal`, `protected_metric`, `operator` (`"lte"` | `"gte"`), `protected_limit`, `min_sample_for_scale`.
- **CreativeVersion**: `version_id`, `ad_id`, `channel_type` (`copy` | `image` | `video`), `summary`, `hook_angle`, `policy_or_claim_risk` (e.g., `"discount_mismatch"`, `"unverified_sla"`, `"none"`).
- **PerformanceRecord**: `campaign_id`, `ad_id`, `version_id`, `market`, `status` (`"final"` | `"pending"`), `impressions`, `clicks`, `orders_or_downloads`, `qualified_conversions`, `spend_usd`, `revenue_usd`, `return_rate`, `cpa_usd`.

## 3. Agent Tools
1. `get_client_brief(campaign_id: str) -> dict`
   Returns the client's budget, optimization objective, protected metric ceiling/floor, and sample thresholds.
2. `query_performance(campaign_id: str, market: str | None = None, include_pending: bool = True) -> dict`
   Returns performance rows for the campaign (optionally filtered by market), explicitly flagging `pending` vs `final` rows and sample sufficiency.
3. `inspect_creative(campaign_id: str, ad_id: str, version_id: str | None = None) -> dict`
   Returns creative versions (`copy`, `image`, `video`) for an ad, highlighting hook angles and any creative mismatch/risk flags (e.g., ad copy promising free returns when product has final-sale items).
4. `compare_or_propose_test(campaign_id: str, candidate_keys: list[str]) -> dict`
   Compares candidate `(ad_id, version_id, market)` tuples using finalized metrics against protected limits. Where data is missing, pending, or tied, returns a structured **TestProposal** instead of fabricating superiority.

## 4. Allocation Rules & Unallocated Spend
1. **Filter & Classify Candidates**:
   - *Scale-Eligible*: Finalized data, meets sample threshold, and satisfies `protected_metric` limit.
   - *Guardrail-Breaching*: Exceeds `protected_limit` (e.g., return rate > 8%). Do not scale; recommend creative edit or pause.
   - *Pending / Low-Sample*: Results still coming in or sample too small. Do not treat as proven winner; either assign a small bounded test allocation or leave **unallocated**.
2. **Budget Split**:
   - Allocate highest-efficiency scale-eligible candidates first, respecting per-ad/market pacing caps.
   - Optionally assign a small test budget (e.g., up to 10–15% of total budget) to a concrete A/B creative or pending-market test when justified.
   - Leave remaining funds as `unallocated_usd` whenever evidence does not support additional safe spend.
3. **What Would Change the Plan**:
   - Every plan outputs explicit `change_triggers` tied to pending market completion, sample size milestones, protected-metric recovery, or creative edits.

## 5. Evaluator Suite
The evaluator runs end-to-end checks on every campaign plan and tool trace:
1. **Evidence Retrieval Check**: Did the agent call `get_client_brief`, `query_performance`, and `inspect_creative` for the target campaign?
2. **Comparison & Claim Grounding Check**: Does every funded recommendation reference observed metrics/variants rather than inventing numbers or calling pending data "proven"?
3. **Limit & Constraint Compliance Check**:
   - Total `allocated_usd + unallocated_usd == budget_usd` (within floating tolerance).
   - No scale budget given to known limit violators without an explicit edit/pause rationale.
   - Every plan includes `unallocated_usd` accounting and `what_would_change` conditions.