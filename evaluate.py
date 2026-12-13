from __future__ import annotations

import json
from pathlib import Path
import pandas as pd
from pipeline import AgencyBudgetAgent, OUTPUT_COLUMNS, bundle_submission


def run_evaluation(
    requests_path: str = "marketing_requests.csv",
    sample_requests_path: str = "sample_marketing_requests.csv",
    output_path: str = "output.csv",
    eval_md_path: str = "evaluation/evaluation.md",
) -> dict:
    req_df = pd.read_csv(requests_path)
    out_df = pd.read_csv(output_path)

    sample_ids: set[str] = set()
    if Path(sample_requests_path).exists():
        sample_df = pd.read_csv(sample_requests_path)
        if "case_id" in sample_df.columns:
            sample_ids = set(sample_df["case_id"].astype(str))

    verdicts: list[dict] = []
    for _, req in req_df.iterrows():
        cid = str(req["case_id"])
        camp_id = str(req["campaign_id"])
        budget = float(req["budget_usd"])
        sec_metric = str(req["secondary_metric"])
        sec_op = str(req["secondary_operator"])
        sec_limit = float(req["secondary_limit_pct"])

        out_row = out_df[out_df["case_id"].astype(str) == cid]
        if out_row.empty:
            verdicts.append(
                {
                    "case_id": cid,
                    "campaign_id": camp_id,
                    "is_sample": cid in sample_ids,
                    "evidence": "FAIL",
                    "reasoning": "FAIL",
                    "decision": "FAIL",
                    "verdict": "FAIL",
                    "reason": "Missing case_id in output.csv",
                }
            )
            continue

        r = out_row.iloc[0]

        json_ok = True
        try:
            allocs = json.loads(r["allocations_json"])
            metrics = json.loads(r["decision_metrics_json"])
            creatives = json.loads(r["creative_recommendations_json"])
            comparisons = json.loads(r["comparisons_json"])
            ev_refs = json.loads(r["evidence_refs_json"])
            if not all(isinstance(x, list) for x in [allocs, metrics, creatives, comparisons, ev_refs]):
                json_ok = False
        except Exception:
            allocs, metrics, creatives, comparisons, ev_refs = [], [], [], [], []
            json_ok = False

        unalloc = float(r["unallocated_budget_usd"])
        alloc_sum = round(sum(float(a.get("allocation_usd", 0.0)) for a in allocs), 2)
        budget_ok = abs((alloc_sum + unalloc) - budget) < 0.02 and unalloc >= 0.0 and alloc_sum >= 0.0

        ev_ok = json_ok and len(ev_refs) >= 1 and any("marketing_requests.csv" in str(e.get("source_id", "")) for e in ev_refs)

        comp_ok = json_ok and len(comparisons) >= 1 and len(creatives) >= 1 and len(str(r["rationale"]).strip()) >= 20
        if comp_ok:
            rule_txt = str(comparisons[0].get("decision_rule", "") or comparisons[0].get("finding", ""))
            if f"{sec_limit}" not in rule_txt and sec_metric not in str(r["rationale"]):
                comp_ok = False

        sec_ok = True
        for m in metrics:
            sec = m.get("secondary", {})
            if sec.get("name") != sec_metric or sec.get("operator") != sec_op:
                sec_ok = False
        dec_ok = budget_ok and sec_ok

        overall = "PASS" if (ev_ok and comp_ok and dec_ok) else "FAIL"
        verdicts.append(
            {
                "case_id": cid,
                "campaign_id": camp_id,
                "is_sample": cid in sample_ids,
                "evidence": "PASS" if ev_ok else "FAIL",
                "reasoning": "PASS" if comp_ok else "FAIL",
                "decision": "PASS" if dec_ok else "FAIL",
                "verdict": overall,
                "reason": f"alloc=${alloc_sum:.2f}, unalloc=${unalloc:.2f}, budget=${budget:.2f}, refs={len(ev_refs)}",
            }
        )

    v_df = pd.DataFrame(verdicts)
    passed = int((v_df["verdict"] == "PASS").sum())
    total = int(len(v_df))

    Path(eval_md_path).parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "# Agent Evaluation Report",
        "",
        f"- **Scored Requests Evaluated:** {total}",
        f"- **Overall Passed:** {passed}/{total} ({(100.0 * passed / max(1, total)):.1f}%)",
        f"- **Schema Exact Match (`{','.join(OUTPUT_COLUMNS)}`):** `{list(out_df.columns) == OUTPUT_COLUMNS}`",
        "",
        "## Per-Case Verdicts",
        "",
        "| case_id | campaign_id | sample | evidence | reasoning | decision | verdict | notes |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for _, row in v_df.iterrows():
        lines.append(
            f"| {row['case_id']} | {row['campaign_id']} | {'yes' if row['is_sample'] else 'no'} | "
            f"{row['evidence']} | {row['reasoning']} | {row['decision']} | **{row['verdict']}** | {row['reason']} |"
        )
    Path(eval_md_path).write_text("\n".join(lines) + "\n", encoding="utf-8")

    return {
        "total_cases": total,
        "passed_cases": passed,
        "failed_cases": total - passed,
        "schema_exact": list(out_df.columns) == OUTPUT_COLUMNS,
        "total_budget_usd": round(float(req_df["budget_usd"].sum()), 2),
        "total_allocated_usd": round(float(out_df["allocations_json"].apply(lambda s: sum(float(x.get("allocation_usd", 0.0)) for x in json.loads(s))).sum()), 2),
        "total_unallocated_usd": round(float(out_df["unallocated_budget_usd"].sum()), 2),
    }


def write_usage_report(agent: AgencyBudgetAgent, total_requests: int, usage_md_path: str = "evaluation/usage_report.md") -> None:
    Path(usage_md_path).parent.mkdir(parents=True, exist_ok=True)
    u = agent.usage
    est_cost = u.estimated_cost_usd()
    avg_tokens = round(u.total_tokens / max(1, total_requests), 2)
    avg_cost = round(est_cost / max(1, total_requests), 6)

    content = (
        "# Token Usage and Cost Analysis\n\n"
        "## Run Summary (Full Dataset Run)\n"
        f"- **Requests Processed:** {total_requests}\n"
        f"- **Model Calls:** {u.calls}\n"
        f"- **Input Tokens:** {u.input_tokens}\n"
        f"- **Output Tokens:** {u.output_tokens}\n"
        f"- **Total Tokens:** {u.total_tokens}\n"
        f"- **Average Tokens per Request:** {avg_tokens}\n"
        f"- **Estimated Total Cost (USD):** ${est_cost:.6f}\n"
        f"- **Estimated Cost per Request (USD):** ${avg_cost:.6f}\n\n"
        "## Per-Model Breakdown\n\n"
        "| Provider | Model Name | Model Calls | Input Tokens | Output Tokens | Total Tokens | Avg Tokens / Request | Estimated Cost (USD) |\n"
        "| --- | --- | --- | --- | --- | --- | --- | --- |\n"
        f"| {u.provider} | {u.model_name} | {u.calls} | {u.input_tokens} | {u.output_tokens} | {u.total_tokens} | {avg_tokens} | ${est_cost:.6f} |\n\n"
        "## Overall Totals\n"
        f"- **Total Model Calls:** {u.calls}\n"
        f"- **Total Input Tokens:** {u.input_tokens}\n"
        f"- **Total Output Tokens:** {u.output_tokens}\n"
        f"- **Total Tokens:** {u.total_tokens}\n"
        f"- **Overall Estimated Cost (USD):** ${est_cost:.6f}\n"
    )
    Path(usage_md_path).write_text(content, encoding="utf-8")


if __name__ == "__main__":
    agent = AgencyBudgetAgent(root_dir=".")
    out_df = agent.run("marketing_requests.csv", "output.csv")
    summary = run_evaluation(
        requests_path="marketing_requests.csv",
        sample_requests_path="sample_marketing_requests.csv",
        output_path="output.csv",
        eval_md_path="evaluation/evaluation.md",
    )
    write_usage_report(agent, total_requests=len(out_df), usage_md_path="evaluation/usage_report.md")
    bundle_submission("code.zip")
    print("Evaluation & packaging complete:", summary)
