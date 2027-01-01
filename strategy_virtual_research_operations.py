"""Step 206: read-only operational oversight of the existing research lifecycle.

Reuse Step 202's watchdog classifications and Step 205's validated review
register. No new storage, capture, recovery, review writes, orders or promotion.
Dashboard uses persisted checkpoints only; GitHub telemetry is workflow-only.
"""
from __future__ import annotations

import argparse
from collections import Counter
import json
import os

import strategy_virtual_research_lifecycle_multi_asset as l
import strategy_virtual_research_watchdog_multi_asset as w

z = l.u
VERSION = "STEP206_RESEARCH_OPERATIONS_V1"


def finding(level, code, scope, detail):
    return dict(level=level, code=code, scope=scope, detail=detail)


def status(issues):
    counts = {k: sum(x["level"] == k for x in issues)
              for k in ("ACTION", "REVIEW", "INFO")}
    return ("ACTION_REQUIRED" if counts["ACTION"] else
            "REVIEW" if counts["REVIEW"] else "HEALTHY"), counts


def lifecycle_overview(r):
    """Only summaries of verified Step205 results; no decisions or record bodies."""
    if (r["version"] != l.VERSION or r["execution"] != "DISABLED"
            or r["planned_lanes"] != z.TOTAL_EXPERIMENTAL
            or r["max_records"] != l.MAX_RECORDS
            or set(r["ledger_states"]) != {"legacy", "expansion"}):
        raise ValueError("Lifecycle identity differs")
    issues = []
    for name, state in r["ledger_states"].items():
        if state != "VERIFIED":
            issues.append(finding("ACTION", "REVIEW_REGISTER_" + state, name,
                                  "Inspect Step 205 register access and migration. Review creation remains withheld."))
    links = Counter(x["link"] for x in r["history"])
    if links["MISMATCH"]:
        issues.append(finding("ACTION", "REVIEW_PROVENANCE_MISMATCH", "lifecycle",
                              f"{links['MISMATCH']} retained record(s) disagree with independently verified checkpoint evidence. Inspect Step 205; never rewrite history."))
    if links["SNAPSHOT_BEHIND"]:
        issues.append(finding("REVIEW", "REVIEW_SNAPSHOT_BEHIND", "lifecycle",
                              "A review is newer than the separately read capture snapshot. Refresh before drawing conclusions or recording reviews."))
    if links["COHORT_UNAVAILABLE"]:
        issues.append(finding("REVIEW", "REVIEW_LINK_UNAVAILABLE", "lifecycle",
                              "Some retained records cannot be linked on this read; unknown is not a provenance pass."))
    if r["actionable_reviews"] is None and not issues:
        issues.append(finding("REVIEW", "REVIEW_QUEUE_UNVERIFIED", "lifecycle",
                              "Not all review prerequisites could be verified; refresh Step 205."))
    elif r["actionable_reviews"]:
        issues.append(finding("INFO", "HUMAN_RESEARCH_REVIEW_AVAILABLE", "lifecycle",
                              f"{r['actionable_reviews']} current checkpoint(s) may be reviewed manually in Step 205. No automatic decision or paper qualification."))
    # Older-than-retained legacy links are historical, not mismatches.
    return dict(register_state=r["review_ledger"], register_states=r["ledger_states"],
                verified_registers=sum(v == "VERIFIED" for v in r["ledger_states"].values()),
                known_lanes=r["known_lanes"], planned_lanes=r["planned_lanes"],
                evidence_review_ready=r["evidence_review_ready"],
                actionable_reviews=r["actionable_reviews"], documented_lanes=r["documented_lanes"],
                saved_records=r["saved_records"], max_records=r["max_records"],
                retained_links=dict(links), lifecycle_states=r["counts"],
                source_status=r["source_status"], issues=issues)


def reports(saved, ref, *, now=None):
    now = z.i.utc(now or z.now_utc())
    # Both reports independently verify the SAME bounded snapshot, no new reads.
    lifecycle = lifecycle_overview(l.report(saved, ref, now=now))
    research = z.report(saved["snapshot"], ref, now=now)
    return research, lifecycle


def checkpoint_overview(research, lifecycle):
    """Dashboard findings use only persisted evidence, never simulated run metadata."""
    issues = list(lifecycle["issues"])
    scopes = []
    for name, s in research["sources"].items():
        if s["state"] != "VERIFIED":
            issues.append(finding("ACTION", "SOURCE_UNAVAILABLE", name,
                                  "Refresh verified sources; unavailable evidence is not zero."))
    if research["source_link"] != "VERIFIED":
        issues.append(finding("ACTION", "FAMILY_SOURCE_LINK_UNVERIFIED", "family",
                              "Inspect the Step 190/191 provenance link."))
    cohorts = {}
    for name, c in research["cohorts"].items():
        cohorts[name] = None if c is None else {k: c[k] for k in
                        ("registered", "experimental", "controls", "observed_scopes",
                         "evidence_ready", "screen_met", "risk_flagged")}
        if c is None:
            continue
        if not c["registered"]:
            issues.append(finding("ACTION", "COHORT_NOT_REGISTERED", name,
                                  "Verify the existing cohort registration; no initialization here."))
        if c["risk_flagged"]:
            issues.append(finding("REVIEW", "MODEL_RISK_FLAGS", name,
                                  f"{c['risk_flagged']} model risk flag(s); inspect Step 201."))
        for q in c["health"]:
            scopes.append(q)
            scope = name + " · " + q["asset"] + " " + q["frame"]
            if q["health"] == "DELAYED":
                issues.append(finding("ACTION", "CAPTURE_DELAYED", scope,
                                      f"{q['due']} due beyond the grace period; inspect Step 203 and the existing capture workflow."))
            elif q["health"] == "QUALITY_HOLD":
                issues.append(finding("ACTION", "QUALITY_HOLD", scope,
                                      "Persisted input-quality hold. Separate reviewed handling required; never reset or skip bars."))
            elif q["health"] == "WAITING_FOR_CAPTURE":
                issues.append(finding("INFO", "CAPTURE_PENDING", scope,
                                      f"{q['due']} due inside the grace window."))
            elif q["due"] is None:
                issues.append(finding("REVIEW", "CALENDAR_UNVERIFIED", scope,
                                      "Due count unknown; do not infer missing observations."))
    state, counts = status(issues)
    return dict(version=VERSION, status=state, issue_counts=counts, issues=issues,
                as_of=research["as_of"], sources={k:v["state"] for k,v in research["sources"].items()},
                verified_sources=sum(v["state"]=="VERIFIED" for v in research["sources"].values()),
                totals=research["totals"], cohorts=cohorts, scopes=scopes,
                verified_scopes=len(scopes), unknown_due_scopes=sum(q["due"] is None for q in scopes),
                unavailable_scopes=z.TOTAL_SCOPES-len(scopes),
                delayed_scopes=sum(q["health"]=="DELAYED" for q in scopes),
                held_scopes=sum(q["health"]=="QUALITY_HOLD" for q in scopes),
                lifecycle=lifecycle, execution="DISABLED")


def dashboard_report(saved, ref, *, now=None):
    research, lifecycle = reports(saved, ref, now=now)
    return {**checkpoint_overview(research, lifecycle), "read_finished":saved["finished"]}


def run(reader, store, identity, github, flags, *, mode, clock=z.now_utc):
    if mode not in ("dry_run", "monitor"):
        raise ValueError("Unknown monitor mode")
    telemetry = {}
    for name in w.WORKFLOWS:
        try:
            telemetry[name] = github.read(name)
        except Exception:
            telemetry[name] = w.w._unknown()
    # Five existing source reads + one combined register read, two identities.
    saved = l.collect(reader, store, identity, clock=clock)
    research, lifecycle = reports(saved, saved["ref"], now=clock())
    base = w.assess(research, telemetry, flags, mode=mode)
    issues = base["issues"] + lifecycle["issues"]
    state, counts = status(issues)
    return {**base, "schedule_source":getattr(github,"source","NATIVE"), "version":VERSION, "status":state, "issue_counts":counts, "issues":issues,
            "lifecycle":lifecycle, "lifecycle_read_finished":saved["finished"]}


def summary(r):
    def cell(x):
        return "—" if x is None else str(x)
    t = r["lifecycle"]
    lines = [
        "### Lifecycle and human review integrity", "",
        f"Review registers verified: **{t['verified_registers']}/2** · Known experimental lanes: **{t['known_lanes']}/{t['planned_lanes']}**",
        f"Review-ready evidence: **{cell(t['evidence_review_ready'])}/162** · Reviews to document: **{cell(t['actionable_reviews'])}/162** · Saved records: **{cell(t['saved_records'])}/{t['max_records']}**",
        "", "| Review register | State |", "| --- | --- |",
        *[f"| {k.title()} | {v} |" for k,v in t["register_states"].items()],
        "", "| Retained record linkage | Count |", "| --- | --- |",
    ]
    if t["retained_links"]:
        lines += [f"| {k} | {v} |" for k,v in sorted(t["retained_links"].items())]
    else:
        lines += ["| No records returned by verified registers | 0 |" if t["saved_records"] == 0
                  else "| Unknown / withheld | — |"]
    lines += ["", "Five existing research source reads plus one combined lifecycle register read; no new storage. "
              "Separate reads are not an atomic database snapshot. Older legacy records outside the retained receipt window are historical, not newly verified. "
              "Use Step 205 for explicit human review; this workflow cannot write review records or qualify strategies.", ""]
    base = w.summary(r).replace("Step 202 · Unified automated research watchdog",
                                "Step 206 · Unified research operations watchdog", 1)
    return base.replace("### Latest scheduled GitHub run (main only)", "\n".join(lines) +
                        "\n### Latest scheduled GitHub run (main only)", 1)


exit_code = w.exit_code


def main():
    parser = argparse.ArgumentParser(description="Read-only unified research operations watchdog")
    parser.add_argument("--mode", choices=("dry_run", "monitor"), required=True)
    args = parser.parse_args()
    if args.mode == "monitor" and os.environ.get(w.ENABLE_FLAG) != "1":
        print("Watchdog monitoring is not enabled."); return 1
    if any(os.environ.get(k) != "OFF" for k in ("ALPACA_PAPER_MANUAL_EXECUTION", "ALPACA_PAPER_SUPERVISED_EXECUTION")):
        print("Legacy execution flags must be OFF."); return 1
    path = os.environ.get("GITHUB_STEP_SUMMARY")
    try:
        url = os.environ.get("SUPABASE_URL", "")
        key = os.environ.get("STRATEGY_SHADOW_SUPABASE_KEY") or os.environ.get("SUPABASE_KEY", "")
        reader = z.ResearchReader(url, key)
        store = l.ReviewStore(url, key)
        identity = w.PaperIdentity(os.environ.get("ALPACA_PAPER_API_KEY", ""), os.environ.get("ALPACA_PAPER_SECRET_KEY", ""))
        github = w.GitHubRunReader(os.environ.get("GITHUB_REPOSITORY", ""), os.environ.get("WATCHDOG_GITHUB_TOKEN", ""))
        flags = {name: os.environ.get(key, "") for name,key in w.CAPTURE_FLAGS.items()}
        r = run(reader, store, identity, github, flags, mode=args.mode)
        print(json.dumps(r, indent=2, allow_nan=False))
        if path:
            with open(path, "a", encoding="utf-8") as out: out.write(summary(r))
        for x in r["issues"]:
            if x["level"] in ("ACTION", "REVIEW"): print("::warning::" + x["code"] + " · " + x["scope"])
        if exit_code(r): print("::error::Research operations require attention. No automatic repair.")
        return exit_code(r)
    except Exception:
        print("::error::Research operations could not verify configuration, identity or snapshot. No writes or orders attempted.")
        if path:
            try:
                with open(path, "a", encoding="utf-8") as out:
                    out.write("## Step 206 · Research operations unavailable\n\nConfiguration, identity or snapshot verification failed. No writes or orders attempted.\n")
            except OSError:
                pass
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
