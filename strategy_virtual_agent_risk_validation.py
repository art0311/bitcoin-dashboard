"""Step236: source-bound research-selection / fictional risk validation.

No live or paper authority. Rebuild Step234 against the existing authorized
research cache. Explicit human-entered hypothetical buys are mapped only to
exact, selected current-checkpoint references and evaluated together against
a fixed Step235 fictional account fixture. Never derive a trade, signal,
quantity, price, or allocation from research; no model, market, broker,
database or execution calls. A passed preview is not a permit.
"""
from __future__ import annotations

from copy import deepcopy
import strategy_virtual_agent_research_selection as selection
import strategy_virtual_agent_risk_policy as risk

VERSION="STEP236_AGENT_RISK_VALIDATION_V1"
AUTHORITY="FICTIONAL_RISK_VALIDATION_ONLY"
CP="CURRENT_CHECKPOINT_RESEARCH"
FP="COMPLETED_TRIAL_RESEARCH"
MAX_REQUEST_BYTES=8192
MAX_PREVIEW_BYTES=65536
# Only preexisting fixed fictional account fixtures; their old proposals
# are never reused. All specific proposals must be provided explicitly.
FIXTURES=("BASE","CAPACITY","BUFFER","SINGLE","CRYPTO_CLUSTER","GROSS_RESERVE","BRAKE",
          "BASELINE","RESTRICTED","CRYPTO_PERMISSION","OPEN_ORDERS","UNKNOWN_ORDERS","STALE","SHORT","MISSING_HOLDINGS","MISSING_EQUITY")
STATES={
    "POLICY_WITHHELD":"Fictional risk policy failed verification",
    "SOURCE_UNAVAILABLE":"Research cache missing, expired or unverified",
    "SOURCE_WITHHELD":"Step234 catalog withheld",
    "NO_ELIGIBLE":"No eligible Step234 references",
    "NO_SELECTION":"Prepare an explicit Step234 selection",
    "SELECTION_INVALIDATED":"Selection differs from verified research source",
    "HISTORICAL_ONLY":"Completed-trial references remain historical research only",
    "READY_FOR_FICTIONAL_INPUT":"Verified current research selection; no proposal prepared",
    "INTENT_BLOCKED":"The explicit fictional request is invalid",
    "IDLE":"No hypothetical buy requested",
    "FICTIONAL_RISK_BLOCKED":"Fictional batch failed one or more risk checks",
    "FICTIONAL_RISK_WITHIN_LIMITS":"All fictional batch checks passed; execution disabled",
}
POLICY={
    "version":VERSION,"selection_policy_id":selection.POLICY_ID,"risk_policy_id":risk.POLICY_ID,
    "authority":AUTHORITY,"execution":"DISABLED","purposes":{"current":CP,"historical":FP},
    "fixture_ids":list(FIXTURES),"fixture_clock":risk.FIXTURE_NOW,
    "request":"Explicit fictional USD budget per exact selected subject ID; asset must match and belong to existing risk scope",
    "max_buy_slots":risk.LIMITS["max_slots"],"duplicate_rule":"One proposal per exact reference and per asset; reject entire batch",
    "selection_rule":"Rebuild exact Step234 selection from authorized cache at each use; no historical reference, stale review, substitute asset or automatic selection",
    "policy_rule":"Exact legacy profile plus all Step235 fixed policy regressions and control coverage must pass",
    "risk_rule":"Reuse Step235 unchanged, no partial acceptance, risk resizing, price, quantity, sell or order",
    "expiry":"Original research-cache expiry, no new lifetime; fixture timing is independent, not current account timing",
    "states":list(STATES),"live_account_evidence":"NOT_READ","peak_equity_history":"NOT_ESTABLISHED","persistent_stop_state":"NOT_ESTABLISHED",
}
POLICY_ID=risk.digest(POLICY)
ZERO=("paper_qualified","live_qualified","broker_orders","broker_reads","database_writes","llm_calls","market_history_gets")

def _base(state):
    return dict(version=VERSION,policy_id=POLICY_ID,selection_policy_id=selection.POLICY_ID,risk_policy_id=risk.POLICY_ID,
                authority=AUTHORITY,execution="DISABLED",state=state,**{k:0 for k in ZERO})

def _bounded(obj,limit):
    b=risk.canonical(obj)
    if len(b)>limit:raise ValueError("Fictional validation payload exceeds bounds")
    return b

def _hex(s):return selection._hex(s)

def _fixture(k):
    # Never trust externally supplied data labeled fictional. Reconstruct the
    # chosen in-module fixed fixture on every validation.
    if not isinstance(k,str) or k not in FIXTURES:raise ValueError("Unknown fixed fixture")
    rows=[x for x in risk.scenarios() if x["id"]==k]
    if len(rows)!=1:raise ValueError("Fictional fixture identity differs")
    f=rows[0]
    return {"id":f["id"],"title":f["title"],"snapshot":f["snapshot"],"as_of_utc":risk.FIXTURE_NOW}

def fixture_options():
    return {k:_fixture(k)["title"] for k in FIXTURES}

def policy_check(profile):
    """Re-run Step235 regressions; a saved pass count is never trusted."""
    p=risk.report(profile)
    coverage=p["check_coverage"]
    profile_ok=p["profile_verified"] is True
    tested=sum(x["pass"]>0 and x["block"]>0 for x in coverage.values())
    ok=(profile_ok and p["scenario_count"]==p["tests_passed"]==len(p["cases"]) and
        all(x["verified"] is True for x in p["cases"]) and set(coverage)==set(risk.CHECKS) and
        tested==len(risk.CHECKS) and p["authority"]==risk.AUTHORITY and p["execution"]=="DISABLED" and
        all(type(p[k]) is int and p[k]==0 for k in ZERO if k!="market_history_gets") and
        p["policy_id"]==risk.POLICY_ID and risk.digest(POLICY)==POLICY_ID)
    return dict(profile_verified=profile_ok,verified=ok,tests_passed=p["tests_passed"],scenario_count=p["scenario_count"],
                tested_controls=tested,control_count=len(risk.CHECKS))

def inspect(saved,ref,plan,*,profile,now=None):
    """Rebuild the catalog and verify the selected references, with no I/O."""
    p=policy_check(profile)
    out=dict(**_base("POLICY_WITHHELD"),policy_checks=p,catalog=None,selection=None,selected_count=0,
             proposed_slots_limit=risk.LIMITS["max_slots"],eligible_current_count=None,eligible_historical_count=None)
    if not p["verified"]:return out
    out["state"]="SOURCE_UNAVAILABLE"
    if saved is None:return out
    try:
        now=selection.i.utc(now or selection.z.now_utc())
        c=selection.catalog(saved,ref,now=now)
        if c["policy_id"]!=selection.POLICY_ID or c["execution"]!="DISABLED" or c["authority"]!=selection.AUTHORITY:
            return out
        out["catalog"]={k:c[k] for k in ("catalog_id","verified","planned","verified_sources","verified_scopes","batch_state","batch_blockers",
                                           "eligible","review_read_finished_utc","expires_utc")}
        out["eligible_current_count"]=c["counts"][CP];out["eligible_historical_count"]=c["counts"][FP]
        if c["batch_state"]!="VERIFIED":
            out["state"]="SOURCE_WITHHELD";return out
        if plan is None:
            out["state"]="NO_ELIGIBLE" if c["eligible"]==0 else "NO_SELECTION";return out
        try:verified=selection._revalidate(c,plan)
        except Exception:
            out["state"]="SELECTION_INVALIDATED";return out
        out["selection"]=verified
        out["selected_count"]=verified["selected_count"]
        out["state"]="HISTORICAL_ONLY" if verified["purpose"]==FP else "READY_FOR_FICTIONAL_INPUT"
        return out
    except Exception:
        # Do not expose raw cache, account identity or diagnostic exceptions.
        out.update(state="SOURCE_UNAVAILABLE",catalog=None,selection=None,selected_count=0,
                   eligible_current_count=None,eligible_historical_count=None)
        return out

class IntentBlocked(ValueError):
    def __init__(self,code):self.code=code;super().__init__(code)

INTENT_REASONS={
    "SCHEMA":"Exact request fields, selection identity and explicit purpose required",
    "FIXTURE":"Select one existing fixed fictional snapshot",
    "COUNT":"One to four hypothetical buy slots, or explicit empty no-action",
    "IDENTITY":"Each proposed reference must be exactly selected at the verified checkpoint",
    "DUPLICATE":"No repeated selected reference or asset in a single proposed batch",
    "SCOPE":"Asset and sleeve must match the current subject and existing paper-test scope",
    "BUDGET":"Positive explicit decimal USD budget; at most two decimal places",
    "ENVELOPE":"Existing whole-percent macro envelope 0–20; at most one macro and three swing slots",
}

def _intent(plan,request):
    """Internal association of already revalidated references; no fallback."""
    def fail(code):raise IntentBlocked(code)
    if not isinstance(request,dict) or set(request)!={"selection_digest","intent","fixture_id","macro_pct","proposals"}:fail("SCHEMA")
    try:_bounded(request,MAX_REQUEST_BYTES)
    except (ValueError,TypeError,RecursionError):fail("SCHEMA")
    if not _hex(request["selection_digest"]) or request["selection_digest"]!=plan["selection_digest"]:fail("IDENTITY")
    if request["intent"]=="NO_ACTION":
        if request["fixture_id"] is not None or request["macro_pct"] is not None or request["proposals"]!=[]:fail("COUNT")
        return deepcopy(request),None,None
    if request["intent"]!="FICTIONAL_BUY_BATCH":fail("SCHEMA")
    try:f=_fixture(request["fixture_id"])
    except (ValueError,TypeError):fail("FIXTURE")
    n=request["proposals"];pct=request["macro_pct"]
    if not isinstance(n,list) or not 1<=len(n)<=risk.LIMITS["max_slots"]:fail("COUNT")
    if type(pct) is not int or not 0<=pct<=20:fail("ENVELOPE")
    lookup={x["subject_id"]:x for x in plan["subjects"]}
    seen=set();assets=set();pairs=[]
    for x in n:
        if not isinstance(x,dict) or set(x)!={"subject_id","asset","sleeve","budget_usd"}:fail("SCHEMA")
        sid=x["subject_id"]
        if not _hex(sid) or sid not in lookup:fail("IDENTITY")
        q=lookup[sid];symbol=q["asset"];sleeve=x["sleeve"]
        if q["purpose"]!=CP or q["research_role"]!=selection.ROLES[CP] or x["asset"]!=symbol:fail("SCOPE")
        if not isinstance(symbol,str) or symbol not in risk.LIMITS["core_assets"] or sleeve not in risk.LIMITS["sleeves"] or (sleeve=="Macro BTC" and symbol!="BTC/USD"):fail("SCOPE")
        if sid in seen or symbol in assets:fail("DUPLICATE")
        seen.add(sid);assets.add(symbol)
        budget=risk._num(x["budget_usd"],2)
        if budget is None or not 0<budget<=risk.D("1000000"):fail("BUDGET")
        pairs.append((q,dict(subject_id=sid,asset=symbol,sleeve=sleeve,budget_usd=x["budget_usd"])))
    if any(sum(x["sleeve"]==s for _,x in pairs)>risk.LIMITS[cap] for s,cap in (("Macro BTC","macro_slots"),("Swing","swing_slots"))):fail("ENVELOPE")
    pairs.sort(key=lambda t:(t[0]["cohort"],t[0]["lane_id"]))
    clean=dict(selection_digest=plan["selection_digest"],intent="FICTIONAL_BUY_BATCH",fixture_id=f["id"],macro_pct=pct,proposals=[x for _,x in pairs])
    batch=dict(macro_pct=pct,buys=[dict(sleeve=x["sleeve"],symbol=x["asset"],budget_usd=x["budget_usd"]) for _,x in pairs])
    refs=[dict(subject_id=x["subject_id"],asset=x["asset"],sleeve=x["sleeve"],fictional_budget_usd=x["budget_usd"],
               cohort=q["cohort"],lane_id=q["lane_id"],revision=q["revision"],checkpoint_identity=q["checkpoint_identity"]) for q,x in pairs]
    return clean,(batch,refs),f

def evaluate(saved,ref,plan,request,*,profile,now=None):
    """Evaluate only an explicit request tied to a revalidated Step234 plan.

    Returns diagnostics on a withheld selection or malformed request. A
    checksum-bound preview is generated only for a valid current request
    (including explicit no-action) and never carries order authority.
    """
    view=inspect(saved,ref,plan,profile=profile,now=now)
    result=dict(**_base(view["state"]),policy_checks=view["policy_checks"],
                selected_count=view["selected_count"],preview=None,reason=None)
    if view["state"]!="READY_FOR_FICTIONAL_INPUT":
        if view["state"]=="HISTORICAL_ONLY":result["reason"]="Historical references cannot enter new-risk simulation."
        return result
    p=view["selection"]
    try:clean,pairs,f=_intent(p,request)
    except IntentBlocked as e:
        result.update(state="INTENT_BLOCKED",reason=INTENT_REASONS[e.code],reason_code=e.code);return result
    if clean["intent"]=="NO_ACTION":
        state="IDLE";outcome=None;refs=[];fixture=None
    else:
        batch,refs=pairs
        outcome=risk.evaluate(f["snapshot"],batch,as_of_utc=f["as_of_utc"],profile=profile)
        if (outcome["version"]!=risk.VERSION or outcome["policy_id"]!=risk.POLICY_ID or outcome["source"]!=risk.SOURCE or
            outcome["authority"]!=risk.AUTHORITY or outcome["execution"]!="DISABLED" or
            any(type(outcome[k]) is not int or outcome[k]!=0 for k in ZERO if k!="market_history_gets") or
            set(outcome["checks"])!=set(risk.CHECKS) or outcome["state"] not in ("SIMULATION_WITHIN_LIMITS","SIMULATION_BLOCKED")):
            result.update(state="POLICY_WITHHELD",reason="Fictional risk outcome identity differs.");return result
        within=outcome["state"]=="SIMULATION_WITHIN_LIMITS"
        allpass=all(x["state"]=="PASS" for x in outcome["checks"].values())
        if within!=allpass or (within and outcome["requested_slots"]!=len(refs)):
            result.update(state="POLICY_WITHHELD",reason="Fictional risk outcome checks contradict its state.");return result
        state="FICTIONAL_RISK_WITHIN_LIMITS" if within else "FICTIONAL_RISK_BLOCKED"
        fixture=dict(id=f["id"],title=f["title"],fictional_clock=f["as_of_utc"],snapshot_digest=risk.digest(f["snapshot"]))
    preview=dict(**_base(state),selection_digest=p["selection_digest"],catalog_id=p["catalog_id"],
                 source_evidence_id=p["source_evidence_id"],source_read_started_utc=p["source_read_started_utc"],
                 selection_created_utc=p["created_utc"],expires_utc=p["expires_utc"],purpose=p["purpose"],
                 selected_count=p["selected_count"],proposed_count=len(refs),unproposed_selected_count=p["selected_count"]-len(refs),
                 request=clean,proposed_references=refs,fixture=fixture,risk_outcome=outcome,
                 live_account_evidence="NOT_READ",peak_equity_history="NOT_ESTABLISHED",persistent_stop_state="NOT_ESTABLISHED")
    preview["preview_digest"]=risk.digest(preview)
    _bounded(preview,MAX_PREVIEW_BYTES)
    result.update(state=state,preview=preview)
    return result

def revalidate_preview(preview,saved,ref,plan,*,profile,now=None):
    """Rebuild preview from exact source, fixed fixture, profile and request.

    Original source expiry is never renewed. A rehashed edit is not trusted;
    no persisted preview is accepted as a decision, credential or permit.
    """
    if not isinstance(preview,dict):raise ValueError("Expected preview object")
    _bounded(preview,MAX_PREVIEW_BYTES)
    if not _hex(preview.get("preview_digest")) or risk.digest({k:v for k,v in preview.items() if k!="preview_digest"})!=preview["preview_digest"]:
        raise ValueError("Fictional preview checksum differs")
    rebuilt=evaluate(saved,ref,plan,preview["request"],profile=profile,now=now)["preview"]
    if rebuilt is None or _bounded(rebuilt,MAX_PREVIEW_BYTES)!=_bounded(preview,MAX_PREVIEW_BYTES):
        raise ValueError("Fictional preview no longer matches current source")
    return rebuilt
