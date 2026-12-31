"""Step240: final engineering readiness for disabled agent setup only.

One explicit verification runs already-deployed Step232–239 contracts and
fixed tests, obtains existing account-bound research/review evidence, and
reads the durable replay registry with no candidate request. No registry
claim, staging, order payload, broker order, AI, scheduler or qualification.
Result is a short-lived diagnostic, not an approval or execution input.
"""
from __future__ import annotations
from datetime import timedelta
import strategy_virtual_agent_integrated_rehearsal as integrated

replay=integrated.replay
guard=integrated.guard
validation=integrated.validation
selection=integrated.selection
risk=integrated.risk
VERSION="STEP240_FINAL_ENGINEERING_READINESS_V1"
TTL_SECONDS=300
EXPECTED={
 "handoff":"324c5ce68488da4b244e4090945f669e4de4f204fa7ae00f5d4a8ad5c1f3574c",
 "eligibility":"09c8e313ddccfe09375cbd090b880352202beb89909c9287ad4e500f549b68a7",
 "selection":"3cd638e039ee620be2b05d20f00ccf0f6afb7a6695dbed28d0542080e0ab0300",
 "risk":"19bdefdad137104f2bb9b946cc1c8437e9636c21f6561fdd87f30fe6dd0fca65",
 "risk_validation":"d605c3db3bc8c2894e71fadefa2e9415779ea5d3c97e81546616af047e9a1c4a",
 "intent":"50328de367a3e91dd9deec9e83d552f29086cdd93e137468d1444306869fcba2",
 "replay":"8d746b8034374984d9dde9220b87600786eadbf768510eb2bdbdc6a4d44303d5",
 "integrated":"d917173cbca19336a555ea627f1b9618fde3c04d7d7eaa5b8798eb567e38bbb8",
}
CHECKS=(
 ("access","Desk access and execution flags","Exact account binding and both legacy execution flags OFF","Desk settings"),
 ("contracts","Deployed research-to-agent contracts","Eight pinned Step232–239 identities","Steps 232–239"),
 ("risk","Risk policy and validation","27/27 fixtures and 19/19 controls tested in both directions","Steps 235–236"),
 ("intent","Intent and execution safeguards","21/21 offline boundary tests","Step 237"),
 ("replay","Replay and duplicate safeguards","23/23 offline boundary tests","Step 238"),
 ("integrated","Integrated isolated rehearsal","10/10 synthetic scenarios, no actual writes or orders","Step 239"),
 ("research","Current research coverage","5/5 sources, 17/17 scopes and 162/162 lanes","Steps 205 / 232"),
 ("intake","Review registers and agent intake","Verified exact source, both review registers and eligibility manifest","Steps 232–234"),
 ("registry","Durable replay registry","Registered account; verified read-only response","Step 238"),
 ("capacity","Durable registry capacity","Below existing 256-receipt bound; no claim attempted","Step 238"),
)
POLICY_ID=risk.digest(dict(version=VERSION,contracts=EXPECTED,checks=CHECKS,ttl=TTL_SECONDS,
                            authority="DISABLED_AGENT_SETUP_DIAGNOSTIC_ONLY",execution="DISABLED"))
READY="READY FOR DISABLED AGENT SETUP"
WITHHELD="SETUP READINESS WITHHELD"

def _clock(clock):return replay.upstream._clock(clock())
def _allowed(access):
    try:return access() is True
    except Exception:return False

def _same_contracts():
    actual=dict(handoff=selection.rr.handoff.CONTRACT_ID,eligibility=selection.rr.POLICY_ID,
        selection=selection.POLICY_ID,risk=risk.POLICY_ID,risk_validation=validation.POLICY_ID,
        intent=guard.POLICY_ID,replay=replay.POLICY_ID,integrated=integrated.POLICY_ID)
    modules=dict(handoff=selection.rr.handoff,eligibility=selection.rr,selection=selection,risk=risk,
                 risk_validation=validation,intent=guard,replay=replay)
    verified=sum(actual[k]==EXPECTED[k] and risk.digest(m.POLICY)==EXPECTED[k] for k,m in modules.items())
    expected_integrated=risk.digest(dict(version=integrated.VERSION,policy=replay.POLICY_ID,
                                        authority="ISOLATED_REHEARSAL_ONLY",execution="DISABLED"))
    return verified+int(actual["integrated"]==EXPECTED["integrated"]==expected_integrated)

def _exact(n,expected):return type(n) is int and n==expected

def _test_count(d,expected):
    rows=d.get("tests")
    return (d.get("verified") is True and _exact(d.get("passed"),expected) and _exact(d.get("total"),expected)
            and isinstance(rows,list) and len(rows)==expected and all(x.get("verified") is True for x in rows))

def _coverage(c):
    return (_exact(c.get("planned"),162) and _exact(c.get("verified"),162)
            and _exact(c.get("verified_sources"),5) and _exact(c.get("verified_scopes"),17))

def _intake(c):
    if (c.get("batch_state")!="VERIFIED" or c.get("batch_blockers")!=[] or not _coverage(c)
        or c.get("execution")!="DISABLED" or c.get("authority")!=selection.AUTHORITY
        or c.get("policy_id")!=EXPECTED["selection"] or not replay._hex(c.get("catalog_id"))):
        return False
    counts=c.get("counts",{});cur=counts.get(validation.CP);hist=counts.get(validation.FP);eligible=c.get("eligible")
    return (type(cur) is int and type(hist) is int and type(eligible) is int and 0<=cur+hist<=162
            and cur>=0 and hist>=0 and eligible==cur+hist
            and len(c["subjects"])==eligible and all(_exact(c.get(k),0) for k in selection.ZERO))

def _summary(c):
    return dict(catalog_id=c["catalog_id"],source_count=c["verified_sources"],scope_count=c["verified_scopes"],
                lane_count=c["verified"],current_eligible=c["counts"][validation.CP],historical_eligible=c["counts"][validation.FP],
                source_expires_utc=c["expires_utc"],review_finished_utc=c["review_read_finished_utc"])

def run(profile,*,fetch,registry_factory,clock=selection.z.now_utc,access=lambda:False):
    """Explicit verification. fetch returns freshly collected Step205 cache.
    registry_factory creates the existing registry reader. No claim or record.
    Return only sanitized counts, without any cache, account reference,
    receipt, subject, credential, or staged intent.
    """
    states={code:dict(check=code,label=label,expected=expected,inspect=inspect,status="NOT RUN",detail="Not evaluated")
            for code,label,expected,inspect in CHECKS}
    def setrow(code,ok,detail):
        states[code].update(status="PASS" if ok is True else "WITHHELD",detail=detail)
    summary=None;registry=None;source_finished=None;started=None;finished=None;expires=None;profile_id=None
    saved=None;ref=None
    try:
        started=_clock(clock);profile_id=risk.digest(profile)
        allowed=_allowed(access)
        setrow("access",allowed,"Authorized; both execution flags OFF" if allowed else "Access blocked or flags not OFF")
        if allowed:
            try:
                ct=_same_contracts();setrow("contracts",ct==len(EXPECTED),f"{ct}/{len(EXPECTED)} pinned identities match")
            except Exception:setrow("contracts",False,"Contract identity unavailable")
            if states["contracts"]["status"]=="PASS":
                try:
                    p=validation.policy_check(profile)
                    ok=(p["profile_verified"] is True and p["verified"] is True and _exact(p["tests_passed"],27)
                        and _exact(p["scenario_count"],27) and _exact(p["tested_controls"],19) and _exact(p["control_count"],19))
                    setrow("risk",ok,f"{p['tests_passed']}/27 fixtures · {p['tested_controls']}/19 control coverage")
                except Exception:setrow("risk",False,"Risk policy or fixture verification unavailable")
                if _allowed(access):
                    try:
                        p=guard.guard_report();setrow("intent",_test_count(p,21),f"{p['passed']}/21 boundary tests passed")
                    except Exception:setrow("intent",False,"Intent safeguard verification unavailable")
                    try:
                        p=replay.guard_report();setrow("replay",_test_count(p,23),f"{p['passed']}/23 boundary tests passed")
                    except Exception:setrow("replay",False,"Replay safeguard verification unavailable")
                if _allowed(access) and all(states[k]["status"]=="PASS" for k in ("risk","intent","replay")):
                    try:
                        p=integrated.run(profile)
                        ok=(p["policy_id"]==EXPECTED["integrated"] and p["verified"] is True and _exact(p["passed"],10)
                            and _exact(p["total"],10) and len(p["tests"])==10 and all(x["passed"] is True for x in p["tests"])
                            and _exact(p["simulated_receipts"],3) and p["actual_strategy_execution"]=="DISABLED"
                            and all(_exact(p[k],0) for k in ("actual_registry_writes","paper_submissions","live_submissions")))
                        setrow("integrated",ok,f"{p['passed']}/10 isolated scenarios · synthetic receipts only")
                    except Exception:setrow("integrated",False,"Integrated rehearsal unavailable")
                if _allowed(access) and all(states[k]["status"]=="PASS" for k in ("risk","intent","replay","integrated")):
                    try:
                        read_started=_clock(clock)
                        saved=fetch()
                        if not _allowed(access):raise ValueError("Access changed")
                        ref=saved["ref"];source_finished=saved["finished"]
                        c=selection.catalog(saved,ref,now=_clock(clock))
                        if not read_started<=replay._stamp(c["source_read_started_utc"])<=replay._stamp(source_finished)<=_clock(clock):
                            raise ValueError("Not a fresh read for this verification")
                        setrow("research",_coverage(c),f"{c['verified_sources']}/5 sources · {c['verified_scopes']}/17 scopes · {c['verified']}/162 lanes")
                        if _intake(c):
                            summary=_summary(c)
                            setrow("intake",True,"Both review registers and exact intake manifest verified")
                        else:setrow("intake",False,"Research/review catalog withheld or incomplete")
                    except Exception:
                        setrow("research",False,"Current research read or catalog verification unavailable")
                        setrow("intake",False,"Current review/intake evidence unavailable")
                if _allowed(access) and summary and states["intake"]["status"]=="PASS":
                    try:
                        status=replay.read_registry(registry_factory(),ref,None,clock=clock,access=access)
                        registry=dict(registered=status["registered"],count=status["count"],server_at=status["server_at"])
                        ok=registry["registered"] is True
                        setrow("registry",ok,"Registered account · status read verified" if ok else "Research account not registered")
                        setrow("capacity",ok and registry["count"]<replay.CAP,
                               f"{registry['count']}/{replay.CAP} durable receipts" if ok else "Registered capacity unknown")
                    except Exception:
                        setrow("registry",False,"Durable registry read unavailable or unverified")
                        setrow("capacity",False,"Capacity not verified")
        finished=_clock(clock)
        if summary and states["intake"]["status"]=="PASS":
            try:
                c=selection.catalog(saved,ref,now=finished)
                if not _intake(c) or _summary(c)!=summary:raise ValueError("Source changed")
            except Exception:
                setrow("research",False,"Source snapshot changed or expired during verification")
                setrow("intake",False,"Re-run with a fresh research read")
                summary=None
        if not _allowed(access):
            setrow("access",False,"Access or execution flags changed during verification")
            summary=None;registry=None;source_finished=None
        if finished<started or finished-started>timedelta(seconds=TTL_SECONDS):
            setrow("access",False,"Verification clock changed or run exceeded five minutes")
        expires=finished+timedelta(seconds=TTL_SECONDS)
        if summary:expires=min(expires,replay._stamp(summary["source_expires_utc"]))
        if registry:expires=min(expires,replay._stamp(registry["server_at"])+timedelta(seconds=TTL_SECONDS))
        if expires<=finished:setrow("access",False,"Required read freshness expired")
    except Exception:
        setrow("access",False,"Verification could not be completed safely")
        summary=None;registry=None;source_finished=None
    rows=list(states.values());passed=sum(x["status"]=="PASS" for x in rows)
    ok=passed==len(CHECKS) and summary is not None and registry is not None and expires is not None
    return dict(version=VERSION,policy_id=POLICY_ID,authority="DISABLED_AGENT_SETUP_DIAGNOSTIC_ONLY",
                state=READY if ok else WITHHELD,verified=ok,passed=passed,total=len(CHECKS),checks=rows,
                research=summary,registry=registry,source_finished_utc=source_finished,profile_id=profile_id,
                started_utc=started.isoformat() if started else None,finished_utc=finished.isoformat() if finished else None,
                expires_utc=expires.isoformat() if expires else None,execution="DISABLED",submission_allowed=False,
                actual_registry_writes=0,paper_submissions=0,live_submissions=0,llm_calls=0)

def current(report,saved,profile,*,clock=selection.z.now_utc,access=lambda:False):
    """Display-only revalidation, without network or renewal."""
    try:
        if (not _allowed(access) or report["version"]!=VERSION or report["policy_id"]!=POLICY_ID
            or report["profile_id"]!=risk.digest(profile)):
            return False
        at=_clock(clock)
        if not replay._stamp(report["finished_utc"])<=at<replay._stamp(report["expires_utc"]):return False
        if report["source_finished_utc"] is not None:
            if not isinstance(saved,dict) or saved["finished"]!=report["source_finished_utc"]:return False
        if report["verified"] is True:
            if (report["state"]!=READY or report["execution"]!="DISABLED" or report["submission_allowed"] is not False
                or report["passed"]!=report["total"] or report["total"]!=len(CHECKS) or not risk.matches_profile(profile) or _same_contracts()!=len(EXPECTED)
                or [(row["check"],row["status"]) for row in report["checks"]]!=[(key,"PASS") for key,*_ in CHECKS]
                or report["registry"]["registered"] is not True or not 0<=report["registry"]["count"]<replay.CAP):
                return False
            c=selection.catalog(saved,saved["ref"],now=at)
            if not _intake(c) or _summary(c)!=report["research"]:return False
        return _allowed(access)
    except Exception:return False
