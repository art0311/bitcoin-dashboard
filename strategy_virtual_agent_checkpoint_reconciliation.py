"""Step256: reconcile an acknowledged checkpoint with recorded AI findings.

Read only existing Step254/255/248 state. Separate local disposition register;
no verification read, API request, research review, selection, schedule, order,
approval transfer or database write. A matched result describes only the exact
recorded snapshot; it cannot confer continuing qualification or authority.
"""
from __future__ import annotations
from copy import deepcopy
from datetime import timedelta
import strategy_virtual_agent_checkpoint_interpretation as ai

cp,br,monitor,risk,selection,runtime=ai.cp,ai.br,ai.monitor,ai.risk,ai.selection,ai.runtime
co=cp.co
VIEW="AI checkpoint reconciliation"
VERSION="STEP256_CHECKPOINT_RECONCILIATION_V1"
PINNED_AI="e24d9f6e5043175aaebaf365f374560dcf127029bf7d361a2b127db3dab18b65"
MAX_RECORDS=20
AI_STATES=("NOT TESTED","HISTORICAL ONLY","MATCHED","WITHHELD","INTERRUPTED","DIFFERENT SNAPSHOT","UNAVAILABLE")
MODES=("AI MATCH REVIEWED","LOCAL ONLY REVIEWED")
def _policy():
    return risk.digest(dict(version=VERSION,ai=PINNED_AI,states=AI_STATES,modes=MODES,cap=MAX_RECORDS,
        authority="LOCAL_RECONCILIATION_ACKNOWLEDGMENT_ONLY",execution="DISABLED"))
POLICY_ID=_policy()
def contract(profile):
    try:return _policy()==POLICY_ID and ai.POLICY_ID==PINNED_AI and ai.contract(profile)
    except Exception:return False
def _seal(x):return br._seal(x)
def _tag(binding,profile):
    if type(binding) is not str or not binding or len(binding)>1024:raise ValueError("Desk binding")
    return risk.digest(dict(purpose=VERSION,binding=binding,profile=risk.digest(profile)))
def new(binding,profile,*,access=lambda:False):
    if not contract(profile) or not runtime._allowed(access):return None
    return _seal(dict(version=VERSION,policy_id=POLICY_ID,binding_tag=_tag(binding,profile),records=[],execution="DISABLED"))
def _ledger(s,binding,profile,now):
    if (type(s) is not dict or set(s)!={"version","policy_id","binding_tag","records","execution","digest"}
        or s["version"]!=VERSION or s["policy_id"]!=POLICY_ID or s["binding_tag"]!=_tag(binding,profile)
        or s["execution"]!="DISABLED" or _seal(s)!=s or type(s["records"]) is not list or len(s["records"])>MAX_RECORDS):
        raise ValueError("Reconciliation register")
    seen=set();last=None
    for i,r in enumerate(s["records"],1):
        if (type(r) is not dict or set(r)!={"record","review_id","observation","observed_utc","expires_utc","recorded_utc","classification","route","ai_state","mode","advisory","execution"}
            or type(r["record"]) is not int or r["record"]!=i or not monitor._hex(r["review_id"]) or r["review_id"] in seen
            or type(r["observation"]) is not int or not 1<=r["observation"]<=monitor.MAX_ATTEMPTS
            or r["classification"] not in br.CLASSIFICATIONS or r["route"] not in co.router.ROUTES
            or r["advisory"] not in co.ADVISORIES or r["ai_state"] not in AI_STATES or r["ai_state"]=="UNAVAILABLE"
            or r["mode"]!= ("AI MATCH REVIEWED" if r["ai_state"]=="MATCHED" else "LOCAL ONLY REVIEWED") or r["execution"]!="DISABLED"):
            raise ValueError("Record identity")
        observed,end,at=map(br._stamp,(r["observed_utc"],r["expires_utc"],r["recorded_utc"]))
        if not observed<=at<end or at>now or last is not None and at<last:raise ValueError("Record chronology")
        last=at;seen.add(r["review_id"])
    return s
def comparison_label(findings):
    """Display only; zero differences on a baseline is not a comparison."""
    if findings["classification"]=="BASELINE":return "NOT COMPARED / NOT COMPARED"
    return str(findings["preceding_differences"])+" / "+str(findings["baseline_differences"])
def _same_findings(f,w):
    return type(f) is dict and set(f)==set(w) and all(type(f[k]) is type(w[k]) and f[k]==w[k] for k in w)
def _safe(e):
    return dict(attempt=e["attempt"],observation=e["preview"]["attempt"],observed_utc=e["preview"]["observed_utc"],
        finished_utc=e["finished_utc"],status=e["status"],reason=e["reason"],usage=deepcopy(e["usage"]),findings=deepcopy(e["findings"]))
def inspect(register,source,ai_ledger,binding,profile,*,clock=selection.z.now_utc,access=lambda:False,planner=None,
            planner_available=True,source_available=True,ai_available=True):
    out=dict(valid=False,checkpoint_state="WITHHELD",brief=None,acknowledged=False,advisory=None,
        ai_state="UNAVAILABLE",last=None,matched=None,findings=None,review_id=None,mode=None,can_record=False,
        reviewed=False,records=[],execution="DISABLED")
    try:
        if not contract(profile) or not runtime._allowed(access):return out
        now=br._at(clock);args=dict(clock=lambda:now,access=access)
        _ledger(register,binding,profile,now)
        v=cp.inspect(source,binding,profile,**args,plan=planner,planner_available=planner_available)
        if not v["valid"] or source_available is not True:return out
        b=v["brief"];a=v["advisory"]
        result=dict(out,valid=True,checkpoint_state="VERIFIED" if b else (a["monitor_state"] if a else v["state"]),brief=deepcopy(b),
            acknowledged=v["acknowledged"],advisory=deepcopy(a),records=[{k:deepcopy(x) for k,x in r.items() if k!="review_id"} for r in register["records"]])
        # Never compare an unavailable or expired checkpoint with a prior provider result.
        p=ai.prepare(source,binding,profile,**args) if b and v["acknowledged"] else None
        if b and v["acknowledged"] and p is None:return out
        entries=[];ai_state="NOT TESTED";exact=None;last=None;ledger_id=None
        if ai_available is not True:ai_state="UNAVAILABLE"
        elif ai_ledger is not None:
            st=ai.inspect(ai_ledger,None,source,binding,profile,**args)
            if not st["valid"]:ai_state="UNAVAILABLE"
            else:
                entries=ai_ledger["entries"]
                # Guard strict findings types in addition to the original ledger validation.
                if any(e["status"]=="PASSED" and not _same_findings(e["findings"],ai.expected(e["preview"]["data"])) for e in entries):
                    ai_state="UNAVAILABLE";entries=[]
                else:
                    ledger_id=ai_ledger["digest"];last=_safe(entries[-1]) if entries else None
                    if entries:ai_state="HISTORICAL ONLY"
                    if p is not None:
                        exact=next((e for e in entries if e["preview"]["brief_id"]==p["brief_id"]),None)
                        if exact:
                            if exact["preview"]!=p:ai_state="DIFFERENT SNAPSHOT"
                            elif exact["status"]=="PASSED":ai_state="MATCHED"
                            elif exact["status"]=="RESERVED":ai_state="INTERRUPTED"
                            else:ai_state="WITHHELD"
        result.update(ai_state=ai_state,last=last,matched=_safe(exact) if ai_state=="MATCHED" else None,
            findings=ai.expected(p["data"]) if p else None)
        if p and a and ai_state!="UNAVAILABLE":
            # Advisory is the deterministic Step254 route, not a model decision.
            rid=risk.digest(dict(policy=POLICY_ID,preview=p["digest"],advisory=a["advisory_id"],
                ai_state=ai_state,ai_ledger=ledger_id))
            mode="AI MATCH REVIEWED" if ai_state=="MATCHED" else "LOCAL ONLY REVIEWED"
            reviewed=any(r["review_id"]==rid for r in register["records"])
            result.update(review_id=rid,mode=mode,reviewed=reviewed,can_record=not reviewed and len(register["records"])<MAX_RECORDS)
        return result if runtime._allowed(access) else out
    except Exception:return out
def record(register,source,ai_ledger,binding,profile,expected_id,mode,consent,*,clock=selection.z.now_utc,access=lambda:False,
           planner=None,planner_available=True,source_available=True,ai_available=True):
    args=dict(clock=clock,access=access,planner=planner,planner_available=planner_available,source_available=source_available,ai_available=ai_available)
    v=inspect(register,source,ai_ledger,binding,profile,**args)
    if consent is not True or not v["can_record"] or expected_id!=v["review_id"] or mode!=v["mode"]:return register
    b=v["brief"];now=br._at(clock)
    if not br._stamp(b["observed_utc"])<=now<br._stamp(b["display_expires_utc"]) or not runtime._allowed(access):return register
    n=deepcopy(register);n["records"].append(dict(record=len(n["records"])+1,review_id=expected_id,observation=b["attempt"],
        observed_utc=b["observed_utc"],expires_utc=b["display_expires_utc"],recorded_utc=now.isoformat(),
        classification=b["classification"],route=b["next_route"],ai_state=v["ai_state"],mode=mode,advisory=v["advisory"]["advisory"],execution="DISABLED"))
    n=_seal(n);_ledger(n,binding,profile,now);return n
def navigation(register,source,ai_ledger,binding,profile,expected_id,*,clock=selection.z.now_utc,access=lambda:False,
               planner=None,planner_available=True,source_available=True,ai_available=True):
    v=inspect(register,source,ai_ledger,binding,profile,clock=clock,access=access,planner=planner,
              planner_available=planner_available,source_available=source_available,ai_available=ai_available)
    if not v["reviewed"] or v["review_id"]!=expected_id or not runtime._allowed(access):return None
    return cp.navigation(source,source["digest"],v["advisory"]["advisory_id"],binding,profile,
                         clock=clock,access=access,plan=planner,planner_available=planner_available)

def self_test(profile):
    checks=[]
    def check(label,fn):
        try:ok=fn() is True
        except Exception:ok=False
        checks.append(dict(label=label,status="PASS" if ok else "FAIL"))
    g,at=cp.readiness.integrated._load("genesis");binding="reconciliation-fixture";allow=lambda:True
    def t(n):return at+timedelta(seconds=n)
    def kw(n=0):return dict(clock=lambda:t(n),access=allow)
    db=cp.wb._FixtureRegistry(g["ref"],at)
    s=cp.start(None,None,binding,profile,**kw());r=cp.reserve(s,s["digest"],binding,profile,**kw())
    first=cp.complete(r["state"],r["ticket"],binding,profile,fetch=lambda:g,registry_factory=lambda:db,**kw())
    def ack(s,n):
        v=cp.inspect(s,binding,profile,**kw(n));return cp.acknowledge(s,v["state_id"],v["brief"]["brief_id"],True,binding,profile,**kw(n))
    a1=ack(first,0);snap=first["monitor"]["entries"][0]["snapshot"]
    def append(s,n,patch=None,failed=False):
        m=deepcopy(s["monitor"]);i=len(m["entries"])+1;now=t(n)
        q=None if failed else br._seal(dict(snap,started_utc=now.isoformat(),finished_utc=now.isoformat(),
                expires_utc=(now+timedelta(seconds=60)).isoformat(),**(patch or {})))
        m["entries"].append(dict(attempt=i,started_utc=now.isoformat(),finished_utc=now.isoformat(),status="WITHHELD" if failed else "VERIFIED",
            reason="VERIFICATION_WITHHELD" if failed else "OK",reservation_digest=risk.digest(dict(fixture=i)),source_tag=None if failed else m["source_tag"],snapshot=q))
        m=br._seal(m);monitor._validate(m);return cp._seal(m,s["ledger"])
    second=append(a1,1);a2=ack(second,1);failed=append(a2,2,failed=True)
    changed=append(a2,2,{"evidence_digest":"a"*64});ac=ack(changed,2)
    p1=ai.prepare(a1,binding,profile,**kw());p2=ai.prepare(a2,binding,profile,**kw(1))
    empty_ai=ai.new(binding,profile,access=allow);key="sk-fixture-only";calls=[]
    def reserve(s,p,source,n):return ai.reserve(s,p,source,binding,profile,key,"1","1",True,**kw(n))
    def send(key,body):
        calls.append(body);return ai.fixture(__import__("json").loads(body["input"][len(ai.PROMPT):]))
    def finish(r,source,n,transport=send):return ai.run(r["state"],r["ticket"],lambda:source,binding,profile,key,"1","1",**kw(n),transport=transport)
    r1=reserve(empty_ai,p1,a1,0);l1=finish(r1,a1,0)
    r2=reserve(l1,p2,a2,1);l2=finish(r2,a2,1)
    def reject(*_):raise ai.adapter._ProbeError("NETWORK")
    withheld=finish(r2,a2,1,reject)
    register=new(binding,profile,access=allow)
    def view(s=a1,l=l1,reg=register,n=0,**extra):return inspect(reg,s,l,binding,profile,**dict(kw(n),**extra))
    def rec(s=a1,l=l1,reg=register,n=0,mode=None,expected=None,consent=True,**extra):
        v=view(s,l,reg,n,**extra)
        return record(reg,s,l,binding,profile,expected if expected is not None else v["review_id"],mode if mode is not None else v["mode"],consent,**dict(kw(n),**extra))
    def nav(s=a1,l=l1,reg=register,n=0,**extra):
        v=view(s,l,reg,n,**extra);return navigation(reg,s,l,binding,profile,v["review_id"],**dict(kw(n),**extra))
    local=rec(l=None);matched=rec(reg=local);matched2=rec(a2,l2,matched,1)
    old=deepcopy((a1,l1,register));prior_calls=len(calls)
    check("Pinned Step255 and prior contracts",lambda:contract(profile))
    check("Missing checkpoint cannot record",lambda:not view(None,None)["can_record"])
    check("Unacknowledged checkpoint cannot record",lambda:not view(first,None)["can_record"])
    check("Failed latest observation withholds current context",lambda:view(failed,l2,n=2)["brief"] is None and not view(failed,l2,n=2)["can_record"])
    check("Expired checkpoint does not match historical AI",lambda:view(a1,l1,n=181)["ai_state"]=="HISTORICAL ONLY" and view(a1,l1,n=181)["brief"] is None)
    check("No AI ledger is valid local-only review",lambda:view(l=None)["mode"]=="LOCAL ONLY REVIEWED" and view(l=None)["ai_state"]=="NOT TESTED")
    check("Empty validated AI ledger distinct from failure",lambda:view(l=empty_ai)["ai_state"]=="NOT TESTED")
    check("Exact current accepted interpretation matches",lambda:view()["ai_state"]=="MATCHED" and view()["matched"]["findings"]==view()["findings"])
    check("Matching result remains recorded research only",lambda:view()["execution"]=="DISABLED" and view()["mode"]=="AI MATCH REVIEWED")
    check("Unchanged later snapshot cannot inherit prior AI",lambda:view(a2,l1,n=1)["ai_state"]=="HISTORICAL ONLY" and view(a2,l1,n=1)["matched"] is None)
    check("Current unchanged snapshot matches its own AI",lambda:view(a2,l2,n=1)["ai_state"]=="MATCHED")
    check("Changed diagnostic identity cannot inherit prior AI",lambda:view(ac,l2,n=2)["ai_state"]=="HISTORICAL ONLY")
    check("Reserved exact AI attempt is interrupted not approved",lambda:view(a2,r2["state"],n=1)["ai_state"]=="INTERRUPTED")
    check("Withheld exact AI attempt is not a match",lambda:view(a2,withheld,n=1)["ai_state"]=="WITHHELD")
    check("Failed AI permits clearly distinct local-only mode",lambda:view(a2,withheld,n=1)["mode"]=="LOCAL ONLY REVIEWED")
    check("Unavailable wrapper cannot record as if no AI",lambda:view(ai_available=False)["ai_state"]=="UNAVAILABLE" and not view(ai_available=False)["can_record"])
    check("Tampered ledger withheld",lambda:view(l=dict(l1,digest="invalid"))["ai_state"]=="UNAVAILABLE" and not view(l=dict(l1,digest="invalid"))["can_record"])
    check("Wrong account access withheld",lambda:not inspect(register,a1,l1,"other",profile,**kw())["valid"])
    check("Access loss hides all evidence",lambda:not view(access=lambda:False)["valid"] and view(access=lambda:False)["last"] is None)
    check("Checkpoint wrapper unavailable withheld",lambda:not view(source_available=False)["valid"])
    check("Clock before latest AI completion withheld",lambda:view(a2,l2,n=0)["ai_state"]=="UNAVAILABLE" or not view(a2,l2,n=0)["valid"])
    check("Baseline comparison display is not compared",lambda:comparison_label(ai.expected(p1["data"]))=="NOT COMPARED / NOT COMPARED")
    check("Unchanged comparison display is zero differences",lambda:comparison_label(ai.expected(p2["data"]))=="0 / 0")
    check("Explicit local-only record has no model authority",lambda:local["records"][0]["mode"]=="LOCAL ONLY REVIEWED" and local["records"][0]["execution"]=="DISABLED")
    check("Record exact matching AI separately",lambda:matched["records"][-1]["mode"]=="AI MATCH REVIEWED" and len(matched["records"])==2)
    check("Duplicate exact reconciliation blocked",lambda:rec(reg=matched)==matched)
    check("No record without Boolean consent",lambda:rec(consent=False)==register and rec(consent=1)==register)
    check("Mode mismatch blocked",lambda:rec(mode="LOCAL ONLY REVIEWED")==register)
    check("Wrong review identity blocked",lambda:rec(expected="wrong")==register)
    check("New observation has different review identity",lambda:view(a2,l2,n=1)["review_id"]!=view()["review_id"])
    check("Previous reconciliation record not reused",lambda:not view(a2,l2,matched,1)["reviewed"])
    check("Latest record remains separate across observations",lambda:len(matched2["records"])==3 and view(a2,l2,matched2,1)["reviewed"])
    check("No navigation without matching local record",lambda:nav() is None)
    check("Matching acknowledgment opens independent planner only",lambda:nav(reg=matched)==co.DESTINATIONS["planner"])
    check("Old reconciliation cannot navigate on changed context",lambda:nav(a2,l2,matched,1) is None)
    check("Historical acknowledgment cannot renew original window",lambda:nav(reg=matched,n=181) is None and not view(reg=matched,n=181)["can_record"])
    check("Ledger invalidated by tampered record",lambda:not view(reg=dict(matched,digest="bad"))["valid"])
    check("No provider or research reads during reconciliation",lambda:len(calls)==prior_calls==2 and db.reads==1)
    check("Original checkpoint and AI ledger unchanged",lambda:(a1,l1,register)==old)
    check("All recorded dispositions keep execution disabled",lambda:all(r["execution"]=="DISABLED" for r in matched2["records"]))
    return checks
SELF_TEST_COUNT=40
