"""Step264: link a local Step263 acknowledgment to exactly one Step262
follow-up reservation. No additional session/budget, source writes, retries,
scheduler operations, model calls, research review, or execution authority.
"""
from copy import deepcopy
import strategy_virtual_agent_capture_briefing as cb

mon,daily,risk,runtime,selection=cb.monitor,cb.daily,cb.risk,cb.runtime,cb.selection
VERSION="STEP264_CAPTURE_FOLLOWUP_V1"
VIEW="Capture follow-up reconciliation"
PINNED_BRIEF="9cdfe0214f659da988c4cc57cacaea596e2c1ad72bc874844967335dfff21462"
MAX_RECORDS=mon.MAX_ATTEMPTS-1
def _policy():
    return risk.digest(dict(version=VERSION,brief=PINNED_BRIEF,cap=MAX_RECORDS,
        link="EXACT_ACK_AND_NEXT_SHARED_RESERVATION",comparison="EXACT_SCOPE_FIELDS_AND_REASONS",execution="DISABLED"))
POLICY_ID=_policy()
def contract(profile):
    try:return _policy()==POLICY_ID and cb.POLICY_ID==PINNED_BRIEF and cb.contract(profile) and MAX_RECORDS==9
    except Exception:return False
_seal,_stamp,_at=cb._seal,cb._stamp,cb._at
def _tag(s,b,p):
    return risk.digest(dict(policy=POLICY_ID,brief_session=cb._tag(s,b,p)))
def _new(s,b,p):
    return _seal(dict(version=VERSION,policy_id=POLICY_ID,session_tag=_tag(s,b,p),records=[],execution="DISABLED"))
def _validate(reg,s,ack,b,p,now):
    if (type(reg) is not dict or set(reg)!={"version","policy_id","session_tag","records","execution","digest"}
        or reg["version"]!=VERSION or reg["policy_id"]!=POLICY_ID or reg["session_tag"]!=_tag(s,b,p)
        or reg["execution"]!="DISABLED" or _seal(reg)!=reg or type(reg["records"]) is not list or len(reg["records"])>MAX_RECORDS):
        raise ValueError("Register identity")
    acks=cb._ledger_valid(ack,s,b,p,now)["records"] if ack is not None else []
    prior=0
    for r in reg["records"]:
        if (type(r) is not dict or set(r)!={"origin","target","brief_id","acknowledged_utc","reservation","started_utc","effect"}
            or type(r["origin"]) is not int or type(r["target"]) is not int
            or not prior<=r["origin"]<r["target"]<=len(s["entries"]) or r["origin"]<1
            or r["target"]!=r["origin"]+1 or r["effect"]!="READ_ONLY_FOLLOWUP"):
            raise ValueError("Link identity")
        base=cb._prefix(s,r["origin"]);target=s["entries"][r["target"]-1]
        matched=[a for a in acks if a["attempt"]==r["origin"] and a["brief_id"]==r["brief_id"] and a["acknowledged_utc"]==r["acknowledged_utc"]]
        if (len(matched)!=1 or base["brief_id"]!=r["brief_id"] or target["reservation"]!=r["reservation"] or target["started_utc"]!=r["started_utc"]
            or not _stamp(r["acknowledged_utc"])<=_stamp(r["started_utc"])<_stamp(base["display_until_utc"])):
            raise ValueError("Exact acknowledgment or reservation mismatch")
        prior=r["target"]
    return reg
def _source(s,b,p,clock,access,source_tests_ok,brief_tests_ok,tests_ok):
    if tests_ok is not True or not contract(p):raise ValueError("Follow-up tests or contract")
    return cb._source(s,b,p,clock,access,source_tests_ok,brief_tests_ok)
def session_tag(s,b,p,*,clock=selection.z.now_utc,access=lambda:False,source_tests_ok=False,brief_tests_ok=False,tests_ok=False):
    try:
        _,v=_source(s,b,p,clock,access,source_tests_ok,brief_tests_ok,tests_ok)
        return _tag(s,b,p) if v is not None else None
    except Exception:return None
def _compare(s,r):
    a,b=cb._prefix(s,r["origin"]),cb._prefix(s,r["target"])
    fields=mon._changes(s["entries"][r["origin"]-1],s["entries"][r["target"]-1])
    def by_key(x):return {daily._key(q):q for key in ("queue","waiting","other") for q in x[key]}
    aa,bb=by_key(a),by_key(b);rows=[]
    for q in fields["rows"]:
        key=daily._key(q);old,new=aa[key]["reasons"],bb[key]["reasons"]
        rows.append(dict(q,prior_reasons=old,reasons=new,new_reasons=[k for k in new if k not in old],
            absent_reasons=[k for k in old if k not in new]))
    if len(rows)!=17 or sum(q["lanes"] for q in rows)!=162 or fields["gap"]!=0:raise ValueError("Exact coverage")
    return dict(origin=a["attempt"],target=b["attempt"],origin_utc=a["observed_utc"],target_utc=b["observed_utc"],
        target_until_utc=b["display_until_utc"],origin_advisory=a["advisory"],target_advisory=b["advisory"],
        scopes=17,lanes=162,rows=rows,changed_scopes=sum(q["state"]!="UNCHANGED" or q["prior_reasons"]!=q["reasons"] for q in rows),
        field_changed_scopes=fields["changed_scopes"],revision_advances=fields["revision_advances"],revision_decreases=fields["revision_decreases"],
        new_reason_scopes=sum(bool(q["new_reasons"]) for q in rows),absent_reason_scopes=sum(bool(q["absent_reasons"]) for q in rows),
        prior_inspection=a["inspection_scopes"],inspection=b["inspection_scopes"],prior_summary=a["summary"],summary=b["summary"])
def _empty(state="WITHHELD"):
    return dict(state=state,monitor_state="NOT AVAILABLE",attempts=0,verified=0,expires_utc=None,origin=None,identity=None,
        can_capture=False,records=[],result="NOT CAPTURED",comparison=None,latest_link=None,execution="DISABLED")
def inspect(s,ack,reg,b,p,*,clock=selection.z.now_utc,access=lambda:False,source_tests_ok=False,brief_tests_ok=False,tests_ok=False):
    out=_empty()
    if not runtime._allowed(access) or not contract(p):return out
    if tests_ok is not True:return _empty("TESTS REQUIRED")
    if source_tests_ok is not True:return _empty("MONITOR TESTS REQUIRED")
    if brief_tests_ok is not True:return _empty("BRIEFING TESTS REQUIRED")
    try:
        now,m=_source(s,b,p,clock,access,source_tests_ok,brief_tests_ok,tests_ok)
        if m is None:return _empty("NO MONITOR")
        if ack is not None:cb._ledger_valid(ack,s,b,p,now)
        records=deepcopy(_validate(reg,s,ack,b,p,now)["records"]) if reg is not None else []
        history=[];cmp=None;result="NOT CAPTURED";last_link=None
        for r in records:
            e=s["entries"][r["target"]-1];status=e["status"]
            current=status=="VERIFIED" and r["target"]==m["attempts"] and m["latest"]=="VERIFIED"
            status=("VERIFIED" if current else "HISTORICAL") if status=="VERIFIED" else "INTERRUPTED" if status=="RESERVED" else "WITHHELD"
            history.append(dict(origin=r["origin"],target=r["target"],started_utc=r["started_utc"],finished_utc=e["finished_utc"],status=status,reason=e["reason"]))
        if records:
            r=records[-1];last_link=history[-1];result=last_link["status"]
            if result in ("VERIFIED","HISTORICAL"):cmp=_compare(s,r)
        v=cb.inspect(s,ack,b,p,clock=lambda:now,access=access,source_tests_ok=True,tests_ok=True)
        origin=v["brief"]
        if m["state"]=="LIMIT REACHED":state="LIMIT REACHED"
        elif not m["can_capture"]:state=m["state"]
        elif m["latest"]!="VERIFIED":state="FRESH CAPTURE REQUIRED"
        elif not v["acknowledged"]:state="ACKNOWLEDGMENT REQUIRED"
        elif len(records)>=MAX_RECORDS:state="LIMIT REACHED"
        elif any(r["origin"]==origin["attempt"] for r in records):state="ALREADY LINKED"
        else:state="READY"
        identity=risk.digest(dict(policy=POLICY_ID,brief=v["identity"],session=s["digest"],register=reg["digest"] if reg else None)) if state=="READY" else None
        if not runtime._allowed(access):return out
        return dict(out,state=state,monitor_state=m["state"],attempts=m["attempts"],verified=m["verified"],expires_utc=m["expires_utc"],
            origin=origin,identity=identity,can_capture=state=="READY",records=history,result=result,comparison=cmp,latest_link=last_link)
    except Exception:return out
def reserve(s,ack,reg,b,p,expected_id,**kw):
    unchanged=dict(session=s,register=reg,ticket=None)
    try:
        v=inspect(s,ack,reg,b,p,**kw)
        if not v["can_capture"] or expected_id!=v["identity"]:return unchanged
        clock,access=kw["clock"],kw["access"]
        x=mon.reserve(s,b,p,clock=clock,access=access,tests_ok=True)
        if x["ticket"] is None:return unchanged
        nxt=x["session"];target=nxt["entries"][-1];origin=v["origin"]
        if _stamp(target["started_utc"])>=_stamp(origin["display_until_utc"]):return unchanged
        a=next(a for a in ack["records"] if a["brief_id"]==origin["brief_id"])
        nr=deepcopy(reg) if reg is not None else _new(s,b,p)
        nr["records"].append(dict(origin=origin["attempt"],target=target["attempt"],brief_id=a["brief_id"],acknowledged_utc=a["acknowledged_utc"],
            reservation=target["reservation"],started_utc=target["started_utc"],effect="READ_ONLY_FOLLOWUP"))
        nr=_validate(_seal(nr),nxt,ack,b,p,_at(clock))
        if not runtime._allowed(access):return unchanged
        return dict(session=nxt,register=nr,ticket=x["ticket"])
    except Exception:return unchanged
def complete(s,ack,reg,ticket,b,p,*,fetch,clock=selection.z.now_utc,access=lambda:False,source_tests_ok=False,brief_tests_ok=False,tests_ok=False):
    now,_=_source(s,b,p,clock,access,source_tests_ok,brief_tests_ok,tests_ok)
    r=_validate(reg,s,ack,b,p,now)["records"][-1]
    e=s["entries"][-1]
    if r["target"]!=e["attempt"] or e["status"]!="RESERVED" or risk.digest(ticket)!=r["reservation"]:raise ValueError("Exact reservation required")
    return mon.complete(s,ticket,b,p,fetch=fetch,clock=clock,access=access,tests_ok=True)

def self_test(profile):
    from datetime import timedelta
    checks=[]
    def check(label,fn):
        try:ok=fn() is True
        except Exception:ok=False
        checks.append(dict(label=label,status="PASS" if ok else "FAIL"))
    def rejects(fn):
        try:fn()
        except Exception:return True
        return False
    g,at=daily.release.cp.readiness.integrated._load("genesis")
    fresh=daily.release.cp.planner._fresh_fixture;b="followup-fixture";reads=[]
    def t(n):return at+timedelta(seconds=n)
    def mk(n):return dict(clock=lambda:t(n),access=lambda:True,tests_ok=True)
    def kw(n=0,**ex):return dict(dict(clock=lambda:t(n),access=lambda:True,source_tests_ok=True,brief_tests_ok=True,tests_ok=True),**ex)
    def read(n):reads.append(n);return fresh(g,at,t(n))
    def capture(s,n):
        r=mon.reserve(s,b,profile,**mk(n))
        return mon.complete(r["session"],r["ticket"],b,profile,fetch=lambda:read(n),**mk(n))
    def v(s,ack=None,reg=None,n=0,bind=b,**ex):return inspect(s,ack,reg,bind,profile,**kw(n,**ex))
    def acknowledge(s,n=0,prev=None):
        opts=dict(clock=lambda:t(n),access=lambda:True,source_tests_ok=True,tests_ok=True)
        x=cb.inspect(s,prev,b,profile,**opts)
        return cb.acknowledge(s,prev,b,profile,x["identity"],True,**opts)["register"]
    def res(s,a,r=None,n=0,ident=None,**ex):return reserve(s,a,r,b,profile,ident if ident is not None else v(s,a,r,n)["identity"],**kw(n,**ex))
    def finish(r,a,n,fetch=None,**ex):return complete(r["session"],a,r["register"],r["ticket"],b,profile,fetch=fetch or (lambda:read(n)),**kw(n,**ex))
    start=mon.new(b,profile,**mk(0));first=capture(start,0);ack=acknowledge(first)
    before=deepcopy((first,ack));n=len(reads)
    check("Pinned Step263 and monitor contract",lambda:contract(profile))
    check("No monitor no follow-up",lambda:v(None)["state"]=="NO MONITOR")
    check("Monitor tests required",lambda:v(first,ack,source_tests_ok=False)["state"]=="MONITOR TESTS REQUIRED")
    check("Briefing tests required",lambda:v(first,ack,brief_tests_ok=False)["state"]=="BRIEFING TESTS REQUIRED")
    check("Follow-up tests required",lambda:v(first,ack,tests_ok=False)["state"]=="TESTS REQUIRED")
    check("No capture without observation",lambda:v(start)["state"]=="FRESH CAPTURE REQUIRED")
    check("Acknowledgment required",lambda:v(first)["state"]=="ACKNOWLEDGMENT REQUIRED" and res(first,None)["ticket"] is None)
    check("Exact acknowledged origin ready",lambda:v(first,ack)["state"]=="READY" and v(first,ack)["origin"]["attempt"]==1)
    check("Wrong binding withheld",lambda:v(first,ack,bind="other")["state"]=="WITHHELD")
    check("Revoked access withheld",lambda:v(first,ack,access=lambda:False)["state"]=="WITHHELD")
    check("Stale click rejected",lambda:res(first,ack,ident="stale")["ticket"] is None)
    check("Original window expires",lambda:res(first,ack,n=181)["ticket"] is None)
    check("Inspect and blocked clicks have no reads or mutation",lambda:len(reads)==n and (first,ack)==before)
    r=res(first,ack,n=1);s=r["session"];reg=r["register"]
    check("Reserve next shared attempt before read",lambda:s["entries"][-1]["status"]=="RESERVED" and len(s["entries"])==2 and len(reads)==n)
    check("One exact link, no ticket persisted",lambda:len(reg["records"])==1 and reg["records"][0]["origin"]==1 and reg["records"][0]["target"]==2 and "nonce" not in str(reg))
    check("Interrupted reservation cannot retry",lambda:v(s,ack,reg,1)["result"]=="INTERRUPTED" and res(s,ack,reg,1)["ticket"] is None)
    second=finish(r,ack,1);x=v(second,ack,reg,1);c=x["comparison"]
    check("Exactly one read and complete shared attempt",lambda:len(reads)==n+1 and second["entries"][-1]["status"]=="VERIFIED")
    check("Full exact follow-up coverage",lambda:x["result"]=="VERIFIED" and c["scopes"]==17 and c["lanes"]==162 and len(c["rows"])==17)
    check("Unchanged fixture exact comparison",lambda:c["changed_scopes"]==0 and c["revision_advances"]==0 and c["revision_decreases"]==0)
    check("Unknown overdue preserved",lambda:all(q["overdue_delta"] is None for q in c["rows"] if q["overdue"] is None or q["prior_overdue"] is None))
    check("Original acknowledgement not mutated or transferred",lambda:ack==before[1] and x["state"]=="ACKNOWLEDGMENT REQUIRED")
    check("Completed ticket rejected",lambda:rejects(lambda:complete(second,ack,reg,r["ticket"],b,profile,fetch=lambda:read(2),**kw(2))))
    check("Mismatched ticket rejected",lambda:rejects(lambda:complete(s,ack,reg,dict(r["ticket"],nonce="0"*64),b,profile,fetch=lambda:read(2),**kw(2))))
    check("Revoked completion rejected",lambda:rejects(lambda:finish(r,ack,1,access=lambda:False)))
    check("No additional calls on rejection",lambda:len(reads)==n+1)
    check("Expired result explicitly historical",lambda:v(second,ack,reg,183)["result"]=="HISTORICAL" and not v(second,ack,reg,183)["can_capture"])
    bad=deepcopy(reg);bad["records"][0]["reservation"]="0"*64;bad=_seal(bad)
    check("Resealed forged reservation rejected",lambda:v(second,ack,bad,1)["state"]=="WITHHELD")
    bad=deepcopy(reg);bad["records"][0]["acknowledged_utc"]=t(1).isoformat();bad=_seal(bad)
    check("Resealed forged acknowledgment rejected",lambda:v(second,ack,bad,1)["state"]=="WITHHELD")
    bad=deepcopy(reg);bad["records"][0]["effect"]="REPAIRED";bad=_seal(bad)
    check("No forged repair authority",lambda:v(second,ack,bad,1)["state"]=="WITHHELD")
    check("Missing acknowledgement ledger with link withheld",lambda:v(second,None,reg,1)["state"]=="WITHHELD")
    check("New monitor session never reuses link",lambda:v(mon.new(b,profile,**mk(2)),None,reg,2)["state"]=="WITHHELD")
    a2=acknowledge(second,1,ack);r2=res(second,a2,reg,2)
    check("Fresh acknowledgment can link successive attempt",lambda:len(r2["register"]["records"])==2 and r2["register"]["records"][-1]["target"]==3)
    fail=finish(r2,a2,2,lambda:(_ for _ in ()).throw(ValueError("fixture unavailable")))
    y=v(fail,a2,r2["register"],2)
    check("Failed follow-up consumed and no comparison",lambda:y["result"]=="WITHHELD" and y["comparison"] is None and y["attempts"]==3 and not y["can_capture"])
    check("Stop preserves historical link without current authority",lambda:v(mon.stop(second,b,profile,**mk(2)),ack,reg,2)["result"]=="HISTORICAL")
    third=capture(second,2)
    check("Unlinked newer capture makes prior result historical",lambda:v(third,ack,reg,2)["result"]=="HISTORICAL")
    wait=cb._fixture_wait(first,b,profile);wa=acknowledge(wait);wr=res(wait,wa,n=1)
    check("Wait acknowledgement also supports optional follow-up",lambda:wr["ticket"] is not None and v(wait,wa)["origin"]["advisory"]=="WAIT")
    changed=finish(wr,wa,1);ch=v(changed,wa,wr["register"],1)["comparison"]
    check("Changed exact scope evidence and new reasons reported",lambda:ch["changed_scopes"]>0 and ch["new_reason_scopes"]>0 and ch["inspection"]>ch["prior_inspection"])
    # Synthetic test-only revision decrease. All source snapshots revalidated.
    raised=deepcopy(wait);snap=raised["entries"][-1]["snapshot"];snap["scopes"][0]["revision"]=9;raised["entries"][-1]["snapshot"]=_seal(snap);raised=mon._validate(_seal(raised),b,profile)
    ra=acknowledge(raised);rr=res(raised,ra,n=1);lower=cb._fixture_wait(finish(rr,ra,1),b,profile)
    cc=v(lower,ra,rr["register"],1)["comparison"]
    check("Revision decrease is inspection evidence not diagnosis",lambda:cc["revision_decreases"]>0 and any("REVISION_DECREASE" in q["new_reasons"] for q in cc["rows"]))
    capped=third
    for i in range(3,10):capped=capture(capped,i)
    ca=acknowledge(capped,9,ack)
    check("Existing shared ten-attempt cap enforced",lambda:v(capped,ca,reg,9)["state"]=="LIMIT REACHED" and res(capped,ca,reg,9)["ticket"] is None)
    check("No raw account or execution authority in results",lambda:g["ref"] not in str(x) and b not in str(x) and x["execution"]=="DISABLED")
    return checks
SELF_TEST_COUNT=40
