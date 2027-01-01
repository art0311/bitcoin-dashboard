"""Step265: one supervised console over Step262/263/264 shared state.
Only manual captures perform one existing verified source read. No private
session, extra attempt budget, auto acknowledgment, polling, retry, repair,
scheduler action, review write, model request or order.
"""
from copy import deepcopy
import strategy_virtual_agent_capture_followup as fu

cb,mon,daily,risk,runtime,selection=fu.cb,fu.mon,fu.daily,fu.risk,fu.runtime,fu.selection
VIEW="Supervised capture workflow"
VERSION="STEP265_SUPERVISED_CAPTURE_WORKFLOW_V1"
PINNED_FOLLOWUP="362e29ab55885dfab00b8d7a1176375753f77af6f60905de7d64381844f5f815"
ACTIONS=("START","CAPTURE","ACKNOWLEDGE","FOLLOWUP","STOP")
STAGES={
    "TESTS":"OFFLINE TESTS REQUIRED","WITHHELD":"WORKFLOW WITHHELD",
    "START":"SESSION NOT ACTIVE","CAPTURE":"CAPTURE REQUIRED","ACKNOWLEDGE":"ACKNOWLEDGMENT REQUIRED",
    "FOLLOWUP":"FOLLOW-UP READY","INTERRUPTED":"CAPTURE INTERRUPTED","LIMIT":"SHARED LIMIT REACHED",
}
def _policy():
    return risk.digest(dict(version=VERSION,followup=PINNED_FOLLOWUP,actions=ACTIONS,stages=STAGES,
        limits=(mon.MAX_ATTEMPTS,mon.SESSION_SECONDS,cb.MAX_RECORDS,fu.MAX_RECORDS),execution="DISABLED",
        authority="MANUAL_SHARED_CAPTURE_ACKNOWLEDGMENT_AND_LINK_ONLY"))
POLICY_ID=_policy()
def contract(profile):
    try:return _policy()==POLICY_ID and fu.POLICY_ID==PINNED_FOLLOWUP and fu.contract(profile)
    except Exception:return False
def _empty(stage="WITHHELD"):
    return dict(stage=stage,actions=[],identity=None,monitor_state="NOT AVAILABLE",latest="NOT OBSERVED",
        attempts=0,verified=0,expires_utc=None,brief=None,acknowledged=False,ack_count=0,followup=None,history=[],execution="DISABLED")
def _opts(clock,access):
    return dict(clock=clock,access=access,tests_ok=True)
def _validated(s,a,r,b,p,clock,access):
    now=fu._at(clock);opts=_opts(lambda:now,access)
    m=mon.inspect(s,b,p,**opts)
    if m["state"] in ("WITHHELD","TESTS REQUIRED"):raise ValueError("Monitor invalid")
    if s is None:
        if a is not None or r is not None:raise ValueError("Unbound records")
    else:
        mon._bound(s,b,p,lambda:now,access,True)
        if a is not None:cb._ledger_valid(a,s,b,p,now)
        if r is not None:fu._validate(r,s,a,b,p,now)
    return now,m
def inspect(s,a,r,b,p,*,clock=selection.z.now_utc,access=lambda:False,tests_ok=False,monitor_ok=False,brief_ok=False,followup_ok=False):
    out=_empty()
    if not runtime._allowed(access) or not contract(p):return out
    if not all(x is True for x in (tests_ok,monitor_ok,brief_ok,followup_ok)):return _empty("TESTS")
    try:
        now,m=_validated(s,a,r,b,p,clock,access)
        opts=_opts(lambda:now,access)
        q=cb.inspect(s,a,b,p,source_tests_ok=True,**opts)
        f=fu.inspect(s,a,r,b,p,source_tests_ok=True,brief_tests_ok=True,**opts)
        # A failed read may legitimately be the latest WITHHELD observation,
        # but an invalid register or unavailable follow-up context is distinct.
        if (q["state"]=="WITHHELD" and m["latest"]!="WITHHELD") or q["register"]=="WITHHELD" or f["state"]=="WITHHELD":
            raise ValueError("Shared state")
        if q["attempts"]!=m["attempts"] or f["attempts"]!=m["attempts"]:raise ValueError("Shared attempt count")
        brief=q["brief"];actions=["STOP"] if m["can_stop"] else []
        if m["state"]=="INTERRUPTED":stage="INTERRUPTED"
        elif m["latest"]=="VERIFIED" and brief is not None and not q["acknowledged"] and q["can_ack"]:
            stage="ACKNOWLEDGE";actions.append("ACKNOWLEDGE")
        elif m["state"]=="LIMIT REACHED":
            stage="LIMIT"
            if m["can_start"]:actions.append("START")
        elif m["can_start"]:stage="START";actions.append("START")
        elif m["can_capture"] and m["latest"]!="VERIFIED":stage="CAPTURE";actions.append("CAPTURE")
        elif f["can_capture"] and q["acknowledged"]:stage="FOLLOWUP";actions.append("FOLLOWUP")
        else:stage="WITHHELD"
        v=dict(out,stage=stage,actions=actions,monitor_state=m["state"],latest=m["latest"],attempts=m["attempts"],verified=m["verified"],
            expires_utc=m["expires_utc"],brief=brief,acknowledged=q["acknowledged"],ack_count=len(q["records"]),
            followup=f,history=q["history"])
        def dig(x):return x["digest"] if x is not None else None
        v["identity"]=risk.digest(dict(policy=POLICY_ID,binding=b,profile=risk.digest(p),source=dig(s),ack=dig(a),links=dig(r),stage=stage,actions=actions,
            monitor=m["identity"],brief=q["identity"],followup=f["identity"]))
        return v if runtime._allowed(access) else out
    except Exception:return out
def _allowed(s,a,r,b,p,expected,action,kw):
    v=inspect(s,a,r,b,p,**kw)
    return v if expected is not None and v["identity"]==expected and action in v["actions"] else None
def local_action(s,a,r,b,p,expected,action,consent,**kw):
    unchanged=dict(session=s,ack=a,register=r,changed=False)
    if consent is not True or action not in ("START","ACKNOWLEDGE","STOP"):return unchanged
    try:
        if not _allowed(s,a,r,b,p,expected,action,kw):return unchanged
        clock,access=kw["clock"],kw["access"];opts=_opts(clock,access)
        if action=="START":
            # Restart only after validated can_start; reset old local registers
            # together with the new session, preserving prerequisite test flags.
            now,m=_validated(s,a,r,b,p,clock,access)
            if not m["can_start"]:return unchanged
            nxt=mon.new(b,p,**opts)
            return dict(session=nxt,ack=None,register=None,changed=True) if nxt is not None and runtime._allowed(access) else unchanged
        if action=="STOP":
            nxt=mon.stop(s,b,p,**opts)
            return dict(unchanged,session=nxt,changed=nxt!=s)
        q=cb.inspect(s,a,b,p,source_tests_ok=True,**opts)
        ans=cb.acknowledge(s,a,b,p,q["identity"],True,source_tests_ok=True,**opts)
        return dict(unchanged,ack=ans["register"],changed=ans["recorded"])
    except Exception:return unchanged
def reserve(s,a,r,b,p,expected,action,consent,**kw):
    unchanged=dict(session=s,ack=a,register=r,ticket=None,mode=None)
    if consent is not True or action not in ("CAPTURE","FOLLOWUP"):return unchanged
    try:
        if not _allowed(s,a,r,b,p,expected,action,kw):return unchanged
        opts=_opts(kw["clock"],kw["access"])
        if action=="CAPTURE":
            # No bypass of the acknowledgment by a stale direct capture.
            now,m=_validated(s,a,r,b,p,kw["clock"],kw["access"])
            if m["latest"]=="VERIFIED" or not m["can_capture"]:return unchanged
            x=mon.reserve(s,b,p,**opts)
            return dict(unchanged,session=x["session"],ticket=x["ticket"],mode=action) if x["ticket"] is not None else unchanged
        f=fu.inspect(s,a,r,b,p,source_tests_ok=True,brief_tests_ok=True,**opts)
        x=fu.reserve(s,a,r,b,p,f["identity"],source_tests_ok=True,brief_tests_ok=True,**opts)
        return dict(unchanged,session=x["session"],register=x["register"],ticket=x["ticket"],mode=action) if x["ticket"] is not None else unchanged
    except Exception:return unchanged
def complete(s,a,r,ticket,mode,b,p,*,fetch,clock=selection.z.now_utc,access=lambda:False,tests_ok=False,monitor_ok=False,brief_ok=False,followup_ok=False):
    if not all(x is True for x in (tests_ok,monitor_ok,brief_ok,followup_ok)) or not contract(p):raise ValueError("Prerequisites")
    now,m=_validated(s,a,r,b,p,clock,access)
    if m["state"]!="INTERRUPTED" and m["state"]!="EXPIRED":raise ValueError("No pending reservation")
    e=s["entries"][-1]
    if e["status"]!="RESERVED" or risk.digest(ticket)!=e["reservation"]:raise ValueError("Exact reservation")
    linked=r is not None and any(z["target"]==e["attempt"] and z["reservation"]==e["reservation"] for z in r["records"])
    opts=_opts(clock,access)
    if mode=="FOLLOWUP" and linked:return fu.complete(s,a,r,ticket,b,p,fetch=fetch,source_tests_ok=True,brief_tests_ok=True,**opts)
    if mode=="CAPTURE" and not linked:return mon.complete(s,ticket,b,p,fetch=fetch,**opts)
    raise ValueError("Reservation mode mismatch")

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
    g,at=daily.release.cp.readiness.integrated._load("genesis");fresh=daily.release.cp.planner._fresh_fixture;b="supervised-capture-fixture";reads=[]
    def t(n):return at+timedelta(seconds=n)
    def kw(n=0,**extra):return dict(dict(clock=lambda:t(n),access=lambda:True,tests_ok=True,monitor_ok=True,brief_ok=True,followup_ok=True),**extra)
    def read(n):reads.append(n);return fresh(g,at,t(n))
    def v(s,a=None,r=None,n=0,bind=b,**extra):return inspect(s,a,r,bind,profile,**kw(n,**extra))
    def loc(s,a=None,r=None,n=0,action="START",consent=True,ident=None,**extra):
        return local_action(s,a,r,b,profile,v(s,a,r,n)["identity"] if ident is None else ident,action,consent,**kw(n,**extra))
    def res(s,a=None,r=None,n=0,action="CAPTURE",consent=True,ident=None,**extra):
        return reserve(s,a,r,b,profile,v(s,a,r,n)["identity"] if ident is None else ident,action,consent,**kw(n,**extra))
    def finish(x,n,fetch=None,mode=None,**extra):
        return complete(x["session"],x["ack"],x["register"],x["ticket"],mode or x["mode"],b,profile,fetch=fetch or (lambda:read(n)),**kw(n,**extra))
    check("Pinned Step264 and transitive contracts",lambda:contract(profile))
    check("No session offers explicit start only",lambda:v(None)["stage"]=="START" and v(None)["actions"]==["START"])
    check("Own tests required",lambda:v(None,tests_ok=False)["stage"]=="TESTS")
    check("Monitor tests required",lambda:v(None,monitor_ok=False)["stage"]=="TESTS")
    check("Briefing tests required",lambda:v(None,brief_ok=False)["stage"]=="TESTS")
    check("Follow-up tests required",lambda:v(None,followup_ok=False)["stage"]=="TESTS")
    check("Locked desk withholds",lambda:v(None,access=lambda:False)["stage"]=="WITHHELD")
    check("Explicit start consent",lambda:not loc(None,consent=False)["changed"])
    check("Stale start identity rejected",lambda:not loc(None,ident="stale")["changed"])
    check("No source read in inspection or local start",lambda:len(reads)==0)
    started=loc(None);s=started["session"]
    check("Create only one existing monitor session",lambda:started["changed"] and v(s)["stage"]=="CAPTURE" and s["version"]==mon.VERSION and not loc(s)["changed"])
    check("Wrong binding withheld",lambda:v(s,bind="foreign")["stage"]=="WITHHELD")
    check("Explicit capture consent required",lambda:res(s,consent=False)["ticket"] is None)
    check("Stale capture identity rejected",lambda:res(s,ident="stale")["ticket"] is None)
    x=res(s)
    check("First reservation consumes shared attempt before source read",lambda:x["mode"]=="CAPTURE" and x["session"]["entries"][-1]["status"]=="RESERVED" and len(reads)==0)
    check("Interrupted reservation disallows another read",lambda:v(x["session"])["stage"]=="INTERRUPTED" and res(x["session"])["ticket"] is None)
    check("Wrong completion mode rejected",lambda:rejects(lambda:finish(x,0,mode="FOLLOWUP")))
    first=finish(x,0);z=v(first)
    check("First capture verified with full scope roster",lambda:len(reads)==1 and z["brief"]["summary"]["scopes"]==17 and z["brief"]["summary"]["lanes"]==162)
    check("Verified observation requires acknowledgment",lambda:z["stage"]=="ACKNOWLEDGE" and "FOLLOWUP" not in z["actions"] and res(first,action="FOLLOWUP")["ticket"] is None)
    check("Cannot bypass acknowledgment by ordinary capture",lambda:res(first)["ticket"] is None)
    check("No auto acknowledgment",lambda:z["ack_count"]==0 and not z["acknowledged"])
    check("Explicit acknowledgement allowed only for exact current briefing",lambda:not loc(first,action="ACKNOWLEDGE",consent=False)["changed"] and not loc(first,action="ACKNOWLEDGE",ident="old")["changed"])
    aa=loc(first,action="ACKNOWLEDGE");a=aa["ack"]
    check("Shared Step263 acknowledgment, no source modification or read",lambda:aa["changed"] and aa["session"]==first and len(reads)==1 and v(first,a)["ack_count"]==1)
    check("Duplicate acknowledgment blocked",lambda:not loc(first,a,action="ACKNOWLEDGE")["changed"])
    check("Acknowledged observation enables linked followup only",lambda:v(first,a)["stage"]=="FOLLOWUP" and res(first,a)["ticket"] is None)
    check("Expired briefing never authorizes a link",lambda:v(first,a,n=181)["stage"]=="CAPTURE" and res(first,a,n=181,action="FOLLOWUP")["ticket"] is None)
    before=deepcopy((first,a));y=res(first,a,n=1,action="FOLLOWUP")
    check("One exact next reservation in shared Step264 register",lambda:y["mode"]=="FOLLOWUP" and y["register"]["records"][0]["target"]==2 and len(y["session"]["entries"])==2 and (first,a)==before and len(reads)==1)
    check("Cannot complete linked followup as ordinary capture",lambda:rejects(lambda:finish(y,1,mode="CAPTURE")))
    second=finish(y,1);r=y["register"];z=v(second,a,r,1)
    check("Followup verified across full roster with one read",lambda:len(reads)==2 and z["followup"]["result"]=="VERIFIED" and z["followup"]["comparison"]["scopes"]==17 and z["followup"]["comparison"]["lanes"]==162)
    check("Unchanged exact evidence and no authority",lambda:z["followup"]["comparison"]["changed_scopes"]==0 and z["execution"]=="DISABLED")
    check("Followup needs separate new acknowledgment",lambda:z["stage"]=="ACKNOWLEDGE" and z["ack_count"]==1 and not z["acknowledged"])
    check("Earlier click cannot reserve same observation again",lambda:res(second,a,r,n=1,action="FOLLOWUP",ident=v(first,a)["identity"])["ticket"] is None)
    check("Completed ticket cannot be replayed",lambda:rejects(lambda:finish(dict(y,session=second),1)))
    check("Expired result strictly historical",lambda:v(second,a,r,182)["followup"]["result"]=="HISTORICAL" and v(second,a,r,182)["stage"]=="CAPTURE")
    bad=deepcopy(r);bad["records"][0]["target"]=9;bad=fu._seal(bad)
    check("Resealed corrupt link blocks workflow",lambda:v(second,a,bad,1)["stage"]=="WITHHELD")
    check("Missing original acknowledgment with link blocked",lambda:v(second,None,r,1)["stage"]=="WITHHELD")
    a2=loc(second,a,r,1,"ACKNOWLEDGE")["ack"]
    rr=res(second,a2,r,2,"FOLLOWUP");failed=finish(rr,2,lambda:(_ for _ in ()).throw(ValueError("failed fixture")))
    f=v(failed,a2,rr["register"],2)
    check("Failed followup consumed, no stale comparison",lambda:f["attempts"]==3 and f["stage"]=="CAPTURE" and f["followup"]["result"]=="WITHHELD" and f["followup"]["comparison"] is None)
    check("Fresh explicit unlinked capture after failure allowed, not a retry",lambda:res(failed,a2,rr["register"],3)["ticket"] is not None and res(failed,a2,rr["register"],3,action="FOLLOWUP")["ticket"] is None)
    stopped=loc(second,a,r,2,"STOP")
    check("Stop does not clear historical evidence or grant authority",lambda:stopped["changed"] and stopped["ack"]==a and stopped["register"]==r and v(stopped["session"],a,r,2)["followup"]["result"]=="HISTORICAL")
    restart=loc(stopped["session"],a,r,3)
    check("Explicit new session clears both shared local registers",lambda:restart["changed"] and restart["ack"] is None and restart["register"] is None and len(restart["session"]["entries"])==0)
    check("Historical records cannot transfer across sessions",lambda:v(restart["session"],a,r,3)["stage"]=="WITHHELD")
    intr=loc(y["session"],a,r,2,"STOP")
    check("Stopping interrupted reservation preserves consumed attempt",lambda:intr["changed"] and intr["session"]["entries"][-1]["status"]=="WITHHELD" and len(intr["session"]["entries"])==2)
    check("Render exposes no raw source identity or account binding",lambda:b not in str(z) and g["ref"] not in str(z))
    return checks
SELF_TEST_COUNT=43
