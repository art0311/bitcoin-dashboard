"""Step254: manual bounded research checkpoint, in one independent local session.

One explicitly requested read-only observation, deterministic interpretation,
explicit local acknowledgment and optional navigation. No automatic retry,
background poll, AI request, research review, strategy selection or order.
"""
from __future__ import annotations
from copy import deepcopy
from datetime import timedelta
import strategy_virtual_agent_workflow_coordination as co

br,monitor,planner,risk,selection,readiness,wb,runtime=co.br,co.monitor,co.planner,co.risk,co.selection,co.readiness,co.wb,co.runtime
VIEW="Supervised research checkpoint"
VERSION="STEP254_SUPERVISED_RESEARCH_CHECKPOINT_V1"
PINNED_COORDINATION="3d65986f400b7a7eb16e71acce5d90b95b77debe91229d26f76dd08579e18387"
def _policy():
    return risk.digest(dict(version=VERSION,coordination=PINNED_COORDINATION,attempts=monitor.MAX_ATTEMPTS,
        seconds=monitor.SESSION_SECONDS,authority="MANUAL_READ_AND_LOCAL_ACK_ONLY",execution="DISABLED"))
POLICY_ID=_policy()
def contract(profile):
    try:return _policy()==POLICY_ID and co.POLICY_ID==PINNED_COORDINATION and co.contract(profile)
    except Exception:return False
def _seal(m,l):
    return br._seal(dict(version=VERSION,policy_id=POLICY_ID,monitor=m,ledger=l,execution="DISABLED"))
def _validate(s,binding,profile,clock,access):
    if (type(s) is not dict or set(s)!={"version","policy_id","monitor","ledger","execution","digest"}
        or s["version"]!=VERSION or s["policy_id"]!=POLICY_ID or s["execution"]!="DISABLED"
        or _seal(s["monitor"],s["ledger"])!=s):raise ValueError("Checkpoint identity")
    m=monitor.inspect(s["monitor"],binding,profile,clock=clock,access=access)
    b=br.inspect(s["monitor"],s["ledger"],binding,profile,clock=clock,access=access)
    if not m["valid"] or s["monitor"] is None or not b["valid"] or b["ledger_state"]!="READY":
        raise ValueError("Checkpoint monitor or acknowledgment identity")
    return m,b

def inspect(s,binding,profile,*,clock=selection.z.now_utc,access=lambda:False,plan=None,planner_available=True):
    out=dict(valid=False,state="WITHHELD",can_start=False,can_stop=False,can_capture=False,can_ack=False,
        state_id=None,attempts=0,verified=0,ack_count=0,expires_utc=None,brief=None,acknowledged=False,advisory=None,
        history=[],execution="DISABLED")
    try:
        if not contract(profile) or not runtime._allowed(access):return out
        now=br._at(clock);args=dict(clock=lambda:now,access=access)
        if s is None:return dict(out,valid=True,state="NOT INITIALIZED",can_start=True)
        m,b=_validate(s,binding,profile,**args)
        fresh=b["state"]=="VERIFIED";pending=fresh and not b["acknowledged"]
        advisory=co.inspect(s["monitor"],s["ledger"],plan,binding,profile,**args,briefing_tests_ok=True,planner_available=planner_available)
        if not advisory["valid"] or not runtime._allowed(access):return out
        return dict(out,valid=True,state=m["state"],can_start=m["can_start"] and not pending,
            can_stop=m["can_stop"],can_capture=m["can_capture"] and not pending,can_ack=b["can_ack"],
            state_id=s["digest"],attempts=m["attempts"],verified=m["verified"],ack_count=len(b["receipts"]),
            expires_utc=m["expires_utc"],brief=deepcopy(b["brief"]) if fresh else None,
            acknowledged=fresh and b["acknowledged"],advisory=advisory,history=deepcopy(b["history"]))
    except Exception:return out

def start(s,expected,binding,profile,*,clock=selection.z.now_utc,access=lambda:False):
    v=inspect(s,binding,profile,clock=clock,access=access)
    if not v["can_start"] or v["state_id"]!=expected:return s
    m=monitor.new(binding,profile,clock=clock,access=access)
    l=br.new_ledger(m,binding,profile,clock=clock,access=access)
    return _seal(m,l) if m is not None and l is not None and runtime._allowed(access) else s

def reserve(s,expected,binding,profile,*,clock=selection.z.now_utc,access=lambda:False):
    v=inspect(s,binding,profile,clock=clock,access=access)
    if not v["can_capture"] or v["state_id"]!=expected:return dict(state=s,ticket=None)
    r=monitor.reserve(s["monitor"],binding,profile,clock=clock,access=access)
    return dict(state=_seal(r["state"],s["ledger"]),ticket=r["ticket"]) if r["ticket"] else dict(state=s,ticket=None)

def complete(s,ticket,binding,profile,*,fetch,registry_factory,clock=selection.z.now_utc,access=lambda:False):
    # UI persists the reserved state before this call; tickets never survive reruns.
    _validate(s,binding,profile,clock,access)
    m=monitor.complete(s["monitor"],ticket,binding,profile,fetch=fetch,registry_factory=registry_factory,clock=clock,access=access)
    return _seal(m,s["ledger"]) if m is not None and runtime._allowed(access) else None

def acknowledge(s,expected,brief_id,consent,binding,profile,*,clock=selection.z.now_utc,access=lambda:False):
    v=inspect(s,binding,profile,clock=clock,access=access)
    if consent is not True or not v["can_ack"] or v["state_id"]!=expected or v["brief"]["brief_id"]!=brief_id:return s
    r=br.acknowledge(s["monitor"],s["ledger"],binding,profile,brief_id,consent,clock=clock,access=access)
    return _seal(s["monitor"],r["state"]) if r["recorded"] else s

def stop(s,expected,binding,profile,*,clock=selection.z.now_utc,access=lambda:False):
    v=inspect(s,binding,profile,clock=clock,access=access)
    if not v["can_stop"] or v["state_id"]!=expected:return s
    return _seal(monitor.stop(s["monitor"],binding,profile,clock=clock,access=access),s["ledger"])

def navigation(s,expected,advisory_id,binding,profile,*,clock=selection.z.now_utc,access=lambda:False,plan=None,planner_available=True):
    v=inspect(s,binding,profile,clock=clock,access=access,plan=plan,planner_available=planner_available)
    a=v["advisory"]
    if not v["acknowledged"] or v["state_id"]!=expected or not a or a["advisory_id"]!=advisory_id:return None
    if a["advisory"] in ("WAIT","INSPECT_CHANGE"):
        # Recorded changes are inspected in this page, not passed to Step252.
        return co.DESTINATIONS["progress"] if runtime._allowed(access) else None
    if a["destination"]=="planner" and runtime._allowed(access):return co.DESTINATIONS["planner"]
    return None

def self_test(profile):
    checks=[]
    def check(label,fn):
        try:ok=fn() is True
        except Exception:ok=False
        checks.append(dict(label=label,status="PASS" if ok else "FAIL"))
    g,at=readiness.integrated._load("genesis"); binding="checkpoint-fixture";allow=lambda:True
    def time(n):return at+timedelta(seconds=n)
    def kw(n=0,access=allow):return dict(clock=lambda:time(n),access=access)
    reads=[];regs=[]
    def fetch(n):
        reads.append(n);return planner._fresh_fixture(g,at,time(n))
    def registry(n):
        db=wb._FixtureRegistry(g["ref"],time(n));regs.append(db);return db
    def view(s,n=0,**extra):return inspect(s,binding,profile,**dict(kw(n),**extra))
    def init(s=None,n=0):return start(s,view(s,n)["state_id"],binding,profile,**kw(n))
    def reservation(s,n=0,expected=None):
        return reserve(s,view(s,n)["state_id"] if expected is None else expected,binding,profile,**kw(n))
    def finish(r,n=0,failed=False):
        def fail():reads.append("failed");raise ValueError("Fixture source unavailable")
        return complete(r["state"],r["ticket"],binding,profile,fetch=fail if failed else lambda:fetch(n),
                        registry_factory=lambda:registry(n),**kw(n))
    def ack(s,n=0,consent=True,expected=None,brief_id=None):
        v=view(s,n);return acknowledge(s,expected if expected is not None else v["state_id"],
            brief_id if brief_id is not None else (v["brief"] or {}).get("brief_id"),consent,binding,profile,**kw(n))
    def nav(s,n=0,**extra):
        v=view(s,n,**extra);return navigation(s,v["state_id"],(v["advisory"] or {}).get("advisory_id"),binding,profile,**dict(kw(n),**extra))
    empty=init();r=reservation(empty);reserved=r["state"];first=finish(r);a1=ack(first)
    second=finish(reservation(a1,1),1);a2=ack(second,1)
    failure=finish(reservation(a2,2),2,True)
    recovered=finish(reservation(failure,3),3);a3=ack(recovered,3)
    interrupted=reservation(a2,2)["state"]
    stopped=stop(interrupted,view(interrupted,2)["state_id"],binding,profile,**kw(2))
    snap=first["monitor"]["entries"][0]["snapshot"]
    # A schema-validated all-WAIT projection only for offline test coverage.
    wait_routes=[dict(q,lanes=162,scopes=17,cohorts={k:len(br.rr.handoff.rob.roster(k)) for k in br.rr.NAMES}) if q["route"]=="WAIT"
                 else dict(q,lanes=0,scopes=0,cohorts={k:0 for k in br.rr.NAMES}) for q in snap["routes"]]
    wm=deepcopy(first["monitor"]);wm["entries"][0]["snapshot"]=br._seal(dict(snap,routes=wait_routes,next_route="WAIT"));wm=br._seal(wm);monitor._validate(wm)
    wait=_seal(wm,first["ledger"]);wa=ack(wait)
    old=deepcopy((a2,second));read_count=len(reads)
    check("Pinned coordination and preceding contracts",lambda:contract(profile))
    check("Empty session can start without capture",lambda:view(None)["can_start"] and not view(None)["can_capture"])
    check("Initialization creates local session only",lambda:view(empty)["attempts"]==0 and view(empty)["can_capture"])
    check("Active session cannot be restarted",lambda:init(empty)==empty)
    check("Reservation consumes attempt before read",lambda:view(reserved)["attempts"]==1 and view(reserved)["state"]=="INTERRUPTED")
    check("Reserved state cannot reserve again",lambda:reservation(reserved)["ticket"] is None)
    check("Stale state token blocks reservation",lambda:reservation(a1,expected=empty["digest"])["ticket"] is None)
    check("First capture establishes baseline",lambda:view(first)["brief"]["classification"]=="BASELINE")
    check("Catalog coverage validated",lambda:view(first)["brief"]["coverage"]["verified_lanes"]==162)
    check("Fresh unacknowledged checkpoint blocks repeat reads",lambda:not view(first)["can_capture"] and reservation(first)["ticket"] is None)
    check("No acknowledgment without explicit consent",lambda:ack(first,consent=False)==first and ack(first,consent=1)==first)
    check("Wrong briefing identifier blocks acknowledgment",lambda:ack(first,brief_id="wrong")==first)
    check("Wrong state identifier blocks acknowledgment",lambda:ack(first,expected=empty["digest"])==first)
    check("Acknowledgment changes only local ledger",lambda:a1["monitor"]==first["monitor"] and view(a1)["acknowledged"] and view(a1)["ack_count"]==1)
    check("Duplicate acknowledgment blocked",lambda:ack(a1)==a1)
    check("Acknowledged checkpoint permits explicit next read",lambda:view(a1)["can_capture"])
    check("Second read exact comparison is unchanged",lambda:view(second,1)["brief"]["classification"]=="UNCHANGED")
    check("Earlier acknowledgment cannot cover next read",lambda:not view(second,1)["acknowledged"])
    check("Second acknowledgment stored separately",lambda:view(a2,1)["ack_count"]==2)
    check("Failed read consumes attempt and suppresses older evidence",lambda:view(failure,2)["attempts"]==3 and view(failure,2)["brief"] is None)
    check("Failure cannot be acknowledged",lambda:not view(failure,2)["can_ack"])
    check("No stale navigation after failure",lambda:nav(failure,2) is None)
    check("Explicit recovery captures verified gap",lambda:view(recovered,3)["brief"]["failed_gap"]==1 and view(recovered,3)["verified"]==3)
    check("Recovered acknowledgment keeps prior history",lambda:view(a3,3)["ack_count"]==3 and len(view(a3,3)["history"])==4)
    check("Interrupted reservation cannot be retried",lambda:view(interrupted,2)["state"]=="INTERRUPTED" and not view(interrupted,2)["can_capture"])
    check("Stop finalizes interrupted reservation",lambda:view(stopped,2)["state"]=="STOPPED" and view(stopped,2)["history"][-1]["reason"]=="INTERRUPTED")
    check("Stopped session starts fresh without imported history",lambda:view(init(stopped,3),3)["attempts"]==0)
    check("Expired observation cannot be acknowledged",lambda:ack(first,181)==first and view(first,181)["brief"] is None)
    check("Expired observation permits explicit fresh capture",lambda:view(first,181)["can_capture"])
    check("Session expiry blocks capture",lambda:view(a1,1800)["can_start"] and not view(a1,1800)["can_capture"])
    check("Wrong desk binding withheld",lambda:not inspect(a1,"other",profile,**kw())["valid"])
    check("Access loss withholds evidence and navigation",lambda:not view(a1,access=lambda:False)["valid"] and nav(a1,access=lambda:False) is None)
    check("Tampered wrapper denied",lambda:not view(dict(a1,digest="wrong"))["valid"])
    check("Tampered ledger with resealed wrapper denied",lambda:not view(_seal(a1["monitor"],dict(a1["ledger"],records=[])))["valid"])
    check("Clock reversal fails closed",lambda:not view(a2,0)["valid"])
    check("No navigation before explicit acknowledgment",lambda:nav(first) is None)
    check("WAIT uses no new planner",lambda:view(wa)["advisory"]["advisory"]=="WAIT")
    check("WAIT navigation is existing evidence progress only",lambda:nav(wa)==co.DESTINATIONS["progress"])
    check("Non-WAIT navigation opens independent planner only",lambda:nav(a1)==co.DESTINATIONS["planner"])
    check("Advisory stale after new capture or expiry",lambda:navigation(second,a1["digest"],view(a1)["advisory"]["advisory_id"],binding,profile,**kw(1)) is None and nav(a1,181) is None)
    check("All inspection and navigation preserve local inputs",lambda:(a2,second)==old)
    check("Exactly one source read per explicit completed attempt",lambda:len(reads)==read_count==4 and len(regs)==3 and all(db.reads==1 for db in regs))
    check("All results preserve execution disabled",lambda:all(view(s,n)["execution"]=="DISABLED" for s,n in ((empty,0),(first,0),(a2,1),(failure,2),(wa,0),(stopped,2))))
    return checks

SELF_TEST_COUNT=43
