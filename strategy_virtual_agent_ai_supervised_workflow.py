"""Step259: optional consented Step255 interpretation inside Step258.

Reuses exactly the Step255 preview, ledger, model, two enable flags and three
attempts. No separate budget, source reread, automatic reconciliation, order,
strategy selection, scheduler, tool call or other provider operation.
"""
from __future__ import annotations
from copy import deepcopy
from datetime import timedelta
import strategy_virtual_agent_supervised_workflow as wf

rc,cp,br,monitor,risk,selection,runtime=wf.rc,wf.cp,wf.br,wf.monitor,wf.risk,wf.selection,wf.runtime
ai=rc.ai
VIEW="AI-assisted supervised workflow"
VERSION="STEP259_AI_ASSISTED_SUPERVISED_WORKFLOW_V1"
PINNED_WORKFLOW="afab67156aaaa29e4ee57d47fb261b09bcc51a9ef29e5a9ea9fbc70e294d9df5"
PINNED_AI="e24d9f6e5043175aaebaf365f374560dcf127029bf7d361a2b127db3dab18b65"
def _policy():
    return risk.digest(dict(version=VERSION,workflow=PINNED_WORKFLOW,ai=PINNED_AI,attempts=ai.MAX_ATTEMPTS,
        authority="SHARED_EXPLICIT_PREVIEW_AND_ONE_CONSENTED_STEP255_REQUEST_ONLY",execution="DISABLED"))
POLICY_ID=_policy()
def contract(profile):
    try:return _policy()==POLICY_ID and wf.POLICY_ID==PINNED_WORKFLOW and ai.POLICY_ID==PINNED_AI and wf.contract(profile) and ai.contract(profile)
    except Exception:return False

def config_tag(key,enabled,context_enabled):
    # Identical to Step255's server-side configuration identity. Never displayed.
    return risk.digest(dict(purpose=ai.VERSION,key=key,enabled=enabled,context_enabled=context_enabled))
def _empty():
    return dict(valid=False,configuration="UNAVAILABLE",preview_ready=False,can_prepare=False,can_send=False,
        attempts=0,history=[],last=None,preview_id=None,prepare_id=None,send_id=None,projection=None,observed_utc=None,
        expires_utc=None,observation=None,ai_state="UNAVAILABLE",reviewed=False,review_mode=None,execution="DISABLED")
def inspect(source,register,ledger,preview,preview_config,binding,profile,key,enabled,context_enabled,*,
            clock=selection.z.now_utc,access=lambda:False,tests_ok=False,source_available=True,
            reconciliation_available=True,ai_available=True,planner=None,planner_available=True):
    out=_empty()
    try:
        if tests_ok is not True or not contract(profile) or not runtime._allowed(access):return out
        if source_available is not True or reconciliation_available is not True or ai_available is not True:return out
        now=br._at(clock);args=dict(clock=lambda:now,access=access)
        c=cp.inspect(source,binding,profile,**args)
        if not c["valid"]:return out
        # A not-yet-opened Step255 ledger is virtual for inspection only.
        # Create it in shared state only on the explicit prepare action.
        l=ai.new(binding,profile,access=access) if ledger is None else ledger
        config=config_tag(key,enabled,context_enabled)
        p=preview if preview_config==config else None
        a=ai.inspect(l,p,source,binding,profile,**args)
        r=rc.inspect(register,source,ledger,binding,profile,**args,planner=planner,planner_available=planner_available)
        if not a["valid"] or not r["valid"] or r["ai_state"]=="UNAVAILABLE":return out
        ready=a["preview_ready"]
        current=ai.prepare(source,binding,profile,**args)
        duplicate=bool(current and any(e["preview"]["brief_id"]==current["brief_id"] for e in l["entries"]))
        available=bool(current and not duplicate and a["attempts"]<ai.MAX_ATTEMPTS)
        configured=enabled=="1" and context_enabled=="1" and ai.adapter.key_present(key)
        label="DISABLED" if enabled!="1" or context_enabled!="1" else "NOT CONFIGURED" if not ai.adapter.key_present(key) else "ENABLED"
        result=dict(out,valid=True,configuration=label,preview_ready=ready,can_prepare=available,
            can_send=bool(configured and a["can_reserve"] and ready and ledger is not None),
            attempts=a["attempts"],history=deepcopy(a["history"]),last=deepcopy(a["last"]),
            preview_id=p["digest"] if ready else None,projection=ai.payload(p["data"]) if ready else None,
            observed_utc=p["observed_utc"] if ready else None,expires_utc=p["expires_utc"] if ready else None,
            observation=p["attempt"] if ready else None,ai_state=r["ai_state"],reviewed=r["reviewed"],review_mode=r["mode"])
        identity=dict(policy=POLICY_ID,config=config,source=c["state_id"],register=register["digest"],
            ledger=l["digest"],shared_ledger_exists=ledger is not None,reconciliation=r["review_id"],preview=p["digest"] if ready else None)
        result["prepare_id"]=risk.digest(dict(identity=identity,projection=current["digest"])) if available else None
        result["send_id"]=risk.digest(dict(identity=identity,purpose="ONE_CONSENTED_REQUEST")) if result["can_send"] else None
        return result if runtime._allowed(access) else out
    except Exception:return out

def prepare(source,register,ledger,preview,preview_config,binding,profile,key,enabled,context_enabled,expected,consent,**kwargs):
    """Explicit local preview; caller stores returned ledger and preview in Step255."""
    out=dict(ledger=ledger,preview=preview,config_tag=preview_config,prepared=False)
    if consent is not True:return out
    v=inspect(source,register,ledger,preview,preview_config,binding,profile,key,enabled,context_enabled,**kwargs)
    if not v["can_prepare"] or expected is None or expected!=v["prepare_id"]:return out
    access=kwargs.get("access",lambda:False);clock=kwargs.get("clock",selection.z.now_utc)
    p=ai.prepare(source,binding,profile,clock=clock,access=access)
    l=ledger if ledger is not None else ai.new(binding,profile,access=access)
    if not p or l is None or not runtime._allowed(access):return out
    # No invisible renewal: recompute exact identity immediately before saving.
    if inspect(source,register,ledger,preview,preview_config,binding,profile,key,enabled,context_enabled,**kwargs)["prepare_id"]!=expected:return out
    return dict(ledger=l,preview=p,config_tag=config_tag(key,enabled,context_enabled),prepared=True)

def reserve(source,register,ledger,preview,preview_config,binding,profile,key,enabled,context_enabled,expected,consent,**kwargs):
    out=dict(state=ledger,ticket=None)
    if consent is not True:return out
    v=inspect(source,register,ledger,preview,preview_config,binding,profile,key,enabled,context_enabled,**kwargs)
    if not v["can_send"] or expected is None or expected!=v["send_id"]:return out
    return ai.reserve(ledger,preview,source,binding,profile,key,enabled,context_enabled,True,
        clock=kwargs.get("clock",selection.z.now_utc),access=kwargs.get("access",lambda:False))

def complete(ledger,ticket,current,binding,profile,key,enabled,context_enabled,*,clock=selection.z.now_utc,access=lambda:False,transport=None):
    """Caller must store the consumed Step255 reservation before transport.
    The transient ticket is never persisted; no retry after interruption.
    """
    if not contract(profile) or not runtime._allowed(access):return ledger
    try:return ai.run(ledger,ticket,current,binding,profile,key,enabled,context_enabled,clock=clock,access=access,transport=transport)
    except Exception:return ledger

def self_test(profile):
    checks=[]
    def check(label,fn):
        try:ok=fn() is True
        except Exception:ok=False
        checks.append(dict(label=label,status="PASS" if ok else "FAIL"))
    g,at=cp.readiness.integrated._load("genesis");binding="ai-workflow-fixture";allow=lambda:True;key="sk-fixture-only"
    reads=[];registries=[];calls=[]
    def t(n=0):return at+timedelta(seconds=n)
    def kw(n=0,**extra):return dict(dict(clock=lambda:t(n),access=allow,tests_ok=True),**extra)
    def capture(s,n):
        r=cp.reserve(s,s["digest"],binding,profile,clock=lambda:t(n),access=allow)
        def fetch():reads.append(1);return cp.planner._fresh_fixture(g,at,t(n))
        def registry():
            d=cp.wb._FixtureRegistry(g["ref"],t(n));registries.append(d);return d
        return cp.complete(r["state"],r["ticket"],binding,profile,fetch=fetch,registry_factory=registry,clock=lambda:t(n),access=allow)
    def ack(s,n):
        v=cp.inspect(s,binding,profile,clock=lambda:t(n),access=allow)
        return cp.acknowledge(s,s["digest"],v["brief"]["brief_id"],True,binding,profile,clock=lambda:t(n),access=allow)
    s0=cp.start(None,None,binding,profile,clock=lambda:t(),access=allow)
    first=capture(s0,0);s=ack(first,0);s2=ack(capture(s,1),1);s3=ack(capture(s2,2),2);s4=ack(capture(s3,3),3)
    r0=rc.new(binding,profile,access=allow)
    def inp(source=s,reg=r0,ledger=None,p=None,tag=None,k=key,e="1",ce="1"):
        return (source,reg,ledger,p,tag,binding,profile,k,e,ce)
    def view(source=s,reg=r0,ledger=None,p=None,tag=None,n=0,k=key,e="1",ce="1",**extra):
        return inspect(*inp(source,reg,ledger,p,tag,k,e,ce),**kw(n,**extra))
    def prep(source=s,reg=r0,ledger=None,p=None,tag=None,n=0,k=key,e="1",ce="1",expected=None,consent=True,**extra):
        z=view(source,reg,ledger,p,tag,n,k,e,ce,**extra)
        return prepare(*inp(source,reg,ledger,p,tag,k,e,ce),z["prepare_id"] if expected is None else expected,consent,**kw(n,**extra))
    def send(source=s,reg=r0,ledger=None,p=None,tag=None,n=0,k=key,e="1",ce="1",expected=None,consent=True,**extra):
        z=view(source,reg,ledger,p,tag,n,k,e,ce,**extra)
        return reserve(*inp(source,reg,ledger,p,tag,k,e,ce),z["send_id"] if expected is None else expected,consent,**kw(n,**extra))
    def finish(res,source=s,n=0,transport=None,**extra):
        def provider(k,body):
            calls.append(body);return ai.fixture(__import__("json").loads(body["input"][len(ai.PROMPT):]))
        return complete(res["state"],res["ticket"],lambda:source,binding,profile,key,"1","1",
            **dict(dict(clock=lambda:t(n),access=allow,transport=transport or provider),**extra))
    prepared=prep();l0=prepared["ledger"];p1=prepared["preview"];tag=prepared["config_tag"]
    z=view(ledger=l0,p=p1,tag=tag);reserved=send(ledger=l0,p=p1,tag=tag);l1=finish(reserved)
    a2=prep(s2,ledger=l1,n=1);rr2=send(s2,ledger=l1,p=a2["preview"],tag=tag,n=1);l2=finish(rr2,s2,1)
    a3=prep(s3,ledger=l2,n=2);rr3=send(s3,ledger=l2,p=a3["preview"],tag=tag,n=2);l3=finish(rr3,s3,2)
    def reject(*_):raise ai.adapter._ProbeError("NETWORK")
    failed=finish(reserved,transport=reject)
    stale=finish(reserved,s2,1)
    expired=finish(reserved,n=181)
    x=rc.inspect(r0,s,None,binding,profile,clock=lambda:t(),access=allow)
    local_reg=rc.record(r0,s,None,binding,profile,x["review_id"],x["mode"],True,clock=lambda:t(),access=allow)
    x=rc.inspect(local_reg,s,l1,binding,profile,clock=lambda:t(),access=allow)
    match_reg=rc.record(local_reg,s,l1,binding,profile,x["review_id"],x["mode"],True,clock=lambda:t(),access=allow)
    prior=deepcopy((s,r0,l0,p1,l1,local_reg,match_reg));read_count=len(reads);call_count=len(calls)
    check("Pinned Step258 and Step255 contracts",lambda:contract(profile))
    check("Additional offline tests required for any interpretation control",lambda:not view(tests_ok=False)["valid"])
    check("Missing checkpoint cannot prepare",lambda:not view(None)["can_prepare"])
    check("Unacknowledged checkpoint cannot prepare",lambda:not view(first)["can_prepare"])
    check("Source and reconciliation wrappers must be available",lambda:not view(source_available=False)["valid"] and not view(reconciliation_available=False)["valid"])
    check("Invalid existing AI ledger fails closed",lambda:not view(ledger=dict(l0,digest="bad"))["valid"] and not view(ai_available=False)["valid"])
    check("No existing Step255 ledger permits local preview only",lambda:view()["can_prepare"] and not view()["can_send"] and view()["attempts"]==0)
    check("Disabled configuration permits preview without sending",lambda:prep(e="0")["prepared"] and view(ledger=l0,p=p1,tag=config_tag(key,"0","1"),e="0")["configuration"]=="DISABLED")
    check("Missing key does not prevent local preview",lambda:prep(k="")["prepared"] and not view(ledger=l0,p=p1,tag=config_tag("","1","1"),k="")["can_send"])
    check("Prepare requires exact rendered identity and Boolean click",lambda:not prep(expected="bad")["prepared"] and not prep(consent=1)["prepared"] and not prep(consent=False)["prepared"])
    check("Prepared payload identical to original Step255 payload",lambda:prepared["prepared"] and p1==ai.prepare(s,binding,profile,clock=lambda:t(),access=allow) and z["projection"]==ai.payload(p1["data"]))
    check("Exact original expiration preserved by explicit preview",lambda:p1["expires_utc"]==cp.inspect(s,binding,profile,clock=lambda:t(),access=allow)["brief"]["display_expires_utc"])
    check("Only aggregate projection leaves dashboard",lambda:binding not in str(z["projection"]) and p1["brief_id"] not in str(z["projection"]) and z["projection"]["tools"]==[] and z["projection"]["store"] is False)
    check("Two independent flags required",lambda:not view(ledger=l0,p=p1,tag=config_tag(key,"1","0"),ce="0")["can_send"] and not view(ledger=l0,p=p1,tag=config_tag(key,"0","1"),e="0")["can_send"])
    check("Configuration change invalidates old preview and consent",lambda:not view(ledger=l0,p=p1,tag=tag,k="sk-changed")["preview_ready"] and not view(ledger=l0,p=p1,tag=tag,ce="0")["can_send"])
    check("New checkpoint with same counts invalidates preview",lambda:not view(s2,ledger=l0,p=p1,tag=tag,n=1)["preview_ready"])
    check("Expired checkpoint withholds preview and send",lambda:not view(ledger=l0,p=p1,tag=tag,n=181)["can_send"])
    check("Shared local review change invalidates old consent identity",lambda:not send(reg=local_reg,ledger=l0,p=p1,tag=tag,expected=z["send_id"])["ticket"])
    check("Send requires explicit Boolean consent",lambda:send(ledger=l0,p=p1,tag=tag,consent=False)["ticket"] is None and send(ledger=l0,p=p1,tag=tag,consent=1)["ticket"] is None)
    check("Wrong send identity blocked",lambda:send(ledger=l0,p=p1,tag=tag,expected="bad")["ticket"] is None)
    check("Preview without shared persisted ledger cannot reserve",lambda:send(p=p1,tag=tag)["ticket"] is None)
    check("Reservation consumes existing Step255 attempt before request",lambda:reserved["ticket"] is not None and reserved["state"]["entries"][-1]["status"]=="RESERVED" and len(l0["entries"])==0)
    check("Interrupted same observation cannot reserve again",lambda:send(ledger=reserved["state"],p=p1,tag=tag)["ticket"] is None)
    check("Fake provider returns independently validated exact finding",lambda:l1["entries"][-1]["status"]=="PASSED" and l1["entries"][-1]["findings"]==ai.expected(p1["data"]))
    check("Shared Step255 inspection sees same accepted attempt",lambda:ai.inspect(l1,p1,s,binding,profile,clock=lambda:t(),access=allow)["attempts"]==1)
    check("Shared three-attempt budget cannot be duplicated",lambda:view(s4,ledger=l3,n=3)["attempts"]==3 and not view(s4,ledger=l3,n=3)["can_prepare"])
    check("No retry of a completed observation",lambda:not view(ledger=l1,p=p1,tag=tag)["can_prepare"] and not view(ledger=l1,p=p1,tag=tag)["can_send"])
    check("Failed provider result consumes attempt and is not matched",lambda:failed["entries"][0]["status"]=="WITHHELD" and view(ledger=failed)["ai_state"]=="WITHHELD")
    check("Changed checkpoint before transport withholds without provider call",lambda:stale["entries"][0]["attempted"] is False and stale["entries"][0]["status"]=="WITHHELD")
    check("Expired checkpoint before transport withholds without provider call",lambda:expired["entries"][0]["attempted"] is False and expired["entries"][0]["status"]=="WITHHELD")
    check("Old accepted result remains historical on new checkpoint",lambda:view(s2,ledger=l1,n=1)["ai_state"]=="HISTORICAL ONLY")
    check("Exact accepted result still requires explicit reconciliation",lambda:view(ledger=l1)["ai_state"]=="MATCHED" and not view(ledger=l1)["reviewed"])
    check("Earlier local review does not silently become AI match review",lambda:not view(reg=local_reg,ledger=l1)["reviewed"])
    check("Exact existing AI match review recognized",lambda:view(reg=match_reg,ledger=l1)["reviewed"] and view(reg=match_reg,ledger=l1)["review_mode"]=="AI MATCH REVIEWED")
    check("AI optional local route still uses existing supervised decision",lambda:wf.inspect(s,local_reg,None,None,None,binding,profile,**kw())["stage"]=="READY")
    check("Access loss blocks preview and send",lambda:not view(access=lambda:False)["valid"] and send(ledger=l0,p=p1,tag=tag,access=lambda:False)["ticket"] is None)
    check("Reusing completed ticket cannot send another request",lambda:complete(l1,reserved["ticket"],lambda:s,binding,profile,key,"1","1",clock=lambda:t(),access=allow,transport=lambda *_:calls.append("unexpected"))==l1)
    check("No extra source or registry reads during all AI operations",lambda:len(reads)==read_count==4 and all(d.reads==1 for d in registries))
    check("No unexpected provider requests in inspection or preview",lambda:len(calls)==call_count==3)
    check("Source, review and prior AI state remain unmodified; no authority",lambda:(s,r0,l0,p1,l1,local_reg,match_reg)==prior and view(ledger=l1)["execution"]=="DISABLED")
    return checks
SELF_TEST_COUNT=40
