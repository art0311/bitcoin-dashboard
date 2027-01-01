"""Step246: one bounded, manually operated research agent workbench.

Compose the existing Step241 observation runtime and the already-tested
Step243/244/245 descriptive AI routes. No new model request contract, model
selection, automatic invocation, trading signal, tools, orders or writes.
Explicit observation prepares one exact preview. Consent reserves and consumes
the preview before transport. Session-only log; an interrupted attempt is never
automatically resumed. No persistent replay or provider billing guarantee.
"""
from __future__ import annotations
from copy import deepcopy
from datetime import timedelta
import secrets
import time
import strategy_virtual_agent_research_comparison as comparison

aggregate=comparison.base
lane=comparison.lane_context
runtime=comparison.runtime
adapter=comparison.adapter
risk,selection,replay,readiness=(runtime.risk,runtime.selection,runtime.replay,runtime.readiness)
VERSION="STEP246_MANUAL_RESEARCH_WORKBENCH_V1"
ENABLE_SECRET="STRATEGY_AGENT_WORKBENCH_ENABLED"
KEY_SECRET=adapter.KEY_SECRET
MAX_ATTEMPTS=3
TTL=180
ROUTES={"aggregate":aggregate,"lane":lane,"pair":comparison}
MODES={"observe":"Observation only (no AI)","aggregate":"Portfolio research overview","lane":"Individual strategy diagnostics","pair":"Matched strategy comparison"}
PINNED={
    "runtime":"5dc2d471de0302ec6663c423f7cec781c0711f2254221418bb004a018bcad931",
    "aggregate":"abcfe5e2cc5b462f47ff60248760b30d3346e4d26096440e9582e8514c8f4e65",
    "lane":"23291b5ffb778ed061e8a28495569951d438ec958de8c08a63961bfb0c25781e",
    "pair":"2d2735331c0d923414345a2c6e9d009848f4f791cfbe98f512230b15f6884d8c"}
def _policy():
    return risk.digest(dict(version=VERSION,contracts=PINNED,modes=MODES,flag=ENABLE_SECRET,key=KEY_SECRET,
        route_flags={k:m.ENABLE_SECRET for k,m in ROUTES.items()},attempts=MAX_ATTEMPTS,ttl=TTL,
        authority="MANUAL_RESEARCH_ONLY",execution="DISABLED",
        checks="fresh Step241 observation; exact existing typed preview; re-read same account and unchanged registry count; one consumed click"))
POLICY_ID=_policy()
REASONS={**aggregate.REASONS,**lane.REASONS,**comparison.REASONS,
    "OK":"Existing research route independently verified.",
    "DISABLED":"Workbench or selected route opt-in is off.",
    "INIT":"Initialize a fresh authorized workbench session.",
    "SELECTION":"Select the exact manual research task and any required frozen lanes.",
    "RUNTIME_HALTED":"The existing observation runtime halted; inspect the last observation.",
    "OBSERVED":"Read-only agent observation completed; no AI request.",
    "REGISTRY":"Replay registry is unavailable or its count changed since the observation.",
    "LIMIT":"Shared three-attempt session limit reached.",
    "INTERRUPTED":"Reserved attempt interrupted; outcome or billing may be unknown. No automatic retry.",
    "PREVIEW":"Preview missing, changed, consumed or expired; observe again.",
    "SOURCE":"Fresh verified research or observation could not be matched.",
    "CHANGED":"Evidence, provider configuration or session identity changed.",
    "POLICY":"A pinned research or risk contract differs."}
def contract(profile):
    try:return (_policy()==POLICY_ID and runtime.POLICY_ID==PINNED["runtime"] and runtime._contract(profile)
        and all(m.POLICY_ID==PINNED[k] and m.contract(profile) for k,m in ROUTES.items()))
    except Exception:return False

def task_valid(task):
    try:
        if type(task) is not dict or set(task)!={"mode","cohort","lanes"} or type(task["lanes"]) is not list:return False
        mode,co,ls=task["mode"],task["cohort"],task["lanes"]
        if mode in ("observe","aggregate"):return co=="" and ls==[]
        if mode=="lane":return len(ls)==1 and lane._selection(co,ls[0])
        if mode=="pair":return len(ls)==2 and comparison.selection_valid(co,*ls)
        return False
    except Exception:return False

def task_label(task):
    if not task_valid(task):return "Incomplete task"
    return MODES[task["mode"]]+(" · "+" versus ".join(lane.lane_label(task["cohort"],k) for k in task["lanes"]) if task["lanes"] else "")
def _args(task):return [task["cohort"],*task["lanes"]] if task["mode"] in ("lane","pair") else []
def _config_tag(key,master,route_flag):
    return risk.digest(dict(purpose=VERSION,configured=adapter.key_present(key),
        key_tag=risk.digest(dict(purpose=VERSION,key=key)) if adapter.key_present(key) else None,
        master=master=="1",route=route_flag=="1"))
def _seal(state):
    s=deepcopy(state);s.pop("digest",None);s["digest"]=risk.digest(s);return s
def _stamp(x):return runtime._stamp(x)
def _at(clock):return runtime._at(clock)
def _coverage(task,inner):return inner["counts"] if task["mode"]=="aggregate" else inner["coverage"]
def _input(task,inner):return inner["counts"] if task["mode"]=="aggregate" else inner["diagnostic"]
def outgoing(task,inner):
    if not task_valid(task) or task["mode"] not in ROUTES:raise ValueError("Unknown task")
    return ROUTES[task["mode"]].payload(_input(task,inner))
def _usage(u):
    if type(u) is not dict or set(u)!={"input_tokens","output_tokens","total_tokens"}:raise ValueError("Usage fields")
    i,o,t=(u[k] for k in ("input_tokens","output_tokens","total_tokens"))
    if any(type(x) is not int for x in (i,o,t)) or not 0<i<=adapter.MAX_INPUT or not 0<o<=adapter.MAX_OUTPUT or t!=i+o:raise ValueError("Usage bounds")
    return deepcopy(u)
def _exact(x,y):return type(x) is dict and type(y) is dict and set(x)==set(y) and all(type(x[k]) is type(y[k]) and x[k]==y[k] for k in y)

def _validate(state):
    if (type(state) is not dict or set(state)!={"version","policy_id","runtime","preview","attempts","digest"}
        or state["version"]!=VERSION or state["policy_id"]!=POLICY_ID or _seal(state)!=state
        or type(state["attempts"]) is not list or len(state["attempts"])>MAX_ATTEMPTS):raise ValueError("Workbench identity differs")
    rt=runtime._validate(state["runtime"]);history=rt["history"];expires=_stamp(rt["expires_utc"])
    cycle=0;previous=_stamp(rt["created_utc"])
    for j,e in enumerate(state["attempts"],1):
        if (type(e) is not dict or set(e)!={"sequence","cycle","task","started_utc","deadline_utc","status","reason","attempted","finished_utc","usage","input","interpretation","ticket_digest"}
            or type(e["sequence"]) is not int or e["sequence"]!=j or type(e["cycle"]) is not int or not cycle<e["cycle"]<=len(history)
            or not task_valid(e["task"]) or e["task"]["mode"] not in ROUTES or not replay._hex(e["ticket_digest"])
            or e["reason"] not in REASONS or e["status"] not in ("RESERVED","PASSED","WITHHELD")):raise ValueError("Attempt identity differs")
        cycle=e["cycle"];obs=history[cycle-1];started=_stamp(e["started_utc"]);deadline=_stamp(e["deadline_utc"])
        if obs["outcome"] not in ("IDLE_NO_ELIGIBLE","REVIEW_REQUIRED") or not max(previous,_stamp(obs["finished_utc"]))<=started<deadline<=expires:
            raise ValueError("Attempt observation differs")
        if e["status"]=="RESERVED":
            if j!=len(state["attempts"]) or e["reason"]!="INTERRUPTED" or any(e[k] is not None for k in ("finished_utc","attempted","usage","input","interpretation")):
                raise ValueError("Unfinished reservation differs")
        elif e["status"]=="PASSED":
            if (e["reason"]!="OK" or e["attempted"] is not True or not started<=_stamp(e["finished_utc"])<deadline
                or not _exact(e["interpretation"],ROUTES[e["task"]["mode"]].expected(e["input"]))):raise ValueError("Validated result differs")
            _usage(e["usage"])
            if e["task"]["mode"]=="aggregate" and e["input"]!=obs["research"]:raise ValueError("Aggregate differs from observation")
        else:
            if e["reason"]=="OK" or not started<=_stamp(e["finished_utc"]) or (e["attempted"] is not None and type(e["attempted"]) is not bool) or any(e[k] is not None for k in ("usage","input","interpretation")):
                raise ValueError("Withheld attempt differs")
        previous=_stamp(e["finished_utc"]) if e["finished_utc"] is not None else started
    p=state["preview"]
    if p is not None:
        if (type(p) is not dict or set(p)!={"task","cycle","runtime_digest","inner","config_tag","expires_utc","digest"}
            or _seal(p)!=p or not task_valid(p["task"]) or p["task"]["mode"] not in ROUTES or not replay._hex(p["config_tag"])
            or type(p["cycle"]) is not int or p["cycle"]!=len(history) or p["cycle"]<=cycle or p["runtime_digest"]!=rt["runtime_digest"]
            or history[-1]["outcome"] not in ("IDLE_NO_ELIGIBLE","REVIEW_REQUIRED") or rt["terminal"] is not None
            or _coverage(p["task"],p["inner"])!=history[-1]["research"] or not _stamp(history[-1]["finished_utc"])<=_stamp(p["inner"]["created_utc"])<_stamp(p["expires_utc"])<=min(expires,_stamp(p["inner"]["expires_utc"]))
            or risk.digest(outgoing(p["task"],p["inner"]))!=p["inner"]["payload_digest"]):
            raise ValueError("Workbench preview differs")
    return state

def _active(rt,profile,clock,access):
    if not runtime._allowed(access) or not contract(profile):return False
    return runtime.inspect(rt,profile,clock=clock,access=access)["state"] in (*runtime.ACTIVE,"LIMIT_REACHED")

def _preview_valid(p,rt,profile,task,key,master,route_flag,clock,access):
    try:
        if not _active(rt,profile,clock,access) or not task_valid(task) or task["mode"] not in ROUTES:return False
        if (_seal(p)!=p or p["task"]!=task or p["runtime_digest"]!=rt["runtime_digest"]
            or p["cycle"]!=len(rt["history"]) or p["config_tag"]!=_config_tag(key,master,route_flag)
            or p["cycle"]<1 or rt["history"][-1]["outcome"] not in ("IDLE_NO_ELIGIBLE","REVIEW_REQUIRED")
            or _coverage(task,p["inner"])!=rt["history"][-1]["research"]
            or not _stamp(rt["history"][-1]["finished_utc"])<=_at(clock)<_stamp(p["expires_utc"])<=_stamp(rt["expires_utc"])):return False
        return ROUTES[task["mode"]].preview_valid(p["inner"],profile,*_args(task),clock=clock,access=access)
    except Exception:return False

def inspect(state,profile,task=None,key="",master="0",route_flag="0",*,clock=selection.z.now_utc,access=lambda:False):
    out=dict(state="UNINITIALIZED",can_prepare=False,can_stop=False,preview_ready=False,can_send=False,cycles=0,remaining_cycles=runtime.CONFIG["max_cycles"],
        attempts=0,remaining_attempts=MAX_ATTEMPTS,passed=0,confirmed_transport_attempts=0,unknown_attempts=0,expires_utc=None,last=None,execution="DISABLED")
    if state is None:return out
    try:
        if not runtime._allowed(access):raise ValueError("Access blocked")
        _validate(state)
        r=runtime.inspect(state["runtime"],profile,clock=clock,access=access)
        if not contract(profile) or r["state"]=="RESTART_REQUIRED":raise ValueError("Contract")
        events=state["attempts"]
        if events and _at(clock)<_stamp(events[-1]["finished_utc"] or events[-1]["started_utc"]):raise ValueError("Attempt chronology")
        valid=_preview_valid(state["preview"],state["runtime"],profile,task,key,master,route_flag,clock,access)
        out.update(state=r["state"],can_prepare=r["can_run"],can_stop=_active(state["runtime"],profile,clock,access),
            cycles=r["cycles"],remaining_cycles=r["remaining"],attempts=len(events),remaining_attempts=MAX_ATTEMPTS-len(events),
            passed=sum(e["status"]=="PASSED" for e in events),confirmed_transport_attempts=sum(e["attempted"] is True for e in events),
            unknown_attempts=sum(e["attempted"] is None for e in events),expires_utc=r["expires_utc"],last=deepcopy(r["last"]),
            preview_ready=valid,can_send=valid and len(events)<MAX_ATTEMPTS and master=="1" and route_flag=="1" and adapter.key_present(key))
        return out
    except Exception:
        return dict(out,state="RESTART_REQUIRED")

def initialize(profile,*,fetch,registry_factory,clock=selection.z.now_utc,access=lambda:False):
    if not runtime._allowed(access) or not contract(profile):return dict(state=None,setup=None)
    out=runtime.initialize(profile,fetch=fetch,registry_factory=registry_factory,clock=clock,access=access)
    st=out["runtime"]
    if st is None:return dict(state=None,setup=out["setup"])
    s=_seal(dict(version=VERSION,policy_id=POLICY_ID,runtime=st,preview=None,attempts=[]));_validate(s)
    return dict(state=s,setup=out["setup"])

def _interrupt(state,clock):
    """Retire an unfinished reservation on a later explicit observation or stop."""
    if state["attempts"] and state["attempts"][-1]["status"]=="RESERVED":
        e=state["attempts"][-1];e.update(status="WITHHELD",reason="INTERRUPTED",finished_utc=max(_at(clock),_stamp(e["started_utc"])).isoformat())
def prepare_cycle(state,profile,task,key="",master="0",route_flag="0",*,fetch,registry_factory,clock=selection.z.now_utc,access=lambda:False):
    if not inspect(state,profile,clock=clock,access=access)["can_prepare"]:return dict(state=state,reason="INIT")
    if not task_valid(task):return dict(state=state,reason="SELECTION")
    s=deepcopy(state);s["preview"]=None;_interrupt(s,clock);calls=0
    def observe_fetch():
        nonlocal calls
        if calls:raise ValueError("Repeated observation")
        calls+=1;held=[]
        def once():
            if held:raise ValueError("Repeated source read")
            saved=fetch();held.append(saved);return saved
        s["runtime"]=runtime.run_cycle(s["runtime"],profile,fetch=once,registry_factory=registry_factory,clock=clock,access=access)
        if not held or s["runtime"]["history"][-1]["outcome"]=="HALTED":raise ValueError("Observation withheld")
        return held[0]
    reason="SOURCE"
    try:
        if task["mode"]=="observe":
            observe_fetch();reason="OBSERVED"
        else:
            m=ROUTES[task["mode"]]
            out=m.prepare(profile,*_args(task),fetch=observe_fetch,clock=clock,access=access)
            inner=out["preview"]
            if inner is not None and calls==1:
                rt=s["runtime"];obs=rt["history"][-1]
                expires=min(_stamp(inner["expires_utc"]),_stamp(rt["expires_utc"]),_stamp(obs["finished_utc"])+timedelta(seconds=TTL))
                p=_seal(dict(task=deepcopy(task),cycle=len(rt["history"]),runtime_digest=rt["runtime_digest"],inner=inner,
                    config_tag=_config_tag(key,master,route_flag),expires_utc=expires.isoformat()))
                if _preview_valid(p,rt,profile,task,key,master,route_flag,clock,access):
                    s["preview"]=p;reason="OK"
            else:reason=out["reason"] if out["reason"] in REASONS else "SOURCE"
    except Exception:reason="SOURCE"
    if s["runtime"]["terminal"]=="HALTED":reason="RUNTIME_HALTED"
    s=_seal(s);_validate(s)
    return dict(state=s,reason=reason)

def reserve(state,profile,task,key,master,route_flag,consent,*,clock=selection.z.now_utc,access=lambda:False):
    """Reserve and consume before the UI does any external request."""
    status=inspect(state,profile,task,key,master,route_flag,clock=clock,access=access)
    reason="PREVIEW"
    if not runtime._allowed(access):reason="ACCESS"
    elif not contract(profile):reason="POLICY"
    elif master!="1" or route_flag!="1":reason="DISABLED"
    elif not adapter.key_present(key):reason="KEY"
    elif consent is not True:reason="CONSENT"
    elif status["remaining_attempts"]<=0:reason="LIMIT"
    elif status["can_send"]:
        s=deepcopy(state);p=s["preview"];now=_at(clock)
        if now>=_stamp(p["expires_utc"]):return dict(state=state,ticket=None,reason="PREVIEW")
        ticket=dict(nonce=secrets.token_hex(16),session_id=s["runtime"]["session_id"],preview=p,started_utc=now.isoformat())
        s["preview"]=None
        s["attempts"].append(dict(sequence=len(s["attempts"])+1,cycle=p["cycle"],task=deepcopy(task),started_utc=now.isoformat(),
            deadline_utc=p["expires_utc"],status="RESERVED",reason="INTERRUPTED",attempted=None,finished_utc=None,
            usage=None,input=None,interpretation=None,ticket_digest=risk.digest(ticket)))
        s=_seal(s);_validate(s);return dict(state=s,ticket=ticket,reason="OK")
    return dict(state=state,ticket=None,reason=reason)

def complete(state,ticket,profile,task,key,master,route_flag,*,fetch,registry_factory,clock=selection.z.now_utc,
             access=lambda:False,monotonic=time.monotonic,transport=None):
    """Complete the in-memory reservation only on the initiating click stack.
    A stored RESERVED event is not an executable ticket and is never resumed.
    """
    _validate(state);s=deepcopy(state)
    if not s["attempts"] or s["attempts"][-1]["status"]!="RESERVED":raise ValueError("No fresh reservation")
    e=s["attempts"][-1];rt=s["runtime"]
    if (type(ticket) is not dict or set(ticket)!={"nonce","session_id","preview","started_utc"} or
        risk.digest(ticket)!=e["ticket_digest"] or ticket["session_id"]!=rt["session_id"] or ticket["started_utc"]!=e["started_utc"]):
        raise ValueError("Reservation ticket differs")
    p=ticket["preview"];sent=0;read=0;reason="PREVIEW";attempted=False;u=None;data=None;ins=None
    deadline=_stamp(e["deadline_utc"]);started=_stamp(e["started_utc"]);obs=rt["history"][e["cycle"]-1]
    def guard():
        try:return (runtime._allowed(access) and contract(profile) and started<=_at(clock)<deadline and master=="1" and route_flag=="1"
            and adapter.key_present(key) and p["config_tag"]==_config_tag(key,master,route_flag))
        except Exception:return False
    read_reason=None
    def bound_fetch():
        nonlocal read,read_reason
        if read or not guard():raise ValueError("Read boundary")
        read+=1;saved=fetch();ref=saved["ref"]
        if not guard() or runtime._tag(ref,rt["session_id"])!=rt["account_tag"]:
            read_reason="CHANGED";raise ValueError("Account changed")
        try:
            reg=replay.read_registry(registry_factory(),ref,None,clock=clock,access=guard)
            if reg["registered"] is not True or reg["count"]!=obs["registry_count"] or not runtime._int(reg["count"],0,replay.CAP-1):raise ValueError("Registry changed")
        except Exception:
            read_reason="REGISTRY";raise ValueError("Registry withheld") from None
        return saved
    def once(k,body):
        nonlocal sent
        if sent or read!=1 or not guard() or k!=key or body!=outgoing(task,p["inner"]):raise ValueError("Transport boundary")
        sent+=1;return (transport or adapter._post)(k,body)
    try:
        if (e["task"]==task and e["cycle"]==p["cycle"] and guard() and _preview_valid(p,rt,profile,task,key,master,route_flag,clock,guard)):
            m=ROUTES[task["mode"]]
            res=m.interpret(p["inner"],profile,*_args(task),key,route_flag,True,fetch=bound_fetch,access=guard,clock=clock,
                            monotonic=monotonic,transport=once)
            attempted=bool(sent);reason=read_reason or res["reason"]
            if res["status"]=="PASSED" and sent==1 and guard() and res["execution"]=="DISABLED" and res["submission_allowed"] is False:
                d=_input(task,p["inner"]);want=m.expected(d)
                if not _exact(res["interpretation"],want):raise ValueError("Result differs")
                u=_usage(res["usage"]);data=deepcopy(d);ins=deepcopy(want);reason="OK"
            elif reason=="OK":reason="RESPONSE"
        elif not runtime._allowed(access):reason="ACCESS"
        elif master!="1" or route_flag!="1":reason="DISABLED"
        elif not guard():reason="CLOCK" if _at(clock)>=deadline else "CHANGED"
    except Exception:
        attempted=bool(sent);reason="RESPONSE";u=data=ins=None
    try:now=max(_at(clock),started)
    except Exception:now=started;reason="CLOCK"
    if reason=="OK" and (now>=deadline or not guard()):reason="CLOCK" if now>=deadline else "ACCESS"
    if reason!="OK":u=data=ins=None
    if reason not in REASONS:reason="RESPONSE"
    e.update(status="PASSED" if reason=="OK" else "WITHHELD",reason=reason,attempted=attempted,finished_utc=now.isoformat(),
             usage=u,input=data,interpretation=ins)
    s=_seal(s);_validate(s);return s

def discard_preview(state):
    _validate(state);s=deepcopy(state);s["preview"]=None;s=_seal(s);_validate(s);return s

def stop(state,*,clock=selection.z.now_utc):
    _validate(state);s=deepcopy(state);_interrupt(s,clock);s["preview"]=None;s["runtime"]=runtime.stop(s["runtime"])
    s=_seal(s);_validate(s);return s

class _FixtureRegistry:
    """Read-only local fixture; never used for real page data."""
    def __init__(self,ref,at,count=0,registered=True):
        self.ref=ref;self.at=at;self.count=count;self.registered=registered;self.reads=0
    def read(self,ref,request):
        if ref!=self.ref or request is not None:raise AssertionError("Unexpected registry request")
        self.reads+=1;rows=[]
        for j in range(min(self.count,replay.RECENT)):
            dig=risk.digest({"workbench_fixture":j})
            q=dict(intent_id=replay._intent_id(dig),preview_digest=dig,envelope_digest=dig,source_evidence_id=dig,
                prepared_utc=(self.at-timedelta(seconds=1)).isoformat(),expires_utc=(self.at+timedelta(seconds=299)).isoformat(),
                source_expires_utc=(self.at+timedelta(seconds=299)).isoformat(),disposition="IDLE",checkpoint_ids=[])
            rows.append(dict(q,recorded_at=self.at.isoformat(),policy_id=replay.POLICY_ID))
        return dict(policy_id=replay.POLICY_ID,registered=self.registered,count=self.count,recent=rows,
                    matched=None,checkpoint_conflict=False,server_at=self.at.isoformat())
    def claim(self,*args,**kw):raise AssertionError("Registry write prohibited")

def self_test(profile):
    """Actual existing source fixtures plus fake provider and read-only registry."""
    checks=[]
    def check(label,fn):
        try:ok=fn() is True
        except Exception:ok=False
        checks.append(dict(label=label,status="PASS" if ok else "FAIL"))
    def rejects(fn):
        try:fn()
        except Exception:return True
        return False
    g,at=readiness.integrated._load("genesis");cur,ct=readiness.integrated._load("current")
    key="sk-fake-workbench-test";allow=lambda:True
    ag=dict(mode="aggregate",cohort="",lanes=[]);ob=dict(mode="observe",cohort="",lanes=[])
    ln=dict(mode="lane",cohort="arena",lanes=["btc-4h-baseline-bullish"])
    pr=dict(mode="pair",cohort="arena",lanes=["btc-4h-baseline-bullish","btc-4h-baseline-no-mixed"])
    cr=dict(mode="pair",cohort="arena",lanes=["btc-daily-baseline-bullish","btc-daily-baseline-unfiltered"])
    def init(s=g,t=at,**kw):
        reads=[];db=_FixtureRegistry(s["ref"],t)
        def fetch():reads.append(1);return s
        args=dict(fetch=fetch,registry_factory=lambda:db,clock=lambda:t,access=allow);args.update(kw)
        return initialize(profile,**args),reads,db
    first,reads,db=init();initial=first["state"]
    current,_,_=init(cur,ct);ci=current["state"]
    check("Pinned Step241 and all existing AI route contracts",lambda:contract(profile))
    check("Real 10/10 engineering setup and one source/registry read",lambda:initial is not None and first["setup"]["passed"]==10 and reads==[1] and db.reads==1)
    check("Initial session idle and no provider attempt",lambda:inspect(initial,profile,clock=lambda:at,access=allow)["state"]=="INITIALIZED" and initial["attempts"]==[])
    check("Initialization blocked by access",lambda:initialize(profile,fetch=lambda:(_ for _ in ()).throw(AssertionError()),registry_factory=lambda:db,clock=lambda:at,access=lambda:False)["state"] is None)
    check("Invalid tasks, lanes and pair scope rejected",lambda:not task_valid(dict(mode="pair",cohort="arena",lanes=[ln["lanes"][0],"btc-daily-baseline-bullish"])) and not task_valid(dict(mode="observe",cohort="",lanes=["fake"])) and not task_valid(dict(mode="unknown",cohort="",lanes=[])))
    def prep(task=ag,st=initial,s=g,t=at,k=key,master="1",route="1",**kw):
        calls=[];db=_FixtureRegistry(s["ref"],t)
        def fetch():calls.append(1);return s
        args=dict(fetch=fetch,registry_factory=lambda:db,clock=lambda:t,access=allow);args.update(kw)
        x=prepare_cycle(st,profile,task,k,master,route,**args)
        return x["state"],x["reason"],calls,db
    pa,reason,pc,pdb=prep()
    pl,_,_,_=prep(ln);pp,_,_,_=prep(pr)
    cp,_,_,_=prep(cr,ci,cur,ct)
    observed,why,oc,odb=prep(ob)
    check("Observation-only route: one source read, one registry read, no preview",lambda:why=="OBSERVED" and oc==[1] and odb.reads==1 and observed["preview"] is None and observed["runtime"]["history"][-1]["outcome"]=="IDLE_NO_ELIGIBLE")
    check("Aggregate observation shares one read and registry check",lambda:reason=="OK" and pc==[1] and pdb.reads==1 and pa["preview"]["inner"]["counts"]==pa["runtime"]["history"][-1]["research"])
    check("Single-lane preview uses existing exact Step244 payload",lambda:pl["preview"] is not None and outgoing(ln,pl["preview"]["inner"])==lane.payload(pl["preview"]["inner"]["diagnostic"]))
    check("Pair preview uses existing exact Step245 payload",lambda:pp["preview"] is not None and outgoing(pr,pp["preview"]["inner"])==comparison.payload(pp["preview"]["inner"]["diagnostic"]))
    check("Current reviewed fixture stays human-review-only",lambda:cp["runtime"]["history"][-1]["outcome"]=="REVIEW_REQUIRED" and cp["preview"]["inner"]["coverage"]["current_eligible"]==1)
    check("No request occurs on inspect",lambda:inspect(pa,profile,ag,key,"1","1",clock=lambda:at,access=allow)["can_send"] and pc==[1] and pdb.reads==1)
    check("Preview available with master off but cannot send",lambda:(lambda x:inspect(x,profile,ag,key,"0","1",clock=lambda:at,access=allow)["preview_ready"] and not inspect(x,profile,ag,key,"0","1",clock=lambda:at,access=allow)["can_send"])(prep(master="0")[0]))
    check("Route opt-in required",lambda:(lambda x:not inspect(x,profile,ag,key,"1","0",clock=lambda:at,access=allow)["can_send"])(prep(route="0")[0]))
    check("Selection changes invalidate exact preview",lambda:not inspect(pa,profile,ln,key,"1","1",clock=lambda:at,access=allow)["preview_ready"])
    check("Credential rotation invalidates exact preview",lambda:not inspect(pa,profile,ag,"sk-fake-rotated-test","1","1",clock=lambda:at,access=allow)["preview_ready"])
    check("Preview expires without renewing session",lambda:not inspect(pa,profile,ag,key,"1","1",clock=lambda:at+timedelta(seconds=TTL),access=allow)["preview_ready"])
    check("Expired runtime cannot observe",lambda:not inspect(initial,profile,clock=lambda:at+timedelta(seconds=1800),access=allow)["can_prepare"])
    check("Tampered session rejected",lambda:inspect(dict(pa,attempts=[{}]),profile,clock=lambda:at,access=allow)["state"]=="RESTART_REQUIRED")
    check("Risk policy change blocks session",lambda:inspect(pa,dict(profile,gross_equity_cap="0.21"),clock=lambda:at,access=allow)["state"]=="RESTART_REQUIRED")
    def res(st=pa,task=ag,t=at,k=key,master="1",route="1",consent=True,**kw):
        return reserve(st,profile,task,k,master,route,consent,clock=lambda:t,access=kw.get("access",allow))
    check("Consent alone cannot bypass disabled master",lambda:res(master="0")["ticket"] is None and res(master="0")["reason"]=="DISABLED")
    check("Consent alone cannot bypass task flag",lambda:res(route="0")["ticket"] is None)
    check("Missing key blocks reservation",lambda:res(k="")["reason"]=="KEY")
    check("No consent blocks reservation",lambda:res(consent=False)["reason"]=="CONSENT")
    check("Access loss blocks reservation",lambda:res(access=lambda:False)["reason"]=="ACCESS")
    r=res()
    check("Reserve consumes preview before I/O",lambda:r["ticket"] is not None and r["state"]["preview"] is None and r["state"]["attempts"][-1]["status"]=="RESERVED")
    check("Cannot reserve consumed preview again",lambda:res(st=r["state"])["ticket"] is None)
    def finish(rsv=r,task=ag,s=g,t=at,k=key,master="1",route="1",count=0,registered=True,**kw):
        calls=[];reads=[];db=_FixtureRegistry(s["ref"],t,count,registered)
        def fetch():reads.append(1);return s
        def send(secret,body):
            calls.append(body);return ROUTES[task["mode"]].fixture(_input(task,rsv["ticket"]["preview"]["inner"]))
        args=dict(fetch=fetch,registry_factory=lambda:db,clock=lambda:t,access=allow,transport=send);args.update(kw)
        x=complete(rsv["state"],rsv["ticket"],profile,task,k,master,route,**args)
        return x,calls,reads,db
    def success(st,task,s=g,t=at):
        rr=res(st,task,t)
        x,calls,reads,db=finish(rr,task,s,t)
        e=x["attempts"][-1]
        return e["status"]=="PASSED" and e["attempted"] is True and calls==[outgoing(task,rr["ticket"]["preview"]["inner"])] and reads==[1] and db.reads==1
    check("Aggregate exact route calls once after fresh registry revalidation",lambda:success(pa,ag))
    check("Individual exact route calls once after revalidation",lambda:success(pl,ln))
    check("Matched comparison exact route calls once after revalidation",lambda:success(pp,pr))
    check("Reviewed lane pair stays diagnostic only",lambda:success(cp,cr,cur,ct))
    passed,calls,rd,db=finish()
    check("Validated result private and execution disabled",lambda:passed["attempts"][-1]["status"]=="PASSED" and g["ref"] not in str(passed) and key not in str(passed) and inspect(passed,profile,clock=lambda:at,access=allow)["execution"]=="DISABLED")
    check("Completed reservation cannot be replayed",lambda:rejects(lambda:complete(passed,r["ticket"],profile,ag,key,"1","1",fetch=lambda:None,registry_factory=lambda:None,clock=lambda:at,access=allow)))
    check("Altered ticket rejected before transport",lambda:rejects(lambda:complete(r["state"],dict(r["ticket"],nonce="bad"),profile,ag,key,"1","1",fetch=lambda:None,registry_factory=lambda:None,clock=lambda:at,access=allow)))
    def withheld(reason,**kw):
        x,calls,_,_=finish(**kw);e=x["attempts"][-1]
        return e["status"]=="WITHHELD" and e["reason"]==reason and not calls and e["attempted"] is False and e["interpretation"] is None
    check("Changed registry count blocks provider",lambda:withheld("REGISTRY",count=1))
    check("Unregistered registry blocks provider",lambda:withheld("REGISTRY",registered=False))
    check("Fresh account mismatch blocks provider",lambda:withheld("CHANGED",s=dict(g,ref="b"*64)))
    check("Expired pending preview blocks provider",lambda:withheld("CLOCK",t=at+timedelta(seconds=TTL)))
    check("Disabled master after reservation blocks provider",lambda:withheld("DISABLED",master="0"))
    check("Access loss after reservation blocks provider",lambda:withheld("ACCESS",access=lambda:False))
    def invalid_response():
        def send(*_):return dict(object="response",status="incomplete")
        x,_,_,_=finish(transport=send);e=x["attempts"][-1]
        return e["status"]=="WITHHELD" and e["reason"]=="RESPONSE" and e["attempted"] is True and e["interpretation"] is None
    check("Provider refusal/incomplete response not accepted",invalid_response)
    def interrupted():
        x,why,_,_=prep(ag,r["state"])
        return why=="OK" and x["attempts"][0]["status"]=="WITHHELD" and x["attempts"][0]["reason"]=="INTERRUPTED" and x["attempts"][0]["attempted"] is None and x["preview"]["cycle"]==2
    check("Interrupted reservation never resumed and consumes shared attempt",interrupted)
    def cap():
        st=passed
        for task in (ln,pr):
            st,_,_,_=prep(task,st);rr=res(st,task);st,_,_,_=finish(rr,task)
        st,_,_,_=prep(ag,st);status=inspect(st,profile,ag,key,"1","1",clock=lambda:at,access=allow)
        return status["attempts"]==3 and status["passed"]==3 and status["preview_ready"] and not status["can_send"] and res(st)["reason"]=="LIMIT"
    check("Three attempts shared across all different AI modes",cap)
    check("Stopping invalidates pending preview",lambda:(lambda x:x["preview"] is None and inspect(x,profile,clock=lambda:at,access=allow)["state"]=="STOPPED")(stop(pa,clock=lambda:at)))
    def halted():
        db=_FixtureRegistry(g["ref"],at,registered=False)
        x,why,_,_=prep(ag,registry_factory=lambda:db)
        return why=="RUNTIME_HALTED" and x["preview"] is None and not inspect(x,profile,clock=lambda:at,access=allow)["can_prepare"]
    check("Failed observation terminally halts instead of uploading",halted)
    return checks

SELF_TEST_COUNT=44
