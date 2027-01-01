"""Step255: optional consented interpretation of a recorded Step254 checkpoint.

No fresh market/research read; exact local checkpoint revalidation before and
after one provider attempt. Only verified aggregate counts, comparison statuses
and gap count leave the dashboard. No source identifiers, positions, prices,
free-form input, model tools, strategy selection, forecasts or external writes.
"""
from __future__ import annotations
import json
import time
from copy import deepcopy
from secrets import token_hex
from datetime import timedelta
import strategy_virtual_agent_supervised_checkpoint as cp
import strategy_virtual_agent_research_context as ctx

br,monitor,risk,selection,runtime,adapter=cp.br,cp.monitor,cp.risk,cp.selection,cp.runtime,ctx.adapter
VIEW="AI checkpoint interpretation"
VERSION="STEP255_CHECKPOINT_INTERPRETATION_V1"
PINNED_CHECKPOINT="dd58004e43add5d5b347628e56141996457759e8bdd09f55598e7eb0c7987908"
PINNED_CONTEXT="abcfe5e2cc5b462f47ff60248760b30d3346e4d26096440e9582e8514c8f4e65"
MODEL=adapter.MODEL
KEY_SECRET=adapter.KEY_SECRET
ENABLE_SECRET="STRATEGY_AGENT_CHECKPOINT_TEST_ENABLED"
CONTEXT_SECRET=ctx.ENABLE_SECRET
MAX_ATTEMPTS=3
FIELDS=tuple(monitor.FIELDS)
STATUSES=("NOT_COMPARED","MATCHED","DIFFERENT")
CLASSES=tuple(br.CLASSIFICATIONS)
LIMITATION="RECORDED_RESEARCH_ONLY"
PROMPT=("Describe only the supplied recorded research checkpoint. All five fields in each comparison are "
        "NOT_COMPARED for a baseline. Otherwise classify BASELINE if neither comparison exists, UNCHANGED if both "
        "have zero DIFFERENT, PERSISTING if preceding has zero differences but baseline has any, RETURNED if "
        "preceding has differences but baseline has zero, CHANGED if both have differences. Count DIFFERENT fields in "
        "each comparison; use zero for NOT_COMPARED, not a claim of matching evidence. Classify verification_gap as "
        "GAP_PRESENT if failed_gap is positive, otherwise NO_GAP. Compute other_lanes as verified_lanes minus "
        "current_eligible minus historical_eligible. Classify current and historical reference presence using the "
        "specified literals. Return only the schema; no forecasts, recommendations, decisions or actions. Input: ")
def _enum(*v):return dict(type="string",enum=list(v))
SCHEMA=dict(type="object",properties={
    "classification":_enum(*CLASSES),"preceding_differences":{"type":"integer"},"baseline_differences":{"type":"integer"},
    "verification_gap":_enum("GAP_PRESENT","NO_GAP"),"current":_enum(*ctx.CURRENT),"historical":_enum(*ctx.HISTORICAL),
    "other_lanes":{"type":"integer"},"limitation":_enum(LIMITATION),"execution":_enum("DISABLED")},
    required=["classification","preceding_differences","baseline_differences","verification_gap","current","historical","other_lanes","limitation","execution"],
    additionalProperties=False)
REASONS={**adapter.REASONS,"OK":"Exact structured checkpoint interpretation independently matched the recorded evidence.",
    "DISABLED":"Checkpoint and existing aggregate research enable flags must both be on.",
    "PREVIEW":"Exact acknowledged Step254 observation is missing, changed or expired.",
    "LIMIT":"Local attempt limit reached or this exact observation was already reserved.",
    "INTERRUPTED":"Attempt was reserved but not completed; billing status may be unknown.",
    "RESPONSE":"Response was refused, incomplete, invalid, or inconsistent with the exact checkpoint."}
def _policy():
    return risk.digest(dict(version=VERSION,checkpoint=PINNED_CHECKPOINT,context=PINNED_CONTEXT,model=MODEL,
        key=KEY_SECRET,enable=ENABLE_SECRET,context_enable=CONTEXT_SECRET,attempts=MAX_ATTEMPTS,
        fields=FIELDS,prompt=PROMPT,schema=SCHEMA,authority="RECORDED_CHECKPOINT_INTERPRETATION_ONLY"))
POLICY_ID=_policy()
def contract(profile):
    try:return _policy()==POLICY_ID and cp.POLICY_ID==PINNED_CHECKPOINT and ctx.POLICY_ID==PINNED_CONTEXT and cp.contract(profile) and ctx.contract(profile)
    except Exception:return False
def _seal(x):return br._seal(x)
def _tag(binding,profile):
    if type(binding) is not str or not binding or len(binding)>1024:raise ValueError("Binding")
    return risk.digest(dict(purpose=VERSION,binding=binding,profile=risk.digest(profile)))
def _data(d):
    if type(d) is not dict or set(d)!={"counts","preceding","baseline","failed_gap"}:raise ValueError("Input shape")
    counts=ctx._counts(d["counts"])
    if type(d["failed_gap"]) is not int or not 0<=d["failed_gap"]<monitor.MAX_ATTEMPTS:raise ValueError("Gap")
    for name in ("preceding","baseline"):
        c=d[name]
        if type(c) is not dict or set(c)!=set(FIELDS) or any(type(x) is not str or x not in STATUSES for x in c.values()):raise ValueError("Status values")
        if "NOT_COMPARED" in c.values() and set(c.values())!={"NOT_COMPARED"}:raise ValueError("Partial comparison")
    if ("NOT_COMPARED" in d["preceding"].values())!=("NOT_COMPARED" in d["baseline"].values()):raise ValueError("Incomplete baseline")
    return deepcopy(dict(d,counts=counts))
def expected(d):
    d=_data(d);p=sum(x=="DIFFERENT" for x in d["preceding"].values());b=sum(x=="DIFFERENT" for x in d["baseline"].values())
    classification="BASELINE" if "NOT_COMPARED" in d["preceding"].values() else "CHANGED" if p and b else "RETURNED" if p else "PERSISTING" if b else "UNCHANGED"
    e=ctx.expected(d["counts"])
    return dict(classification=classification,preceding_differences=p,baseline_differences=b,
        verification_gap="GAP_PRESENT" if d["failed_gap"] else "NO_GAP",current=e["current"],historical=e["historical"],
        other_lanes=e["other_lanes"],limitation=LIMITATION,execution="DISABLED")
def payload(d):
    d=_data(d)
    return dict(model=MODEL,input=PROMPT+json.dumps(d,separators=(",",":"),sort_keys=True),store=False,stream=False,
        reasoning={"effort":"none"},tools=[],max_output_tokens=adapter.MAX_OUTPUT,
        text={"format":{"type":"json_schema","name":"recorded_checkpoint_interpretation","strict":True,"schema":deepcopy(SCHEMA)}})
def prepare(source,binding,profile,*,clock=selection.z.now_utc,access=lambda:False):
    """Construct exact local preview only; re-render never extends expiry."""
    try:
        if not contract(profile) or not runtime._allowed(access):return None
        v=cp.inspect(source,binding,profile,clock=clock,access=access);b=v["brief"]
        if not v["valid"] or not b or not v["acknowledged"]:return None
        def statuses(c):return {k:"NOT_COMPARED" if c is None else "DIFFERENT" if k in c["fields"] else "MATCHED" for k in FIELDS}
        data=_data(dict(counts=b["coverage"],preceding=statuses(b["comparison"]),baseline=statuses(b["baseline_comparison"]),failed_gap=b["failed_gap"]))
        if expected(data)["classification"]!=b["classification"]:return None
        return _seal(dict(version=VERSION,policy_id=POLICY_ID,binding_tag=_tag(binding,profile),source_id=v["state_id"],
            brief_id=b["brief_id"],attempt=b["attempt"],observed_utc=b["observed_utc"],expires_utc=b["display_expires_utc"],
            data=data,payload_digest=risk.digest(payload(data))))
    except Exception:return None
def _preview_shape(p,binding,profile):
    if (type(p) is not dict or set(p)!={"version","policy_id","binding_tag","source_id","brief_id","attempt","observed_utc","expires_utc","data","payload_digest","digest"}
        or p["version"]!=VERSION or p["policy_id"]!=POLICY_ID or p["binding_tag"]!=_tag(binding,profile)
        or _seal(p)!=p or not all(monitor._hex(p[x]) for x in ("source_id","brief_id","payload_digest"))
        or type(p["attempt"]) is not int or not 1<=p["attempt"]<=monitor.MAX_ATTEMPTS
        or not br._stamp(p["observed_utc"])<br._stamp(p["expires_utc"])
        or risk.digest(payload(p["data"]))!=p["payload_digest"]):raise ValueError("Preview identity")
def matches(p,source,binding,profile,*,clock=selection.z.now_utc,access=lambda:False):
    try:
        _preview_shape(p,binding,profile)
        return prepare(source,binding,profile,clock=clock,access=access)==p
    except Exception:return False
def validate(response,d):
    if (type(response) is not dict or response.get("object")!="response" or response.get("status")!="completed"
        or response.get("model")!=MODEL or response.get("error") is not None or response.get("incomplete_details") is not None):raise ValueError("Response identity")
    out=response.get("output")
    if type(out) is not list or not 1<=len(out)<=2:raise ValueError("Output count")
    messages=[]
    for item in out:
        if type(item) is not dict:raise ValueError("Output item")
        if item.get("type")=="message":messages.append(item)
        elif item.get("type")=="reasoning" and item.get("summary")==[] and item.get("content") in (None,[]):pass
        else:raise ValueError("Output type")
    if len(messages)!=1:raise ValueError("Message count")
    msg=messages[0];parts=msg.get("content")
    if (msg.get("role")!="assistant" or msg.get("status")!="completed" or type(parts) is not list or len(parts)!=1
        or type(parts[0]) is not dict or parts[0].get("type")!="output_text" or parts[0].get("annotations") not in (None,[])):raise ValueError("Message content")
    text=parts[0].get("text")
    if type(text) is not str or len(text)>1024:raise ValueError("Text boundary")
    obj=adapter._decode(text);want=expected(d)
    if type(obj) is not dict or set(obj)!=set(want) or any(type(obj[k]) is not type(want[k]) or obj[k]!=want[k] for k in want):raise ValueError("Response inconsistent")
    return want,_usage(response.get("usage"))
def _usage(usage):
    if type(usage) is not dict:raise ValueError("Usage")
    i,o,t=(usage.get(k) for k in ("input_tokens","output_tokens","total_tokens"))
    if any(type(v) is not int for v in (i,o,t)) or not 0<i<=adapter.MAX_INPUT or not 0<o<=adapter.MAX_OUTPUT or t!=i+o:raise ValueError("Usage")
    return dict(input_tokens=i,output_tokens=o,total_tokens=t)

def new(binding,profile,*,access=lambda:False):
    if not contract(profile) or not runtime._allowed(access):return None
    return _seal(dict(version=VERSION,policy_id=POLICY_ID,binding_tag=_tag(binding,profile),entries=[],execution="DISABLED"))
def _ledger(s,binding,profile):
    if (type(s) is not dict or set(s)!={"version","policy_id","binding_tag","entries","execution","digest"}
        or s["version"]!=VERSION or s["policy_id"]!=POLICY_ID or s["binding_tag"]!=_tag(binding,profile)
        or s["execution"]!="DISABLED" or _seal(s)!=s or type(s["entries"]) is not list or len(s["entries"])>MAX_ATTEMPTS):raise ValueError("Ledger")
    seen=set();last=None
    for i,e in enumerate(s["entries"],1):
        if (type(e) is not dict or set(e)!={"attempt","preview","started_utc","finished_utc","reservation_digest","status","reason","attempted","usage","findings"}
            or type(e["attempt"]) is not int or e["attempt"]!=i or not monitor._hex(e["reservation_digest"])):raise ValueError("Entry")
        p=e["preview"];_preview_shape(p,binding,profile);start=br._stamp(e["started_utc"])
        if p["brief_id"] in seen or not br._stamp(p["observed_utc"])<=start<br._stamp(p["expires_utc"]) or last is not None and start<last:raise ValueError("Entry chronology")
        seen.add(p["brief_id"])
        if e["status"]=="RESERVED":
            if e["reason"]!="INTERRUPTED" or e["finished_utc"] is not None or any(e[k] is not None for k in ("usage","findings","attempted")):raise ValueError("Reservation")
            last=start
        else:
            last=br._stamp(e["finished_utc"])
            if last<start or type(e["attempted"]) is not bool:raise ValueError("Completion")
            if e["status"]=="PASSED":
                if e["reason"]!="OK" or e["attempted"] is not True or e["findings"]!=expected(p["data"]) or _usage(e["usage"])!=e["usage"] or last>=br._stamp(p["expires_utc"]):raise ValueError("Accepted result")
            elif e["status"]=="WITHHELD":
                if e["reason"] not in REASONS or e["reason"]=="OK" or e["findings"] is not None or e["usage"] is not None:raise ValueError("Withheld result")
            else:raise ValueError("Status")
    return s
def inspect(s,p,source,binding,profile,*,clock=selection.z.now_utc,access=lambda:False):
    out=dict(valid=False,preview_ready=False,can_reserve=False,attempts=0,history=[],last=None,execution="DISABLED")
    try:
        if not contract(profile) or not runtime._allowed(access):return out
        _ledger(s,binding,profile)
        now=br._at(clock)
        if s["entries"] and now<br._stamp(s["entries"][-1]["finished_utc"] or s["entries"][-1]["started_utc"]):return out
        ready=matches(p,source,binding,profile,clock=lambda:now,access=access)
        entries=s["entries"];duplicate=ready and any(e["preview"]["brief_id"]==p["brief_id"] for e in entries)
        history=[dict(attempt=e["attempt"],observation=e["preview"]["attempt"],observed_utc=e["preview"]["observed_utc"],status=e["status"],reason=e["reason"],
                      attempted=e["attempted"],usage=deepcopy(e["usage"]),findings=deepcopy(e["findings"]),finished_utc=e["finished_utc"]) for e in entries]
        return dict(out,valid=True,preview_ready=ready,can_reserve=bool(ready and not duplicate and len(entries)<MAX_ATTEMPTS),attempts=len(entries),history=history,last=history[-1] if history else None)
    except Exception:return out
def reserve(s,p,source,binding,profile,key,enabled,context_enabled,consent,*,clock=selection.z.now_utc,access=lambda:False):
    v=inspect(s,p,source,binding,profile,clock=clock,access=access)
    if not v["can_reserve"] or enabled!="1" or context_enabled!="1" or not adapter.key_present(key) or consent is not True:return dict(state=s,ticket=None)
    now=br._at(clock)
    if not br._stamp(p["observed_utc"])<=now<br._stamp(p["expires_utc"]) or not runtime._allowed(access):return dict(state=s,ticket=None)
    ticket=token_hex(32);n=deepcopy(s)
    n["entries"].append(dict(attempt=len(n["entries"])+1,preview=deepcopy(p),started_utc=now.isoformat(),finished_utc=None,
        reservation_digest=risk.digest(ticket),status="RESERVED",reason="INTERRUPTED",attempted=None,usage=None,findings=None))
    n=_seal(n);_ledger(n,binding,profile);return dict(state=n,ticket=ticket)
def run(s,ticket,current,binding,profile,key,enabled,context_enabled,*,clock=selection.z.now_utc,access=lambda:False,monotonic=time.monotonic,transport=None):
    """UI must persist reservation before calling; never resumes a ticket after rerun."""
    _ledger(s,binding,profile)
    if not s["entries"]:raise ValueError("No attempt")
    e=s["entries"][-1];p=e["preview"]
    if e["status"]!="RESERVED" or type(ticket) is not str or risk.digest(ticket)!=e["reservation_digest"]:raise ValueError("Reservation changed")
    attempted=False;reason="PREVIEW";findings=usage=None
    def fresh():return matches(p,current(),binding,profile,clock=clock,access=access)
    try:
        if not runtime._allowed(access):reason="ACCESS"
        elif not contract(profile):reason="POLICY"
        elif enabled!="1" or context_enabled!="1":reason="DISABLED"
        elif not adapter.key_present(key):reason="KEY"
        elif fresh() and runtime._allowed(access) and br._at(clock)<br._stamp(p["expires_utc"]):
            started=monotonic();attempted=True;response=(transport or adapter._post)(key,payload(p["data"]))
            if not runtime._allowed(access):reason="ACCESS"
            elif not 0<=monotonic()-started<=adapter.ACCEPT_SECONDS or br._at(clock)>=br._stamp(p["expires_utc"]):reason="CLOCK"
            elif not fresh():reason="PREVIEW"
            else:
                findings,usage=validate(response,p["data"]);reason="OK"
    except adapter._ProbeError as exc:
        reason=str(exc) if str(exc) in ("NETWORK","AUTH","RATE_LIMIT","MODEL","PROVIDER","RESPONSE") else "NETWORK"
    except Exception:reason="RESPONSE"
    now=br._at(clock)
    if now<br._stamp(e["started_utc"]):raise ValueError("Clock reversal")
    if reason=="OK" and (not runtime._allowed(access) or now>=br._stamp(p["expires_utc"])):reason="CLOCK"
    n=deepcopy(s);n["entries"][-1].update(status="PASSED" if reason=="OK" else "WITHHELD",reason=reason,attempted=attempted,
        finished_utc=now.isoformat(),findings=findings if reason=="OK" else None,usage=usage if reason=="OK" else None)
    n=_seal(n);_ledger(n,binding,profile);return n
def fixture(d):
    r=adapter.fixture();r["output"][0]["content"][0]["text"]=json.dumps(expected(d));return r

def self_test(profile):
    checks=[]
    def check(label,fn):
        try:ok=fn() is True
        except Exception:ok=False
        checks.append(dict(label=label,status="PASS" if ok else "FAIL"))
    g,at=cp.readiness.integrated._load("genesis");binding="checkpoint-ai-fixture";allow=lambda:True
    def t(n):return at+timedelta(seconds=n)
    def kw(n=0):return dict(clock=lambda:t(n),access=allow)
    db=cp.wb._FixtureRegistry(g["ref"],at)
    s=cp.start(None,None,binding,profile,**kw())
    r=cp.reserve(s,s["digest"],binding,profile,**kw())
    first=cp.complete(r["state"],r["ticket"],binding,profile,fetch=lambda:g,registry_factory=lambda:db,**kw())
    def ack(s,n):
        v=cp.inspect(s,binding,profile,**kw(n))
        return cp.acknowledge(s,v["state_id"],v["brief"]["brief_id"],True,binding,profile,**kw(n))
    a1=ack(first,0);snap=first["monitor"]["entries"][0]["snapshot"]
    # Explicit local fixture projections; validate through original monitor schema.
    def append(s,n,patch=None,failed=False):
        m=deepcopy(s["monitor"]);i=len(m["entries"])+1;now=t(n)
        q=None if failed else br._seal(dict(snap,started_utc=now.isoformat(),finished_utc=now.isoformat(),
            expires_utc=(now+timedelta(seconds=60)).isoformat(),**(patch or {})))
        m["entries"].append(dict(attempt=i,started_utc=now.isoformat(),finished_utc=now.isoformat(),
            status="WITHHELD" if failed else "VERIFIED",reason="VERIFICATION_WITHHELD" if failed else "OK",
            reservation_digest=risk.digest(dict(fixture=i)),source_tag=None if failed else m["source_tag"],snapshot=q))
        m=br._seal(m);monitor._validate(m);return cp._seal(m,s["ledger"])
    second=append(a1,1);a2=ack(second,1)
    third=append(a2,2,{"registry_count":1});a3=ack(third,2)
    failed=append(a3,3,failed=True);fourth=append(failed,4,{"registry_count":1});a4=ack(fourth,4)
    returned=append(a4,5);a5=ack(returned,5)
    def prep(s=a1,n=0,**extra):return prepare(s,binding,profile,**dict(kw(n),**extra))
    p1=prep();p2=prep(a2,1);p3=prep(a3,2);p4=prep(a4,4);p5=prep(a5,5)
    empty=new(binding,profile,access=allow);key="sk-fixture-only"
    def res(s=empty,p=p1,source=a1,n=0,**extra):
        return reserve(s,p,source,binding,profile,**dict(key=key,enabled="1",context_enabled="1",consent=True,**kw(n))|extra)
    calls=[]
    def good_send(k,body):
        calls.append(body);data=json.loads(body["input"][len(PROMPT):]);return fixture(data)
    def finish(r,source=a1,n=0,**extra):
        options=dict(key=key,enabled="1",context_enabled="1",transport=good_send,**kw(n));options.update(extra)
        return run(r["state"],r["ticket"],lambda:source,binding,profile,**options)
    def view(s,p=p1,source=a1,n=0,**extra):return inspect(s,p,source,binding,profile,**dict(kw(n),**extra))
    def rejected(mod):
        x=fixture(p1["data"]);mod(x)
        try:validate(x,p1["data"])
        except Exception:return True
        return False
    r1=res();s1=finish(r1);r2=res(s1,p2,a2,1);s2=finish(r2,a2,1);r3=res(s2,p3,a3,2);s3=finish(r3,a3,2)
    check("Pinned Step254 and existing aggregate adapter contracts",lambda:contract(profile))
    check("No checkpoint means no preview",lambda:prep(None) is None)
    check("Unacknowledged checkpoint cannot be previewed",lambda:prep(first) is None)
    check("Acknowledged first observation classifies baseline",lambda:expected(p1["data"])["classification"]=="BASELINE")
    check("Second exact observation classifies unchanged",lambda:expected(p2["data"])["classification"]=="UNCHANGED")
    check("Changed evidence classified exactly",lambda:expected(p3["data"])["classification"]=="CHANGED")
    check("Persistent baseline change and gap preserved",lambda:expected(p4["data"])["classification"]=="PERSISTING" and expected(p4["data"])["verification_gap"]=="GAP_PRESENT")
    check("Return to baseline classified without resolution inference",lambda:expected(p5["data"])["classification"]=="RETURNED")
    check("Failed latest capture suppresses previous preview",lambda:prep(failed,3) is None)
    check("Original expiry is never extended",lambda:prep(a1,1)==p1 and prep(a1,181) is None)
    check("Wrong account binding withheld",lambda:prepare(a1,"other",profile,**kw()) is None)
    check("Access loss withholds preview",lambda:prep(access=lambda:False) is None)
    check("Outgoing body contains only bounded projected data",lambda:json.loads(payload(p1["data"])["input"][len(PROMPT):])==p1["data"] and set(p1["data"])=={"counts","preceding","baseline","failed_gap"})
    check("No raw checkpoint identifiers, tools or storage",lambda:all(x not in json.dumps(payload(p1["data"])) for x in (p1["brief_id"],p1["source_id"],binding,g["ref"])) and payload(p1["data"])["tools"]==[] and payload(p1["data"])["store"] is False)
    check("No reserve without new enable",lambda:res(enabled="0")["ticket"] is None)
    check("No reserve without existing context enable",lambda:res(context_enabled="0")["ticket"] is None)
    check("No reserve without explicit Boolean consent",lambda:all(res(consent=x)["ticket"] is None for x in (False,1,None,"yes")))
    check("No reserve without key",lambda:res(key="")["ticket"] is None)
    check("No reserve on stale preview",lambda:res(p=p1,source=a2,n=1)["ticket"] is None)
    check("No reserve on expired preview",lambda:res(n=181)["ticket"] is None)
    check("No reserve on access loss",lambda:res(access=lambda:False)["ticket"] is None)
    check("Reservation consumed before transport",lambda:view(r1["state"])["attempts"]==1 and view(r1["state"])["last"]["status"]=="RESERVED")
    check("Same observation blocked after reservation",lambda:res(r1["state"])["ticket"] is None)
    check("First accepted result exact and token usage bounded",lambda:view(s1)["last"]["findings"]==expected(p1["data"]) and view(s1)["last"]["usage"]["total_tokens"]==124)
    check("Same observation blocked after pass",lambda:res(s1)["ticket"] is None)
    check("Different observation allowed within bounded limit",lambda:view(s2,p2,a2,1)["attempts"]==2 and view(s2,p2,a2,1)["last"]["status"]=="PASSED")
    check("Three reserved attempts consume entire local limit",lambda:view(s3,p4,a4,4)["attempts"]==3 and not view(s3,p4,a4,4)["can_reserve"])
    check("Historical result remains labeled and not current preview",lambda:not view(s1,p1,a2,1)["preview_ready"] and view(s1,p1,a2,1)["last"]["status"]=="PASSED")
    check("Exactly one transport per successful attempt",lambda:len(calls)==3 and calls[0]==payload(p1["data"]))
    def failtest(source=a1,n=0,**extra):
        sent=[]
        def send(k,b):sent.append(1);return fixture(p1["data"])
        x=finish(r1,source,n,**dict(transport=send,**extra));return x["entries"][-1],sent
    check("Changed checkpoint before send consumes reservation without provider",lambda:failtest(a2,1)[0]["reason"]=="PREVIEW" and not failtest(a2,1)[1])
    check("Expired checkpoint before send blocks provider",lambda:not failtest(n=181)[1])
    check("Disable flag changed before send blocks provider",lambda:not failtest(enabled="0")[1])
    check("Access lost before send blocks provider",lambda:not failtest(access=lambda:False)[1])
    changed=[a1];sent=[]
    def change_send(k,b):sent.append(1);changed[0]=a2;return fixture(p1["data"])
    changed_out=run(r1["state"],r1["ticket"],lambda:changed[0],binding,profile,key,"1","1",clock=lambda:t(1),access=allow,transport=change_send)
    check("Checkpoint changed during request withholds result",lambda:len(sent)==1 and changed_out["entries"][-1]["reason"]=="PREVIEW" and changed_out["entries"][-1]["findings"] is None)
    check("Wrong model rejected",lambda:rejected(lambda x:x.update(model="other")))
    check("Refusal rejected",lambda:rejected(lambda x:x["output"][0]["content"][0].update(type="refusal")))
    check("Extra free-form output rejected",lambda:rejected(lambda x:x["output"].append(dict(type="tool_call"))))
    check("Wrong classification rejected",lambda:rejected(lambda x:x["output"][0]["content"][0].update(text=json.dumps(dict(expected(p1["data"]),classification="UNCHANGED")))))
    check("Wrong arithmetic rejected",lambda:rejected(lambda x:x["output"][0]["content"][0].update(text=json.dumps(dict(expected(p1["data"]),other_lanes=0)))))
    check("Invalid token usage rejected",lambda:rejected(lambda x:x["usage"].update(total_tokens=0)))
    check("Tampered ledger withheld",lambda:not view(dict(s1,digest="bad"))["valid"])
    check("No additional evidence reads from previews, reserve or provider",lambda:db.reads==1)
    check("Strategy execution always disabled",lambda:all(view(s,p1,a1,2)["execution"]=="DISABLED" for s in (empty,s1,s2,s3)))
    return checks
SELF_TEST_COUNT=43
