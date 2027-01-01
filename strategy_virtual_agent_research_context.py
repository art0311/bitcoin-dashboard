"""Step243 — manually consented, bounded aggregate research interpretation.

Fresh Step205/232–234 verification; only five integer counts leave the app.
No strategy references, prices, raw research, credentials in prompt, tools,
free-form outputs, decisions, registry/broker writes or scheduling. Step241
and Step242 remain separate. Re-read before send; report is historical.
"""
from __future__ import annotations
import json
import time
from copy import deepcopy
from datetime import timedelta
import strategy_virtual_agent_model_interface as adapter

runtime=adapter.runtime
risk=runtime.risk
readiness=runtime.readiness
selection=runtime.selection
replay=runtime.replay
VERSION="STEP243_AGGREGATE_RESEARCH_INTERPRETATION_V1"
MODEL=adapter.MODEL
ENABLE_SECRET="STRATEGY_AGENT_RESEARCH_TEST_ENABLED"
KEY_SECRET=adapter.KEY_SECRET
TTL=180
MAX_ATTEMPTS=3
MAX_OUTPUT=adapter.MAX_OUTPUT
COUNT_KEYS=("verified_sources","verified_scopes","verified_lanes","current_eligible","historical_eligible")
COVERAGE="FULL_CATALOG_VERIFIED"
CURRENT=("NO_CURRENT_REVIEWED_REFERENCES","CURRENT_REVIEWED_REFERENCES_PRESENT")
HISTORICAL=("NO_HISTORICAL_REVIEWED_REFERENCES","HISTORICAL_REVIEWED_REFERENCES_PRESENT")
LIMITATION="RESEARCH_ELIGIBILITY_ONLY"
PROMPT=("Classify the following verified aggregate experimental research counts. "
        "This is a descriptive research audit, not trading advice or strategy selection. "
        "Choose the current and historical labels according to whether the respective count is zero or positive. "
        "Compute other_lanes as verified_lanes minus current_eligible minus historical_eligible. "
        "Return the prescribed coverage, current, historical, other_lanes, limitation, execution fields. "
        "No forecasts, recommendations, strategy selection or other text. Historical references are not current. "
        "Aggregate input: ")
SCHEMA=dict(type="object",properties={
    "coverage":{"type":"string","enum":[COVERAGE]},
    "current":{"type":"string","enum":list(CURRENT)},
    "historical":{"type":"string","enum":list(HISTORICAL)},
    "other_lanes":{"type":"integer"},
    "limitation":{"type":"string","enum":[LIMITATION]},
    "execution":{"type":"string","enum":["DISABLED"]}},
    required=["coverage","current","historical","other_lanes","limitation","execution"],additionalProperties=False)
ADAPTER_POLICY="82555587171b45d3e84ef662be6e98982b36af478a353df7dfe7861c070b4ace"
READINESS_POLICY=runtime.READINESS_POLICY
def _policy():
    return risk.digest(dict(version=VERSION,adapter=ADAPTER_POLICY,readiness=READINESS_POLICY,
        fields=COUNT_KEYS,ttl=TTL,attempts=MAX_ATTEMPTS,model=MODEL,output=MAX_OUTPUT,key=KEY_SECRET,
        enable=ENABLE_SECRET,schema=SCHEMA,prompt=PROMPT,authority="AGGREGATE_INTERPRETATION_ONLY"))
POLICY_ID=_policy()
REASONS={**adapter.REASONS,
    "OK":"Structured aggregate interpretation independently matched the verified counts.",
    "DISABLED":"Explicit Step243 research-test flag is off.",
    "SOURCE":"Fresh verified research and both review registers were unavailable.",
    "PREVIEW":"Preview absent, invalid, consumed or expired; prepare again.",
    "CHANGED":"Fresh aggregate or account identity differs from the consented preview. Prepare again.",
    "CLOCK":"Preview or response acceptance window expired.",
    "RESPONSE":"Provider response refused, incomplete, inconsistent with evidence or outside the exact contract.",
}
def contract(profile):
    try:
        return _policy()==POLICY_ID and adapter.POLICY_ID==ADAPTER_POLICY and adapter.contract(profile)
    except Exception:
        return False

def _result(reason,attempted=False,usage=None,interpretation=None,counts=None,completed=None):
    return dict(status="PASSED" if reason=="OK" else "WITHHELD",reason=reason,attempted=attempted,
                usage=usage,interpretation=interpretation,counts=counts,completed_utc=completed,
                execution="DISABLED",submission_allowed=False)

def _counts(x):
    if type(x) is not dict or set(x)!=set(COUNT_KEYS) or any(type(x[k]) is not int for k in COUNT_KEYS) or not runtime._research_valid(x):
        raise ValueError("Invalid aggregate")
    return {k:x[k] for k in COUNT_KEYS}
def expected(counts):
    c=_counts(counts)
    return dict(coverage=COVERAGE,current=CURRENT[int(c["current_eligible"]>0)],
                historical=HISTORICAL[int(c["historical_eligible"]>0)],
                other_lanes=c["verified_lanes"]-c["current_eligible"]-c["historical_eligible"],
                limitation=LIMITATION,execution="DISABLED")

def payload(counts):
    c=_counts(counts)
    return dict(model=MODEL,input=PROMPT+json.dumps(c,separators=(",",":"),sort_keys=True),
                store=False,stream=False,reasoning={"effort":"none"},tools=[],max_output_tokens=MAX_OUTPUT,
                text={"format":{"type":"json_schema","name":"research_aggregate_interpretation","strict":True,"schema":deepcopy(SCHEMA)}})

def _account(ref):
    if not replay._hex(ref):raise ValueError("Unverified identity")
    return risk.digest(dict(purpose=VERSION,ref=ref))
def _check_catalog(c):
    if not readiness._intake(c):raise ValueError("Intake unavailable")
    return _counts(runtime._research(readiness._summary(c)))
def _read(profile,fetch,clock,access):
    """Exactly one authorized fresh collection plus local manifest rebuild."""
    if not runtime._allowed(access) or not contract(profile):raise ValueError("Access or policy")
    start=runtime._at(clock);saved=fetch()
    if not runtime._allowed(access):raise ValueError("Access changed")
    now=runtime._at(clock);ref=saved["ref"]
    c=selection.catalog(saved,ref,now=now)
    counts=_check_catalog(c)
    if not start<=runtime._stamp(c["source_read_started_utc"])<=runtime._stamp(saved["finished"])<=now:
        raise ValueError("Not a fresh source collection")
    expires=runtime._stamp(c["expires_utc"])
    if not start<=now<expires or now-start>timedelta(seconds=TTL):
        raise ValueError("Source clock expired")
    return saved,c,counts,_account(ref),now,expires

def _seal(preview):
    p=deepcopy(preview);p.pop("digest",None);p["digest"]=risk.digest(p);return p
def prepare(profile,*,fetch,clock=selection.z.now_utc,access=lambda:False):
    if not runtime._allowed(access):return dict(preview=None,reason="ACCESS")
    if not contract(profile):return dict(preview=None,reason="POLICY")
    try:
        saved,c,counts,tag,now,expires=_read(profile,fetch,clock,access)
        # Retain only aggregate, timestamps and internal checksums in session.
        p=_seal(dict(version=VERSION,policy_id=POLICY_ID,profile_id=risk.digest(profile),account_tag=tag,
            created_utc=now.isoformat(),expires_utc=min(expires,now+timedelta(seconds=TTL)).isoformat(),
            counts=counts,payload_digest=risk.digest(payload(counts))))
        if not runtime._allowed(access) or not contract(profile):raise ValueError("Access or policy changed")
        return dict(preview=p,reason="OK")
    except Exception:
        return dict(preview=None,reason="SOURCE")

def preview_valid(p,profile,*,clock=selection.z.now_utc,access=lambda:False):
    try:
        if not runtime._allowed(access) or not contract(profile):return False
        if (type(p) is not dict or set(p)!={"version","policy_id","profile_id","account_tag","created_utc","expires_utc","counts","payload_digest","digest"}
            or p["version"]!=VERSION or p["policy_id"]!=POLICY_ID or p["profile_id"]!=risk.digest(profile)
            or not replay._hex(p["account_tag"]) or _seal(p)!=p
            or risk.digest(payload(p["counts"]))!=p["payload_digest"]):return False
        now=runtime._at(clock);created=runtime._stamp(p["created_utc"]);expires=runtime._stamp(p["expires_utc"])
        return created<=now<expires and expires<=created+timedelta(seconds=TTL)
    except Exception:return False

def validate(response,counts):
    """Exact output shape, independent semantic check, bounded usage."""
    if (type(response) is not dict or response.get("object")!="response" or response.get("status")!="completed"
        or response.get("model")!=MODEL or response.get("error") is not None or response.get("incomplete_details") is not None):
        raise ValueError("Response identity")
    out=response.get("output")
    if type(out) is not list or not 1<=len(out)<=2:raise ValueError("Output count")
    messages=[]
    for item in out:
        if type(item) is not dict:raise ValueError("Output item")
        if item.get("type")=="message":messages.append(item)
        elif item.get("type")=="reasoning" and item.get("summary")==[] and item.get("content") in (None,[]):pass
        else:raise ValueError("Unexpected output item")
    if len(messages)!=1:raise ValueError("Message count")
    msg=messages[0];parts=msg.get("content")
    if (msg.get("role")!="assistant" or msg.get("status")!="completed" or type(parts) is not list
        or len(parts)!=1 or type(parts[0]) is not dict or parts[0].get("type")!="output_text"
        or parts[0].get("annotations") not in (None,[])):
        raise ValueError("Message content")
    text=parts[0].get("text")
    if type(text) is not str or len(text)>1024:raise ValueError("Text boundary")
    obj=adapter._decode(text);want=expected(counts)
    if type(obj) is not dict or set(obj)!=set(want) or any(type(obj[k]) is not type(want[k]) or obj[k]!=want[k] for k in want):
        raise ValueError("Interpretation contradicts input")
    usage=response.get("usage")
    if type(usage) is not dict:raise ValueError("Usage")
    i,o,t=(usage.get(k) for k in ("input_tokens","output_tokens","total_tokens"))
    if any(type(v) is not int for v in (i,o,t)) or not 0<i<=adapter.MAX_INPUT or not 0<o<=MAX_OUTPUT or t!=i+o:
        raise ValueError("Usage bounds")
    return want,dict(input_tokens=i,output_tokens=o,total_tokens=t)

def interpret(preview,profile,key,enabled,consent,*,fetch,access=lambda:False,clock=selection.z.now_utc,
              monotonic=time.monotonic,transport=None):
    """Single explicit attempt; requires fresh matching aggregate. Does not
    re-upload a prior snapshot. Caller consumes preview pre-attempt."""
    if not runtime._allowed(access):return _result("ACCESS")
    if not contract(profile):return _result("POLICY")
    if enabled!="1":return _result("DISABLED")
    if not adapter.key_present(key):return _result("KEY")
    if consent is not True:return _result("CONSENT")
    if not preview_valid(preview,profile,clock=clock,access=access):return _result("PREVIEW")
    try:saved,c,counts,tag,now,expires=_read(profile,fetch,clock,access)
    except Exception:return _result("SOURCE")
    if tag!=preview["account_tag"] or counts!=preview["counts"] or risk.digest(payload(counts))!=preview["payload_digest"]:
        return _result("CHANGED")
    if not preview_valid(preview,profile,clock=clock,access=access):return _result("PREVIEW")
    deadline=min(expires,runtime._stamp(preview["expires_utc"]))
    if runtime._at(clock)>=deadline:return _result("CLOCK")
    # All identity and request boundaries passed; only now may transport run.
    try:
        started=monotonic();res=(transport or adapter._post)(key,payload(counts))
        if not runtime._allowed(access):return _result("ACCESS",True)
        if not contract(profile):return _result("POLICY",True)
        now=runtime._at(clock)
        if not 0<=monotonic()-started<=adapter.ACCEPT_SECONDS or not runtime._stamp(preview["created_utc"])<=now<deadline:
            return _result("CLOCK",True)
        try:
            again=selection.catalog(saved,saved["ref"],now=now)
            if _check_catalog(again)!=counts or readiness._summary(again)!=readiness._summary(c):
                return _result("CHANGED",True)
        except Exception:return _result("SOURCE",True)
        insight,usage=validate(res,counts)
        if not runtime._allowed(access):return _result("ACCESS",True)
        return _result("OK",True,usage,insight,counts,now.isoformat())
    except adapter._ProbeError as exc:
        reason=str(exc)
        return _result(reason if reason in ("NETWORK","AUTH","RATE_LIMIT","MODEL","PROVIDER","RESPONSE") else "NETWORK",True)
    except Exception:return _result("RESPONSE",True)

def fixture(counts):
    res=adapter.fixture()
    res["output"][0]["content"][0]["text"]=json.dumps(expected(counts))
    return res

def self_test(profile):
    """Local fixture checks only, using actual embedded verified source fixtures."""
    checks=[]
    def check(label,fn):
        try:ok=fn() is True
        except Exception:ok=False
        checks.append(dict(label=label,status="PASS" if ok else "FAIL"))
    genesis,at=readiness.integrated._load("genesis")
    current,at_current=readiness.integrated._load("current")
    access=lambda:True
    prep=lambda s=genesis,t=at:prepare(profile,fetch=lambda:s,clock=lambda:t,access=access)["preview"]
    p=prep()
    check("Pinned Step241–242 and existing risk contract",lambda:contract(profile))
    check("Verified genesis aggregate only",lambda:p is not None and p["counts"]==dict(verified_sources=5,verified_scopes=17,verified_lanes=162,current_eligible=0,historical_eligible=0))
    check("Current-reviewed alternate fixture",lambda:prep(current,at_current)["counts"]["current_eligible"]==1)
    def attempt(p=p,s=genesis,t=at,**kw):
        calls=[]
        def send(key,body):
            calls.append(body);return fixture(p["counts"])
        opts=dict(key="sk-fake-test-only",enabled="1",consent=True,fetch=lambda:s,access=access,clock=lambda:t,transport=send)
        opts.update(kw)
        result=interpret(p,opts.pop("profile",profile),**opts)
        return result,calls
    check("No transport when disabled",lambda:attempt(enabled="0")[0]["reason"]=="DISABLED" and not attempt(enabled="0")[1])
    check("No transport without consent",lambda:attempt(consent=False)[0]["reason"]=="CONSENT" and not attempt(consent=False)[1])
    check("No transport without key",lambda:attempt(key="")[0]["reason"]=="KEY" and not attempt(key="")[1])
    check("No transport without access",lambda:attempt(access=lambda:False)[0]["reason"]=="ACCESS" and not attempt(access=lambda:False)[1])
    check("No transport on changed profile",lambda:attempt(profile=dict(profile,gross_equity_cap="0.21"))[0]["reason"]=="POLICY")
    check("Expired preview withheld",lambda:attempt(t=at+timedelta(seconds=TTL))[0]["reason"]=="PREVIEW")
    check("Altered preview checksum withheld",lambda:attempt(p=dict(p,counts=dict(p["counts"],current_eligible=1)))[0]["reason"]=="PREVIEW")
    check("Rehashed wrong aggregate does not authorize send",lambda:attempt(p=_seal(dict(p,counts=dict(p["counts"],current_eligible=1),payload_digest=risk.digest(payload(dict(p["counts"],current_eligible=1))))))[0]["reason"]=="CHANGED")
    check("Wrong account tag withheld",lambda:attempt(p=_seal(dict(p,account_tag="a"*64)))[0]["reason"]=="CHANGED")
    check("Missing source read withheld",lambda:attempt(s={})[0]["reason"]=="SOURCE")
    check("Stale source read withheld",lambda:attempt(t=at+timedelta(seconds=5))[0]["reason"]=="SOURCE")
    def request_ok():
        result,calls=attempt()
        return result["status"]=="PASSED" and len(calls)==1 and calls[0]==payload(p["counts"]) and result["interpretation"]==expected(p["counts"])
    check("One exact aggregate-only request and validated result",request_ok)
    check("No credentials, identifiers, research text or tools in payload",lambda:payload(p["counts"])["input"]==PROMPT+json.dumps(p["counts"],sort_keys=True,separators=(",",":")) and payload(p["counts"])["tools"]==[] and payload(p["counts"])["store"] is False and genesis["ref"] not in str(payload(p["counts"])))
    def malformed(change):
        x=fixture(p["counts"]);change(x)
        try:validate(x,p["counts"])
        except Exception:return True
        return False
    def change_field(**kw):
        return lambda x:x["output"][0]["content"][0].update(text=json.dumps(dict(expected(p["counts"]),**kw)))
    check("Reject contradictory current interpretation",lambda:malformed(change_field(current=CURRENT[1])))
    check("Reject contradictory historical interpretation",lambda:malformed(change_field(historical=HISTORICAL[1])))
    check("Reject wrong lane arithmetic",lambda:malformed(change_field(other_lanes=161)))
    check("Reject extra text or execution authority",lambda:malformed(change_field(execution="ENABLED",note="fixture")))
    check("Reject refusal",lambda:malformed(lambda x:x["output"][0].update(content=[dict(type="refusal",refusal="fixture")])))
    check("Reject incomplete response",lambda:malformed(lambda x:x.update(status="incomplete")))
    check("Reject tool output",lambda:malformed(lambda x:x["output"].append(dict(type="function_call"))))
    check("Reject over-bound or inconsistent usage",lambda:malformed(lambda x:x["usage"].update(output_tokens=257)))
    check("Reject unexpected model",lambda:malformed(lambda x:x.update(model="other")))
    check("Reject duplicate JSON keys",lambda:malformed(lambda x:x["output"][0]["content"][0].update(text=json.dumps(expected(p["counts"]))[:-1]+',"execution":"DISABLED"}')))
    def late():
        ticks=iter((0,31));r,_=attempt(monotonic=lambda:next(ticks))
        return r["reason"]=="CLOCK" and r["attempted"] and r["interpretation"] is None
    check("Late provider response withheld",late)
    def loss():
        allowed=[True]
        def send(*_):allowed[0]=False;return fixture(p["counts"])
        r,_=attempt(access=lambda:allowed[0],transport=send)
        return r["reason"]=="ACCESS" and r["attempted"] and r["interpretation"] is None
    check("Access loss after request withholds interpretation",loss)
    return checks
