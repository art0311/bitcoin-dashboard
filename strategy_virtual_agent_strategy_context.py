"""Step244: user-selected frozen lane, descriptive gate interpretation only.

Rebuild verified Step233/234 evidence, bind consent to the selected lane and
its exact diagnostic row, and transmit only enumerated gate/check statuses.
No prices, economics, identifiers, forecasts, selection or order authority.
"""
from __future__ import annotations
import json
import time
from copy import deepcopy
from datetime import timedelta
import strategy_virtual_agent_research_context as base

adapter,runtime,risk,selection,readiness,replay=(base.adapter,base.runtime,base.risk,base.selection,base.readiness,base.replay)
rr=selection.rr
VERSION="STEP244_SELECTED_LANE_DIAGNOSTIC_V1"
BASE_POLICY="abcfe5e2cc5b462f47ff60248760b30d3346e4d26096440e9582e8514c8f4e65"
KEY_SECRET=base.KEY_SECRET
ENABLE_SECRET="STRATEGY_AGENT_STRATEGY_CONTEXT_ENABLED"
MODEL=base.MODEL
TTL=base.TTL
MAX_ATTEMPTS=base.MAX_ATTEMPTS
MAX_OUTPUT=base.MAX_OUTPUT
BASIS=("CURRENT","COMPLETED_TRIAL","WITHHELD")
INTAKE=("CURRENT_REVIEWED","HISTORICAL_REVIEWED","NOT_ELIGIBLE")
GATE_CLASS=("UNAVAILABLE","ALL_MET","NOT_ALL_MET")
PROMPT=("Interpret one user-selected frozen experimental lane's existing research diagnostic statuses only. "
        "Evidence basis: CURRENT for CURRENT_CONTEXT, COMPLETED_TRIAL for FINAL_TRIAL_CONTEXT, otherwise WITHHELD. "
        "Intake class: CURRENT_REVIEWED for INTAKE_CURRENT, HISTORICAL_REVIEWED for INTAKE_FINAL, otherwise NOT_ELIGIBLE. "
        "Count MET, NOT_MET and UNKNOWN independently among the six intake checks. "
        "Frozen gate class: UNAVAILABLE if gates is null, ALL_MET if every gate is PASS, otherwise NOT_ALL_MET. "
        "Return the exact schema, execution DISABLED. No ranking, economics, predictions, trade suggestions or additional text. "
        "Diagnostic input: ")
def _enum(values):return dict(type="string",enum=list(values))
PROPS=dict(evidence_basis=_enum(BASIS),intake_class=_enum(INTAKE),checks_met={"type":"integer"},
           checks_not_met={"type":"integer"},checks_unknown={"type":"integer"},
           frozen_gate_class=_enum(GATE_CLASS),execution=_enum(("DISABLED",)))
SCHEMA=dict(type="object",properties=PROPS,required=list(PROPS),additionalProperties=False)
def _policy():
    return risk.digest(dict(version=VERSION,base=BASE_POLICY,intake=rr.POLICY_ID,selection=selection.POLICY_ID,
        model=MODEL,ttl=TTL,attempts=MAX_ATTEMPTS,max_output=MAX_OUTPUT,flag=ENABLE_SECRET,
        prompt=PROMPT,schema=SCHEMA,checks=rr.CHECKS,gates=rr.ev.GATES,authority="SELECTED_LANE_DIAGNOSTIC_ONLY"))
POLICY_ID=_policy()
REASONS={**base.REASONS,"OK":"Selected lane diagnostic interpretation matched verified evidence.",
         "DISABLED":"Explicit Step244 strategy-context flag is off.",
         "SOURCE":"Fresh fully verified source, review registers or selected lane unavailable.",
         "CHANGED":"Selected lane checkpoint, diagnostic state, account or exact outgoing body changed; prepare again."}
def contract(profile):
    try:return _policy()==POLICY_ID and base.POLICY_ID==BASE_POLICY and base.contract(profile)
    except Exception:return False

def roster(cohort):
    return rr.handoff.rob.roster(cohort)
def lane_label(cohort,lane):
    return " · ".join(roster(cohort)[lane])
def _selection(cohort,lane):
    return type(cohort) is str and cohort in rr.NAMES and type(lane) is str and lane in roster(cohort)

def _input(d):
    if (type(d) is not dict or set(d)!={"availability","intake_state","checks","gates"} or
        d["availability"] not in rr.handoff.STATES or d["intake_state"] not in rr.STATES or
        type(d["checks"]) is not dict or set(d["checks"])!=set(rr.CHECKS) or
        any(v not in rr.CHECK_STATES for v in d["checks"].values()) or d["checks"]["batch"]!="MET"):
        raise ValueError("Invalid diagnostic fields")
    available=d["availability"] in rr.handoff.CONTEXT
    if d["checks"]["context"]!=("MET" if available else "NOT_MET"):
        raise ValueError("Availability differs")
    g=d["gates"]
    if available:
        if (type(g) is not dict or not any(set(g)==set(v) for v in rr.ev.GATES.values()) or
            any(v not in rr.ev.GATE_STATES for v in g.values()) or
            d["intake_state"] in ("CONTEXT_WITHHELD","BATCH_WITHHELD")):
            raise ValueError("Frozen gates unavailable")
    elif (g is not None or d["intake_state"]!="CONTEXT_WITHHELD" or
          any(d["checks"][k]!="UNKNOWN" for k in rr.CHECKS if k not in ("batch","context"))):
        raise ValueError("Withheld context cannot expose gates")
    state=d["intake_state"]
    if ((state in rr.INTAKE)!=all(v=="MET" for v in d["checks"].values()) or
        (state=="INTAKE_CURRENT" and d["availability"]!="CURRENT_CONTEXT") or
        (state=="INTAKE_FINAL" and d["availability"]!="FINAL_TRIAL_CONTEXT")):
        raise ValueError("Intake classification differs")
    return deepcopy(d)

def _diagnostic(row):
    cohort=row["cohort"]
    if (not _selection(cohort,row["lane_id"]) or row["verified"] is not True or
        row["execution"]!="DISABLED" or row["paper_qualified"] is not False or row["live_qualified"] is not False):
        raise ValueError("Lane boundary differs")
    gates=None
    if row["context_available"] is True:
        keys=set(rr.ev.GATES[cohort]);not_met=row["existing_gates_not_met"];unobserved=row["existing_gates_unobserved"]
        if (type(not_met) is not list or type(unobserved) is not list or
            len(set(not_met))!=len(not_met) or len(set(unobserved))!=len(unobserved) or
            set(not_met)&set(unobserved) or not (set(not_met)|set(unobserved))<=keys):
            raise ValueError("Gate partition differs")
        gates={k:"NOT_MET" if k in not_met else "UNOBSERVED" if k in unobserved else "PASS" for k in sorted(keys)}
    elif row["context_available"] is not False or row["existing_gates_not_met"] is not None or row["existing_gates_unobserved"] is not None:
        raise ValueError("Withheld gates differ")
    return _input(dict(availability=row["availability"],intake_state=row["state"],checks=row["checks"],gates=gates))

def expected(d):
    d=_input(d);checks=list(d["checks"].values());g=d["gates"]
    basis=BASIS[0] if d["availability"]=="CURRENT_CONTEXT" else BASIS[1] if d["availability"]=="FINAL_TRIAL_CONTEXT" else BASIS[2]
    intake=INTAKE[0] if d["intake_state"]=="INTAKE_CURRENT" else INTAKE[1] if d["intake_state"]=="INTAKE_FINAL" else INTAKE[2]
    return dict(evidence_basis=basis,intake_class=intake,checks_met=checks.count("MET"),checks_not_met=checks.count("NOT_MET"),
                checks_unknown=checks.count("UNKNOWN"),frozen_gate_class=GATE_CLASS[0] if g is None else GATE_CLASS[1] if all(v=="PASS" for v in g.values()) else GATE_CLASS[2],execution="DISABLED")

def payload(d):
    return dict(model=MODEL,input=PROMPT+json.dumps(_input(d),separators=(",",":"),sort_keys=True),
                store=False,stream=False,reasoning={"effort":"none"},tools=[],max_output_tokens=MAX_OUTPUT,
                text={"format":{"type":"json_schema","name":"selected_lane_diagnostic","strict":True,"schema":deepcopy(SCHEMA)}})

def _lane(saved,now,cohort,lane):
    m=rr.report(saved,saved["ref"],now=now)
    c=selection._catalog(m)
    counts=base._check_catalog(c)
    rows=[r for r in m["lanes"] if r["cohort"]==cohort and r["lane_id"]==lane]
    if len(rows)!=1:raise ValueError("Missing exact lane")
    row=rows[0];d=_diagnostic(row)
    return c,counts,d,risk.digest(row),row["revision"]

def _read(profile,cohort,lane,fetch,clock,access):
    if not runtime._allowed(access) or not contract(profile) or not _selection(cohort,lane):raise ValueError("Access or selection")
    start=runtime._at(clock);saved=fetch()
    if not runtime._allowed(access):raise ValueError("Access changed")
    now=runtime._at(clock);c,counts,d,row_id,revision=_lane(saved,now,cohort,lane)
    if not start<=runtime._stamp(c["source_read_started_utc"])<=runtime._stamp(saved["finished"])<=now:raise ValueError("Not fresh")
    expires=runtime._stamp(c["expires_utc"])
    if not start<=now<expires or now-start>timedelta(seconds=TTL):raise ValueError("Clock")
    tag=risk.digest(dict(purpose=VERSION,ref=saved["ref"])) if replay._hex(saved["ref"]) else None
    if tag is None:raise ValueError("Unverified account")
    return saved,counts,d,row_id,revision,tag,now,expires

def prepare(profile,cohort,lane,*,fetch,clock=selection.z.now_utc,access=lambda:False):
    if not runtime._allowed(access):return dict(preview=None,reason="ACCESS")
    if not contract(profile):return dict(preview=None,reason="POLICY")
    try:
        _,counts,d,row_id,rev,tag,now,expires=_read(profile,cohort,lane,fetch,clock,access)
        p=base._seal(dict(version=VERSION,policy_id=POLICY_ID,profile_id=risk.digest(profile),account_tag=tag,
            cohort=cohort,lane=lane,revision=rev,row_digest=row_id,diagnostic=d,coverage=counts,
            created_utc=now.isoformat(),expires_utc=min(expires,now+timedelta(seconds=TTL)).isoformat(),payload_digest=risk.digest(payload(d))))
        if not runtime._allowed(access) or not contract(profile):raise ValueError("Access changed")
        return dict(preview=p,reason="OK")
    except Exception:return dict(preview=None,reason="SOURCE")

def preview_valid(p,profile,cohort,lane,*,clock=selection.z.now_utc,access=lambda:False):
    try:
        if not runtime._allowed(access) or not contract(profile) or not _selection(cohort,lane):return False
        if (type(p) is not dict or set(p)!={"version","policy_id","profile_id","account_tag","cohort","lane","revision","row_digest","diagnostic","coverage","created_utc","expires_utc","payload_digest","digest"}
            or p["version"]!=VERSION or p["policy_id"]!=POLICY_ID or p["profile_id"]!=risk.digest(profile)
            or p["cohort"]!=cohort or p["lane"]!=lane or type(p["revision"]) is not int or p["revision"]<0
            or any(not replay._hex(p[k]) for k in ("account_tag","row_digest")) or base._seal(p)!=p
            or base._counts(p["coverage"])!=p["coverage"] or risk.digest(payload(p["diagnostic"]))!=p["payload_digest"]):return False
        now=runtime._at(clock);created=runtime._stamp(p["created_utc"]);expires=runtime._stamp(p["expires_utc"])
        return created<=now<expires<=created+timedelta(seconds=TTL)
    except Exception:return False

def _result(reason,attempted=False,usage=None,interpretation=None,snapshot=None,completed=None):
    return dict(status="PASSED" if reason=="OK" else "WITHHELD",reason=reason,attempted=attempted,usage=usage,
        interpretation=interpretation,snapshot=snapshot,completed_utc=completed,execution="DISABLED",submission_allowed=False)

def validate(response,diagnostic):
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
    obj=adapter._decode(text);want=expected(diagnostic)
    if type(obj) is not dict or set(obj)!=set(want) or any(type(obj[k]) is not type(want[k]) or obj[k]!=want[k] for k in want):
        raise ValueError("Interpretation contradicts input")
    usage=response.get("usage")
    if type(usage) is not dict:raise ValueError("Usage")
    i,o,t=(usage.get(k) for k in ("input_tokens","output_tokens","total_tokens"))
    if any(type(v) is not int for v in (i,o,t)) or not 0<i<=adapter.MAX_INPUT or not 0<o<=MAX_OUTPUT or t!=i+o:
        raise ValueError("Usage bounds")
    return want,dict(input_tokens=i,output_tokens=o,total_tokens=t)

def interpret(preview,profile,cohort,lane,key,enabled,consent,*,fetch,access=lambda:False,clock=selection.z.now_utc,
              monotonic=time.monotonic,transport=None):
    if not runtime._allowed(access):return _result("ACCESS")
    if not contract(profile):return _result("POLICY")
    if enabled!="1":return _result("DISABLED")
    if not adapter.key_present(key):return _result("KEY")
    if consent is not True:return _result("CONSENT")
    if not preview_valid(preview,profile,cohort,lane,clock=clock,access=access):return _result("PREVIEW")
    try:saved,counts,d,row_id,rev,tag,now,expires=_read(profile,cohort,lane,fetch,clock,access)
    except Exception:return _result("SOURCE")
    if (tag!=preview["account_tag"] or row_id!=preview["row_digest"] or rev!=preview["revision"] or
        d!=preview["diagnostic"] or counts!=preview["coverage"] or risk.digest(payload(d))!=preview["payload_digest"]):
        return _result("CHANGED")
    if not preview_valid(preview,profile,cohort,lane,clock=clock,access=access):return _result("PREVIEW")
    deadline=min(expires,runtime._stamp(preview["expires_utc"]))
    if runtime._at(clock)>=deadline:return _result("CLOCK")
    try:
        started=monotonic();res=(transport or adapter._post)(key,payload(d))
        if not runtime._allowed(access):return _result("ACCESS",True)
        if not contract(profile):return _result("POLICY",True)
        now=runtime._at(clock)
        if not 0<=monotonic()-started<=adapter.ACCEPT_SECONDS or not runtime._stamp(preview["created_utc"])<=now<deadline:
            return _result("CLOCK",True)
        try:
            _,again,dd,identity,revision=_lane(saved,now,cohort,lane)
            if (again,dd,identity,revision)!=(counts,d,row_id,rev):return _result("CHANGED",True)
        except Exception:return _result("SOURCE",True)
        insight,usage=validate(res,d)
        if not runtime._allowed(access):return _result("ACCESS",True)
        snap=dict(cohort=cohort,lane=lane,revision=rev,diagnostic=d,coverage=counts)
        return _result("OK",True,usage,insight,snap,now.isoformat())
    except adapter._ProbeError as exc:
        reason=str(exc)
        return _result(reason if reason in ("NETWORK","AUTH","RATE_LIMIT","MODEL","PROVIDER","RESPONSE") else "NETWORK",True)
    except Exception:return _result("RESPONSE",True)

def fixture(d):
    res=adapter.fixture()
    res["output"][0]["content"][0]["text"]=json.dumps(expected(d))
    return res

def self_test(profile):
    """Offline source fixtures and fake transport; no external requests."""
    checks=[]
    def check(label,fn):
        try:ok=fn() is True
        except Exception:ok=False
        checks.append(dict(label=label,status="PASS" if ok else "FAIL"))
    def rejects(fn):
        try:fn()
        except Exception:return True
        return False
    g,at=readiness.integrated._load("genesis")
    cur,ct=readiness.integrated._load("current")
    co="arena";lane="btc-4h-baseline-bullish";eligible="btc-daily-baseline-unfiltered";review="btc-daily-baseline-bullish"
    access=lambda:True
    def prep(s=g,t=at,l=lane,c=co):
        return prepare(profile,c,l,fetch=lambda:s,clock=lambda:t,access=access)["preview"]
    p=prep();cp=prep(cur,ct,eligible);rp=prep(cur,ct,review)
    check("Pinned existing model and risk contracts",lambda:contract(profile))
    check("All 162 unique frozen lane selections",lambda:sum(len(roster(k)) for k in rr.NAMES)==162)
    check("Fresh verified withheld lane",lambda:p is not None and p["diagnostic"]["gates"] is None and expected(p["diagnostic"])["evidence_basis"]=="WITHHELD")
    check("Verified current reviewed lane",lambda:cp is not None and expected(cp["diagnostic"])["intake_class"]=="CURRENT_REVIEWED" and expected(cp["diagnostic"])["checks_met"]==6)
    check("Current human review still required",lambda:rp is not None and rp["diagnostic"]["intake_state"]=="REVIEW_REQUIRED" and expected(rp["diagnostic"])["intake_class"]=="NOT_ELIGIBLE")
    def historical():
        d=deepcopy(cp["diagnostic"]);d.update(availability="FINAL_TRIAL_CONTEXT",intake_state="INTAKE_FINAL")
        return expected(d)["intake_class"]=="HISTORICAL_REVIEWED" and expected(d)["evidence_basis"]=="COMPLETED_TRIAL"
    check("Synthetic historical classification is not current",historical)
    check("Non-roster lane rejected",lambda:prep(l="unknown") is None)
    def attempt(pp=p,s=g,t=at,l=lane,c=co,**kw):
        calls=[]
        def send(key,body):
            calls.append(body);return fixture(pp["diagnostic"])
        args=dict(key="sk-fake-test-only",enabled="1",consent=True,fetch=lambda:s,access=access,clock=lambda:t,transport=send)
        args.update(kw);result=interpret(pp,args.pop("profile",profile),c,l,**args)
        return result,calls
    def no_send(reason,**kw):
        r,c=attempt(**kw);return r["reason"]==reason and not c and not r["attempted"]
    check("Disabled flag blocks transport",lambda:no_send("DISABLED",enabled="0"))
    check("Explicit consent required",lambda:no_send("CONSENT",consent=False))
    check("Dedicated key required",lambda:no_send("KEY",key=""))
    check("Desk access required",lambda:no_send("ACCESS",access=lambda:False))
    check("Changed risk policy rejected",lambda:no_send("POLICY",profile=dict(profile,gross_equity_cap="0.21")))
    check("Alternate lane cannot reuse consent",lambda:no_send("PREVIEW",l=eligible))
    check("Expired preview withheld",lambda:no_send("PREVIEW",t=at+timedelta(seconds=TTL)))
    check("Changed diagnostic checksum withheld",lambda:no_send("PREVIEW",pp=dict(p,revision=1)))
    check("Rehashed wrong checkpoint withheld",lambda:no_send("CHANGED",pp=base._seal(dict(p,row_digest="a"*64))))
    check("Changed identity withheld",lambda:no_send("CHANGED",pp=base._seal(dict(p,account_tag="a"*64))))
    check("Unknown source read withheld",lambda:no_send("SOURCE",s={}))
    check("Old source read withheld",lambda:no_send("SOURCE",t=at+timedelta(seconds=5)))
    def success():
        r,c=attempt();return r["status"]=="PASSED" and r["execution"]=="DISABLED" and r["submission_allowed"] is False and c==[payload(p["diagnostic"])]
    check("Exactly one matching diagnostic request",success)
    check("Current reviewed fixture still grants no authority",lambda:attempt(pp=cp,s=cur,t=ct,l=eligible)[0]["status"]=="PASSED" and attempt(pp=cp,s=cur,t=ct,l=eligible)[0]["submission_allowed"] is False)
    def privacy():
        b=payload(cp["diagnostic"]);raw=b["input"].split("Diagnostic input: ")[1]
        return (json.loads(raw)==cp["diagnostic"] and set(json.loads(raw))=={"availability","intake_state","checks","gates"} and
            all(x not in str(b) for x in (cur["ref"],eligible,cp["row_digest"],"BTC/USD","sk-fake-test-only")) and
            b["tools"]==[] and b["store"] is False and b["max_output_tokens"]==256)
    check("Only bounded diagnostic statuses leave app",privacy)
    check("Withheld gates cannot be turned into passes",lambda:rejects(lambda:payload(dict(p["diagnostic"],gates=cp["diagnostic"]["gates"]))))
    check("Unrecognized diagnostic fields rejected",lambda:rejects(lambda:payload(dict(p["diagnostic"],price=100))))
    def malformed(change):
        x=fixture(p["diagnostic"]);change(x)
        return rejects(lambda:validate(x,p["diagnostic"]))
    def change_field(**kw):
        return lambda x:x["output"][0]["content"][0].update(text=json.dumps(dict(expected(p["diagnostic"]),**kw)))
    check("Reject false current evidence",lambda:malformed(change_field(evidence_basis="CURRENT")))
    check("Reject false eligibility",lambda:malformed(change_field(intake_class="CURRENT_REVIEWED")))
    check("Reject incorrect check arithmetic",lambda:malformed(change_field(checks_met=6)))
    check("Reject invented gate pass",lambda:malformed(change_field(frozen_gate_class="ALL_MET")))
    check("Reject extra output or execution authority",lambda:malformed(change_field(execution="ENABLED",order="fixture")))
    check("Reject refusal",lambda:malformed(lambda x:x["output"][0].update(content=[dict(type="refusal",refusal="fixture")])))
    check("Reject incomplete response",lambda:malformed(lambda x:x.update(status="incomplete")))
    check("Reject tool output",lambda:malformed(lambda x:x["output"].append(dict(type="function_call"))))
    check("Reject incorrect token usage",lambda:malformed(lambda x:x["usage"].update(output_tokens=257)))
    check("Reject unexpected model",lambda:malformed(lambda x:x.update(model="other")))
    check("Reject duplicate JSON keys",lambda:malformed(lambda x:x["output"][0]["content"][0].update(text=json.dumps(expected(p["diagnostic"]))[:-1]+',"execution":"DISABLED"}')))
    def late():
        ticks=iter((0,31));r,_=attempt(monotonic=lambda:next(ticks))
        return r["reason"]=="CLOCK" and r["attempted"] and r["interpretation"] is None
    check("Late provider response withheld",late)
    def loss():
        allowed=[True]
        def send(*_):allowed[0]=False;return fixture(p["diagnostic"])
        r,_=attempt(access=lambda:allowed[0],transport=send)
        return r["reason"]=="ACCESS" and r["attempted"] and r["interpretation"] is None
    check("Access loss after send withholds response",loss)
    return checks

SELF_TEST_COUNT=37
