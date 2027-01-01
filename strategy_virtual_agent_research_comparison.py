"""Step245: two explicitly selected frozen research lanes, diagnostic comparison.

A matched cohort/asset/timeframe/capture revision is mandatory. Both rows are
rebuilt together from the existing verified research handoff. Compare statuses,
never strategy profitability, ranking, predictions, selection or permissions.
No identifiers or raw research leave the application. One consented request.
"""
from __future__ import annotations
import json
import time
from copy import deepcopy
from datetime import timedelta
import strategy_virtual_agent_strategy_context as lane_context

base=lane_context.base
adapter,runtime,risk,selection,readiness,replay,rr=(base.adapter,base.runtime,base.risk,base.selection,base.readiness,base.replay,lane_context.rr)
VERSION="STEP245_MATCHED_PAIR_DIAGNOSTICS_V1"
LANE_POLICY="23291b5ffb778ed061e8a28495569951d438ec958de8c08a63961bfb0c25781e"
KEY_SECRET=base.KEY_SECRET
ENABLE_SECRET="STRATEGY_AGENT_COMPARISON_ENABLED"
MODEL=base.MODEL
TTL=base.TTL
MAX_ATTEMPTS=base.MAX_ATTEMPTS
MAX_OUTPUT=base.MAX_OUTPUT
BASIS=("MATCHED_CURRENT","MATCHED_COMPLETED_TRIAL","NOT_COMPARABLE")
CHECK_KEYS=tuple(sorted(rr.CHECKS))
GATE_KEYS=tuple(sorted({k for g in rr.ev.GATES.values() for k in g}))
PROMPT=("Compare the existing research diagnostic statuses of two manually selected frozen lanes A and B. "
        "The app already verified a common capture scope and revision; this is only a status audit, not a performance comparison. "
        "Set gate_basis to MATCHED_CURRENT only if both availability values are CURRENT_CONTEXT, "
        "MATCHED_COMPLETED_TRIAL only if both are FINAL_TRIAL_CONTEXT, otherwise NOT_COMPARABLE. "
        "Return different_checks (six intake check keys whose A/B statuses differ), "
        "shared_unmet_checks (both NOT_MET), shared_unknown_checks (both UNKNOWN). "
        "For matched gate basis return different_gates (A/B frozen gate statuses differ), "
        "shared_unmet_gates (both NOT_MET), shared_unobserved_gates (both UNOBSERVED). "
        "For NOT_COMPARABLE return empty arrays for all three gate fields; do not infer gate results. "
        "Every array contains only applicable exact keys, no duplicates, sorted alphabetically. "
        "Return execution DISABLED. No rank, winner, strategy recommendation, forecast, trade or text outside schema. "
        "Comparison input: ")
def _enum(values):return dict(type="string",enum=list(values))
def _arr(values):return dict(type="array",items=_enum(values))
PROPS=dict(gate_basis=_enum(BASIS),different_checks=_arr(CHECK_KEYS),shared_unmet_checks=_arr(CHECK_KEYS),
           shared_unknown_checks=_arr(CHECK_KEYS),different_gates=_arr(GATE_KEYS),shared_unmet_gates=_arr(GATE_KEYS),
           shared_unobserved_gates=_arr(GATE_KEYS),execution=_enum(("DISABLED",)))
SCHEMA=dict(type="object",properties=PROPS,required=list(PROPS),additionalProperties=False)
def _policy():
    return risk.digest(dict(version=VERSION,lane_policy=LANE_POLICY,model=MODEL,ttl=TTL,attempts=MAX_ATTEMPTS,
        output=MAX_OUTPUT,flag=ENABLE_SECRET,prompt=PROMPT,schema=SCHEMA,checks=rr.CHECKS,gates=rr.ev.GATES,
        authority="MATCHED_PAIR_DIAGNOSTICS_ONLY",scope="same cohort, asset, frame, scope_asset, revision"))
POLICY_ID=_policy()
REASONS={**lane_context.REASONS,
    "OK":"Matched-pair diagnostic differences and shared evidence gaps independently verified.",
    "DISABLED":"Explicit Step245 comparison flag is off.",
    "SELECTION":"Choose two distinct frozen lanes within the same cohort, asset and timeframe.",
    "SOURCE":"Fresh verified source, review registers or matched capture revision unavailable.",
    "CHANGED":"At least one selected row, shared revision, account, coverage or outgoing body changed; prepare again."}
def contract(profile):
    try:return _policy()==POLICY_ID and lane_context.POLICY_ID==LANE_POLICY and lane_context.contract(profile)
    except Exception:return False

def roster(cohort):return lane_context.roster(cohort)
def lane_label(cohort,lane):return lane_context.lane_label(cohort,lane)
def matched_options(cohort,lane):
    if not lane_context._selection(cohort,lane):return []
    r=roster(cohort)
    return sorted((k for k in r if k!=lane and r[k][:2]==r[lane][:2]),key=lambda k:r[k])
def selection_valid(cohort,a,b):
    try:return lane_context._selection(cohort,a) and lane_context._selection(cohort,b) and b in matched_options(cohort,a)
    except Exception:return False

def _basis(a,b):
    if a["availability"]==b["availability"]=="CURRENT_CONTEXT":return BASIS[0]
    if a["availability"]==b["availability"]=="FINAL_TRIAL_CONTEXT":return BASIS[1]
    return BASIS[2]

def _input(d):
    if type(d) is not dict or set(d)!={"a","b"}:raise ValueError("Unexpected pair input")
    a=lane_context._input(d["a"]);b=lane_context._input(d["b"])
    if a["gates"] is not None and b["gates"] is not None and set(a["gates"])!=set(b["gates"]):
        raise ValueError("Different frozen gate definitions")
    return dict(a=a,b=b)

def _for_cohort(d,cohort):
    d=_input(d)
    if any(x["gates"] is not None and set(x["gates"])!=set(rr.ev.GATES[cohort]) for x in d.values()):
        raise ValueError("Gate definition differs from frozen cohort")
    return d

def _differences(a,b):return sorted(k for k in a if a[k]!=b[k])
def _shared(a,b,value):return sorted(k for k in a if a[k]==b[k]==value)
def expected(d):
    d=_input(d);a,b=d["a"],d["b"];basis=_basis(a,b);ac,bc=a["checks"],b["checks"]
    ag,bg=(a["gates"],b["gates"]) if basis!=BASIS[2] else ({},{})
    return dict(gate_basis=basis,different_checks=_differences(ac,bc),shared_unmet_checks=_shared(ac,bc,"NOT_MET"),
        shared_unknown_checks=_shared(ac,bc,"UNKNOWN"),different_gates=_differences(ag,bg),
        shared_unmet_gates=_shared(ag,bg,"NOT_MET"),shared_unobserved_gates=_shared(ag,bg,"UNOBSERVED"),execution="DISABLED")

def payload(d):
    return dict(model=MODEL,input=PROMPT+json.dumps(_input(d),separators=(",",":"),sort_keys=True),
        store=False,stream=False,reasoning={"effort":"none"},tools=[],max_output_tokens=MAX_OUTPUT,
        text={"format":{"type":"json_schema","name":"matched_pair_diagnostic","strict":True,"schema":deepcopy(SCHEMA)}})

def _pair_rows(rows,cohort,a,b):
    if not selection_valid(cohort,a,b):raise ValueError("Unmatched selection")
    found=[]
    for lane in (a,b):
        subset=[r for r in rows if r["cohort"]==cohort and r["lane_id"]==lane]
        if len(subset)!=1:raise ValueError("Missing or duplicate frozen lane")
        row=subset[0];r=roster(cohort)[lane]
        if (row["asset"],row["frame"])!=r[:2] or type(row["scope_asset"]) is not str:
            raise ValueError("Capture scope identity differs")
        if type(row["revision"]) is not int or row["revision"]<0:raise ValueError("Invalid capture revision")
        found.append(row)
    arow,brow=found
    if any(arow[k]!=brow[k] for k in ("cohort","asset","frame","scope_asset","revision")):
        raise ValueError("Pair is not from a matched capture revision")
    d=_for_cohort(dict(a=lane_context._diagnostic(arow),b=lane_context._diagnostic(brow)),cohort)
    return d,[risk.digest(arow),risk.digest(brow)],arow["revision"]

def _pair(saved,now,cohort,a,b):
    # One manifest rebuild verifies the existing cross-lane shared scope invariants.
    m=rr.report(saved,saved["ref"],now=now)
    c=selection._catalog(m);counts=base._check_catalog(c)
    d,ids,rev=_pair_rows(m["lanes"],cohort,a,b)
    return c,counts,d,ids,rev

def _read(profile,cohort,a,b,fetch,clock,access):
    if not runtime._allowed(access) or not contract(profile) or not selection_valid(cohort,a,b):raise ValueError("Access or selection")
    start=runtime._at(clock);saved=fetch()
    if not runtime._allowed(access):raise ValueError("Access changed")
    now=runtime._at(clock);c,counts,d,ids,rev=_pair(saved,now,cohort,a,b)
    if not start<=runtime._stamp(c["source_read_started_utc"])<=runtime._stamp(saved["finished"])<=now:raise ValueError("Not fresh")
    expires=runtime._stamp(c["expires_utc"])
    if not start<=now<expires or now-start>timedelta(seconds=TTL):raise ValueError("Clock")
    tag=risk.digest(dict(purpose=VERSION,ref=saved["ref"])) if replay._hex(saved["ref"]) else None
    if tag is None:raise ValueError("Unverified account")
    return saved,counts,d,ids,rev,tag,now,expires

def prepare(profile,cohort,a,b,*,fetch,clock=selection.z.now_utc,access=lambda:False):
    if not runtime._allowed(access):return dict(preview=None,reason="ACCESS")
    if not contract(profile):return dict(preview=None,reason="POLICY")
    if not selection_valid(cohort,a,b):return dict(preview=None,reason="SELECTION")
    try:
        _,counts,d,ids,rev,tag,now,expires=_read(profile,cohort,a,b,fetch,clock,access)
        p=base._seal(dict(version=VERSION,policy_id=POLICY_ID,profile_id=risk.digest(profile),account_tag=tag,
            cohort=cohort,lanes=[a,b],revision=rev,row_digests=ids,diagnostic=d,coverage=counts,
            created_utc=now.isoformat(),expires_utc=min(expires,now+timedelta(seconds=TTL)).isoformat(),payload_digest=risk.digest(payload(d))))
        if not runtime._allowed(access) or not contract(profile):raise ValueError("Access changed")
        return dict(preview=p,reason="OK")
    except Exception:return dict(preview=None,reason="SOURCE")

def preview_valid(p,profile,cohort,a,b,*,clock=selection.z.now_utc,access=lambda:False):
    try:
        if not runtime._allowed(access) or not contract(profile) or not selection_valid(cohort,a,b):return False
        if (type(p) is not dict or set(p)!={"version","policy_id","profile_id","account_tag","cohort","lanes","revision","row_digests","diagnostic","coverage","created_utc","expires_utc","payload_digest","digest"}
            or p["version"]!=VERSION or p["policy_id"]!=POLICY_ID or p["profile_id"]!=risk.digest(profile)
            or p["cohort"]!=cohort or p["lanes"]!=[a,b] or type(p["revision"]) is not int or p["revision"]<0
            or type(p["row_digests"]) is not list or len(p["row_digests"])!=2 or len(set(p["row_digests"]))!=2
            or any(not replay._hex(x) for x in [p["account_tag"],*p["row_digests"]]) or base._seal(p)!=p
            or base._counts(p["coverage"])!=p["coverage"] or _for_cohort(p["diagnostic"],cohort)!=p["diagnostic"]
            or risk.digest(payload(p["diagnostic"]))!=p["payload_digest"]):return False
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

def interpret(preview,profile,cohort,a,b,key,enabled,consent,*,fetch,access=lambda:False,clock=selection.z.now_utc,
              monotonic=time.monotonic,transport=None):
    if not runtime._allowed(access):return _result("ACCESS")
    if not contract(profile):return _result("POLICY")
    if enabled!="1":return _result("DISABLED")
    if not adapter.key_present(key):return _result("KEY")
    if consent is not True:return _result("CONSENT")
    if not preview_valid(preview,profile,cohort,a,b,clock=clock,access=access):return _result("PREVIEW")
    try:saved,counts,d,ids,rev,tag,now,expires=_read(profile,cohort,a,b,fetch,clock,access)
    except Exception:return _result("SOURCE")
    if (tag!=preview["account_tag"] or ids!=preview["row_digests"] or rev!=preview["revision"] or
        d!=preview["diagnostic"] or counts!=preview["coverage"] or risk.digest(payload(d))!=preview["payload_digest"]):
        return _result("CHANGED")
    if not preview_valid(preview,profile,cohort,a,b,clock=clock,access=access):return _result("PREVIEW")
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
            _,again,dd,identity,revision=_pair(saved,now,cohort,a,b)
            if (again,dd,identity,revision)!=(counts,d,ids,rev):return _result("CHANGED",True)
        except Exception:return _result("SOURCE",True)
        insight,usage=validate(res,d)
        if not runtime._allowed(access):return _result("ACCESS",True)
        snap=dict(cohort=cohort,lanes=[a,b],revision=rev,diagnostic=d,coverage=counts)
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
    """Offline verification against genuine embedded source fixtures and fake transport."""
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
    co="arena";a="btc-4h-baseline-bullish";b="btc-4h-baseline-no-mixed"
    ca="btc-daily-baseline-bullish";cb="btc-daily-baseline-unfiltered"
    access=lambda:True
    def prep(s=g,t=at,x=a,y=b,c=co):
        return prepare(profile,c,x,y,fetch=lambda:s,clock=lambda:t,access=access)["preview"]
    p=prep();cp=prep(cur,ct,ca,cb)
    check("Pinned Step244 and existing risk contracts",lambda:contract(profile))
    check("Roster matches 162 frozen lanes without duplicates",lambda:sum(len(roster(k)) for k in rr.NAMES)==162)
    check("Comparison options exclude self and other market scopes",lambda:b in matched_options(co,a) and a not in matched_options(co,a) and ca not in matched_options(co,a))
    check("Unselected or duplicate lane rejected",lambda:prep(y="") is None and prep(y=a) is None)
    check("Different asset rejected",lambda:prep(y="eth-4h-baseline-bullish") is None)
    check("Different timeframe rejected",lambda:prep(y=ca) is None)
    check("Different cohort rejected",lambda:prep(y="btc-4h-family-abs_momentum") is None)
    check("Verified withheld pair remains noncomparable",lambda:p is not None and expected(p["diagnostic"])["gate_basis"]==BASIS[2] and p["diagnostic"]["a"]["gates"] is None)
    check("Withheld pair does not report gate differences or shared passed evidence",lambda:all(expected(p["diagnostic"])[k]==[] for k in ("different_gates","shared_unmet_gates","shared_unobserved_gates")))
    check("Shared unknown intake checks kept distinct from unmet",lambda:expected(p["diagnostic"])["shared_unknown_checks"]==["further_research","review_current","review_ready","risk_clear"] and expected(p["diagnostic"])["shared_unmet_checks"]==["context"])
    check("Verified current pair retains exact review state differences",lambda:cp is not None and expected(cp["diagnostic"])["gate_basis"]==BASIS[0] and set(expected(cp["diagnostic"])["different_checks"])=={"review_current","further_research"})
    def synthetic_final():
        d=deepcopy(cp["diagnostic"])
        for x in d.values():
            x["availability"]="FINAL_TRIAL_CONTEXT"
            if x["intake_state"]=="INTAKE_CURRENT":x["intake_state"]="INTAKE_FINAL"
        return expected(d)["gate_basis"]==BASIS[1]
    check("Synthetic completed-trial pair is not current",synthetic_final)
    def mixed():
        d=deepcopy(cp["diagnostic"]);d["b"]=deepcopy(p["diagnostic"]["b"])
        out=expected(d)
        return out["gate_basis"]==BASIS[2] and out["different_gates"]==[] and out["shared_unmet_gates"]==[] and out["shared_unobserved_gates"]==[]
    check("Mixed current/withheld does not compare frozen gates",mixed)
    def gate_gaps():
        d=deepcopy(cp["diagnostic"])
        # Synthetic, deliberately non-eligible rows for gate-status arithmetic only.
        for x in d.values():
            x["intake_state"]="ACCUMULATING";x["checks"]["review_ready"]="NOT_MET";x["checks"]["review_current"]="NOT_MET";x["checks"]["further_research"]="UNKNOWN"
            x["gates"]["duration"]="NOT_MET";x["gates"]["trades"]="UNOBSERVED"
        d["a"]["gates"]["net"]="NOT_MET";d["b"]["gates"]["net"]="PASS"
        out=expected(d)
        return out["shared_unmet_gates"]==["duration"] and out["shared_unobserved_gates"]==["trades"] and out["different_gates"]==["net"]
    check("Synthetic shared unmet/unobserved and differing gate keys",gate_gaps)
    def pair_mismatch(key,value):
        m=rr.report(g,g["ref"],now=at);rows=deepcopy(m["lanes"])
        row=next(x for x in rows if x["cohort"]==co and x["lane_id"]==b);row[key]=value
        return rejects(lambda:_pair_rows(rows,co,a,b))
    check("Shared capture revision mismatch rejected",lambda:pair_mismatch("revision",1))
    check("Shared capture scope mismatch rejected",lambda:pair_mismatch("scope_asset","changed"))
    check("Lane roster asset mismatch rejected",lambda:pair_mismatch("asset","ETH/USD"))
    def attempt(pp=p,s=g,t=at,x=a,y=b,c=co,**kw):
        calls=[]
        def send(key,body):
            calls.append(body);return fixture(pp["diagnostic"])
        args=dict(key="sk-fake-test-only",enabled="1",consent=True,fetch=lambda:s,access=access,clock=lambda:t,transport=send)
        args.update(kw);r=interpret(pp,args.pop("profile",profile),c,x,y,**args)
        return r,calls
    def no_send(reason,**kw):
        r,c=attempt(**kw);return r["reason"]==reason and not c and not r["attempted"]
    check("Disabled flag blocks transport",lambda:no_send("DISABLED",enabled="0"))
    check("Explicit consent required",lambda:no_send("CONSENT",consent=False))
    check("Dedicated key required",lambda:no_send("KEY",key=""))
    check("Desk access required",lambda:no_send("ACCESS",access=lambda:False))
    check("Changed risk policy rejected",lambda:no_send("POLICY",profile=dict(profile,gross_equity_cap="0.21")))
    check("Alternate A/B orientation requires new consent",lambda:no_send("PREVIEW",x=b,y=a))
    check("Alternate same-scope B requires new consent",lambda:no_send("PREVIEW",y="btc-4h-baseline-unfiltered"))
    check("Expired preview withheld",lambda:no_send("PREVIEW",t=at+timedelta(seconds=TTL)))
    check("Changed preview checksum withheld",lambda:no_send("PREVIEW",pp=dict(p,revision=1)))
    check("Rehashed wrong first checkpoint withheld",lambda:no_send("CHANGED",pp=base._seal(dict(p,row_digests=["a"*64,p["row_digests"][1]]))))
    check("Rehashed wrong second checkpoint withheld",lambda:no_send("CHANGED",pp=base._seal(dict(p,row_digests=[p["row_digests"][0],"a"*64]))))
    check("Wrong account binding withheld",lambda:no_send("CHANGED",pp=base._seal(dict(p,account_tag="a"*64))))
    check("Unverified source withheld",lambda:no_send("SOURCE",s={}))
    check("Stale source read withheld",lambda:no_send("SOURCE",t=at+timedelta(seconds=5)))
    def success():
        r,c=attempt();return r["status"]=="PASSED" and r["execution"]=="DISABLED" and r["submission_allowed"] is False and c==[payload(p["diagnostic"])]
    check("Exactly one matching pair request",success)
    def current_success():
        r,c=attempt(pp=cp,s=cur,t=ct,x=ca,y=cb)
        return r["status"]=="PASSED" and r["submission_allowed"] is False and c==[payload(cp["diagnostic"])]
    check("Reviewed current pair still grants no authority",current_success)
    def privacy():
        body=payload(cp["diagnostic"]);d=json.loads(body["input"].split("Comparison input: ")[1])
        return (d==cp["diagnostic"] and set(d)=={"a","b"} and all(set(x)=={"availability","intake_state","checks","gates"} for x in d.values()) and
            all(x not in str(body) for x in (cur["ref"],ca,cb,*cp["row_digests"],"BTC/USD","sk-fake-test-only")) and body["tools"]==[] and body["store"] is False and body["max_output_tokens"]==256)
    check("Only enumerated diagnostic fields leave app",privacy)
    check("Reject unknown pair fields",lambda:rejects(lambda:payload(dict(cp["diagnostic"],price=100))))
    check("Reject nonmatching gate taxonomy",lambda:rejects(lambda:_input(dict(a=cp["diagnostic"]["a"],b=dict(cp["diagnostic"]["b"],gates={k:"PASS" for k in rr.ev.GATES["family"]})))))
    def malformed(change):
        x=fixture(p["diagnostic"]);change(x)
        return rejects(lambda:validate(x,p["diagnostic"]))
    def change_field(**kw):
        return lambda x:x["output"][0]["content"][0].update(text=json.dumps(dict(expected(p["diagnostic"]),**kw)))
    check("Reject false matched-current basis",lambda:malformed(change_field(gate_basis="MATCHED_CURRENT")))
    check("Reject invented gate difference",lambda:malformed(change_field(different_gates=["net"])))
    check("Reject fabricated shared unmet check",lambda:malformed(change_field(shared_unmet_checks=["batch"])))
    check("Reject duplicate/unsorted key results",lambda:malformed(change_field(shared_unknown_checks=["risk_clear","risk_clear"])))
    check("Reject fabricated unknown/missing statuses",lambda:malformed(change_field(shared_unknown_checks=[])))
    check("Reject extra text, rank or execution authority",lambda:malformed(change_field(execution="ENABLED",winner="a")))
    check("Reject refusal",lambda:malformed(lambda x:x["output"][0].update(content=[dict(type="refusal",refusal="fixture")])))
    check("Reject incomplete response",lambda:malformed(lambda x:x.update(status="incomplete")))
    check("Reject tool output",lambda:malformed(lambda x:x["output"].append(dict(type="function_call"))))
    check("Reject invalid token usage",lambda:malformed(lambda x:x["usage"].update(output_tokens=257)))
    check("Reject unexpected model",lambda:malformed(lambda x:x.update(model="other")))
    check("Reject duplicate JSON keys",lambda:malformed(lambda x:x["output"][0]["content"][0].update(text=json.dumps(expected(p["diagnostic"]))[:-1]+',"execution":"DISABLED"}')))
    def late():
        ticks=iter((0,31));r,_=attempt(monotonic=lambda:next(ticks))
        return r["reason"]=="CLOCK" and r["attempted"] and r["interpretation"] is None
    check("Late response withheld",late)
    def loss():
        allowed=[True]
        def send(*_):allowed[0]=False;return fixture(p["diagnostic"])
        r,_=attempt(access=lambda:allowed[0],transport=send)
        return r["reason"]=="ACCESS" and r["attempted"] and r["interpretation"] is None
    check("Access loss after send withholds interpretation",loss)
    return checks

SELF_TEST_COUNT=50
