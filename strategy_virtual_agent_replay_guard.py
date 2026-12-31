"""Step238: durable fictional rehearsal admission receipts, never order claims.

Server-side app independently rebuilds the Step237 envelope from current
authorized research. A narrowly scoped service-role RPC then serializes
claims per existing research account, refuses exact preview/intent replays
and overlapping committed scope checkpoints, and appends one compact receipt.
A receipt is historical research metadata, never authority to execute.
"""
from __future__ import annotations

from datetime import timedelta
import json
from urllib.parse import urlsplit
from urllib.request import Request, build_opener
import strategy_virtual_agent_execution_safeguards as upstream

risk=upstream.risk
selection=upstream.selection
VERSION="STEP238_FICTIONAL_REPLAY_GUARD_V1"
AUTHORITY="FICTIONAL_REHEARSAL_RECEIPT_ONLY"
PURPOSE="RECORD_FICTIONAL_REHEARSAL"
CAP=256
RECENT=5
ZERO=tuple(k for k in upstream.ZERO if k!="database_writes")
POLICY={"version":VERSION,"authority":AUTHORITY,"upstream_policy_id":upstream.POLICY_ID,"purpose":PURPOSE,
        "cap_per_account":CAP,"recent_limit":RECENT,"execution":"DISABLED","transport":"NONE",
        "submission_allowed":False,"order_payload":"ABSENT","scope":"Existing research account in one database",
        "uniqueness":"One exact intent/preview and no overlapping proposed scope-checkpoint identities; idle has no checkpoint fence",
        "clock":"Original exclusive Step237 expiry, server clock at serialized claim; no renewal or release",
        "storage":"Append-only narrow digest receipts; never broker order, real reservation, account balance or live authorization",
        "ambiguity":"No automatic retry; inspect immutable registry; same preview cannot append twice",
        "zero_counters":list(ZERO)}
POLICY_ID=risk.digest(POLICY)
REQUEST_KEYS={"intent_id","preview_digest","envelope_digest","source_evidence_id","prepared_utc","expires_utc",
              "source_expires_utc","disposition","checkpoint_ids"}
CODES=("RECORDED","REPLAY_BLOCKED","CHECKPOINT_BLOCKED","LIMIT_REACHED","EXPIRED","NOT_REGISTERED")
STATES={"GUARDS_WITHHELD":"Local replay guard checks failed","UPSTREAM_WITHHELD":"Research or risk evidence unavailable",
        "NO_INTENT":"No verified staged Step237 intent","INTENT_INVALID":"Staged intent expired or no longer matches",
        "READY_IDLE":"Verified idle intent · no checkpoint fence","READY_REHEARSAL":"Verified fictional intent · no execution authority"}

def _base():
    return dict(version=VERSION,policy_id=POLICY_ID,authority=AUTHORITY,execution="DISABLED",
                transport="NONE",order_payload="ABSENT",submission_allowed=False,database_writes=0,fictional_receipt_writes=0,**{k:0 for k in ZERO})

def _hex(x):return upstream.validation._hex(x)

def _ack(purpose,confirmed):
    if purpose!=PURPOSE or confirmed is not True:raise ValueError("Explicit fictional receipt confirmation required")

def _stamp(value):return risk._stamp(value)

def _intent_id(preview_digest):
    return risk.digest({"safeguard_policy_id":upstream.POLICY_ID,"preview_digest":preview_digest})

def _keys(value):
    if not isinstance(value,list) or len(value)>risk.LIMITS["max_slots"] or not all(_hex(x) for x in value) or value!=sorted(set(value)):
        raise ValueError("Invalid ordered checkpoint set")
    return value

def _request(p):
    """Strict wire contract; no user-supplied payloads or arbitrary SQL writes."""
    if not isinstance(p,dict) or set(p)!=REQUEST_KEYS or len(risk.canonical(p))>4096:
        raise ValueError("Invalid rehearsal receipt fields")
    if not all(_hex(p[k]) for k in ("intent_id","preview_digest","envelope_digest","source_evidence_id")) or p["intent_id"]!=_intent_id(p["preview_digest"]):
        raise ValueError("Invalid intent/preview digest")
    keys=_keys(p["checkpoint_ids"])
    if (p["disposition"]=="IDLE" and keys) or (p["disposition"]=="REHEARSAL_ONLY" and not keys) or p["disposition"] not in ("IDLE","REHEARSAL_ONLY"):
        raise ValueError("Disposition contradicts checkpoint set")
    created,expires,source=(_stamp(p[k]) for k in ("prepared_utc","expires_utc","source_expires_utc"))
    if not created<expires==min(source,created+timedelta(seconds=upstream.TTL_SECONDS)):
        raise ValueError("Invalid original expiry")
    return {**p,**{k:_stamp(p[k]).isoformat() for k in ("prepared_utc","expires_utc","source_expires_utc")}}

def _derive(e,preview):
    # Only after full independent Step237 reconstruction. Scope identity is
    # shared by lanes at the same committed checkpoint, not a lane ranking.
    keys=sorted(x["checkpoint_identity"] for x in preview["proposed_references"])
    if len(keys)!=e["fictional_slot_count"]:raise ValueError("Checkpoint count differs")
    return _request({**{k:e[k] for k in REQUEST_KEYS-{"checkpoint_ids"}},"checkpoint_ids":keys})

def _receipt(row):
    if not isinstance(row,dict) or set(row)!=REQUEST_KEYS|{"recorded_at","policy_id"} or row["policy_id"]!=POLICY_ID:
        raise ValueError("Unverified durable receipt")
    p=_request({k:row[k] for k in REQUEST_KEYS})
    recorded=_stamp(row["recorded_at"])
    if not _stamp(p["prepared_utc"])<=recorded<_stamp(p["expires_utc"]):raise ValueError("Receipt outside original window")
    return dict(**p,policy_id=POLICY_ID,recorded_at=recorded.isoformat())

def _status(raw,request=None):
    fields={"policy_id","registered","server_at","count","recent","matched","checkpoint_conflict"}
    if not isinstance(raw,dict) or set(raw)!=fields or raw["policy_id"]!=POLICY_ID or type(raw["registered"]) is not bool or type(raw["checkpoint_conflict"]) is not bool:
        raise ValueError("Invalid durable status")
    n=raw["count"];recent=raw["recent"]
    if type(n) is not int or not 0<=n<=CAP or not isinstance(recent,list) or len(recent)!=min(n,RECENT):
        raise ValueError("Registry count/coverage differs")
    asof=_stamp(raw["server_at"]);rows=[_receipt(x) for x in recent]
    matched=None if raw["matched"] is None else _receipt(raw["matched"])
    ids=[x["intent_id"] for x in rows];previews=[x["preview_digest"] for x in rows]
    keys=[k for x in rows for k in x["checkpoint_ids"]]
    if len(ids)!=len(set(ids)) or len(previews)!=len(set(previews)) or len(keys)!=len(set(keys)) or any(_stamp(x["recorded_at"])>asof for x in rows):
        raise ValueError("Recent receipt chronology or uniqueness differs")
    if matched:
        if not n or request is None or matched["intent_id"]!=request["intent_id"] or matched["preview_digest"]!=request["preview_digest"] or _stamp(matched["recorded_at"])>asof:
            raise ValueError("Matched receipt differs")
        if any(x["intent_id"]==matched["intent_id"] and x!=matched for x in rows):raise ValueError("Conflicting matched receipt")
    if request is None and raw["checkpoint_conflict"]:raise ValueError("Unexpected checkpoint conflict")
    if not raw["registered"] and (n or matched or raw["checkpoint_conflict"]):raise ValueError("Unregistered account returned receipts")
    if request and not matched and any(x["intent_id"]==request["intent_id"] for x in rows):raise ValueError("Missing matched receipt")
    if request and any(set(x["checkpoint_ids"])&set(request["checkpoint_ids"]) for x in rows) and not raw["checkpoint_conflict"]:
        raise ValueError("Recent overlapping checkpoint not reported")
    return dict(raw,recent=rows,matched=matched,server_at=asof.isoformat())

def _outcome(raw,p):
    if not isinstance(raw,dict) or set(raw)!={"policy_id","code","receipt","server_at"} or raw["policy_id"]!=POLICY_ID or raw["code"] not in CODES:
        raise ValueError("Unconfirmed registry outcome")
    at=_stamp(raw["server_at"]);r=raw["receipt"]
    if raw["code"] in ("RECORDED","REPLAY_BLOCKED"):
        r=_receipt(r)
        if r["intent_id"]!=p["intent_id"] or r["preview_digest"]!=p["preview_digest"] or _stamp(r["recorded_at"])>at:
            raise ValueError("Claim receipt identity differs")
        if raw["code"]=="RECORDED" and any(r[k]!=p[k] for k in REQUEST_KEYS):raise ValueError("New receipt differs from verified request")
    elif r is not None:raise ValueError("Unexpected receipt on blocked attempt")
    return dict(raw,receipt=r,server_at=at.isoformat())

def _clock(clock):return upstream._clock(clock())

def _server_clock(message,start,end):
    at=_stamp(message["server_at"])
    if end<start or not start-timedelta(seconds=60)<=at<=end+timedelta(seconds=60):
        raise ValueError("Registry server clock differs")

def guard_report():
    """Offline schema/time/receipt regression tests, not database proof."""
    t=_stamp("2026-01-01T00:00:00+00:00")
    p=dict(intent_id=_intent_id("a"*64),preview_digest="a"*64,envelope_digest="b"*64,source_evidence_id="c"*64,
           prepared_utc=t.isoformat(),expires_utc=(t+timedelta(seconds=300)).isoformat(),
           source_expires_utc=(t+timedelta(minutes=25)).isoformat(),disposition="REHEARSAL_ONLY",checkpoint_ids=["d"*64])
    row=dict(p,policy_id=POLICY_ID,recorded_at=(t+timedelta(seconds=1)).isoformat())
    good=dict(policy_id=POLICY_ID,code="RECORDED",receipt=row,server_at=row["recorded_at"])
    status=dict(policy_id=POLICY_ID,registered=True,count=1,recent=[row],matched=row,checkpoint_conflict=True,server_at=row["recorded_at"])
    cases=[
      ("Exact bounded schema",lambda:_request(p),False),
      ("Order field rejected",lambda:_request(dict(p,order={})),True),
      ("Spoofed intent identity",lambda:_request(dict(p,intent_id="e"*64)),True),
      ("Repeated scope checkpoint",lambda:_request(dict(p,checkpoint_ids=["d"*64]*2)),True),
      ("Unsorted checkpoint set",lambda:_request(dict(p,checkpoint_ids=["e"*64,"d"*64])),True),
      ("Unbounded checkpoint count",lambda:_request(dict(p,checkpoint_ids=[str(x)*64 for x in range(5)])),True),
      ("Invalid idle fence",lambda:_request(dict(p,disposition="IDLE")),True),
      ("Idle zero checkpoint receipt",lambda:_request(dict(p,disposition="IDLE",checkpoint_ids=[])),False),
      ("Empty buy rehearsal",lambda:_request(dict(p,checkpoint_ids=[])),True),
      ("Renewed expiry rejected",lambda:_request(dict(p,expires_utc=p["source_expires_utc"])),True),
      ("Explicit confirmation",lambda:_ack(PURPOSE,True),False),
      ("Implicit confirmation rejected",lambda:_ack(PURPOSE,1),True),
      ("Execution purpose rejected",lambda:_ack("SUBMIT",True),True),
      ("Recorded receipt verified",lambda:_outcome(good,p),False),
      ("Recorded receipt altered",lambda:_outcome(dict(good,receipt=dict(row,envelope_digest="f"*64)),p),True),
      ("Replay existing original receipt",lambda:_outcome(dict(good,code="REPLAY_BLOCKED"),dict(p,envelope_digest="f"*64)),False),
      ("Blocked claim with receipt rejected",lambda:_outcome(dict(good,code="CHECKPOINT_BLOCKED"),p),True),
      ("Late receipt rejected",lambda:_receipt(dict(row,recorded_at=p["expires_utc"])),True),
      ("Status duplicate count rejected",lambda:_status(dict(status,count=2,recent=[row,row]),p),True),
      ("Registry status and match verified",lambda:_status(status,p),False),
      ("Hidden overlapping checkpoint rejected",lambda:_status(dict(status,checkpoint_conflict=False),p),True),
      ("Unregistered receipt rejected",lambda:_status(dict(status,registered=False),p),True),
      ("Server clock skew rejected",lambda:_server_clock(good,t+timedelta(minutes=5),t+timedelta(minutes=5)),True),
    ]
    rows=[]
    for title,fn,raises in cases:
        try:fn();ok=not raises
        except ValueError:ok=raises
        except Exception:ok=False
        rows.append({"test":title,"verified":ok})
    passed=sum(x["verified"] is True for x in rows)
    return dict(passed=passed,total=len(rows),verified=passed==len(rows) and risk.digest(POLICY)==POLICY_ID,tests=rows)

class Registry:
    READ="strategy_agent_rehearsal238_status"
    CLAIM="strategy_agent_rehearsal238_claim"
    def __init__(self,url,key):
        u=urlsplit(str(url).strip())
        if u.scheme!="https" or not u.hostname or u.username or u.password or u.query or u.fragment or u.path not in ("","/") or not key:
            raise ValueError("Invalid server-only replay registry configuration")
        self._base=str(url).strip().rstrip("/")+"/rest/v1/rpc/"
        self._headers={"apikey":str(key),"Content-Type":"application/json","Accept":"application/json"}
        if not str(key).startswith("sb_"):self._headers["Authorization"]="Bearer "+str(key)
    def _call(self,name,args):
        expected={self.READ:{"p_account_ref","p_policy_id","p_intent_id","p_checkpoints"},self.CLAIM:{"p_account_ref","p_policy_id","p_claim"}}
        if name not in expected or set(args)!=expected[name] or not _hex(args["p_account_ref"]) or args["p_policy_id"]!=POLICY_ID:
            raise ValueError("Forbidden rehearsal registry RPC")
        if name==self.READ:
            if args["p_intent_id"] is not None and not _hex(args["p_intent_id"]):raise ValueError("Invalid lookup identity")
            _keys(args["p_checkpoints"])
        else:_request(args["p_claim"])
        body=risk.canonical(args)
        if len(body)>8192:raise ValueError("Registry request exceeds bound")
        try:
            url=self._base+name
            req=Request(url,data=body,headers=self._headers,method="POST")
            with build_opener(selection.a.NoRedirect()).open(req,timeout=15) as res:
                if res.geturl()!=url:raise ValueError("Registry redirect refused")
                data=res.read(32769)
            if len(data)>32768:raise ValueError("Registry response exceeds bound")
            return json.loads(data,object_pairs_hook=selection.i._pairs,parse_constant=selection.i._constant)
        except Exception:raise RuntimeError("Registry response unavailable or unconfirmed; inspect before any retry.") from None
    def read(self,ref,p=None):
        if p is not None:p=_request(p)
        return self._call(self.READ,dict(p_account_ref=ref,p_policy_id=POLICY_ID,p_intent_id=None if p is None else p["intent_id"],
                                       p_checkpoints=[] if p is None else p["checkpoint_ids"]))
    def claim(self,ref,p):return self._call(self.CLAIM,dict(p_account_ref=ref,p_policy_id=POLICY_ID,p_claim=_request(p)))

def inspect(saved,ref,plan,preview,envelope,*,profile,expected_prepared_utc=None,now=None):
    tests=guard_report();out=dict(**_base(),state="GUARDS_WITHHELD",guard_tests=tests,upstream_state=None,
                                  catalog=None,request=None,selected_count=0)
    if not tests["verified"]:return out
    at=upstream._clock(now)
    view=upstream.inspect(saved,ref,plan,preview,profile=profile,now=at)
    out.update(state="UPSTREAM_WITHHELD",upstream_state=view["state"],catalog=view["catalog"],selected_count=view["selected_count"])
    if view["state"] not in ("READY_IDLE","READY_REHEARSAL"):return out
    if envelope is None:out["state"]="NO_INTENT";return out
    try:
        e=upstream.revalidate_envelope(envelope,saved,ref,plan,preview,profile=profile,expected_prepared_utc=expected_prepared_utc,now=at)
        p=_derive(e,preview)
        out.update(state="READY_IDLE" if p["disposition"]=="IDLE" else "READY_REHEARSAL",request=p)
    except Exception:out["state"]="INTENT_INVALID"
    return out

def read_registry(store,ref,request=None,*,clock=selection.z.now_utc,access=lambda:False):
    # Caller uses bound already-verified account cache. A read does not
    # admit an intent and does not consult the broker.
    if not access() or not _hex(ref):raise ValueError("Registry access blocked")
    if request is not None:request=_request(request)
    start=_clock(clock);raw=store.read(ref,request);end=_clock(clock)
    status=_status(raw,request);_server_clock(status,start,end)
    if not access():raise ValueError("Registry access changed")
    return status

def record(store,saved,ref,plan,preview,envelope,*,profile,expected_prepared_utc,purpose,confirmed,clock=selection.z.now_utc,access=lambda:False):
    _ack(purpose,confirmed)
    if not access() or not _hex(ref) or not guard_report()["verified"]:raise ValueError("Registry access or policy blocked")
    at=_clock(clock)
    e=upstream.revalidate_envelope(envelope,saved,ref,plan,preview,profile=profile,expected_prepared_utc=expected_prepared_utc,now=at)
    p=_derive(e,preview)
    if not access():raise ValueError("Registry access changed")
    start=_clock(clock)
    if not _stamp(p["prepared_utc"])<=start<_stamp(p["expires_utc"]):raise ValueError("Original rehearsal expired before recording")
    # Exactly one attempt. A malformed, lost or late response never promotes
    # an intent; the only recovery is an explicit registry inspection.
    try:
        raw=store.claim(ref,p);end=_clock(clock)
        outcome=_outcome(raw,p);_server_clock(outcome,start,end)
        if not access():raise ValueError("Registry access changed after attempt")
    except Exception:raise RuntimeError("Fictional receipt outcome unconfirmed. Inspect registry; do not automatically retry.") from None
    out=dict(**_base(),**{k:v for k,v in outcome.items() if k!="policy_id"},intent_id=p["intent_id"])
    out["database_writes"]=out["fictional_receipt_writes"]=int(outcome["code"]=="RECORDED")
    return out
