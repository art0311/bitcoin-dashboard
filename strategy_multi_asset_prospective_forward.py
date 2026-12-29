"""Step200: bounded, append-only daily capture for the Step199 virtual cohort.

Provider observations are captured only after complete daily sessions. One
shared input bar per asset drives eight isolated virtual lanes; no broker
order routes, no qualifications, no changes to other cohorts.
"""
from datetime import date, datetime, timedelta, timezone
from decimal import Decimal as D, localcontext
from hashlib import sha256
from urllib.parse import urlencode
from urllib.request import Request
import argparse
import json
import os
import re
import time
import strategy_multi_asset_prospective_registry as r

h=r.h
x=r.x
Error=r.Error
VERSION="STEP200_MULTI_ASSET_PROSPECTIVE_FORWARD_V1"
FLAG="STRATEGY_VIRTUAL_MULTI_ASSET_CAPTURE"
WARMUP=40
HORIZON=r.HORIZON
MAX_BATCH=3
MAX_PAGES=2
PAGE_SIZE=200
MAX_GETS=len(r.ASSETS)*MAX_PAGES+3
CACHE_SECONDS=1800
ZERO="0"*64
HOLD_CODES=("INPUT_REVISION","CALENDAR_REVISION","PRICE_DISCONTINUITY")
POLICY={
    "version":VERSION,"registry_plan":r.PLAN_ID,"registry_policy":r.POLICY_ID,
    "warmup":WARMUP,"horizon":HORIZON,"max_batch_per_asset":MAX_BATCH,
    "calendar":"Freeze 180 provider session labels and 40 prior labels on first capture. Equity calendar range boundary minus 100 to plus 320 calendar days. Crypto consecutive UTC days. Re-read and compare exact date grid; never synthesize a missing session.",
    "publication":"Completed prior date with Step197 16 minute safety buffer (ET stock/ETF; UTC crypto).",
    "input":"Refetch exact entire canonical input tape (40 warmup + all committed observations + at most 3 next due). Compare every stored OHLCV value numerically, fail closed; no rewrites. Permanent scope hold on confirmed calendar/input revisions or open-to-prior-close ratio <=0.5 or >=2 (conservative extreme discontinuity screen, not exhaustive corporate action detection).",
    "model":"Step198 lagged signals and base/stress proportional friction; independent flat USD1000, cash zero yield, no forced exit. Recompute from persisted canonical inputs; no synthetic trades, no paper qualification.",
    "catchup":"At most three due completed bars per asset per run in order. Missed scheduler captures are retrospective modeled observations, not actual contemporaneous signals or fills.",
    "storage":"One seed per asset, <=180 append-only shared-bar checkpoints, at most one permanent quality hold. No duplicate per-lane price rows.",
    "authority":"DISABLED",
}
POLICY_ID=x.digest(POLICY)
PLAN_ID=x.digest({"policy":POLICY_ID,"registry_plan":r.PLAN_ID})


def canonical(obj):
    return json.dumps(obj,sort_keys=True,separators=(",",":"),allow_nan=False)


def hashtext(s):
    return sha256(s.encode("utf-8")).hexdigest()


def day(s):
    try:
        z=date.fromisoformat(s)
        if z.isoformat()!=s:raise ValueError()
        return z
    except (TypeError,ValueError):raise Error("Invalid session date") from None


def exact_s(s,n):
    return isinstance(s,str) and len(s)<=n


def numtext(n):
    z=D(str(n))
    if not z.is_finite() or not D("1e-12")<=z<=D("1e18"):
        raise Error("Numerical bar bound exceeded")
    # Fixed decimal, canonical numerical equality across provider formatting.
    t=format(z,"f")
    if "." in t:t=t.rstrip("0").rstrip(".")
    if len(t)>48:raise Error("Numerical precision bound exceeded")
    return t


def decode_bar(text, expected):
    try:
        if not exact_s(text,400):raise ValueError()
        v=json.loads(text)
        if canonical(v)!=text or not isinstance(v,list) or len(v)!=6 or v[0]!=expected or day(v[0]).isoformat()!=expected:
            raise ValueError()
        if not all(isinstance(t,str) and re.fullmatch(r"[0-9]+(?:\.[0-9]+)?",t) and numtext(t)==t for t in v[1:]):
            raise ValueError()
        o,hi,lo,c,vol=(D(t) for t in v[1:])
        if max(o,hi,lo,c)>D("1e12") or not lo<=min(o,c)<=max(o,c)<=hi:raise ValueError()
        return (v[0],o,hi,lo,c,vol)
    except (ValueError,TypeError,ArithmeticError,Error):
        raise Error("Canonical bar invalid") from None


def encode_bar(d,row):
    if not x.bar_valid(row):raise Error("Invalid OHLCV")
    t=canonical([d.isoformat(),*(numtext(row[k]) for k in ("o","h","l","c","v"))])
    decode_bar(t,d.isoformat())
    return t


def expected_grid(asset,boundary,calendar=None):
    anchor=x.stamp(boundary)
    if anchor.time()!=datetime.min.time():raise Error("Registry boundary is not UTC midnight")
    if asset not in r.ASSETS:raise Error("Asset outside cohort")
    if x.ASSETS[asset]=="Crypto":
        warm=tuple(anchor.date()-timedelta(days=k) for k in range(WARMUP,0,-1))
        obs=tuple(anchor.date()+timedelta(days=k) for k in range(HORIZON))
    else:
        start=anchor.date()-timedelta(days=100)
        end=anchor.date()+timedelta(days=320)
        if not isinstance(calendar,list) or not 0<len(calendar)<=(end-start).days+1:
            raise Error("Exchange calendar missing or malformed")
        dates=[]
        for row in calendar:
            try:
                d=day(row["date"])
                opened=datetime.strptime(row["open"],"%H:%M").time()
                closed=datetime.strptime(row["close"],"%H:%M").time()
                if not start<=d<=end or d.weekday()>=5 or opened>=closed or (dates and d<=dates[-1]):
                    raise ValueError()
            except (TypeError,KeyError,ValueError,Error):raise Error("Exchange calendar row invalid") from None
            dates.append(d)
        earlier=[d for d in dates if x.midnight(d,x.ASSETS[asset]).astimezone(timezone.utc)<anchor]
        later=[d for d in dates if x.midnight(d,x.ASSETS[asset]).astimezone(timezone.utc)>=anchor]
        if len(earlier)<WARMUP or len(later)<HORIZON or (anchor.date()-earlier[-1]).days>7 or (later[0]-anchor.date()).days>7:
            raise Error("Exchange calendar does not cover frozen horizon")
        warm=tuple(earlier[-WARMUP:]);obs=tuple(later[:HORIZON])
    return warm,obs


def due_count(asset,obs,now):
    safe=x.stamp(now)-timedelta(minutes=x.LAG_MINUTES)
    cutoff=safe.date() if x.ASSETS[asset]=="Crypto" else safe.astimezone(x.ET).date()
    return sum(d<cutoff for d in obs)


class Market(x.Market):
    """Reuse fixed GET routes/timeout and credentials, with a new bounded date window."""
    def forward_bars(self,asset,days,token):
        if (asset not in r.ASSETS or not WARMUP<len(days)<=WARMUP+HORIZON or
            tuple(sorted(set(days)))!=tuple(days) or (token is not None and (not isinstance(token,str) or not 0<len(token)<=2048))):
            raise Error("Forward data request outside frozen scope")
        group=x.ASSETS[asset]
        start=x.midnight(days[0],group)
        end=x.midnight(days[-1]+timedelta(days=1),group)-timedelta(seconds=1)
        if x.stamp(end)>x.utc_now()-timedelta(minutes=15):
            raise Error("Daily history not yet eligible")
        q={"symbols":asset,"timeframe":"1Day","start":start.isoformat(),"end":end.isoformat(),"limit":PAGE_SIZE,"sort":"asc"}
        if group!="Crypto":q.update(feed="sip",adjustment="all")
        if token is not None:q["page_token"]=token
        return self.get("crypto" if group=="Crypto" else "stocks",q)


def fetch(market,asset,days):
    expected={x.midnight(d,x.ASSETS[asset]).astimezone(timezone.utc):d for d in days}
    rows={};tokens=set();token=None
    for _ in range(MAX_PAGES):
        p=market.forward_bars(asset,days,token)
        if not isinstance(p,dict) or "bars" not in p or "next_page_token" not in p:raise Error("Bar page shape differs")
        b=p["bars"] if p["bars"] is not None else {}
        if not isinstance(b,dict) or set(b)-{asset}:raise Error("Unexpected bar symbol")
        a=b.get(asset,[])
        if not isinstance(a,list) or len(a)>PAGE_SIZE:raise Error("Bar page capacity exceeded")
        for row in a:
            try:
                raw=row["t"]
                if not isinstance(raw,str) or not re.fullmatch(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(?:\.0{1,9})?(?:Z|[+-]\d{2}:\d{2})",raw):
                    raise ValueError()
                ts=x.bar_stamp(raw)
                if ts not in expected or ts in rows:raise ValueError()
                # Provider requests sort=asc; reject out-of-order responses.
                if rows and ts<=next(reversed(rows)):raise ValueError()
                rows[ts]=encode_bar(expected[ts],row)
            except (KeyError,ValueError,TypeError,AttributeError,ArithmeticError,Error):
                raise Error("Missing, duplicate, unexpected, unordered or invalid provider bar") from None
        token=p["next_page_token"]
        if token is None:break
        if not isinstance(token,str) or not 0<len(token)<=2048 or token in tokens:raise Error("Invalid continuation token")
        tokens.add(token)
    else:raise Error("Pagination bound reached")
    if set(rows)!=set(expected):raise Error("Incomplete expected provider grid; no bars skipped")
    return tuple(rows[t] for t in sorted(expected))


def seed_for(asset,reg,warm,obs,warm_text):
    return canonical({"asset":asset,"policy":POLICY_ID,"registry_plan":r.PLAN_ID,
                      "source":reg["source_evaluation_digest"],"not_before":r.parse_time(reg["not_before"]).isoformat(),
                      "warmup":list(warm_text),"days":[d.isoformat() for d in obs]})


def seed_decode(text,asset,reg):
    try:
        if not exact_s(text,22000):raise ValueError()
        s=json.loads(text)
        if canonical(s)!=text or set(s)!={"asset","policy","registry_plan","source","not_before","warmup","days"}:
            raise ValueError()
        if (s["asset"]!=asset or s["policy"]!=POLICY_ID or s["registry_plan"]!=r.PLAN_ID or
            s["source"]!=reg["source_evaluation_digest"] or s["not_before"]!=r.parse_time(reg["not_before"]).isoformat()):
            raise ValueError()
        if not isinstance(s["warmup"],list) or len(s["warmup"])!=WARMUP or not isinstance(s["days"],list) or len(s["days"])!=HORIZON:raise ValueError()
        warm=[decode_bar(t,json.loads(t)[0]) for t in s["warmup"]]
        warmdays=tuple(day(b[0]) for b in warm);obs=tuple(day(z) for z in s["days"])
        all_days=warmdays+obs
        if tuple(sorted(set(all_days)))!=all_days:raise ValueError()
        bound=r.parse_time(reg["not_before"]);g=x.ASSETS[asset]
        if x.stamp(x.midnight(warmdays[-1],g))>=bound or x.stamp(x.midnight(obs[0],g))<bound:raise ValueError()
        if g=="Crypto":
            w,o=expected_grid(asset,bound)
            if warmdays!=w or obs!=o:raise ValueError()
        elif any(d.weekday()>=5 for d in all_days) or (obs[0]-bound.date()).days>7:raise ValueError()
        return s,warmdays,obs
    except (ValueError,TypeError,KeyError,IndexError,Error):
        raise Error("Stored warmup/calendar seed invalid") from None


def next_head(prev,text):
    return hashtext(prev+":"+text)


def validate_snapshot(raw,ref):
    if not isinstance(raw,dict) or set(raw)!={"registry","policy_id","plan_id","server_at","scopes","checkpoints","holds"}:
        raise Error("Capture snapshot shape differs")
    if raw["policy_id"]!=POLICY_ID or raw["plan_id"]!=PLAN_ID:raise Error("Capture policy differs")
    now=r.parse_time(raw["server_at"])
    base=r.validate_snapshot(raw["registry"],ref);reg=base["registry"]
    for k,n in (("scopes",len(r.ASSETS)),("checkpoints",len(r.ASSETS)*HORIZON),("holds",len(r.ASSETS))):
        if not isinstance(raw[k],list) or len(raw[k])>n:raise Error("Snapshot capacity differs")
    if reg is None and any(raw[k] for k in ("scopes","checkpoints","holds")):raise Error("Orphan capture evidence")
    groups={asset:{"asset":asset,"seed_text":None,"seed_digest":None,"bars":[],"head":ZERO,"hold":None,"last_commit":None} for asset in r.ASSETS}
    for s in raw["scopes"]:
        if set(s)!={"asset","seed_text","seed_digest","created_at"} or s["asset"] not in groups:
            raise Error("Seed row invalid")
        g=groups[s["asset"]]
        if g["seed_text"] is not None or hashtext(s["seed_text"])!=s["seed_digest"] or not r.parse_time(reg["registered_at"])<=r.parse_time(s["created_at"])<=now:
            raise Error("Seed digest or timestamp differs")
        d,w,o=seed_decode(s["seed_text"],s["asset"],reg)
        g.update(seed_text=s["seed_text"],seed_digest=s["seed_digest"],seed=d,warm_days=w,obs_days=o,head=s["seed_digest"],seed_at=s["created_at"])
    for b in raw["checkpoints"]:
        if set(b)!={"asset","revision","day","bar_text","prev_head","head","committed_at"} or b["asset"] not in groups:
            raise Error("Checkpoint row shape differs")
        g=groups[b["asset"]]
        i=len(g["bars"])
        if (g["seed_text"] is None or type(b["revision"]) is not int or b["revision"]!=i+1 or i>=HORIZON or b["prev_head"]!=g["head"]
            or b["day"]!=g["obs_days"][i].isoformat() or next_head(g["head"],b["bar_text"])!=b["head"]):
            raise Error("Checkpoint continuity or digest differs")
        decode_bar(b["bar_text"],b["day"])
        committed=r.parse_time(b["committed_at"])
        if not r.parse_time(g["last_commit"] or g["seed_at"])<=committed<=now or due_count(b["asset"],g["obs_days"],committed)<i+1:
            raise Error("Checkpoint chronology differs")
        g["bars"].append(b["bar_text"]);g["head"]=b["head"];g["last_commit"]=b["committed_at"]
    for g in groups.values():
        if g["seed_text"] is not None and not g["bars"]:raise Error("Orphan seed")
    for z in raw["holds"]:
        if set(z)!={"asset","code","evidence_digest","revision","head","held_at"} or z["asset"] not in groups or z["code"] not in HOLD_CODES or not r.hex_ok(z["evidence_digest"]):
            raise Error("Quality hold differs")
        g=groups[z["asset"]]
        if (g["hold"] is not None or type(z["revision"]) is not int or z["revision"]!=len(g["bars"]) or z["head"]!=g["head"] or
            not r.parse_time(g["last_commit"] or reg["registered_at"])<=r.parse_time(z["held_at"])<=now):
            raise Error("Quality hold linkage invalid")
        g["hold"]=z
    return reg,groups


class Store(r.RegistryStore):
    READ="strategy_multi_asset_forward_read"
    COMMIT="strategy_multi_asset_forward_commit"
    HOLD="strategy_multi_asset_forward_hold"
    def rpc(self,name,args):
        fields={
            self.READ:{"p_account_ref"},
            self.COMMIT:{"p_account_ref","p_asset","p_expected_revision","p_expected_head","p_seed_text","p_seed_digest","p_batch"},
            self.HOLD:{"p_account_ref","p_asset","p_expected_revision","p_expected_head","p_code","p_evidence_digest"},
        }
        if name not in fields or set(args)!=fields[name] or not r.hex_ok(args["p_account_ref"]):raise Error("Forbidden capture RPC")
        if name!=self.READ and args["p_asset"] not in r.ASSETS:raise Error("Asset outside capture roster")
        try:
            raw=canonical(args).encode()
            if len(raw)>30000:raise ValueError()
            url=self.base+name
            req=Request(url,data=raw,headers=self.headers,method="POST")
            with self.opener.open(req,timeout=20) as resp:
                if resp.geturl()!=url:raise ValueError()
                data=resp.read(4_000_001)
            if len(data)>4_000_000:raise ValueError()
            ret=json.loads(data,object_pairs_hook=r.pairs,parse_constant=lambda _: (_ for _ in ()).throw(ValueError()))
            if not isinstance(ret,dict):raise ValueError()
            return ret
        except Exception:raise Error("Capture RPC unavailable or unconfirmed; read persisted state before retry") from None
    def read(self,ref):return self.rpc(self.READ,{"p_account_ref":ref})
    def commit(self,ref,q):
        return self.rpc(self.COMMIT,{"p_account_ref":ref,"p_asset":q["asset"],"p_expected_revision":q["revision"],
                                      "p_expected_head":q["head"],"p_seed_text":q["seed_text"],"p_seed_digest":q["seed_digest"],"p_batch":q["batch"]})
    def hold(self,ref,q):
        return self.rpc(self.HOLD,{"p_account_ref":ref,"p_asset":q["asset"],"p_expected_revision":q["revision"],
                                    "p_expected_head":q["head"],"p_code":q["hold_code"],"p_evidence_digest":q["evidence_digest"]})


def checked_read(store,ref,clock):
    begin=x.stamp(clock());raw=store.read(ref);end=x.stamp(clock())
    reg,groups=validate_snapshot(raw,ref)
    if end<begin or not begin-timedelta(seconds=120)<=r.parse_time(raw["server_at"])<=end+timedelta(seconds=120):
        raise Error("Capture source clock differs")
    return raw,reg,groups


def candidate(asset,g,reg,market,calendar,now):
    revision=len(g["bars"])
    base={"asset":asset,"revision":revision,"head":g["head"],"state":"WAITING","due":None,"prepared":0,"reason":None,
          "batch":[],"seed_text":None,"seed_digest":None,"hold_code":None,"evidence_digest":None}
    def block(code,evidence):
        return dict(base,state="HOLD_REQUIRED",reason=code,hold_code=code,evidence_digest=x.digest(evidence))
    if g["hold"]:return dict(base,state="HELD",reason=g["hold"]["code"])
    if revision==HORIZON:return dict(base,state="HORIZON_COMPLETE",due=0)
    try:
        if x.ASSETS[asset]!="Crypto" and calendar is None:raise Error("Exchange calendar unavailable")
        w,o=expected_grid(asset,r.parse_time(reg["not_before"]),calendar)
        due=due_count(asset,o,now)
        base.update(due=max(0,due-revision))
        if g["seed_text"] and (w!=g["warm_days"] or o!=g["obs_days"]):
            return block("CALENDAR_REVISION",{"warm":[d.isoformat() for d in w],"obs":[d.isoformat() for d in o],"head":g["head"]})
        if due<revision:raise Error("Observation clock is behind persisted progress")
        if due==revision:return dict(base,state="CURRENT" if revision else "AWAITING_FIRST_BAR")
        n=min(due,revision+MAX_BATCH)
        tape=fetch(market,asset,w+o[:n])
        prior=tuple(g["seed"]["warmup"])+tuple(g["bars"]) if g["seed_text"] else ()
        if prior and tape[:len(prior)]!=prior:
            return block("INPUT_REVISION",{"prior_head":g["head"],"observed_tape":list(tape[:len(prior)])})
        # Conservative discontinuity gate checks incoming observations, not warmup history.
        all_bars=[decode_bar(t,d.isoformat()) for t,d in zip(tape,w+o[:n])]
        for i in range(WARMUP+revision,len(all_bars)):
            ratio=all_bars[i][1]/all_bars[i-1][4]
            if ratio<=D(".5") or ratio>=D(2):
                return block("PRICE_DISCONTINUITY",{"previous":tape[i-1],"current":tape[i],"head":g["head"]})
        seed=None;sd=None;head=g["head"]
        if not prior:
            seed=seed_for(asset,reg,w,o,tape[:WARMUP]);sd=hashtext(seed);head=sd
        batch=[]
        for j in range(revision,n):
            t=tape[WARMUP+j]
            nh=next_head(head,t)
            batch.append({"revision":j+1,"day":o[j].isoformat(),"bar_text":t,"prev_head":head,"head":nh})
            head=nh
        # Verify modeled arithmetic before allowing input commit.
        replay(asset,all_bars)
        return dict(base,state="PREPARED",prepared=len(batch),batch=batch,seed_text=seed,seed_digest=sd)
    except (Error,ValueError,ArithmeticError,TypeError):
        # No retry or synthetic repair. A later run may retry a temporarily missing bar.
        return dict(base,state="DATA_WITHHELD",reason="Exact calendar/bar grid or modeled arithmetic unavailable")


def replay(asset,bars):
    n=len(bars)-WARMUP
    if not 1<=n<=HORIZON:raise Error("Replay length differs")
    with localcontext() as ctx:
        ctx.prec=50
        states={k:False for k in h.FAMILY_KEYS}
        seqs={k:[] for k in h.FAMILY_KEYS}
        for i in range(WARMUP,len(bars)):
            sig=h.signals(bars[:i-1])
            for k,(entry,exit_) in sig.items():
                a="HOLD"
                if states[k] and exit_:states[k]=False;a="SELL"
                elif not states[k] and entry:states[k]=True;a="BUY"
                seqs[k].append(a)
        seqs["BUY_HOLD"]=["BUY"]+["HOLD"]*(n-1)
        seqs["CASH"]=["HOLD"]*n
        values=[]
        for k,seq in seqs.items():
            paths={};metrics={}
            for name,bps in zip(("base","stress"),h.COST_BPS[x.ASSETS[asset]]):
                rate=D(bps)/10000
                cash,qty,peak,dd=D(r.CAPITAL),D(0),D(r.CAPITAL),D(0)
                entries=closed=invested=0;path=[]
                for b,a in zip(bars[WARMUP:],seq):
                    if a=="BUY":
                        if qty or cash<=0:raise Error("Invalid modeled entry")
                        qty=cash/(b[1]*(1+rate));cash=D(0);entries+=1
                    elif a=="SELL":
                        if qty<=0:raise Error("Invalid modeled exit")
                        cash=qty*b[1]*(1-rate);qty=D(0);closed+=1
                    invested+=bool(qty)
                    mark=cash+qty*b[4]*(1-rate)
                    if not mark.is_finite() or mark<=0:raise Error("Invalid modeled equity")
                    peak=max(peak,mark);dd=max(dd,(peak-mark)/peak)
                    path.append((b[0],h.number(mark)))
                metrics[name]={"equity":h.number(mark),"net_pct":h.number((mark/D(r.CAPITAL)-1)*100),
                               "drawdown_pct":h.number(dd*100),"closed_trades":closed,"entries":entries,
                               "invested_pct":h.number(D(invested)*100/n),"open":bool(qty)}
                paths[name]=path
            values.append({"family":k,"name":h.LABELS[k],"kind":"CONTROL" if k in h.CONTROLS else "EXPERIMENTAL",
                           "metrics":metrics,"paths":paths})
        return values


def scope_report(reg,g,now):
    n=len(g["bars"]);asset=g["asset"]
    state="NOT_REGISTERED" if reg is None else "AWAITING_FIRST_BAR"
    due=None
    if reg:
        if g["hold"]:state="QUALITY_HOLD"
        elif n==HORIZON:state="HORIZON_COMPLETE"
        elif n:
            due=max(0,due_count(asset,g["obs_days"],now)-n)
            state="DATA_PENDING" if due else "CURRENT"
        elif x.stamp(now)<r.parse_time(reg["not_before"])+timedelta(days=1,minutes=x.LAG_MINUTES):
            state="AWAITING_FIRST_BAR";due=0
        else:state="UNOBSERVED";due=None
    values=[]
    if n:
        tape=[decode_bar(t,json.loads(t)[0]) for t in g["seed"]["warmup"]+g["bars"]]
        values=replay(asset,tape)
    return {"asset":asset,"class":x.ASSETS[asset],"state":state,"committed":n,"due":due,
            "last_day":json.loads(g["bars"][-1])[0] if n else None,"last_commit":g["last_commit"],
            "hold":g["hold"]["code"] if g["hold"] else None,"head":g["head"],"lanes":values}


def report(raw,ref,now=None):
    reg,groups=validate_snapshot(raw,ref)
    now=x.stamp(now if now is not None else x.utc_now())
    scopes=[scope_report(reg,g,now) for g in groups.values()]
    return {"version":VERSION,"policy_id":POLICY_ID,"plan_id":PLAN_ID,"registered":reg is not None,
            "registered_lanes":len(r.SPECS) if reg else 0,"not_before":reg["not_before"] if reg else None,"scopes":scopes,
            "observations":sum(g["committed"] for g in scopes),"horizon_total":len(r.ASSETS)*HORIZON,
            "observed_experimental":sum(g["committed"]>0 for g in scopes)*6,"held_scopes":sum(g["state"]=="QUALITY_HOLD" for g in scopes),
            "execution":"DISABLED","paper_qualified":0,"broker_orders":0}


def read_only(store,identity,*,clock=x.utc_now,access=lambda:True):
    if not access():raise Error("Research access blocked")
    ref=identity.identity();raw,_,_=checked_read(store,ref,clock)
    if not access() or identity.identity()!=ref or not access():raise Error("Paper identity/access changed")
    return {"ref":ref,"raw":raw}


def valid_cache(saved,now=None):
    try:
        validate_snapshot(saved["raw"],saved["ref"])
        return timedelta(0)<=x.stamp(now or x.utc_now())-r.parse_time(saved["raw"]["server_at"])<=timedelta(seconds=CACHE_SECONDS)
    except (Error,KeyError,TypeError,ValueError):return False


def run(store,market,*,mode="dry_run",clock=x.utc_now,access=lambda:True):
    if mode not in ("dry_run","save") or not access():raise Error("Research access/mode blocked")
    asof=x.stamp(clock());ref=market.identity()
    raw,reg,groups=checked_read(store,ref,clock);reads=1
    candidates=[];calendar=None
    if reg:
        bound=r.parse_time(reg["not_before"])
        if asof>=bound+timedelta(days=1,minutes=x.LAG_MINUTES):
            # Need only one exchange calendar across all eight stock/ETF scopes.
            if any(x.ASSETS[a]!="Crypto" and not g["hold"] and len(g["bars"])<HORIZON for a,g in groups.items()):
                try:calendar=market.calendar(bound.date()-timedelta(days=100),bound.date()+timedelta(days=320))
                except Error:calendar=None
            for a,g in groups.items():
                if not access():raise Error("Research access changed")
                candidates.append(candidate(a,g,reg,market,calendar,asof))
        else:
            candidates=[{"asset":a,"state":"AWAITING_FIRST_BAR","prepared":0,"due":0,"reason":None,"batch":[],"hold_code":None} for a in r.ASSETS]
    if not access() or market.identity()!=ref or not access():raise Error("Paper identity/access changed; no capture attempted")
    if sum(market.counts.values())>MAX_GETS:raise Error("Provider budget exceeded")
    writes=holds=attempts=0
    committed=[];held=[]
    if mode=="save":
        for q in candidates:
            if not access():raise Error("Capture access changed; read persisted state")
            if q["state"]=="PREPARED":
                attempts+=1
                out=store.commit(ref,q)
                if out!={"code":"COMMITTED","revision":q["revision"]+len(q["batch"]),"head":q["batch"][-1]["head"]}:
                    raise Error("Capture commit unconfirmed or conflicted; read persisted state before retry")
                committed.append(q);writes+=len(q["batch"])
            elif q["state"]=="HOLD_REQUIRED":
                attempts+=1
                out=store.hold(ref,q)
                if out!={"code":"HELD"}:raise Error("Quality hold unconfirmed or conflicted; read persisted state")
                held.append(q);holds+=1
        if attempts:
            raw,reg,groups=checked_read(store,ref,clock);reads+=1
            for q in committed:
                g=groups[q["asset"]]
                if len(g["bars"])!=q["revision"]+len(q["batch"]) or g["head"]!=q["batch"][-1]["head"] or g["bars"][-len(q["batch"]):]!=[b["bar_text"] for b in q["batch"]]:
                    raise Error("Persisted checkpoint read-back differs")
            for q in held:
                z=groups[q["asset"]]["hold"]
                if not z or z["code"]!=q["hold_code"] or z["evidence_digest"]!=q["evidence_digest"]:raise Error("Persisted quality hold read-back differs")
    out=report(raw,ref,now=x.stamp(clock()))
    has_issue=any(q["state"] in ("DATA_WITHHELD","HELD","HOLD_REQUIRED") for q in candidates) or out["held_scopes"]>0
    status="NOT_REGISTERED" if not reg else "REVIEW_REQUIRED" if has_issue else "CAPTURED" if writes else "READY_TO_CAPTURE" if any(q["prepared"] for q in candidates) else "NO_DUE_OBSERVATIONS"
    out.update(mode=mode,status=status,asof=asof.isoformat(),database_reads=reads,commit_attempts=attempts,
               checkpoint_writes=writes,hold_writes=holds,market_history_gets=market.counts["stocks"]+market.counts["crypto"],
               calendar_gets=market.counts["calendar"],identity_gets=market.counts["identity"],
               candidates=[{k:q.get(k) for k in ("asset","state","due","prepared","reason")} for q in candidates],
               llm_calls=0,registrations=0)
    return out


def summary(q):
    lines=["# Step 200 · Multi-asset prospective forward capture","",
           f"**{q['status']}** · {q['mode']} · Execution DISABLED",
           f"Registered lanes: {q['registered_lanes']}/88 · Observations: {q['observations']}/{q['horizon_total']} · Experimental lanes observed: {q['observed_experimental']}/66",
           f"Checkpoint writes verified: {q['checkpoint_writes']} · Quality hold writes verified: {q['hold_writes']} · Database reads: {q['database_reads']} · RPC attempts: {q['commit_attempts']}",
           f"History GETs: {q['market_history_gets']} · Calendar GETs: {q['calendar_gets']} · Paper identity GETs: {q['identity_gets']}",
           "Zero registrations, orders, paper qualification or LLM calls. Prior 116 portfolios unchanged.","",
           "| Asset | Persisted bars | State | Before-run due | Prepared | Last recorded day |",
           "|---|---:|---|---:|---:|---|"]
    by={s["asset"]:s for s in q["candidates"]}
    for s in q["scopes"]:
        c=by.get(s["asset"],{})
        lines.append(f"| {s['asset']} | {s['committed']}/180 | {c.get('state',s['state'])} → {s['state']} | {c.get('due') if c.get('due') is not None else '—'} | {c.get('prepared',0)} | {s['last_day'] or '—'} |")
    lines += ["", "Only completed observations at or after the registered boundary; at most three new observations per scope per run. Replayed virtual results, not real fills or qualification evidence. Permanent quality holds require separate reviewed research handling; no rewrite/reset here."]
    return "\n".join(lines)+"\n"


def main():
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument("--mode",choices=("dry_run","save"),required=True)
    args=a.parse_args()
    access=lambda:all(os.environ.get(k)=="OFF" for k in ("ALPACA_PAPER_MANUAL_EXECUTION","ALPACA_PAPER_SUPERVISED_EXECUTION")) and (args.mode!="save" or os.environ.get(FLAG)=="1")
    if not access():raise Error("Capture flag or execution boundary blocked")
    store=Store(os.environ.get("SUPABASE_URL",""),os.environ.get("STRATEGY_SHADOW_SUPABASE_KEY") or os.environ.get("SUPABASE_KEY"))
    market=Market(os.environ.get("ALPACA_PAPER_API_KEY"),os.environ.get("ALPACA_PAPER_SECRET_KEY"),access=access)
    q=run(store,market,mode=args.mode,access=access)
    # Log summary and scope metrics, not full input tapes/equity path arrays.
    print(json.dumps({**q,"scopes":[{**s,"lanes":[{k:v for k,v in lane.items() if k!="paths"} for lane in s["lanes"]]} for s in q["scopes"]]},indent=2))
    if os.environ.get("GITHUB_STEP_SUMMARY"):
        with open(os.environ["GITHUB_STEP_SUMMARY"],"a",encoding="utf-8") as f:f.write(summary(q))
    return int(q["status"] in ("NOT_REGISTERED","REVIEW_REQUIRED"))


if __name__=="__main__":
    try:raise SystemExit(main())
    except Error as exc:raise SystemExit(str(exc)) from None
