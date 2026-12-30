"""Step217: descriptive position-state overlap among frozen research strategies.

One account-bound Step204 report plus the same verified position paths used
by Step215. Restrict to one cohort, asset, timeframe and aligned committed
window. Legacy windows use only retained action receipts; expansion uses its
complete committed tape. Jointly flat observations never establish active
overlap; no return correlation, ranking, selection, portfolio construction,
new gates, persistence, market history reads, or execution authority.
"""
from __future__ import annotations

from decimal import Decimal as D
from itertools import combinations

import strategy_virtual_research_exposure as ex

ce,tr,ev,z,a,f,v,p,rob=ex.ce,ex.tr,ex.ev,ex.z,ex.a,ex.f,ex.v,ex.p,ex.rob
VERSION="STEP217_POSITION_OVERLAP_V1"
NAMES=tr.NAMES
STATES=ce.STATES
COVERAGE=ex.COVERAGE
choices=tr.choices


def _pct(k,n):
    return round(100*k/n,6) if n else None


def _pair(left,right,left_actions,right_actions):
    """Invested-state Jaccard, joint flat/active and transition disagreement."""
    n=len(left)
    if not n or len(right)!=n or len(left_actions)!=n or len(right_actions)!=n:
        raise ValueError("Position overlap window differs")
    if any(type(x) is not bool for x in (*left,*right)) or any(
            type(x) is not int or x not in (-1,0,1) for x in (*left_actions,*right_actions)):
        raise ValueError("Invalid overlap position or action")
    co=sum(x and y for x,y in zip(left,right))
    lo=sum(x and not y for x,y in zip(left,right))
    ro=sum(y and not x for x,y in zip(left,right))
    flat=sum(not x and not y for x,y in zip(left,right))
    if co+lo+ro+flat!=n:raise ValueError("Overlap partition differs")
    union=co+lo+ro
    diff_actions=sum(x!=y for x,y in zip(left_actions,right_actions))
    return {"observations":n,"co_invested":co,"left_only":lo,"right_only":ro,"both_flat":flat,
            "active_union":union,"active_overlap_pct":_pct(co,union),
            "co_invested_pct":_pct(co,n),"state_disagreement_pct":_pct(lo+ro,n),
            "state_agreement_pct":_pct(co+flat,n),"action_disagreements":diff_actions,
            "action_disagreement_pct":_pct(diff_actions,n),
            "identical_position_path":lo+ro==0,"identical_active_path":union>0 and lo+ro==0,
            "both_always_flat":union==0}


def _analyze(path,ids):
    """Use only aligned, verified, eligible position/action marks."""
    if len(ids)!=len(set(ids)):raise ValueError("Duplicate overlap lane")
    n=len(path);positions={k:[] for k in ids};actions={k:[] for k in ids}
    seen=set()
    for j,x in enumerate(path):
        if (type(x["revision"]) is not int or x["revision"]<1 or
                (j and x["revision"]!=path[j-1]["revision"]+1) or
                not isinstance(x["observation"],str) or x["observation"] in seen or
                set(x["held"])!=set(ids) or set(x["actions"])!=set(ids)):
            raise ValueError("Overlap path not contiguous and aligned")
        seen.add(x["observation"])
        for k in ids:
            held=x["held"][k];action=x["actions"][k]
            if type(held) is not bool or type(action) is not int or action not in (-1,0,1):
                raise ValueError("Invalid position evidence")
            if int(held)-action not in (0,1) or (j and int(held)-int(positions[k][-1])!=action):
                raise ValueError("Position transition differs")
            positions[k].append(held);actions[k].append(action)
    if not n:
        if ids:raise ValueError("Eligible lanes lack aligned observations")
        return {},[],[],[],{"pairs":0,"active_pairs":0,"both_flat_pairs":0,"identical_active_pairs":0,
                             "active_lanes":0,"flat_lanes":0,"active_patterns":0}
    lane_metrics={};groups={}
    for k in ids:
        seq=tuple(positions[k]);count=sum(seq)
        lane_metrics[k]={"invested_marks":count,"flat_marks":n-count,"invested_pct":_pct(count,n),
                         "entries":actions[k].count(1),"exits":actions[k].count(-1),"held":seq[-1],
                         "always_flat":not count}
        # Stable order, not ordered by group size or any performance.
        groups.setdefault(seq,[]).append(k)
    signatures=[{"pattern":f"P{j:02d}","lanes":members,"invested_marks":sum(seq),"all_flat":not any(seq)}
                for j,(seq,members) in enumerate(groups.items(),1)]
    memberships={k:g["pattern"] for g in signatures for k in g["lanes"]}
    for k,m in lane_metrics.items():m["pattern"]=memberships[k]
    pairs=[];pair_lookup={}
    for k,h in combinations(ids,2):
        m=_pair(positions[k],positions[h],actions[k],actions[h])
        pair={"left":k,"right":h,**m}
        pairs.append(pair);pair_lookup[k,h]=m
    diagonals={k:_pair(positions[k],positions[k],actions[k],actions[k]) for k in ids}
    matrices=[]
    for k in ids:
        row=[]
        for h in ids:
            if k==h:m=diagonals[k]
            elif (k,h) in pair_lookup:m=pair_lookup[k,h]
            else:
                old=pair_lookup[h,k]
                m={**old,"left_only":old["right_only"],"right_only":old["left_only"]}
            row.append(m)
        matrices.append(row)
    flat_lanes=sum(m["always_flat"] for m in lane_metrics.values())
    summary={"pairs":len(pairs),"active_pairs":sum(x["active_union"]>0 for x in pairs),
             "both_flat_pairs":sum(x["both_always_flat"] for x in pairs),
             "identical_active_pairs":sum(x["identical_active_path"] for x in pairs),
             "active_lanes":len(ids)-flat_lanes,"flat_lanes":flat_lanes,
             "active_patterns":sum(not x["all_flat"] for x in signatures)}
    if (summary["pairs"]!=len(ids)*(len(ids)-1)//2 or summary["active_pairs"]+summary["both_flat_pairs"]!=summary["pairs"]):
        raise ValueError("Overlap pair coverage differs")
    return lane_metrics,pairs,signatures,matrices,summary


def report(snapshot,ref,cohort,asset,frame,lane_id,*,now=None):
    configs=choices(cohort,asset,frame)
    if lane_id not in {x["lane_id"] for x in configs}:raise ValueError("Unknown overlap selection")
    e=ev.report(snapshot,ref,now=now)
    if (e["version"]!=ev.VERSION or e["policy_id"]!=ev.POLICY_ID or
            e["execution"]!="DISABLED" or e["paper_qualified"]!=0):
        raise ValueError("Research authority differs")
    summary,rows=ce._overview(e)
    c=e["cohorts"][cohort]
    by_scope={x["lane_id"]:x for x in rows[cohort] if (x["asset"],x["frame"])==(asset,frame)}
    r={"version":VERSION,"cohort":cohort,"asset":asset,"frame":frame,"lane_id":lane_id,
       "state":c["state"],"source_status":e["status"],"known_lanes":e["known_lanes"],"planned_lanes":e["planned_lanes"],
       "verified_sources":e["verified_sources"],"planned_sources":e["planned_sources"],
       "read_finished":e["read_finished"],"as_of":e["as_of"],"evidence_id":e["evidence_id"],"policy_id":e["policy_id"],
       "summary":summary,"scope":None,"basis":None,"coverage":None,"covered":0,"lanes":[],"eligible_ids":[],
       "pairs":[],"patterns":[],"matrix":[],"statistics":None,"path":[],"selected_pairs":[],
       "execution":"DISABLED","paper_qualified":0,"broker_orders":0,"database_writes":0,"market_history_gets":0,
       "authority":"DESCRIPTIVE_RESEARCH_ONLY"}
    if c["state"]!="VERIFIED":return r
    lookup={x["lane_id"]:x for x in c["lanes"] if (x["asset"],x["frame"])==(asset,frame)}
    all_ids=[x["lane_id"] for x in configs]
    if set(by_scope)!=set(all_ids) or set(lookup)!=set(all_ids):raise ValueError("Overlap scope roster differs")
    q=ce._scope(c,cohort,lookup[lane_id]);n=q["revision"]
    for x in lookup.values():
        if x["checkpoint_identity"]!=q["checkpoint_identity"]:raise ValueError("Overlap checkpoint mismatch")
    # Pending observations allow an explicitly archival comparison ending at
    # the common committed mark, never treated as current. Quality failure
    # takes precedence over pending. Unobserved/unknown lanes remain absent.
    eligible_ids=[k for k in all_ids if n and by_scope[k]["state"] in ("CURRENT","CAPTURE") and not by_scope[k]["quality_withheld"]]
    exp=cohort=="expansion"
    r.update(scope={k:q[k] for k in ("revision","health","due","latest_close","last_observation","last_commit",
                                     "quality_hold","checkpoint_identity")},
             basis="ARCHIVAL" if eligible_ids and (q["due"] is None or q["due"] or any(by_scope[k]["state"]=="CAPTURE" for k in eligible_ids))
                   else "CURRENT" if eligible_ids else "UNAVAILABLE")
    # Use exact Step215 reconstruction for all matched eligible paths. Verify
    # underlying cumulative metrics against Step204; mask excluded lanes.
    matched={k:tr._ids(cohort,asset,frame,k)["strategy"] if exp else k for k in all_ids}
    if not n or not eligible_ids:
        coverage="GENESIS" if not n else "FULL_TAPE" if exp else "FULL_RECEIPTS" if n<=f.RECENT_LIMIT else "WINDOW_RECEIPTS"
        path=[];metrics={}
    else:
        if exp:metrics,all_path,coverage=ex._expansion(snapshot,ref,asset,q,matched)
        else:metrics,all_path,coverage=ex._legacy(snapshot,cohort,asset,frame,q,set(matched.values()),matched)
        for k in all_ids:
            m=metrics[matched[k]];x=lookup[k]
            if m["closed"]!=x["closed_trades"] or abs(m["net_pct"]-D(str(x["net_pct"])))>D(".000002"):
                raise ValueError("Overlap cumulative checkpoint differs")
        if not all_path or all_path[-1]["revision"]!=n:
            raise ValueError("Overlap path does not end at checkpoint")
        path=[{"revision":x["revision"],"observation":x["observation"],
               "held":{k:x["held"][k] for k in eligible_ids},
               "actions":{k:x["actions"][k] for k in eligible_ids}} for x in all_path]
    lane_metrics,pairs,patterns,matrix,stats=_analyze(path,eligible_ids)
    # Lane codes are fixed by config order for compact matrix axes.
    lanes=[]
    for i,k in enumerate(all_ids,1):
        row=by_scope[k]
        lanes.append({**{j:row[j] for j in ("lane_id","strategy","policy","state","closed_trades","stage","risk_flag","checkpoint_identity")},
                      "code":f"L{i:02d}","window":lane_metrics.get(k),"eligible":k in eligible_ids})
    selected_pairs=[]
    if lane_id in eligible_ids:
        i=eligible_ids.index(lane_id)
        for j,k in enumerate(eligible_ids):
            if k!=lane_id:selected_pairs.append({"other":k,**matrix[i][j]})
    r.update(coverage=coverage,covered=len(path),lanes=lanes,eligible_ids=eligible_ids,
             pairs=pairs,patterns=patterns,matrix=matrix,statistics=stats,path=path,selected_pairs=selected_pairs)
    return r
