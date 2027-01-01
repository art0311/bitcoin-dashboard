"""Step268: exclusive research scheduler selector and bounded run attribution.
No network, dispatch, credentials, market data, or write authority.
A marked dispatch is an explicitly requested cron mode, NOT independent proof
of cron-job.org origin. Ordinary manual modes never satisfy external recency.
"""
from datetime import datetime
SOURCE_VAR="STRATEGY_RESEARCH_SCHEDULE_SOURCE"
NATIVE="NATIVE"
EXTERNAL="CRON_JOB"
MODE="cron_job"
PAGE_SIZE=10
STEPS={"arena":186,"family":191,"memory":189,"expansion":200,
       "watchdog":206,"recovery":203,"evidence":204,"audit":207}
def source(value=None):
    if value in (None,"",NATIVE):return NATIVE
    if value==EXTERNAL:return EXTERNAL
    raise ValueError("Research schedule source invalid")
def marker(name):return f"RESEARCH-CRON-STEP{STEPS[name]}-V1"
def run_name(name):
    return "run-name: ${{ github.event_name == 'workflow_dispatch' && inputs.mode == 'cron_job' && '"+marker(name)+"' || 'Research Step "+str(STEPS[name])+"' }}"
def query(selected):
    selected=source(selected)
    return {"branch":"main","event":"schedule" if selected==NATIVE else "workflow_dispatch",
            "per_page":1 if selected==NATIVE else PAGE_SIZE}
def permitted(event,mode,selected,ref):
    if ref!="refs/heads/main":return False
    try:selected=source(selected)
    except ValueError:return False
    return (event=="schedule" and selected==NATIVE or
            event=="workflow_dispatch" and mode==MODE and selected==EXTERNAL)
def _time(value):
    if not isinstance(value,str) or len(value)>40:raise ValueError("Timestamp")
    t=datetime.fromisoformat(value.replace("Z","+00:00"))
    if t.tzinfo is None or t.utcoffset() is None:raise ValueError("Timestamp")
    return t
def select(raw,name,selected,workflow_id=None):
    """Read only the newest matching marked first-attempt dispatch in a
    bounded list. If the page is full of manual runs, withhold rather than
    infer absence. Never fall back to an old native success in CRON_JOB mode.
    """
    if name not in STEPS:raise ValueError("Roster")
    if source(selected)==NATIVE:return raw
    if type(raw) is not dict or type(raw.get("total_count")) is not int or raw["total_count"]<0:raise ValueError("Envelope")
    rows=raw.get("workflow_runs");total=raw["total_count"]
    if type(rows) is not list or len(rows)!=min(total,PAGE_SIZE):raise ValueError("Incomplete run envelope")
    matches=[];ids=set()
    for row in rows:
        if (type(row) is not dict or row.get("event")!="workflow_dispatch" or row.get("head_branch")!="main"
            or type(row.get("id")) is not int or not 0<row["id"]<10**18 or row["id"] in ids
            or type(row.get("workflow_id")) is not int or not 0<row["workflow_id"]<10**18
            or workflow_id is not None and row["workflow_id"]!=workflow_id
            or not isinstance(row.get("display_title"),str) or type(row.get("run_attempt")) is not int or row["run_attempt"]<1):
            raise ValueError("Run identity")
        ids.add(row["id"])
        created=_time(row["created_at"]);updated=_time(row["updated_at"])
        if updated<created:raise ValueError("Run clock")
        if row["display_title"]==marker(name):matches.append((created,row["id"],row))
    if not matches:
        if total>PAGE_SIZE:raise ValueError("Bounded dispatch history exhausted")
        return {"total_count":0,"workflow_runs":[]}
    # A rerun cannot mask the result of the first scheduled attempt.
    r=max(matches,key=lambda x:(x[0],x[1]))[2]
    if r["run_attempt"]!=1:raise ValueError("First dispatch attempt unavailable")
    return {"total_count":1,"workflow_runs":[r]}
def external_contract(text,name,flag):
    """Check marker, dedicated mode, and mandatory worker admission guard.
    Cron calendar itself is checked separately by the existing Step207 parser.
    External provider configuration must still be inspected separately.
    """
    return (text.count(run_name(name))==1 and "cron_job" in text and
        text.count("name: Admit selected research scheduler")==1 and
        text.count("STRATEGY_RESEARCH_SCHEDULE_SOURCE: ${{ vars.STRATEGY_RESEARCH_SCHEDULE_SOURCE }}")>=1 and
        "inputs.mode == 'cron_job'" in text and
        "vars.STRATEGY_RESEARCH_SCHEDULE_SOURCE == 'NATIVE'" in text and
        "ADMISSION_ENABLED: ${{ vars."+flag+" }}" in text and
        '[[ "$ADMISSION_SOURCE" == CRON_JOB && "$ADMISSION_ENABLED" == 1 ]]' in text)
