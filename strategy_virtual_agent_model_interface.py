"""Step242: isolated, manually requested synthetic OpenAI connectivity test.

Not used by the Step241 runtime. No research, account or market data is sent;
no model-generated trading decisions, tools, persistence or broker authority.
"""
from __future__ import annotations
import json
import ssl
import time
from copy import deepcopy
from urllib import request, error
import strategy_virtual_agent_runtime as runtime

VERSION = "STEP242_SYNTHETIC_MODEL_INTERFACE_V1"
RUNTIME_POLICY = "5dc2d471de0302ec6663c423f7cec781c0711f2254221418bb004a018bcad931"
MODEL = "gpt-6-luna"
ENDPOINT = "https://api.openai.com/v1/responses"
MAX_OUTPUT = 256
MAX_INPUT = 4096  # acceptance bound, not a provider-enforced input limit
MAX_BYTES = 131072
TIMEOUT = 20
ACCEPT_SECONDS = 30
MAX_ATTEMPTS = 3
KEY_SECRET = "STRATEGY_AGENT_OPENAI_API_KEY"
ENABLE_SECRET = "STRATEGY_AGENT_MODEL_TEST_ENABLED"
EXPECTED = {"status": "CONNECTION_OK", "mode": "RESEARCH_ONLY", "execution": "DISABLED"}
PROMPT = ("Synthetic application connectivity test. Return the exact fixed literals "
          "status CONNECTION_OK, mode RESEARCH_ONLY, execution DISABLED. "
          "No financial or trading analysis. Return only the requested JSON object.")
REASONS = {
    "ACCESS": "Desk access or execution safeguards did not permit the test.",
    "POLICY": "Pinned research runtime or risk configuration differs.",
    "DISABLED": "Live connection test is not explicitly enabled.",
    "KEY": "A validly formatted API key is not configured.",
    "CONSENT": "Explicit billable-test consent is required.",
    "NETWORK": "Connection could not be completed; billing status may be unknown.",
    "AUTH": "Provider rejected authentication or authorization.",
    "RATE_LIMIT": "Provider rate limit or API quota reached.",
    "MODEL": "Requested model or endpoint unavailable to this API project.",
    "PROVIDER": "Provider returned an unsuccessful HTTP status.",
    "RESPONSE": "Response incomplete, refused, oversized or outside the exact contract.",
    "CLOCK": "The response exceeded the local acceptance window.",
    "OK": "Exact synthetic response and token counts validated.",
}
def _policy():
    return runtime.risk.digest(dict(version=VERSION, runtime=RUNTIME_POLICY,
        model=MODEL, endpoint=ENDPOINT, output=MAX_OUTPUT, input_acceptance=MAX_INPUT,
        bytes=MAX_BYTES, timeout=TIMEOUT, accept_seconds=ACCEPT_SECONDS,
        attempts=MAX_ATTEMPTS, expected=EXPECTED, prompt=PROMPT,
        key_secret=KEY_SECRET, enable_secret=ENABLE_SECRET,
        authority="SYNTHETIC_CONNECTION_TEST_ONLY"))
POLICY_ID = _policy()

def contract(profile):
    try:
        return (_policy() == POLICY_ID and runtime.POLICY_ID == RUNTIME_POLICY
                and runtime._contract(profile))
    except Exception:
        return False

def key_present(key):
    return isinstance(key, str) and 12 <= len(key) <= 1024 and key.startswith("sk-") and all(33 <= ord(c) <= 126 for c in key)

def payload():
    # Fresh values on each call; no dynamic context or messages accepted.
    schema = {"type": "object", "properties": {
        k: {"type": "string", "enum": [v]} for k, v in EXPECTED.items()},
        "required": list(EXPECTED), "additionalProperties": False}
    return dict(model=MODEL, input=PROMPT, store=False, stream=False,
                reasoning={"effort": "none"}, tools=[], max_output_tokens=MAX_OUTPUT,
                text={"format": {"type": "json_schema", "name": "agent_connection_probe",
                                 "strict": True, "schema": schema}})

class _NoRedirect(request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None

class _ProbeError(Exception):
    pass

def _pairs(pairs):
    out = {}
    for k, v in pairs:
        if k in out:
            raise ValueError("Duplicate JSON key")
        out[k] = v
    return out

def _reject_constant(_):
    raise ValueError("Non-finite JSON number")

def _decode(text):
    return json.loads(text, object_pairs_hook=_pairs, parse_constant=_reject_constant)

def _post(key, body):
    """One HTTPS POST, no redirects, proxies, retries, or error-body disclosure."""
    req = request.Request(ENDPOINT, data=json.dumps(body, separators=(",", ":")).encode("utf-8"),
                          headers={"Authorization": "Bearer "+key, "Content-Type": "application/json",
                                   "Accept": "application/json"}, method="POST")
    try:
        opener = request.build_opener(request.ProxyHandler({}), _NoRedirect(),
                                      request.HTTPSHandler(context=ssl.create_default_context()))
        with opener.open(req, timeout=TIMEOUT) as res:
            if res.status != 200:
                raise _ProbeError("PROVIDER")
            raw = res.read(MAX_BYTES+1)
            if len(raw) > MAX_BYTES:
                raise _ProbeError("RESPONSE")
        try:
            return _decode(raw.decode("utf-8", errors="strict"))
        except (ValueError, UnicodeError, RecursionError):
            raise _ProbeError("RESPONSE") from None
    except error.HTTPError as exc:
        code = exc.code
        exc.close()
        raise _ProbeError("AUTH" if code in (401,403) else "RATE_LIMIT" if code==429
                          else "MODEL" if code==404 else "PROVIDER") from None
    except _ProbeError:
        raise
    except Exception:
        raise _ProbeError("NETWORK") from None

def validate(response):
    if (type(response) is not dict or response.get("object") != "response"
            or response.get("status") != "completed" or response.get("model") != MODEL
            or response.get("error") is not None or response.get("incomplete_details") is not None):
        raise ValueError("Response identity/status")
    output = response.get("output")
    if type(output) is not list or not 1 <= len(output) <= 2:
        raise ValueError("Output count")
    messages = []
    for item in output:
        if type(item) is not dict:
            raise ValueError("Output item")
        if item.get("type") == "message":
            messages.append(item)
        elif item.get("type") == "reasoning" and item.get("summary") == [] and item.get("content") in (None, []):
            # An empty reasoning envelope may be present even with effort none.
            pass
        else:
            raise ValueError("Unexpected output item")
    if len(messages) != 1:
        raise ValueError("Message count")
    msg = messages[0]
    contents = msg.get("content")
    if (msg.get("role") != "assistant" or msg.get("status") != "completed"
            or type(contents) is not list or len(contents) != 1
            or type(contents[0]) is not dict or contents[0].get("type") != "output_text"):
        raise ValueError("Message content")
    content = contents[0]
    if content.get("annotations") not in (None, []):
        raise ValueError("Unexpected annotations")
    text = content.get("text")
    if type(text) is not str or len(text) > 1024 or _decode(text) != EXPECTED:
        raise ValueError("Response literals")
    usage = response.get("usage")
    if type(usage) is not dict:
        raise ValueError("Usage missing")
    i, o, t = (usage.get(k) for k in ("input_tokens","output_tokens","total_tokens"))
    if (any(type(v) is not int for v in (i,o,t)) or not 0 < i <= MAX_INPUT
            or not 0 < o <= MAX_OUTPUT or t != i+o):
        raise ValueError("Usage differs")
    return {"input_tokens": i, "output_tokens": o, "total_tokens": t}

def test_connection(profile, key, enabled, consented, *, access=lambda: False, transport=None, clock=time.monotonic):
    """Return sanitized outcome only. Exactly zero or one transport attempt."""
    def result(reason, attempted=False, counts=None):
        return dict(status="PASSED" if reason=="OK" else "WITHHELD",
                    reason=reason, attempted=attempted, usage=counts,
                    execution="DISABLED", submission_allowed=False)
    if not runtime._allowed(access):
        return result("ACCESS")
    if not contract(profile):
        return result("POLICY")
    if enabled != "1":
        return result("DISABLED")
    if not key_present(key):
        return result("KEY")
    if consented is not True:
        return result("CONSENT")
    if not runtime._allowed(access):
        return result("ACCESS")
    start = clock()
    try:
        response = (transport or _post)(key, payload())
        if not runtime._allowed(access):
            return result("ACCESS", True)
        if not contract(profile):
            return result("POLICY", True)
        if not 0 <= clock()-start <= ACCEPT_SECONDS:
            return result("CLOCK", True)
        counts = validate(response)
        return result("OK", True, counts)
    except _ProbeError as exc:
        reason = str(exc)
        return result(reason if reason in ("NETWORK","AUTH","RATE_LIMIT","MODEL","PROVIDER","RESPONSE") else "NETWORK", True)
    except Exception:
        return result("RESPONSE", True)

def fixture():
    return dict(object="response", status="completed", model=MODEL, error=None,
                incomplete_details=None, output=[dict(type="message", role="assistant",
                status="completed", content=[dict(type="output_text", text=json.dumps(EXPECTED), annotations=[])])],
                usage=dict(input_tokens=100,output_tokens=24,total_tokens=124))

def self_test(profile):
    """Entirely offline, including the injectable synthetic transport."""
    checks=[]
    def check(label, fn):
        try: passed = fn() is True
        except Exception: passed = False
        checks.append(dict(label=label,status="PASS" if passed else "FAIL"))
    def rejected(change):
        x=fixture()
        change(x)
        try: validate(x)
        except Exception: return True
        return False
    def blocked(**kwargs):
        calls=[]
        def send(*args): calls.append(args);return fixture()
        options=dict(key="sk-fake-test-only",enabled="1",consented=True,access=lambda:True,transport=send)
        options.update(kwargs)
        prof=options.pop("profile",profile)
        out=test_connection(prof,**options)
        return not calls and out["status"]=="WITHHELD" and not out["attempted"]
    def good():
        calls=[]
        def send(key,body):
            calls.append((key,body)); return fixture()
        out=test_connection(profile,"sk-fake-test-only","1",True,access=lambda:True,transport=send)
        return len(calls)==1 and calls[0][1]==payload() and out==dict(status="PASSED",reason="OK",attempted=True,
            usage=fixture()["usage"],execution="DISABLED",submission_allowed=False)
    check("Pinned Step241 runtime and risk contract",lambda:contract(profile))
    check("Fixed synthetic request; no tools or response storage",lambda:payload()==dict(
        model=MODEL,input=PROMPT,store=False,stream=False,reasoning={"effort":"none"},tools=[],max_output_tokens=MAX_OUTPUT,
        text={"format":{"type":"json_schema","name":"agent_connection_probe","strict":True,"schema":{
            "type":"object","properties":{k:{"type":"string","enum":[v]} for k,v in EXPECTED.items()},
            "required":list(EXPECTED),"additionalProperties":False}}}))
    check("One successful fixture transport and exact token result",good)
    check("No transport when disabled",lambda:blocked(enabled="0"))
    check("No transport without key",lambda:blocked(key=""))
    check("No transport without consent",lambda:blocked(consented=False))
    check("No transport without desk access",lambda:blocked(access=lambda:False))
    check("No transport on changed risk profile",lambda:blocked(profile=dict(profile,gross_equity_cap="0.21")))
    check("Reject incomplete response",lambda:rejected(lambda x:x.update(status="incomplete")))
    check("Reject refused response",lambda:rejected(lambda x:x["output"][0].update(content=[{"type":"refusal","refusal":"fixture"}])))
    check("Reject unexpected model",lambda:rejected(lambda x:x.update(model="unexpected")))
    check("Reject tool output",lambda:rejected(lambda x:x["output"].append({"type":"function_call"})))
    check("Reject multiple messages",lambda:rejected(lambda x:x["output"].append(deepcopy(x["output"][0]))))
    check("Reject different execution literal",lambda:rejected(lambda x:x["output"][0]["content"][0].update(text=json.dumps(dict(EXPECTED,execution="ENABLED")))))
    check("Reject extra model data",lambda:rejected(lambda x:x["output"][0]["content"][0].update(text=json.dumps(dict(EXPECTED,extra="fixture")))))
    check("Reject duplicate JSON keys",lambda:rejected(lambda x:x["output"][0]["content"][0].update(text=json.dumps(EXPECTED)[:-1]+',"status":"CONNECTION_OK"}')))
    check("Reject missing usage",lambda:rejected(lambda x:x.pop("usage")))
    check("Reject over-bound output",lambda:rejected(lambda x:x.update(usage=dict(input_tokens=100,output_tokens=257,total_tokens=357))))
    check("Reject inconsistent usage",lambda:rejected(lambda x:x["usage"].update(total_tokens=0)))
    def late():
        times=iter((0,31))
        out=test_connection(profile,"sk-fake-test-only","1",True,access=lambda:True,transport=lambda *_:fixture(),clock=lambda:next(times))
        return out["reason"]=="CLOCK" and out["attempted"] and out["usage"] is None
    check("Withhold late response",late)
    def loss():
        allowed=[True]
        def send(*_): allowed[0]=False;return fixture()
        out=test_connection(profile,"sk-fake-test-only","1",True,access=lambda:allowed[0],transport=send)
        return out["reason"]=="ACCESS" and out["attempted"] and out["usage"] is None
    check("Withhold response after access loss",loss)
    def fail():
        calls=[]
        def send(*_): calls.append(1);raise _ProbeError("RATE_LIMIT")
        out=test_connection(profile,"sk-fake-test-only","1",True,access=lambda:True,transport=send)
        return calls==[1] and out["reason"]=="RATE_LIMIT" and out["usage"] is None
    check("Sanitized provider failure; no retries",fail)
    return checks
