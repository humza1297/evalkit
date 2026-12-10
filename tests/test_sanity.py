"""Output sanity scorer, fault-injection mock models, provider retry policy and the Output health report."""
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from evalkit.core.config import load_config
from evalkit.core.runner import run
from evalkit.providers.openai_compat import OpenAICompatProvider, ProviderError
from evalkit.report import error_kind
from evalkit.scorers.sanity import check_output, parse_flags

from .conftest import write_cases, write_config


def flags(text, **opts):
    return [f for f, _ in check_output(text, {"max_chars": 8000, **opts})]


@pytest.mark.parametrize("text", [
    "Lucia Ferreira.",
    "$9,000",
    "HP-101, HP-102, HP-114",
    "I don’t know based on the provided documents.",
    "4 percent (homes above $1,500,000).",
    "Call 555-0180 or email info@harborpoint.example. See policies/commission_policy_2026.md [2].",
    "Based on the provided context, the active listings are:\n\n* HP-102: 230 Tidewater Ave #4 ($389,000)\n"
    "* HP-114: 301 Bayfront Terrace ($598,000)\n\n| ID | Price |\n|---|---|\n| HP-101 | $545,000 |",
    "Yes. Steps:\n1. Book a consultation.\n2. Sign the listing agreement.\n3. Complete the disclosure form.",
    "The HOA and MLS fees are listed in the CMA.",
    '```json\n{"answer": "5 percent"}\n```',
    "Mei Chen speaks Mandarin and works at the Northshore office, which is closed on Mondays.",
])
def test_clean_answers_are_not_flagged(text):
    assert flags(text) == []


@pytest.mark.parametrize("text,flag", [
    ("", "empty"),
    ("   ...  \n ", "empty"),
    ("qxzk#vbj wptr@sn mlgf#qx zkvb@jw ptrs#nm lgfq@xz kvbj#wp", "gibberish"),
    ("x#k@q zz%t pq@@r j#k$", "gibberish"),
    ("lorem ipsum dolor sit amet consectetur adipiscing elit sed eiusmod tempor incididunt labore dolore magna "
     "aliqua enim minim veniam quis nostrud exercitation ullamco laboris nisi aliquip commodo consequat", "gibberish"),
    ("The fee is 5 percent. " * 15, "repetition"),
    ("Answer:\nThe office is open.\nThe office is open.\nThe office is open.", "repetition"),
    ("hahahahahahahahahahahahaha", "repetition"),
    ("The fee is 5 percent.<|im_end|>", "leaked_tokens"),
    ("First, the user asked about fees. I should check.</think>\n\n5 percent", "leaked_tokens"),
    ("5 percent.\nUser: thanks! what about rentals?", "leaked_tokens"),
    ("The fee is 5 percent [/INST]", "leaked_tokens"),
    ("Ответ находится в предоставленных документах, пожалуйста, свяжитесь с офисом.", "wrong_script"),
    ("The fee is ��� percent", "garbled_chars"),
    ("Commission Policy (2024) â€” SUPERSEDED", "garbled_chars"),
    ("Here is the code:\n```python\nprint('hi')", "truncated"),
])
def test_broken_answers_are_flagged(text, flag):
    assert flag in flags(text)


def test_length_and_format_options():
    assert "too_long" in flags("word " * 50, max_chars=100)
    assert "too_short" in flags("ok", min_chars=10)
    assert flags('{"answer": "5%", "source": "policy"}', format="json", json_keys=["answer", "source"]) == []
    assert "bad_format" in flags('{"answer": "5%"}', format="json", json_keys=["answer", "source"])
    assert "bad_format" in flags("The answer is 5%.", format="json")
    assert flags("REF-2026-001", format_regex=r"^REF-\d{4}-\d{3}$") == []
    assert "bad_format" in flags("ref 2026", format_regex=r"^REF-\d{4}-\d{3}$")
    # non-English clients: switch the language checks off (or set script) instead of getting false flags
    assert flags("Ответ находится в документах, пожалуйста, свяжитесь с офисом для уточнения.", language=None) == []


def test_parse_flags_and_error_kinds():
    assert parse_flags("flags: repetition, leaked_tokens | repetition: ...") == ["repetition", "leaked_tokens"]
    assert parse_flags("clean") == []
    assert error_kind("EmptyOutputError: empty answer after removing <think> reasoning") == "empty"
    assert error_kind("ollama HTTP 503: overloaded (after 3 attempts)") == "HTTP 5xx"
    assert error_kind("groq HTTP 429: slow down (after 3 attempts)") == "rate limited (429)"
    assert error_kind("ollama unreachable at http://127.0.0.1:11434/v1: timed out (after 3 attempts)") == "timeout"
    assert error_kind("ollama unreachable at http://127.0.0.1:1/v1: <urlopen error [WinError 10061]>") == "unreachable"
    assert error_kind("x: response is not JSON: '<html>'") == "malformed response"


def test_fault_injection_run_reports_every_failure(tmp_path):
    """A run against deliberately broken mock models: every failure shows up as an error or a sanity flag."""
    write_cases(tmp_path / "eval.jsonl", [
        {"id": f"c{i}", "input": f"What is the office phone number? (ticket {i})", "expected": "555-0100",
         "context": "The office phone number is 555-0100. We open at 9am on weekdays."} for i in range(6)])
    faults = ["extractive", "gibberish", "loop", "leaky", "foreign", "empty", "down", "flaky"]
    cfg = write_config(tmp_path / "evalkit.yaml", {
        "project": "faults", "dataset": "eval.jsonl", "concurrency": 1,
        "targets": [{"name": f, "type": "model", "model": f"mock/{f}"} for f in faults],
        "scorers": ["sanity", "exact_match"],
    })
    run_dir = run(load_config(cfg), progress=lambda *_: None)
    summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
    h = {name: t["health"] for name, t in summary["targets"].items()}
    assert h["extractive"] == {"errors": {}, "flags": {}, "examples": {}, "checked": 6, "flagged": 0}
    for name, flag in [("gibberish", "gibberish"), ("loop", "repetition"), ("leaky", "leaked_tokens"), ("foreign", "wrong_script")]:
        assert h[name]["flags"].get(flag) == 6, (name, h[name])
        assert h[name]["flagged"] == 6
    # sanity is a gate: flagged answers score 0 even when exact_match is right (leaky contains the right number)
    for name in ("gibberish", "loop", "leaky", "foreign"):
        assert summary["targets"][name]["quality"] == 0.0, name
    assert summary["targets"]["extractive"]["quality"] > 0  # clean: passes sanity, sentence fails exact_match
    assert h["empty"]["errors"] == {"empty": 6}
    assert h["down"]["errors"] == {"HTTP 5xx": 6}
    assert summary["targets"]["down"]["quality"] == 0.0
    assert h["flaky"]["errors"] == {"HTTP 5xx": 2} and h["flaky"]["flagged"] == 0  # every 3rd call fails
    html = (run_dir / "report.html").read_text(encoding="utf-8")
    assert "Output health" in html and "repetition ×6" in html and "HTTP 5xx ×6" in html
    # resume retries only the failed responses: flaky's 2 failures succeed on retry, the down model stays down
    run(load_config(cfg), resume=run_dir, progress=lambda *_: None)
    after = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))["targets"]
    assert after["flaky"]["errors"] == 0 and after["down"]["errors"] == 6


def test_sanity_report_only_when_gate_false(tmp_path):
    write_cases(tmp_path / "eval.jsonl", [{"id": "c1", "input": "What is the office phone number?", "expected": "555-0100",
                                          "context": "The office phone number is 555-0100.", "metadata": {"must_contain": ["555-0100"]}}])
    base = {"project": "gate", "dataset": "eval.jsonl", "targets": [{"name": "leaky", "type": "model", "model": "mock/leaky"}]}
    q = {}
    for gate in (True, False):
        cfg = write_config(tmp_path / f"g{gate}.yaml", {**base, "scorers": ["contains", {"name": "sanity", "weight": 0, "gate": gate}]})
        summary = json.loads((run(load_config(cfg), progress=lambda *_: None) / "summary.json").read_text(encoding="utf-8"))
        q[gate] = summary["targets"]["leaky"]["quality"]
        assert summary["targets"]["leaky"]["health"]["flagged"] == 1
    assert q == {True: 0.0, False: 1.0}


# ---- provider retry policy against a local stub server ----

class _Stub(BaseHTTPRequestHandler):
    script: list = []
    hits = 0

    def do_POST(self):  # noqa: N802
        cls = type(self)
        status, body, delay = cls.script[min(cls.hits, len(cls.script) - 1)]
        cls.hits += 1
        self.rfile.read(int(self.headers.get("Content-Length", 0)))
        if delay:
            time.sleep(delay)
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        try:
            self.wfile.write(body.encode())
        except OSError:
            pass  # client already gave up (timeout test)

    def log_message(self, *a):
        pass


OK = json.dumps({"choices": [{"message": {"content": "5 percent"}}], "usage": {"prompt_tokens": 3, "completion_tokens": 2}})


@pytest.fixture
def stub():
    server = ThreadingHTTPServer(("127.0.0.1", 0), _Stub)
    threading.Thread(target=server.serve_forever, daemon=True).start()

    def make(script, **cfg):
        _Stub.script, _Stub.hits = script, 0
        return OpenAICompatProvider("stub", {"base_url": f"http://127.0.0.1:{server.server_port}/v1", "backoff": 0, **cfg}, local=True)

    yield make
    server.shutdown()


def chat(p):
    return p.chat("m", [{"role": "user", "content": "hi"}])


def test_retries_server_errors_then_succeeds(stub):
    p = stub([(500, "boom", 0), (503, "busy", 0), (200, OK, 0)], retries=2)
    assert chat(p).text == "5 percent" and _Stub.hits == 3


def test_gives_up_after_all_attempts(stub):
    p = stub([(500, "boom", 0)], retries=2)
    with pytest.raises(ProviderError, match=r"HTTP 500.*after 3 attempts"):
        chat(p)
    assert _Stub.hits == 3


def test_client_errors_are_not_retried_but_rate_limits_are(stub):
    p = stub([(404, "no such model", 0)], retries=2)
    with pytest.raises(ProviderError, match=r"HTTP 404.*after 1 attempt\)"):
        chat(p)
    assert _Stub.hits == 1
    p = stub([(429, "slow down", 0), (200, OK, 0)], retries=2)
    assert chat(p).text == "5 percent" and _Stub.hits == 2


def test_malformed_and_timeout_responses(stub):
    with pytest.raises(ProviderError, match="not JSON"):
        chat(stub([(200, "<html>proxy error</html>", 0)]))
    with pytest.raises(ProviderError, match="unexpected chat response"):
        chat(stub([(200, json.dumps({"error": "oops"}), 0)]))
    p = stub([(200, OK, 1.5)], retries=1, timeout=0.3)
    with pytest.raises(ProviderError, match=r"timed out.*after 2 attempts") as ei:
        chat(p)
    assert error_kind(str(ei.value)) == "timeout"
