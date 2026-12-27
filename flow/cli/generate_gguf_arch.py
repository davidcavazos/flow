"""``flow generate-gguf-arch HF_MODEL`` -- derive the GGUF arch rules by instrumenting the
vendored llama.cpp converter on a synthetic, weightless checkpoint.

Phase 0: no compiler yet. The run produces a raw trace (``--trace``); the JSON rule file and the
``--check`` / ``--sweep`` verification land in later phases.
"""

import json
import subprocess
import sys
import tempfile
from pathlib import Path

WORKER = Path(__file__).resolve().parents[2] / "flow" / "ggufgen" / "_worker.py"


def add(sub, name):
    p = sub.add_parser(name, help="derive GGUF arch rules from the converter (phase 0: trace only)")
    p.add_argument("model", help="local directory, HF repo id, or HF URL")
    p.add_argument("output", nargs="?", help="where to write the JSON (not yet implemented)")
    p.add_argument("--arch", help="override the detected GGUF arch string")
    p.add_argument("--outtype", choices=["f32", "f16", "bf16"], default="bf16")
    p.add_argument("--shrink", type=int, default=8, help="width-shrink divisor for the synthetic config")
    p.add_argument("--trace", help="dump the raw trace IR (JSON) for debugging")
    p.add_argument("--collect-errors", action="store_true",
                   help="report every unsupported node, not just the first")
    p.add_argument("--check", action="store_true",
                   help="diff the generated rules against the hand-written models/<arch>.py")
    p.add_argument("--verbose", action="store_true")
    return p


def run(args) -> int:
    if args.output:
        print("error: the compiler is not implemented yet (phase 0); use --trace", file=sys.stderr)
        return 2
    cmd = [sys.executable, str(WORKER), args.model, "--outtype", args.outtype,
           "--shrink", str(args.shrink)]
    if args.arch:
        cmd += ["--arch", args.arch]
    if args.trace:
        cmd += ["--trace", args.trace]
    if args.collect_errors:
        cmd.append("--collect-errors")
    if args.verbose:
        cmd.append("--verbose")
    # the worker runs in its own interpreter: the vendored gguf-py must win over the installed one
    if args.check:
        # the diff imports flow (the hand-written module), so it runs here, not in the worker
        from flow.ggufgen import check
        with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as tmp:
            rules_path = tmp.name
        cmd += ["--rules", rules_path, "--collect-errors"]
        rc = subprocess.run(cmd).returncode
        data = json.loads(Path(rules_path).read_text())
        print(check.format_report(data["arch"], check.diff(data["arch"], data["rules"])))
        return rc
    return subprocess.run(cmd).returncode