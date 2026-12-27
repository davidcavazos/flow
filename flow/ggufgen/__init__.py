"""Deriving flow's GGUF arch rules from the vendored llama.cpp converter.

Phase 0: the harness only -- resolve, synthetic checkpoint, instrumented run, raw trace. The
compiler (trace -> JSON rules) lands in later phases. The modules here never import flow: the
converter run needs the vendored gguf-py to win over the installed one, which only holds if the
flow package is not imported first. ``_worker.py`` runs as a script for that reason.
"""