"""Engine events: the way layers below the CLI speak to the CLI.

Every layer below ``flow.cli`` emits data through :func:`emit`; the CLI registers one handler
(:func:`on`) that renders it. With no handler registered, nothing prints -- importing flow and
running a generation never touch the terminal on their own.
"""

_handler = None


def on(handler) -> None:
    """The CLI's renderer. ``None`` (the default) silences every event."""
    global _handler
    _handler = handler


def emit(kind: str, **data) -> None:
    """One event, as data. Kinds and fields are documented in :mod:`flow.cli.render`."""
    if _handler is not None:
        _handler(kind, **data)