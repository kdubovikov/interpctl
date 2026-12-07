"""The lab's refusal exception (re-exported by engine.py; kept here so the forward core can raise it without importing the engine)."""


class LabError(Exception):
    """A clean refusal or a bad argument: the server reports its message to the caller; any other exception is a bug."""
