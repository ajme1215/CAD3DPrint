"""User-facing modeling errors (Phase 3B)."""

from __future__ import annotations


class FeatureError(ValueError):
    """A feature cannot be built, with a message meant for the user (shown in the tree / status bar as is).

    Raise it with plain words and no OpenCascade jargon, e.g. "the profile crosses the revolve axis" or
    "Through All needs an existing body to cut". Raw kernel exceptions are caught by the rebuild, logged and
    replaced by a generic "OpenCascade could not build ..." message.
    """
