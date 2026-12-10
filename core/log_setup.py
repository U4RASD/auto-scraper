"""Root logging configuration for the AutoScraper CLI.

Logs always go to stderr so stdout remains reserved for structured JSON output.
"""

import logging
import sys


def configure_logging(verbose: bool = False, silent: bool = False) -> None:
    """Configure root stderr logging based on ``--verbose`` and ``--silent``."""
    level = (
        logging.WARNING if silent
        else logging.DEBUG if verbose
        else logging.INFO
    )
    handler = logging.StreamHandler(sys.stderr)
    handler.setFormatter(logging.Formatter("%(message)s"))
    root = logging.getLogger()
    root.handlers.clear()
    root.addHandler(handler)
    root.setLevel(level)

    # These libraries share the root logger; silence their DEBUG chatter under --verbose.
    for noisy in ("httpx", "httpcore", "openai", "urllib3"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
