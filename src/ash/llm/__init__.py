"""LLM subpackage: adapters for LLM-backed behavior."""

import logging

# the openai SDK logs every HTTP request at INFO; we only care about failures.
# Belt and braces: silence the SDK transport ("httpx2" is the vendored-fork name)
# plus a root filter for any record carrying its per-request line.
logging.getLogger("httpx").setLevel(logging.WARNING)
logging.getLogger("httpx2").setLevel(logging.WARNING)
logging.getLogger("openai").setLevel(logging.WARNING)


class _NoRequestLogs(logging.Filter):
    def filter(self, record):
        return "HTTP Request" not in record.getMessage()


logging.getLogger().addFilter(_NoRequestLogs())
