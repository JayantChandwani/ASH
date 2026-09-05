"""In-process simulation implementations of the ASH federated interfaces.

Concrete clients/servers that run against HeMAC + the Ollama LLM adapter in a
single Python process. Swapping in a distributed testbed later means
reimplementing the ABCs in :mod:`ash.fl` — these are disposable.
"""
