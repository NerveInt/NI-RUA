"""Backend-neutral JSONL subprocess and Unix-socket pool transport for simulator and hardware workers."""
from .process import WorkerProcess
from .protocol import WIRE_PREFIX, serve_worker
from .socket_pool_server import SocketWorkerClient, serve_socket_pool

__all__ = [
    "SocketWorkerClient",
    "WIRE_PREFIX",
    "WorkerProcess",
    "serve_socket_pool",
    "serve_worker",
]
