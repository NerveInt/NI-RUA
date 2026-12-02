"""Backend-neutral JSONL subprocess and Unix-socket pool transport for simulator and hardware workers."""
from .process import WorkerProcess
from .protocol import WIRE_PREFIX, serve_worker
from .socket_pool_server import SocketWorkerClient, serve_socket_pool
from .unified_worker import UnifiedSimAdapter, register_driver, registered_drivers

__all__ = [
    "SocketWorkerClient",
    "UnifiedSimAdapter",
    "WIRE_PREFIX",
    "WorkerProcess",
    "register_driver",
    "registered_drivers",
    "serve_socket_pool",
    "serve_worker",
]
