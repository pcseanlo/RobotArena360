"""Readiness probe for an externally started policy server.

The runner never launches policy servers (each policy lives in its own repository with
its own environment; see ``docs/POLICY_SERVERS.md``). It only checks that something is
listening before it builds the first scene, so a missing server fails in seconds rather
than after the simulator has spent minutes loading a splat.
"""

from __future__ import annotations

import socket
import time


def tcp_open(host: str, port: int, timeout_s: float = 2.0) -> bool:
    try:
        with socket.create_connection((host, int(port)), timeout=timeout_s):
            return True
    except OSError:
        return False


def rldx_ping(host: str, port: int, timeout_ms: int = 3000) -> bool:
    """RLDX servers speak msgpack over ZeroMQ REQ/REP; a bare TCP connect is not enough."""
    try:
        import msgpack
        import zmq
    except ImportError:
        return tcp_open(host, port)
    context = zmq.Context.instance()
    client = context.socket(zmq.REQ)
    try:
        client.setsockopt(zmq.RCVTIMEO, timeout_ms)
        client.setsockopt(zmq.SNDTIMEO, timeout_ms)
        client.setsockopt(zmq.LINGER, 0)
        client.connect(f"tcp://{host}:{int(port)}")
        client.send(msgpack.packb({"endpoint": "ping"}))
        response = msgpack.unpackb(client.recv(), raw=False)
        return bool(isinstance(response, dict) and response.get("status") == "ok")
    except Exception:
        return False
    finally:
        client.close()


def is_ready(policy: str, host: str, port: int) -> bool:
    if policy == "rldx":
        return rldx_ping(host, port)
    return tcp_open(host, port)


def wait_until_ready(policy: str, host: str, port: int, timeout_s: float, poll_s: float = 5.0) -> bool:
    """Poll until the server answers or ``timeout_s`` elapses. ``timeout_s <= 0`` probes once."""
    deadline = time.monotonic() + max(0.0, float(timeout_s))
    while True:
        if is_ready(policy, host, port):
            return True
        if time.monotonic() >= deadline:
            return False
        time.sleep(poll_s)
