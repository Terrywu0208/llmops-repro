#!/usr/bin/env python3
"""Standalone Ray head node for this sandbox.

Why not `ray start --head`? In this sandbox, gRPC over IPv4 never
completes a handshake (streams are corrupted by the overlay/NAT64
layer; the same class of issue that forced Kafka onto [::1]), while
gRPC over native IPv6 loopback works — but Ray's C++ binaries bind
"::1" as the IPv4-mapped [::ffff:127.0.0.1], and `ray start`'s own
client verification dials the perspective IPv4 address and hangs
before it ever launches the raylet.

So this script starts the head node's processes (GCS + raylet)
directly through Ray's own Node API, and the whole process tree is
run under infra/ipv6_shim.so (LD_PRELOAD), which translates
bind()/connect() on 127.0.0.1 / the host overlay IPv4 /
[::ffff:127.0.0.1] to native [::1] at the libc boundary. Ray itself
is completely unmodified; it just ends up speaking IPv6 loopback.
Drivers (app/consumer.py) run under the same shim and connect to
127.0.0.1:26379 as usual.
"""
import os
import time

os.environ.setdefault("RAY_AUTH_MODE", "disabled")
# Disable Ray's memory monitor: in this sandbox psutil reports HOST
# memory (8.3GB total, other tenants included), not the ~6.4GB cgroup
# budget, so the monitor kills healthy workers whenever the host
# spikes. Found the hard way on 2026-11-10: raylet logged "Node memory
# usage above threshold, used: 7906594816" while this cell's total RSS
# was 2.1GB, and engine-actor builds died / vLLM refused to build.
os.environ.setdefault("RAY_memory_monitor_refresh_ms", "0")

from ray._private.node import Node
from ray._private.parameter import RayParams

params = RayParams(
    node_ip_address="127.0.0.1",
    gcs_server_port=26379,
    dashboard_host="127.0.0.1",
    dashboard_port=8265,
    num_cpus=4,
    include_dashboard=False,  # dashboard extras not installed; not needed
    object_store_memory=(int(os.environ["LLMOPS_RAY_OBJECT_STORE_MB"]) * 1024 * 1024
                         if os.environ.get("LLMOPS_RAY_OBJECT_STORE_MB") else None),
)
# In Ray 2.60, Node.__init__ starts all node processes itself.
node = Node(params, head=True, shutdown_at_exit=False, spawn_reaper=True)
print(f"[ray-head] started gcs={node.gcs_address} (via ipv6_shim -> [::1])",
      flush=True)
try:
    while True:
        time.sleep(3600)
except KeyboardInterrupt:
    pass
