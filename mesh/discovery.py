"""
mDNS auto-discovery for the LFM2.5 inference mesh.

Uses zeroconf (Bonjour) to advertise and discover LFM2.5 nodes
on the local network without any manual configuration.

Service type: _lfm25._tcp.local.
"""

from __future__ import annotations

import asyncio
import json
import logging
import socket

from zeroconf import IPVersion, ServiceStateChange
from zeroconf.asyncio import (
    AsyncServiceBrowser,
    AsyncServiceInfo,
    AsyncZeroconf,
)

from .config import SERVICE_TYPE, SERVICE_NAME_PREFIX, MESH_PORT
from .models import NodeInfo

log = logging.getLogger("mesh.discovery")


class MeshDiscovery:
    """Advertise this node and discover peers via mDNS/Bonjour."""

    def __init__(
        self,
        node_id: str,
        node_name: str,
        mesh_port: int = MESH_PORT,
        mlx_port: int = 8080,
        on_node_added: callable | None = None,
        on_node_removed: callable | None = None,
    ):
        self.node_id = node_id
        self.node_name = node_name
        self.mesh_port = mesh_port
        self.mlx_port = mlx_port
        self.on_node_added = on_node_added
        self.on_node_removed = on_node_removed

        self._zc: AsyncZeroconf | None = None
        self._browser: AsyncServiceBrowser | None = None
        self._service_info: AsyncServiceInfo | None = None
        self._discovered: dict[str, NodeInfo] = {}

    @property
    def discovered_nodes(self) -> dict[str, NodeInfo]:
        return dict(self._discovered)

    async def start(self):
        """Start advertising this node and browsing for peers."""
        self._zc = AsyncZeroconf(ip_version=IPVersion.V4Only)

        # Register this node
        hostname = socket.gethostname()
        local_ip = self._get_local_ip()

        service_name = f"{SERVICE_NAME_PREFIX}-{self.node_name}.{SERVICE_TYPE}"
        self._service_info = AsyncServiceInfo(
            SERVICE_TYPE,
            service_name,
            addresses=[socket.inet_aton(local_ip)],
            port=self.mesh_port,
            properties={
                b"node_id": self.node_id.encode(),
                b"node_name": self.node_name.encode(),
                b"mlx_port": str(self.mlx_port).encode(),
                b"mesh_port": str(self.mesh_port).encode(),
            },
            server=f"{hostname}.local.",
        )

        await self._zc.async_register_service(self._service_info)
        log.info(
            f"📡 Advertising {self.node_name} at {local_ip}:{self.mesh_port} "
            f"(MLX:{self.mlx_port})"
        )

        # Browse for peers
        self._browser = AsyncServiceBrowser(
            self._zc.zeroconf,
            SERVICE_TYPE,
            handlers=[self._on_service_state_change],
        )
        log.info(f"🔍 Browsing for peers on {SERVICE_TYPE}")

    async def stop(self):
        """Stop advertising and browsing."""
        if self._browser:
            self._browser.cancel()
        if self._service_info and self._zc:
            await self._zc.async_unregister_service(self._service_info)
        if self._zc:
            await self._zc.async_close()
        log.info("📡 Discovery stopped")

    def _on_service_state_change(
        self,
        zeroconf,
        service_type: str,
        name: str,
        state_change: ServiceStateChange,
    ):
        """Callback when a service is added, removed, or updated."""
        asyncio.ensure_future(
            self._handle_state_change(zeroconf, service_type, name, state_change)
        )

    async def _handle_state_change(
        self, zeroconf, service_type, name, state_change
    ):
        if state_change in (ServiceStateChange.Added, ServiceStateChange.Updated):
            info = AsyncServiceInfo(service_type, name)
            await info.async_request(zeroconf, 3000)

            if not info.addresses:
                return

            props = {
                k.decode(): v.decode() if isinstance(v, bytes) else v
                for k, v in (info.properties or {}).items()
            }

            peer_id = props.get("node_id", "")
            if peer_id == self.node_id:
                return  # Skip self

            peer_name = props.get("node_name", name)
            peer_host = socket.inet_ntoa(info.addresses[0])
            peer_mlx_port = int(props.get("mlx_port", 8080))

            node = NodeInfo(
                node_id=peer_id,
                name=peer_name,
                host=peer_host,
                port=peer_mlx_port,
            )

            is_new = peer_id not in self._discovered
            self._discovered[peer_id] = node

            if is_new:
                log.info(f"🟢 Discovered peer: {peer_name} at {peer_host}:{peer_mlx_port}")
                if self.on_node_added:
                    await self._maybe_await(self.on_node_added, node)

        elif state_change == ServiceStateChange.Removed:
            # Find and remove by service name
            to_remove = None
            for nid, node in self._discovered.items():
                if node.name in name:
                    to_remove = nid
                    break

            if to_remove:
                removed = self._discovered.pop(to_remove)
                log.info(f"🔴 Peer left: {removed.name} ({removed.host})")
                if self.on_node_removed:
                    await self._maybe_await(self.on_node_removed, removed)

    @staticmethod
    async def _maybe_await(fn, *args):
        result = fn(*args)
        if asyncio.iscoroutine(result):
            await result

    @staticmethod
    def _get_local_ip() -> str:
        """Get this machine's LAN IP address."""
        try:
            s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            s.connect(("8.8.8.8", 80))
            ip = s.getsockname()[0]
            s.close()
            return ip
        except Exception:
            return "127.0.0.1"
