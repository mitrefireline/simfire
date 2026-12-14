"""Keep the default suite offline: a test that isn't marked ``network`` can't open a
connection to another host (loopback and Unix sockets still work). Proxy variables are
cleared too: a proxy on loopback would otherwise carry a request out of the machine."""

import os
import socket
import urllib.request

import pytest

_LOCAL = {"localhost", "127.0.0.1", "::1", "0.0.0.0", ""}
#: Environment variables HTTP clients (httpx, urllib, requests) read a proxy from.
PROXY_VARIABLES = tuple(
    v
    for name in ("http_proxy", "https_proxy", "all_proxy", "no_proxy")
    for v in (name, name.upper())
)
_real_connect = socket.socket.connect
_real_getaddrinfo = socket.getaddrinfo


class NetworkBlocked(RuntimeError):
    pass


def _guarded_connect(self, address):
    if self.family in (socket.AF_INET, socket.AF_INET6) and address[0] not in _LOCAL:
        raise NetworkBlocked(f"test opened a connection to {address!r}; mark it network")
    return _real_connect(self, address)


def _guarded_getaddrinfo(host, *args, **kwargs):
    if host not in _LOCAL and host is not None:
        raise NetworkBlocked(f"test looked up {host!r}; mark it network")
    return _real_getaddrinfo(host, *args, **kwargs)


@pytest.fixture(autouse=True)
def _no_network(request, monkeypatch):
    if request.node.get_closest_marker("network"):
        yield
        return
    for var in list(os.environ):
        if var.lower().endswith("_proxy"):
            monkeypatch.delenv(var, raising=False)
    monkeypatch.setattr(urllib.request, "getproxies", lambda: {})
    monkeypatch.setattr(socket.socket, "connect", _guarded_connect)
    monkeypatch.setattr(socket, "getaddrinfo", _guarded_getaddrinfo)
    yield
