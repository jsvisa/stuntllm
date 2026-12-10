"""The test suite itself may only talk to loopback."""

import socket

import pytest


def test_the_tests_cannot_connect_outside() -> None:
    with pytest.raises(RuntimeError, match="only loopback is allowed"):
        socket.create_connection(("192.0.2.1", 9), timeout=1)


def test_the_tests_cannot_resolve_an_outside_name() -> None:
    with pytest.raises(RuntimeError, match="only loopback is allowed"):
        socket.getaddrinfo("example.com", 443)


def test_loopback_is_allowed() -> None:
    assert socket.getaddrinfo("127.0.0.1", 80)[0][4][0] == "127.0.0.1"
