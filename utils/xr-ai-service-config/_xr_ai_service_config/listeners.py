# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Bind the configured HTTP addresses before a service loads its model."""

import errno
import socket
from collections.abc import Iterator
from contextlib import ExitStack, contextmanager


@contextmanager
def bind_listeners(host: str, port: int) -> Iterator[list[socket.socket]]:
    """Reserve every available address, rolling back the set on a conflict."""
    addresses = socket.getaddrinfo(host, port, type=socket.SOCK_STREAM, flags=socket.AI_PASSIVE)
    listeners = []
    with ExitStack() as stack:
        for family, _, _, _, address in dict.fromkeys(addresses):
            try:
                listener = socket.create_server(address, family=family)
            except OSError as exc:
                # A hostname may include ::1 on a host with IPv6 disabled.
                if exc.errno in (errno.EAFNOSUPPORT, errno.EADDRNOTAVAIL, errno.EPROTONOSUPPORT):
                    continue
                raise OSError(f"Cannot listen on {host}:{port}: {exc}") from exc
            stack.enter_context(listener)
            listener.setblocking(False)
            listeners.append(listener)
        if not listeners:
            raise OSError(f"Cannot listen on {host}:{port}: no usable local address")
        yield listeners
