import errno
import socket
from urllib.request import urlopen

import pytest

from evalscope import launch


def test_listener_retry_and_explicit_port_contract() -> None:
    with socket.socket() as occupied:
        try:
            occupied.bind(("127.0.0.1", 8421))
            occupied.listen()
        except OSError as exc:
            if exc.errno != errno.EADDRINUSE:
                raise
        with pytest.raises(OSError):
            launch(port=8421, no_open=True)
        with launch(no_open=True) as first, launch(port=0, no_open=True) as second:
            assert int(first.url.rsplit(":", 1)[1]) > 8421
            pages = []
            for studio in (first, second):
                with urlopen(studio.url + "/index.html", timeout=5) as res:
                    assert res.headers["Cache-Control"] == "no-store"
                    page = res.read()
                    assert b'name="evalscope-token"' in page
                    pages.append(page)
            assert pages[0] != pages[1]
