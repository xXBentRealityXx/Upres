"""Runs behind the Windows program. Upres.exe owns the window and talks to this over standard input and output.

Lines sent to Upres.exe: "page <json>" updates the starting page, "url <address>" opens the app,
"play <file>" and "show <file>" hand a file to Windows, and "install <file>" starts an update and closes Upres. The only line it sends is "retry". When it
closes the input, the program is quitting.
"""

from __future__ import annotations

import json
import os
import sys
import threading
import time
import traceback
from typing import TextIO

from . import components, updates




def _start(send):
    """Set up what is missing, then start the server."""
    last = 0.0

    def progress(action: str, done: int, total: int):
        nonlocal last
        if time.monotonic() - last > 0.2 or done == total:
            last = time.monotonic()
            send("page", json.dumps({"action": action, "done": done, "total": total}))

    updates.clean()
    components.install(progress)
    send("page", json.dumps({"action": "Starting"}))
    from .server import make_server  # needs the components

    return make_server(7860)


def main(source: TextIO | None = None, target: TextIO | None = None) -> None:
    source, target = source or sys.stdin, target or sys.stdout
    if target is sys.stdout:
        sys.stdout = sys.stderr  # Upres.exe points this at the log, and stray prints must not reach the window
    lock = threading.Lock()

    def send(kind: str, value: object):
        with lock:
            target.write(f"{kind} {value}\n")
            target.flush()

    try:
        import certifi
        os.environ.setdefault("SSL_CERT_FILE", certifi.where())  # used in addition to Windows' own certificates
    except ImportError:
        pass
    while True:
        try:
            server = _start(send)
            break
        except Exception as e:
            traceback.print_exc()
            send("page", json.dumps({"error": str(e) or type(e).__name__}))
            if not source.readline():
                return
    app = server.RequestHandlerClass.app
    app.play = lambda path: send("play", path)
    app.show = lambda path: send("show", path)
    app.updater.install = lambda path: send("install", path)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    send("url", f"http://127.0.0.1:{server.server_address[1]}/")
    while source.readline():
        pass
    app.close(wait=9)
    server.server_close()


if __name__ == "__main__":
    main()
