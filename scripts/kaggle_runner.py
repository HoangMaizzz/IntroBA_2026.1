"""Reusable CLI and Python helper to upload, run, and download artifacts on a Kaggle Jupyter Proxy."""

import argparse
import base64
import json
import os
import sys
import uuid
from pathlib import Path
from typing import Optional
from urllib.parse import urlparse

import requests
import websocket


def load_proxy_url(env_path: Optional[Path] = None) -> str:
    """Load KAGGLE_PROXY_URL from environment or local .env file."""
    url = os.environ.get("KAGGLE_PROXY_URL", "").strip()
    if url:
        return url.rstrip("/")

    candidate = env_path or (Path(__file__).resolve().parents[1] / ".env")
    if candidate.exists():
        for line in candidate.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, val = line.split("=", 1)
            if key.strip() == "KAGGLE_PROXY_URL":
                return val.strip().strip('"').strip("'").rstrip("/")

    raise RuntimeError(
        "KAGGLE_PROXY_URL not found in environment or .env file."
    )


class KaggleRunner:
    """Client for Jupyter Server API + WebSocket kernel execution."""

    def __init__(self, proxy_url: Optional[str] = None) -> None:
        self.base_url = (proxy_url or load_proxy_url()).rstrip("/")
        self.session = requests.Session()
        self.session.headers.update({"Accept": "application/json"})

    def _api(self, path: str) -> str:
        path = path.lstrip("/")
        return f"{self.base_url}/api/{path}"

    def get_or_create_kernel(self, kernel_name: str = "python3") -> str:
        """Return an active kernel ID, creating one if none exists."""
        resp = self.session.get(self._api("kernels"), timeout=20)
        resp.raise_for_status()
        kernels = resp.json()
        for k in kernels:
            if k.get("name") == kernel_name:
                return k["id"]
        if kernels:
            return kernels[0]["id"]

        created = self.session.post(
            self._api("kernels"),
            json={"name": kernel_name},
            timeout=20,
        )
        created.raise_for_status()
        return created.json()["id"]

    def ensure_remote_dir(self, remote_dir: str) -> None:
        """Create directory hierarchy relative to /kaggle/working via Contents API."""
        clean = remote_dir.strip("/")
        if not clean:
            return
        parts = clean.split("/")
        current = ""
        for part in parts:
            current = f"{current}/{part}" if current else part
            check = self.session.get(
                self._api(f"contents/{current}"),
                params={"content": 0},
                timeout=20,
            )
            if check.status_code == 200:
                continue
            put_resp = self.session.put(
                self._api(f"contents/{current}"),
                json={"type": "directory"},
                timeout=20,
            )
            if put_resp.status_code not in (200, 201):
                put_resp.raise_for_status()

    def upload(self, local_path: str, remote_path: str) -> None:
        """Upload a local file to /kaggle/working/<remote_path>."""
        lp = Path(local_path)
        if not lp.is_file():
            raise FileNotFoundError(f"Local file not found: {local_path}")

        remote_clean = remote_path.strip("/")
        if "/" in remote_clean:
            self.ensure_remote_dir(remote_clean.rsplit("/", 1)[0])

        raw_bytes = lp.read_bytes()
        try:
            text_content = raw_bytes.decode("utf-8")
            payload = {
                "type": "file",
                "format": "text",
                "content": text_content,
            }
        except UnicodeDecodeError:
            payload = {
                "type": "file",
                "format": "base64",
                "content": base64.b64encode(raw_bytes).decode("ascii"),
            }

        resp = self.session.put(
            self._api(f"contents/{remote_clean}"),
            json=payload,
            timeout=60,
        )
        resp.raise_for_status()
        print(f"[upload] {local_path} -> /kaggle/working/{remote_clean}")

    def download(self, remote_path: str, local_path: str) -> None:
        """Download /kaggle/working/<remote_path> to a local file."""
        remote_clean = remote_path.strip("/")
        if remote_clean.endswith(".ipynb"):
            params = {"content": 1}
        else:
            params = {"content": 1, "type": "file", "format": "base64"}

        resp = self.session.get(
            self._api(f"contents/{remote_clean}"),
            params=params,
            timeout=120,
        )
        resp.raise_for_status()
        data = resp.json()
        fmt = data.get("format")
        content = data.get("content")
        lp = Path(local_path)
        lp.parent.mkdir(parents=True, exist_ok=True)

        if fmt == "base64":
            lp.write_bytes(base64.b64decode(content))
        elif fmt == "text":
            lp.write_text(content, encoding="utf-8")
        elif fmt == "json":
            lp.write_text(json.dumps(content, indent=2), encoding="utf-8")
        else:
            raise ValueError(f"Unsupported Jupyter contents format '{fmt}' for {remote_path}")

        print(f"[download] /kaggle/working/{remote_clean} -> {local_path} ({lp.stat().st_size} bytes)")

    def run_code(self, code: str, timeout: int = 1800) -> str:
        """Execute Python code on the Kaggle kernel via WebSocket and stream stdout/stderr."""
        kernel_id = self.get_or_create_kernel()
        parsed = urlparse(self.base_url)
        ws_scheme = "wss" if parsed.scheme == "https" else "ws"
        ws_url = f"{ws_scheme}://{parsed.netloc}{parsed.path}/api/kernels/{kernel_id}/channels"

        ws = websocket.create_connection(ws_url, timeout=timeout)
        msg_id = str(uuid.uuid4())
        session_id = str(uuid.uuid4())
        request_msg = {
            "header": {
                "msg_id": msg_id,
                "username": "runner",
                "session": session_id,
                "msg_type": "execute_request",
                "version": "5.3",
            },
            "parent_header": {},
            "metadata": {},
            "content": {
                "code": code,
                "silent": False,
                "store_history": False,
                "user_expressions": {},
                "allow_stdin": False,
            },
        }

        outputs = []
        had_error = False
        try:
            ws.send(json.dumps(request_msg))
            while True:
                raw = ws.recv()
                msg = json.loads(raw)
                if msg.get("parent_header", {}).get("msg_id") != msg_id:
                    continue
                mtype = msg.get("msg_type")
                content = msg.get("content", {})
                if mtype == "stream":
                    text = content.get("text", "")
                    outputs.append(text)
                    print(text, end="", flush=True)
                elif mtype == "execute_result":
                    text = content.get("data", {}).get("text/plain", "")
                    if text:
                        outputs.append(text + "\n")
                        print(text, flush=True)
                elif mtype == "error":
                    had_error = True
                    tb = "\n".join(content.get("traceback", []))
                    err_line = f"{content.get('ename')}: {content.get('evalue')}\n{tb}"
                    outputs.append(err_line)
                    print(err_line, file=sys.stderr, flush=True)
                elif mtype == "status" and content.get("execution_state") == "idle":
                    break
        finally:
            ws.close()

        if had_error:
            raise RuntimeError("Remote Kaggle kernel execution raised an error.")
        return "".join(outputs)

    def run_file(self, remote_script_path: str, timeout: int = 1800) -> str:
        """Execute a Python script inside /kaggle/working with PYTHONPATH=/kaggle/working."""
        clean = remote_script_path.strip("/")
        code = (
            "import os, subprocess, sys\n"
            "os.chdir('/kaggle/working')\n"
            "env = os.environ.copy()\n"
            "env['PYTHONPATH'] = '/kaggle/working:' + env.get('PYTHONPATH', '')\n"
            f"proc = subprocess.Popen([sys.executable, '-u', '/kaggle/working/{clean}'], "
            "stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=env)\n"
            "for line in proc.stdout:\n"
            "    print(line, end='', flush=True)\n"
            "rc = proc.wait()\n"
            "if rc != 0:\n"
            "    raise RuntimeError(f'Remote script failed with exit code {rc}')\n"
        )
        return self.run_code(code, timeout=timeout)


def main() -> None:
    parser = argparse.ArgumentParser(description="Kaggle Jupyter Proxy Runner")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_up = sub.add_parser("upload", help="Upload local file to /kaggle/working")
    p_up.add_argument("local_path")
    p_up.add_argument("remote_path")

    p_dl = sub.add_parser("download", help="Download file from /kaggle/working")
    p_dl.add_argument("remote_path")
    p_dl.add_argument("local_path")

    p_run = sub.add_parser("run", help="Run inline Python code")
    p_run.add_argument("code")
    p_run.add_argument("--timeout", type=int, default=1800)

    p_rf = sub.add_parser("run-file", help="Run remote script path inside /kaggle/working")
    p_rf.add_argument("remote_path")
    p_rf.add_argument("--timeout", type=int, default=1800)

    args = parser.parse_args()
    runner = KaggleRunner()

    if args.cmd == "upload":
        runner.upload(args.local_path, args.remote_path)
    elif args.cmd == "download":
        runner.download(args.remote_path, args.local_path)
    elif args.cmd == "run":
        runner.run_code(args.code, timeout=args.timeout)
    elif args.cmd == "run-file":
        runner.run_file(args.remote_path, timeout=args.timeout)


if __name__ == "__main__":
    main()
