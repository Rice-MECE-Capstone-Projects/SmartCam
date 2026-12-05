"""Compare the same device and loopback operations in a shell and in Codex."""
import argparse
import errno
import getpass
import json
import os
from pathlib import Path
import shutil
import socket
import stat
import subprocess
import sys
import traceback

from common import atomic_json


def failure(call, exc):
    number = getattr(exc, "errno", None)
    return dict(ok=False, failed_call=call, type=type(exc).__name__, errno=number,
                errno_name=errno.errorcode.get(number), error=str(exc), traceback=traceback.format_exc())


def loopback(kind):
    payload = b"smartcam-door-nav-probe"
    completed = []
    port = None

    def run(label, method, *args):
        nonlocal call
        call = label
        result = method(*args)
        completed.append(label)
        return result

    call = None
    try:
        with run("socket(AF_INET, " + kind.name + ") [receiver]", socket.socket, socket.AF_INET, kind) as server:
            server.settimeout(2)
            run("receiver.bind(('127.0.0.1', 0))", server.bind, ("127.0.0.1", 0))
            address = server.getsockname()
            port = address[1]
            if kind == socket.SOCK_STREAM:
                run("receiver.listen(1)", server.listen, 1)
            with run("socket(AF_INET, " + kind.name + ") [sender]", socket.socket, socket.AF_INET, kind) as client:
                client.settimeout(2)
                if kind == socket.SOCK_STREAM:
                    run("sender.connect(receiver)", client.connect, address)
                    peer, _ = run("receiver.accept()", server.accept)
                    with peer:
                        peer.settimeout(2)
                        for origin, target, direction in [(client, peer, "sender_to_receiver"), (peer, client, "receiver_to_sender")]:
                            run(f"{direction}.sendall()", origin.sendall, payload)
                            data = b""
                            while len(data) < len(payload):
                                chunk = run(f"{direction}.recv()", target.recv, len(payload) - len(data))
                                if not chunk:
                                    break
                                data += chunk
                            if data != payload:
                                raise RuntimeError("TCP payload mismatch")
                else:
                    run("sender.sendto(receiver)", client.sendto, payload, address)
                    data, sender = run("receiver.recvfrom()", server.recvfrom, 128)
                    if data != payload or sender[0] != "127.0.0.1":
                        raise RuntimeError("UDP request mismatch")
                    run("receiver.sendto(sender)", server.sendto, data, sender)
                    echoed, peer = run("sender.recvfrom()", client.recvfrom, 128)
                    if echoed != payload or peer != address:
                        raise RuntimeError("UDP echo mismatch")
    except (OSError, RuntimeError) as exc:
        return dict(failure(call, exc), port=port, completed_calls=completed)
    return dict(ok=True, port=port, completed_calls=completed)


def gpu():
    call = "import torch"
    details = {}
    try:
        import torch
        call = "torch.cuda.is_available()"
        details.update(torch=str(torch.__version__), compiled_cuda=torch.version.cuda,
                       visible=torch.cuda.is_available())
        call = "torch.cuda.init()"
        torch.cuda.init()
        call = "torch.tensor([2., 3.], device='cuda')"
        values = torch.tensor([2., 3.], device="cuda")
        call = "values.square() [CUDA]"
        squares = values.square()
        call = "torch.cuda.synchronize()"
        torch.cuda.synchronize()
        call = "squares.cpu().tolist()"
        result = squares.cpu().tolist()
        if result != [4., 9.]:
            raise RuntimeError(f"unexpected CUDA result {result}")
        details.update(ok=True, squares=result, device=torch.cuda.get_device_name(0))
    except Exception as exc:
        details.update(failure(call, exc))
    return details


def smi():
    args = ["nvidia-smi"]
    try:
        result = subprocess.run(args, capture_output=True, text=True, timeout=15)
    except (OSError, subprocess.TimeoutExpired) as exc:
        return dict(failure("subprocess.run(['nvidia-smi'])", exc), returncode=None)
    return dict(ok=result.returncode == 0, returncode=result.returncode,
                stdout=result.stdout, stderr=result.stderr)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error(f"output already exists: {args.output}")
    fields = ("CapEff:", "CapBnd:", "NoNewPrivs:", "Seccomp:", "Seccomp_filters:", "NSpid:")
    settings = [line for line in Path("/proc/self/status").read_text().splitlines() if line.startswith(fields)]
    devices = {str(path): ("character_device" if stat.S_ISCHR(path.stat().st_mode) else "directory_or_other")
               for path in sorted(Path("/dev").glob("nvidia*"))}
    identity = dict(hostname=socket.gethostname(), user=getpass.getuser(), uid=os.getuid(), euid=os.geteuid(),
                    cwd=os.getcwd(), executable=sys.executable, executable_resolved=str(Path(sys.executable).resolve()),
                    python_on_path=shutil.which("python"), python3_on_path=shutil.which("python3"),
                    version=sys.version.split()[0], process_settings=settings)
    report = dict(identity=identity, nvidia_devices=devices, nvidia_smi=smi(), gpu=gpu(),
                  tcp=loopback(socket.SOCK_STREAM), udp=loopback(socket.SOCK_DGRAM))
    atomic_json(args.output, report)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return int(not all(report[name]["ok"] for name in ("nvidia_smi", "gpu", "tcp", "udp")))


if __name__ == "__main__":
    sys.exit(main())
