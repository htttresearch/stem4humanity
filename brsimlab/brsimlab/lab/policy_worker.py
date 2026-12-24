"""Restricted Linux runner for a frozen, observation-only policy package."""

import ctypes as C
import errno
import importlib
import json
import os
import platform
import resource
import sys
import sysconfig
from pathlib import Path


class _Ruleset(C.Structure):
    _fields_ = [("fs", C.c_uint64), ("net", C.c_uint64)]


class _PathRule(C.Structure):
    _pack_ = 1
    _fields_ = [("access", C.c_uint64), ("parent_fd", C.c_int32)]


def restrict(package, runtime):
    if sys.platform != "linux" or platform.machine() not in {"x86_64", "aarch64"}:
        raise RuntimeError("The isolated policy runner requires Linux x86-64 or AArch64")
    libc = C.CDLL(None, use_errno=True)
    libc.syscall.restype = C.c_long
    seccomp = C.CDLL("libseccomp.so.2", use_errno=True)
    seccomp.seccomp_init.argtypes = [C.c_uint32]
    seccomp.seccomp_init.restype = C.c_void_p
    seccomp.seccomp_syscall_resolve_name.argtypes = [C.c_char_p]
    seccomp.seccomp_rule_add.argtypes = [C.c_void_p, C.c_uint32, C.c_int, C.c_uint]
    seccomp.seccomp_load.argtypes = [C.c_void_p]
    seccomp.seccomp_release.argtypes = [C.c_void_p]
    abi = libc.syscall(444, 0, 0, 1)
    if abi < 4:
        raise RuntimeError("Landlock ABI 4 or newer is required")

    read_file, read_tree = 1 << 2, (1 << 2) | (1 << 3)
    fs = (1 << (16 if abi >= 5 else 15)) - 1
    rules = _Ruleset(fs, 3)
    fd = libc.syscall(444, C.byref(rules), C.sizeof(rules), 0)
    if fd < 0:
        raise OSError(C.get_errno(), "Landlock ruleset")
    try:
        stdlib = Path(sysconfig.get_path("stdlib"))
        library = Path(sys.base_prefix) / "lib"
        paths = {path: read_tree for path in (package, Path("/usr/lib"), Path("/lib"), Path("/lib64"))
                 if path.is_dir()}
        # Keep the standard library available without implicitly opening site-packages.
        paths[stdlib] = 1 << 3
        for path in stdlib.iterdir():
            if path.name in {"site-packages", "dist-packages"} or not path.exists():
                continue
            if path.resolve().is_relative_to(stdlib.resolve()):
                paths[path] = read_tree if path.is_dir() else read_file
        for raw in runtime["site_roots"]:
            paths[Path(raw)] = 1 << 3
        for raw in runtime["read_paths"]:
            path = Path(raw)
            paths[path] = read_tree if path.is_dir() else read_file
        paths.update({path: read_file for path in library.glob("*.so*") if path.is_file()})
        paths.update({path: read_file for path in (Path("/dev/urandom"), Path("/etc/ld.so.cache")) if path.is_file()})
        for path, access in paths.items():
            parent = os.open(path, os.O_PATH | os.O_CLOEXEC)
            try:
                rule = _PathRule(access, parent)
                if libc.syscall(445, fd, 1, C.byref(rule), 0) != 0:
                    raise OSError(C.get_errno(), "Landlock path rule")
            finally:
                os.close(parent)
        if libc.prctl(38, 1, 0, 0, 0) or libc.syscall(446, fd, 0):
            raise OSError(C.get_errno(), "Landlock restriction")
    finally:
        os.close(fd)

    deny = 0x00050000 | errno.EPERM
    ctx = seccomp.seccomp_init(0x7FFF0000)
    if not ctx:
        raise RuntimeError("Cannot initialize seccomp")
    try:
        for name in (
            "socket", "socketpair", "clone", "clone3", "fork", "vfork", "execve", "execveat",
            "ptrace", "process_vm_readv", "process_vm_writev", "pidfd_open", "pidfd_getfd",
            "kill", "tkill", "tgkill", "pidfd_send_signal", "io_uring_setup", "io_uring_enter",
            "io_uring_register", "bpf", "perf_event_open", "userfaultfd", "keyctl",
        ):
            number = seccomp.seccomp_syscall_resolve_name(name.encode())
            if number >= 0 and seccomp.seccomp_rule_add(ctx, deny, number, 0) != 0:
                raise RuntimeError(f"Cannot deny {name}")
        if seccomp.seccomp_load(ctx):
            raise RuntimeError("Cannot activate seccomp")
    finally:
        seccomp.seccomp_release(ctx)
    resource.setrlimit(resource.RLIMIT_AS, (2 << 30, 2 << 30))
    resource.setrlimit(resource.RLIMIT_CPU, (30, 30))
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    resource.setrlimit(resource.RLIMIT_FSIZE, (0, 0))


def main():
    package, entry, variant, runtime_path = sys.argv[1:]
    package = Path(package).resolve()
    wire = sys.stdout
    sys.stdout = sys.stderr

    def send(value):
        print(json.dumps(value, allow_nan=False), file=wire, flush=True)

    try:
        runtime = json.loads(Path(runtime_path).read_text())
        restrict(package, runtime)
        sys.path.extend(runtime["site_roots"])
        sys.path.insert(0, str(package))
        module, function = entry.split(":")
        factory = getattr(importlib.import_module(module), function)
        policy = factory(package, variant or None)
        if not callable(policy):
            raise TypeError("The policy factory must return a callable")
    except Exception as exc:
        send({"startup_error": f"{type(exc).__name__}: {exc}"[:1500]})
        return
    send({"ready": True})
    for line in sys.stdin:
        try:
            send(policy(json.loads(line)))
        except Exception as exc:
            # A scored episode is private. Its observations cannot be included in errors.
            send({"worker_error": type(exc).__name__})
            return


if __name__ == "__main__":
    main()
