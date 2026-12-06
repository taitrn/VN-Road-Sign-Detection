"""Main-rank progress and bounded subprocess streaming, including notebook stdout."""
from __future__ import annotations

import codecs
import functools
import os
import queue
import re
import signal
import subprocess
import sys
import threading
import time

_OUTPUT_LOCK = threading.RLock()
_ACTIVE = []
_LAST_ACTIVITY = time.monotonic()
_ANSI_RE = re.compile(r"\x1b(?:\[[0-9;?]*[ -/]*[@-~]|\][^\x07\x1b]*(?:\x07|\x1b\\)|[@-Z\\-_])")
_CONTROL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")


def strip_ansi(text: str) -> str:
    """Remove ANSI terminal escapes and non-whitespace control bytes."""
    return _CONTROL_RE.sub("", _ANSI_RE.sub("", text))


def is_notebook(stream=None) -> bool:
    """Return True when writing to a Jupyter/Kaggle notebook cell output stream."""
    if "ipykernel" not in sys.modules:
        return False
    target = sys.stdout if stream is None else stream
    return type(target).__name__ == "OutStream"


class StreamSanitizer:
    """Collapse carriage-return progress spam and strip ANSI escapes for notebook logs."""
    def __init__(self, stream, *, max_line_bytes: int = 4096):
        self.stream = stream
        self.max_line_bytes = max_line_bytes
        self._line = ""
        self._pending_cr = False
        self._last_emitted = None

    def _emit_line(self, line: str) -> None:
        cleaned = strip_ansi(line).rstrip()
        if not cleaned:
            if self._last_emitted == "":
                return
            self._last_emitted = ""
            _write(self.stream, "\n")
            return
        if cleaned == self._last_emitted:
            return
        self._last_emitted = cleaned
        _write(self.stream, cleaned + "\n")

    def write(self, text: str) -> int:
        if not text:
            return 0
        # Normalize CRLF so Windows line endings emit normally instead of overwriting.
        index = 0
        length = len(text)
        while index < length:
            ch = text[index]
            if self._pending_cr:
                self._pending_cr = False
                if ch == "\n":
                    self._emit_line(self._line)
                    self._line = ""
                    index += 1
                    continue
                # Standalone CR starts a fresh overwrite frame.
                self._line = ""
            if ch == "\r":
                self._pending_cr = True
                index += 1
            elif ch == "\n":
                self._emit_line(self._line)
                self._line = ""
                index += 1
            else:
                next_r = text.find("\r", index)
                next_n = text.find("\n", index)
                stops = [pos for pos in (next_r, next_n) if pos != -1]
                end = min(stops) if stops else length
                self._line += text[index:end]
                index = end
                if len(self._line) >= self.max_line_bytes:
                    self._emit_line(self._line)
                    self._line = ""
        return length

    def flush(self) -> None:
        with _OUTPUT_LOCK:
            self.stream.flush()

    def finish(self) -> None:
        self._pending_cr = False
        if self._line:
            self._emit_line(self._line)
            self._line = ""


def is_main():
    return os.environ.get("RANK", "0") in ("0", "-1")


def duration(seconds):
    seconds = max(0.0, seconds)
    if seconds < 60:
        return f"{seconds:.1f}s"
    minutes, seconds = divmod(int(seconds), 60)
    hours, minutes = divmod(minutes, 60)
    return f"{hours}h{minutes:02d}m{seconds:02d}s" if hours else f"{minutes}m{seconds:02d}s"


def message(text, *, enabled=True, stream=None):
    global _LAST_ACTIVITY
    if enabled and is_main():
        with _OUTPUT_LOCK:
            print(text, file=stream or sys.stdout, flush=True)
            _LAST_ACTIVITY = time.monotonic()


def _write(stream, text):
    global _LAST_ACTIVITY
    with _OUTPUT_LOCK:
        stream.write(text)
        stream.flush()
        _LAST_ACTIVITY = time.monotonic()


class Progress:
    """Report actual units when known, otherwise elapsed time and quiet heartbeats."""
    def __init__(self, label, total=None, *, enabled=True, interval=1.0, heartbeat=15.0,
                 estimate=False, stream=None):
        if total is not None and total < 0:
            raise ValueError("Progress total must be nonnegative")
        self.label, self.total, self.current = label, total, 0
        self.enabled = enabled and is_main()
        self.interval, self.heartbeat, self.estimate = interval, heartbeat, estimate
        self.stream = stream or sys.stdout
        self.started = self.last_output = time.monotonic()
        self.stopped = threading.Event()
        self.thread = None

    def __enter__(self):
        self.started = self.last_output = time.monotonic()
        self._emit("START")
        if self.enabled:
            with _OUTPUT_LOCK:
                _ACTIVE.append(self)
        if self.enabled and self.heartbeat > 0:
            self.thread = threading.Thread(target=self._heartbeat, daemon=True)
            self.thread.start()
        return self

    def _emit(self, status, detail=""):
        elapsed = time.monotonic() - self.started
        count = f" | {self.current}/{self.total}" if self.total is not None else ""
        eta = ""
        if self.estimate and self.total and 0 < self.current < self.total:
            eta = f" | ETA at observed rate {duration(elapsed / self.current * (self.total-self.current))}"
        suffix = f" | {detail}" if detail else ""
        message(f"[{self.label}] {status}{count} | elapsed {duration(elapsed)}{eta}{suffix}",
                enabled=self.enabled, stream=self.stream)
        self.touch()

    def touch(self):
        self.last_output = time.monotonic()

    def _heartbeat(self):
        while not self.stopped.wait(self.heartbeat):
            with _OUTPUT_LOCK:
                if (_ACTIVE and _ACTIVE[-1] is self
                        and time.monotonic() - max(self.last_output, _LAST_ACTIVITY) >= self.heartbeat):
                    try:
                        self._emit("RUNNING")
                    except Exception:
                        # The foreground writer will surface a disconnected output stream.
                        return

    def update(self, current, detail=""):
        if current < self.current or (self.total is not None and current > self.total):
            raise ValueError("Progress must advance within its known total")
        self.current = current
        if current != self.total and time.monotonic() - self.last_output >= self.interval:
            self._emit("RUNNING", detail)

    def __exit__(self, kind, error, traceback):
        self.stopped.set()
        if self.thread is not None:
            self.thread.join(timeout=1)
        with _OUTPUT_LOCK:
            if self in _ACTIVE:
                _ACTIVE.remove(self)
        status = "CANCELLED" if kind and issubclass(kind, KeyboardInterrupt) else "FAILED" if kind else getattr(self, "outcome", "DONE")
        try:
            self._emit(status, kind.__name__ if kind else getattr(self, "detail", ""))
        except BaseException:
            if kind is None:
                raise
        return False


def reported(label):
    """Time a notebook operation without changing return values or exceptions."""
    def decorate(function):
        @functools.wraps(function)
        def wrapped(*args, **kwargs):
            with Progress(label) as progress:
                result = function(*args, **kwargs)
                if isinstance(result, dict):
                    state = result.get("status", result.get("state"))
                    if state:
                        progress.detail = f"status={state}"
                        if state in ("failed", "invalid", "skipped"):
                            progress.outcome = "SKIPPED" if state == "skipped" else "FAILED"
                return result
        return wrapped
    return decorate


def _windows_job(process):
    """Own descendants without taskkill's system-wide process enumeration.

    Assign immediately after spawn, before draining output. Closing this job
    kills remaining members, including children whose parent has already exited.
    """
    import ctypes
    from ctypes import wintypes

    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.CreateJobObjectW.argtypes = (ctypes.c_void_p, wintypes.LPCWSTR)
    kernel.CreateJobObjectW.restype = wintypes.HANDLE
    kernel.SetInformationJobObject.argtypes = (wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD)
    kernel.AssignProcessToJobObject.argtypes = (wintypes.HANDLE, wintypes.HANDLE)
    kernel.TerminateJobObject.argtypes = (wintypes.HANDLE, wintypes.UINT)
    kernel.CloseHandle.argtypes = (wintypes.HANDLE,)

    class Limits(ctypes.Structure):
        _fields_ = [("per_process", ctypes.c_int64), ("per_job", ctypes.c_int64),
                    ("flags", wintypes.DWORD), ("min_working", ctypes.c_size_t),
                    ("max_working", ctypes.c_size_t), ("active", wintypes.DWORD),
                    ("affinity", ctypes.c_size_t), ("priority", wintypes.DWORD),
                    ("scheduling", wintypes.DWORD)]

    class Extended(ctypes.Structure):
        _fields_ = [("basic", Limits), ("io", ctypes.c_uint64 * 6),
                    ("process_memory", ctypes.c_size_t), ("job_memory", ctypes.c_size_t),
                    ("peak_process", ctypes.c_size_t), ("peak_job", ctypes.c_size_t)]

    handle = kernel.CreateJobObjectW(None, None)
    if not handle:
        raise ctypes.WinError(ctypes.get_last_error())
    limits = Extended()
    limits.basic.flags = 0x2000  # JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
    if (not kernel.SetInformationJobObject(handle, 9, ctypes.byref(limits), ctypes.sizeof(limits))
            or not kernel.AssignProcessToJobObject(handle, int(process._handle))):
        error = ctypes.WinError(ctypes.get_last_error())
        kernel.CloseHandle(handle)
        raise error
    return kernel, handle


def _stop_tree(process, *, interrupted=False, job=None):
    """Terminate only the subprocess session/tree created by this runner."""
    if os.name == "posix":
        try:
            os.killpg(process.pid, signal.SIGINT if interrupted else signal.SIGTERM)
        except ProcessLookupError:
            pass
        try:
            process.wait(timeout=2)
        except subprocess.TimeoutExpired:
            pass
        # Descendants may still hold the pipe even after the leader has exited.
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
    elif job is not None:
        kernel, handle = job
        if not kernel.TerminateJobObject(handle, 1):
            import ctypes
            raise ctypes.WinError(ctypes.get_last_error())
    elif process.poll() is None:
        try:
            subprocess.run(["taskkill", "/PID", str(process.pid), "/T", "/F"],
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False,
                           timeout=5, creationflags=subprocess.CREATE_NO_WINDOW)
        finally:
            if process.poll() is None:
                process.kill()
    process.wait(timeout=5)


def run_streamed(command, *, cwd=None, env=None, check=True, timeout=None, label="Command",
                 stream=None, sanitize=None):
    """Merge/drain both pipes live; keep at most 32 x 4096 bytes in the queue.

    Chunked binary reads preserve carriage returns and incomplete UTF-8 frames.
    No complete log is retained in memory. A notebook stream needs no fileno().
    Interrupts, output errors, and timeouts stop the whole child process group.
    When sanitize is True (or auto-detected in a notebook stdout stream), ANSI
    escape codes are stripped and carriage-return progress spam is collapsed.
    """
    arguments = [os.fspath(value) for value in command]
    if arguments and arguments[0] == sys.executable and "-u" not in arguments[1:2]:
        arguments.insert(1, "-u")
    environment = dict(os.environ if env is None else env)
    environment.update(PYTHONUNBUFFERED="1", PYTHONIOENCODING="utf-8", PYTHONUTF8="1")
    output = stream or sys.stdout
    use_sanitizer = bool(sanitize) if sanitize is not None else (stream is None and is_notebook(output))
    sanitizer = StreamSanitizer(output) if use_sanitizer else None
    options = dict(start_new_session=True) if os.name == "posix" else dict(
        creationflags=subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.CREATE_NO_WINDOW)
    with Progress(label, stream=output) as progress:
        process = subprocess.Popen(arguments, cwd=cwd, env=environment, stdin=subprocess.DEVNULL,
                                   stdout=subprocess.PIPE, stderr=subprocess.STDOUT, bufsize=0, **options)
        chunks = queue.Queue(maxsize=32)
        stopped = threading.Event()

        def put(value):
            while not stopped.is_set():
                try:
                    chunks.put(value, timeout=.1)
                    return
                except queue.Full:
                    pass

        def read():
            try:
                while not stopped.is_set():
                    chunk = process.stdout.read(4096)
                    if not chunk:
                        break
                    put(chunk)
            except Exception as error:
                if not stopped.is_set():
                    put(error)
            finally:
                put(None)

        reader = threading.Thread(target=read, daemon=True)
        decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
        last_character = "\n"
        deadline = time.monotonic() + timeout if timeout is not None else None
        job = None
        try:
            if os.name == "nt":
                job = _windows_job(process)
            reader.start()
            while True:
                if deadline is not None and time.monotonic() >= deadline:
                    raise subprocess.TimeoutExpired(arguments, timeout)
                try:
                    chunk = chunks.get(timeout=.1)
                except queue.Empty:
                    continue
                if chunk is None:
                    break
                if isinstance(chunk, Exception):
                    raise chunk
                text = decoder.decode(chunk)
                if progress.enabled and text:
                    if sanitizer is not None:
                        sanitizer.write(text)
                        last_character = "\n"
                    else:
                        _write(output, text)
                        last_character = text[-1]
                progress.touch()
            tail = decoder.decode(b"", final=True)
            if progress.enabled and tail:
                if sanitizer is not None:
                    sanitizer.write(tail)
                    last_character = "\n"
                else:
                    _write(output, tail)
                    last_character = tail[-1]
            if progress.enabled and sanitizer is not None:
                sanitizer.finish()
            remaining = max(0.0, deadline-time.monotonic()) if deadline is not None else None
            code = process.wait(timeout=remaining)
        except BaseException as error:
            try:
                _stop_tree(process, interrupted=isinstance(error, KeyboardInterrupt), job=job)
            except Exception as cleanup:
                try:
                    message(f"[{label}] cleanup failed: {type(cleanup).__name__}", stream=output)
                except BaseException:
                    pass
            raise
        finally:
            stopped.set()
            if job is not None:
                job[0].CloseHandle(job[1])
            if reader.ident is not None:
                reader.join(timeout=1)
            try:
                process.stdout.close()
            except ValueError:
                pass
            if progress.enabled and last_character != "\n" and sys.exc_info()[0] is None:
                _write(output, "\n")
        if code:
            progress.outcome, progress.detail = "FAILED", f"exit code {code}"
            if check:
                raise subprocess.CalledProcessError(code, arguments)
        return subprocess.CompletedProcess(arguments, code)
