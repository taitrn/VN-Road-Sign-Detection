import io
import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest

from vn_tsd.pipelines.yolo import progress


def python(code):
    return [sys.executable, '-c', code]


def test_streams_before_exit_without_fileno_and_unbuffered(tmp_path):
    seen = threading.Event()
    release = tmp_path / 'release'
    class NotebookStream(io.StringIO):
        def fileno(self):
            raise AssertionError('Notebook output has no usable file descriptor')
        def write(self, text):
            result = super().write(text)
            if 'READY' in self.getvalue():
                seen.set()
            return result
    output = NotebookStream()
    errors = []
    def run():
        try:
            progress.run_streamed(python(
                "import pathlib,time,os,sys; print('READY',os.environ['PYTHONUNBUFFERED']); "
                "print('STDERR',file=sys.stderr); "
                f"p=pathlib.Path({str(release)!r}); "
                "exec('while not p.exists(): time.sleep(.02)')"), stream=output, timeout=10)
        except BaseException as error:
            errors.append(error)
    thread = threading.Thread(target=run)
    thread.start()
    try:
        assert seen.wait(8), output.getvalue()
        assert thread.is_alive(), 'Output must arrive while the child is still running'
    finally:
        release.touch()
        thread.join(10)
    assert not thread.is_alive() and errors == []
    assert 'READY 1' in output.getvalue() and 'STDERR' in output.getvalue()
    assert 'DONE' in output.getvalue()


def test_carriage_returns_and_fragmented_utf8_are_preserved():
    output = io.StringIO()
    progress.run_streamed(python(
        "import os,time; os.write(1,b'0/2\\r1/2\\r2/2\\n'); "
        "os.write(1,b'\\xe2'); time.sleep(.15); os.write(2,b'\\x82\\xac')"), stream=output)
    assert '0/2\r1/2\r2/2\n' in output.getvalue()
    assert '\u20ac\n[Command] DONE' in output.getvalue()
    assert '\ufffd' not in output.getvalue()


def test_large_newline_free_stdout_and_stderr_are_drained_without_retention():
    class Discard:
        count = 0
        def write(self, text):
            self.count += len(text)
        def flush(self):
            pass
    output = Discard()
    result = progress.run_streamed(python(
        "import os; exec(\"for i in range(512):\\n os.write(1,b'x'*4096)\"); "
        "os.write(2,b'y'*1048576)"), stream=output, timeout=15)
    assert result.returncode == 0 and result.stdout is None and result.stderr is None
    assert output.count >= 3*1048576


@pytest.mark.parametrize('check', [True, False])
def test_failure_exit_codes_are_preserved(check):
    output = io.StringIO()
    command = python("import sys; print('explanation',file=sys.stderr); sys.exit(7)")
    if check:
        with pytest.raises(subprocess.CalledProcessError) as error:
            progress.run_streamed(command, stream=output)
        assert error.value.returncode == 7
    else:
        assert progress.run_streamed(command, stream=output, check=False).returncode == 7
    assert 'explanation' in output.getvalue() and 'FAILED' in output.getvalue()
    assert 'DONE' not in output.getvalue()


def capture_children(monkeypatch):
    processes = []
    original = subprocess.Popen
    def popen(*args, **kwargs):
        child = original(*args, **kwargs)
        processes.append(child)
        return child
    monkeypatch.setattr(progress.subprocess, 'Popen', popen)
    return processes


def test_timeout_reaps_child_and_preserves_exception(monkeypatch):
    processes = capture_children(monkeypatch)
    with pytest.raises(subprocess.TimeoutExpired):
        progress.run_streamed(python('import time; time.sleep(30)'), timeout=.25, stream=io.StringIO())
    assert processes[0].poll() is not None
    assert processes[0].stdout.closed


@pytest.mark.parametrize('error', [KeyboardInterrupt, OSError])
def test_interrupt_or_notebook_output_failure_cleans_up_child(monkeypatch, error):
    processes = capture_children(monkeypatch)
    class BrokenStream(io.StringIO):
        def write(self, text):
            if 'CHILD' in text or 'FAILED' in text or 'CANCELLED' in text:
                raise error('original output failure')
            return super().write(text)
    with pytest.raises(error, match='original output failure'):
        progress.run_streamed(python("import time; print('CHILD'); time.sleep(30)"), stream=BrokenStream())
    assert processes[0].poll() is not None and processes[0].stdout.closed


def test_timeout_stops_descendants(tmp_path):
    ticks = tmp_path / 'ticks'
    grandchild = f"import time; f=open({str(ticks)!r},'ab',buffering=0); exec('while True: f.write(b\"x\"); time.sleep(.02)')"
    parent = f"import subprocess,sys,time; subprocess.Popen([sys.executable,'-u','-c',{grandchild!r}]); time.sleep(30)"
    with pytest.raises(subprocess.TimeoutExpired):
        progress.run_streamed(python(parent), timeout=1, stream=io.StringIO())
    assert ticks.exists()
    size = ticks.stat().st_size
    time.sleep(.2)
    assert ticks.stat().st_size == size


@pytest.mark.skipif(os.name != 'posix', reason='POSIX session cleanup after its leader exits')
def test_timeout_stops_descendant_holding_pipe_after_parent_exits(tmp_path):
    ticks = tmp_path / 'ticks'
    grandchild = f"import time; f=open({str(ticks)!r},'ab',buffering=0); exec('while True: f.write(b\"x\"); time.sleep(.02)')"
    parent = f"import subprocess,sys; subprocess.Popen([sys.executable,'-u','-c',{grandchild!r}])"
    with pytest.raises(subprocess.TimeoutExpired):
        progress.run_streamed(python(parent), timeout=1, stream=io.StringIO())
    size = ticks.stat().st_size
    time.sleep(.2)
    assert ticks.stat().st_size == size


def test_progress_reports_real_units_failure_and_no_implicit_eta():
    output = io.StringIO()
    with pytest.raises(ValueError, match='fixture'):
        with progress.Progress('Images', total=3, interval=0, heartbeat=0, stream=output) as stage:
            stage.update(1)
            raise ValueError('fixture')
    text = output.getvalue()
    assert 'START | 0/3' in text and 'RUNNING | 1/3' in text and 'FAILED | 1/3' in text
    assert 'elapsed' in text and 'ETA' not in text
    assert '3/3' not in text and 'DONE' not in text


def test_progress_heartbeat_and_nested_output_do_not_duplicate():
    output = io.StringIO()
    with progress.Progress('Outer', heartbeat=.03, stream=output):
        with progress.Progress('Inner', heartbeat=.02, stream=output):
            time.sleep(.12)
    text = output.getvalue()
    assert '[Inner] RUNNING' in text and '[Outer] RUNNING' not in text
    assert text.count('[Outer] START') == text.count('[Outer] DONE') == 1


def test_progress_eta_is_opt_in_and_based_on_completed_units():
    output = io.StringIO()
    with progress.Progress('Images', total=2, interval=0, heartbeat=0, estimate=True, stream=output) as stage:
        stage.update(1)
        stage.update(2)
    assert 'ETA at observed rate' in output.getvalue() and 'DONE | 2/2' in output.getvalue()


def test_non_main_rank_drains_child_without_rendering(monkeypatch):
    monkeypatch.setenv('RANK', '1')
    output = io.StringIO()
    with progress.Progress('Hidden', stream=output) as stage:
        stage.update(1)
    assert progress.run_streamed(python("print('hidden')"), stream=output).returncode == 0
    assert output.getvalue() == ''


def test_reported_preserves_results_failures_and_skip(capsys):
    @progress.reported('Operation')
    def operation(result):
        if isinstance(result, Exception):
            raise result
        return result
    result = {'status': 'skipped'}
    assert operation(result) is result
    assert 'SKIPPED' in capsys.readouterr().out
    assert operation({'status':'failed'})['status'] == 'failed'
    assert 'FAILED' in capsys.readouterr().out
    with pytest.raises(RuntimeError, match='fixture'):
        operation(RuntimeError('fixture'))
    assert 'FAILED' in capsys.readouterr().out


def bootstrap_context():
    notebook = json.loads((Path(__file__).resolve().parents[1] / 'notebooks/04_train_yolo26m.ipynb').read_text(encoding='utf-8'))
    source = ''.join([c for c in notebook['cells'] if c['cell_type']=='code'][1]['source'])
    # Execute just the stdlib bridge, without acquiring any remote source.
    context = dict(Path=Path, os=os, sys=sys, subprocess=subprocess)
    exec(source[:source.index('if shutil.which')], context)
    return context


def test_bootstrap_streams_carriage_returns_and_failure(capsys):
    run = bootstrap_context()['_bootstrap_git']
    result = run(python("import os; os.write(1,b'BOOT\\rDONE\\n')"))
    assert result.returncode == 0 and 'BOOT\rDONE\n' in capsys.readouterr().out
    with pytest.raises(subprocess.CalledProcessError) as error:
        run(python('import sys; sys.exit(9)'))
    assert error.value.returncode == 9 and 'FAILED' in capsys.readouterr().out


def test_bootstrap_timeout_cleans_up(monkeypatch):
    run = bootstrap_context()['_bootstrap_git']
    processes = capture_children(monkeypatch)
    with pytest.raises(subprocess.TimeoutExpired):
        run([sys._base_executable, '-u', '-c', 'import time; time.sleep(30)'], timeout=.2)
    assert processes[0].poll() is not None


def test_logged_subprocess_keeps_stderr_and_exit_failure(tmp_path, capsys):
    from vn_tsd.pipelines.yolo.diagnostics import run_logged
    path = tmp_path/'console.log'
    with pytest.raises(subprocess.CalledProcessError) as error:
        run_logged(python("import os,sys; os.write(1,b'1/2\\r2/2\\n'); print('diagnostic failure',file=sys.stderr); sys.exit(7)"), path)
    assert error.value.returncode == 7
    assert 'diagnostic failure' in capsys.readouterr().out
    text = path.read_bytes().decode('utf-8')
    assert '1/2\r2/2\n' in text and 'diagnostic failure' in text
