"""One-click launcher for Maki: starts Ollama, GPT-SoVITS and the app if needed."""
import ctypes
import os
import socket
import subprocess
import sys
import time
import traceback
import webbrowser
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PYTHON = ROOT / ".venv" / "Scripts" / "python.exe"
CHROME = Path(r"C:\Program Files\Google\Chrome\Application\chrome.exe")
SOVITS_DIR = Path(os.getenv("MAKI_SOVITS_DIR") or (Path.home() / "Downloads" / "New folder (3)" / "GPT-SoVITS-v3lora-20250228"))
SOVITS_PYTHON = SOVITS_DIR / "runtime" / "python.exe"
OLLAMA_EXE = Path(os.getenv("MAKI_OLLAMA_EXE") or (Path.home() / "AppData" / "Local" / "Programs" / "Ollama" / "ollama.exe"))
LOGS = ROOT / "logs"
URL = "http://127.0.0.1:8080"
CREATE_NO_WINDOW = 0x08000000
MUTEX_NAME = "Local\\MakiLauncher"
ERROR_ALREADY_EXISTS = 183


def log(message):
    line = f"[Maki] {message}"
    if sys.stdout is not None:
        try:
            print(line, flush=True)
        except Exception:
            pass
    try:
        LOGS.mkdir(parents=True, exist_ok=True)
        stamp = time.strftime("%Y-%m-%d %H:%M:%S")
        with open(LOGS / "launcher.log", "a", encoding="utf-8") as f:
            f.write(f"{stamp} {line}\n")
    except OSError:
        pass


def has_console():
    if os.name != "nt":
        return sys.stdout is not None
    try:
        return bool(ctypes.windll.kernel32.GetConsoleWindow())
    except Exception:
        return sys.stdout is not None


def report_failure(message):
    log(message)
    if not has_console():
        try:
            text = f"{message}\n\nLogs: {LOGS}"
            ctypes.windll.user32.MessageBoxW(
                None, text, "Maki", 0x00000010 | 0x00001000
            )
        except Exception:
            pass
    return 1


def acquire_launcher_lock():
    if os.name != "nt":
        return True, None
    try:
        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel32.CreateMutexW.argtypes = [ctypes.c_void_p, ctypes.c_bool, ctypes.c_wchar_p]
        kernel32.CreateMutexW.restype = ctypes.c_void_p
        kernel32.CloseHandle.argtypes = [ctypes.c_void_p]
        handle = kernel32.CreateMutexW(None, False, MUTEX_NAME)
        if not handle:
            return True, None
        if ctypes.get_last_error() == ERROR_ALREADY_EXISTS:
            kernel32.CloseHandle(handle)
            return False, None
        return True, handle
    except Exception:
        return True, None


def port_open(port):
    try:
        with socket.create_connection(("127.0.0.1", port), timeout=0.6):
            return True
    except OSError:
        return False


def wait_for_port(port, label, seconds, proc=None):
    deadline = time.time() + seconds
    while time.time() < deadline:
        if port_open(port):
            return True
        if proc is not None and proc.poll() is not None:
            log(f"{label} exited early (code {proc.returncode}). Check logs/{label.lower()}.log")
            return False
        time.sleep(0.5)
    log(f"Timed out waiting for {label} on port {port}.")
    return False


def detached(args, cwd, log_name, env=None):
    LOGS.mkdir(parents=True, exist_ok=True)
    log_file = open(LOGS / log_name, "ab", buffering=0)
    try:
        full_env = os.environ.copy()
        full_env["PYTHONUTF8"] = "1"
        full_env["PYTHONIOENCODING"] = "utf-8"
        full_env.setdefault("HF_HUB_OFFLINE", "1")
        full_env.setdefault("TRANSFORMERS_OFFLINE", "1")
        if env:
            full_env.update(env)
        return subprocess.Popen(
            args,
            cwd=str(cwd),
            stdin=subprocess.DEVNULL,
            stdout=log_file,
            stderr=subprocess.STDOUT,
            creationflags=CREATE_NO_WINDOW,
            env=full_env,
        )
    finally:
        log_file.close()


def ollama_exe():
    if OLLAMA_EXE.is_file():
        return OLLAMA_EXE
    for name in ("ollama.exe", "ollama"):
        for folder in os.getenv("PATH", "").split(os.pathsep):
            candidate = Path(folder) / name
            if candidate.is_file():
                return candidate
    return None


def open_browser():
    if CHROME.is_file():
        try:
            subprocess.Popen(
                [str(CHROME), f"--app={URL}", "--window-size=1280,820"],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                stdin=subprocess.DEVNULL,
            )
            return True
        except OSError:
            pass
    try:
        if os.name == "nt":
            os.startfile(URL)
        else:
            webbrowser.open(URL)
        return True
    except Exception as e:
        log(f"Could not open Chrome or the default browser ({e}).")
        return False


def start():
    ollama_ready = port_open(11434)
    sovits_ready = port_open(9880)
    app_ready = port_open(8080)

    if ollama_ready:
        log("Ollama is already running on 11434.")
    else:
        exe = ollama_exe()
        if exe is None:
            return report_failure("Ollama was not found. Install Ollama or set MAKI_OLLAMA_EXE.")
        log("Starting Ollama...")
        proc = detached([str(exe), "serve"], exe.parent, "ollama.log")
        if not wait_for_port(11434, "Ollama", 45, proc):
            return report_failure(f"Ollama did not start. Check {LOGS / 'ollama.log'}.")
        log("Ollama is ready.")

    if sovits_ready:
        log("GPT-SoVITS is already running on 9880.")
    else:
        if not (SOVITS_DIR / "api_v2.py").is_file() or not SOVITS_PYTHON.is_file():
            return report_failure(
                f"GPT-SoVITS was not found at:\n{SOVITS_DIR}\n\n"
                "Set MAKI_SOVITS_DIR to its folder."
            )
        log("Starting GPT-SoVITS (this can take a little while)...")
        proc = detached(
            [str(SOVITS_PYTHON), "-X", "utf8", "api_v2.py", "-a", "127.0.0.1", "-p", "9880"],
            SOVITS_DIR,
            "sovits.log",
        )
        if not wait_for_port(9880, "GPT-SoVITS", 180, proc):
            return report_failure(f"GPT-SoVITS did not start. Check {LOGS / 'sovits.log'}.")
        log("GPT-SoVITS is ready.")

    if app_ready:
        log("Maki is already running on 8080.")
    else:
        if not PYTHON.is_file():
            return report_failure(
                "Maki's virtual environment was not found. Run 'uv sync' in the project folder first."
            )
        log("Starting Maki...")
        proc = detached([str(PYTHON), "main.py", "--no-browser"], ROOT, "maki.log")
        if not wait_for_port(8080, "Maki", 90, proc):
            return report_failure(f"Maki did not start. Check {LOGS / 'maki.log'}.")
        log("Maki is ready.")

    log(f"Opening {URL} in Chrome app window...")
    if not open_browser():
        return report_failure(f"Maki is running, but no browser window could be opened. Open {URL} manually.")
    log("Done. Press Stop in the app (or run stop_maki.bat) when finished.")
    return 0


def listener_pids(port):
    script = (
        f"Get-NetTCPConnection -State Listen -LocalPort {port} -ErrorAction SilentlyContinue "
        "| Select-Object -ExpandProperty OwningProcess"
    )
    try:
        result = subprocess.run(
            ["powershell", "-NoProfile", "-Command", script],
            capture_output=True, text=True, timeout=15,
        )
        return sorted({int(x) for x in result.stdout.split() if x.strip().isdigit()})
    except Exception:
        return []


def kill_pid(pid):
    subprocess.run(
        ["taskkill", "/F", "/T", "/PID", str(pid)],
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )


def stop():
    stopped = False
    for port, name in ((8080, "Maki"), (9880, "GPT-SoVITS"), (11434, "Ollama")):
        pids = listener_pids(port)
        if pids:
            for pid in pids:
                kill_pid(pid)
                log(f"Stopped {name} (PID {pid}).")
                stopped = True
        else:
            log(f"{name} is not running on {port}.")
    for image in ("ollama.exe", "ollama app.exe"):
        result = subprocess.run(
            ["taskkill", "/F", "/IM", image],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )
        if result.returncode == 0:
            stopped = True
            log(f"Stopped {image}.")
    if not stopped:
        log("Nothing was running.")
    return 0


if __name__ == "__main__":
    action = (sys.argv[1] if len(sys.argv) > 1 else "").lower()
    if action == "start":
        acquired, lock_handle = acquire_launcher_lock()
        if not acquired:
            log("Another Maki launch is already in progress.")
            sys.exit(0)
        try:
            code = start()
        except Exception as e:
            log(traceback.format_exc())
            code = report_failure(f"Maki could not start:\n{e}")
        sys.exit(code)
    if action == "stop":
        sys.exit(stop())
    print("Usage: python launcher.py [start|stop]")
    sys.exit(2)
