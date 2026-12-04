import ctypes
import io
import multiprocessing
import os
import shutil
import socket
import subprocess
import sys
import threading
import time
import traceback
import webbrowser


class _NullStream(io.TextIOBase):
    def write(self, s: str) -> int:
        return len(s)

    def flush(self) -> None:
        pass

    def isatty(self) -> bool:
        return False


if sys.stdout is None:
    sys.stdout = _NullStream()
if sys.stderr is None:
    sys.stderr = _NullStream()

if os.name == "nt" and getattr(sys, "frozen", False):
    _orig_popen_init = subprocess.Popen.__init__
    _CREATE_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000)
    _CREATE_NEW_CONSOLE = getattr(subprocess, "CREATE_NEW_CONSOLE", 0x00000010)

    def _silent_popen_init(self, *args, **kwargs):
        flags = int(kwargs.get("creationflags", 0) or 0)
        if not (flags & _CREATE_NEW_CONSOLE):
            kwargs["creationflags"] = flags | _CREATE_NO_WINDOW
        return _orig_popen_init(self, *args, **kwargs)

    subprocess.Popen.__init__ = _silent_popen_init

import httpx
import uvicorn

import server as helios_server
from backend.config import DATA_DIR, RESOURCE_DIR


def ensure_ollama_vulkan_running() -> None:
    try:
        with httpx.Client(timeout=1.2) as client:
            r = client.get("http://127.0.0.1:11434/api/version")
            if r.status_code == 200:
                return
    except Exception:
        pass

    ollama_exe = shutil.which("ollama") or os.path.join(os.path.expanduser("~"), "AppData", "Local", "Programs", "Ollama", "ollama.exe")
    if not ollama_exe or not os.path.isfile(ollama_exe):
        return

    env = os.environ.copy()
    if not env.get("OLLAMA_MODELS"):
        for drv in ("D:\\", "E:\\"):
            if os.path.isdir(os.path.join(drv, "blobs")) and (
                os.path.isdir(os.path.join(drv, "manifests")) or os.path.isdir(os.path.join(drv, "manifests-v2"))
            ):
                env["OLLAMA_MODELS"] = drv
                break
    env.setdefault("OLLAMA_VULKAN", "1")
    env.setdefault("OLLAMA_LLM_LIBRARY", "vulkan")
    env.setdefault("OLLAMA_FLASH_ATTENTION", "1")

    creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000) if os.name == "nt" else 0
    try:
        subprocess.Popen(
            [ollama_exe, "serve"],
            env=env,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            creationflags=creationflags,
        )
    except Exception:
        pass


def find_free_port(preferred: int = 8742) -> int:
    for port in (preferred, 0):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            try:
                sock.bind(("127.0.0.1", port))
                return sock.getsockname()[1]
            except OSError:
                continue
    return 8742


def start_backend(port: int) -> uvicorn.Server:
    config = uvicorn.Config(
        helios_server.app,
        host="127.0.0.1",
        port=port,
        log_level="warning",
        access_log=False,
        log_config=None,
    )
    srv = uvicorn.Server(config)
    thread = threading.Thread(target=srv.run, daemon=True)
    thread.start()
    deadline = time.time() + 15.0
    while time.time() < deadline:
        try:
            with socket.create_connection(("127.0.0.1", port), timeout=0.3):
                break
        except OSError:
            time.sleep(0.08)
    return srv


def enable_windows_dark_titlebar(hwnd: int) -> None:
    if os.name != "nt":
        return
    try:
        dwm = ctypes.windll.dwmapi
        val = ctypes.c_int(1)
        for attr in (20, 19):
            dwm.DwmSetWindowAttribute(ctypes.c_void_p(hwnd), ctypes.c_uint(attr), ctypes.byref(val), ctypes.sizeof(val))
    except Exception:
        pass


def run_qt_window(port: int, srv: uvicorn.Server) -> int:
    from PySide6.QtCore import QByteArray, QObject, QUrl, Signal, Slot
    from PySide6.QtGui import QColor, QIcon, QPixmap
    from PySide6.QtWebEngineCore import QWebEngineProfile, QWebEngineSettings
    from PySide6.QtWebEngineWidgets import QWebEngineView
    from PySide6.QtWidgets import QApplication, QFileDialog, QMainWindow

    app = QApplication(sys.argv)
    app.setApplicationName("HELIOS Atomic AI Studio")

    ico_path = os.path.join(RESOURCE_DIR, "assets", "helios.ico")
    if os.path.isfile(ico_path):
        app_icon = QIcon(ico_path)
    else:
        icon_svg = QByteArray(
            b'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 64 64">'
            b'<rect width="64" height="64" rx="16" fill="#060B16"/>'
            b'<ellipse cx="32" cy="32" rx="24" ry="9" fill="none" stroke="#38BDF8" stroke-width="2.5" transform="rotate(30 32 32)"/>'
            b'<ellipse cx="32" cy="32" rx="24" ry="9" fill="none" stroke="#818CF8" stroke-width="2.5" transform="rotate(-30 32 32)"/>'
            b'<ellipse cx="32" cy="32" rx="24" ry="9" fill="none" stroke="#22D3EE" stroke-width="2.5" transform="rotate(90 32 32)"/>'
            b'<circle cx="32" cy="32" r="7" fill="#38BDF8"/>'
            b'<circle cx="32" cy="32" r="3.5" fill="#E0F2FE"/>'
            b'</svg>'
        )
        pix = QPixmap()
        pix.loadFromData(icon_svg)
        app_icon = QIcon(pix)
    app.setWindowIcon(app_icon)

    class PickerBridge(QObject):
        ask_folder = Signal(str)

        def __init__(self, parent_widget) -> None:
            super().__init__()
            self.parent_widget = parent_widget
            self._result = None
            self._ev = threading.Event()
            self.ask_folder.connect(self._open_dialog)

        @Slot(str)
        def _open_dialog(self, initial_dir: str) -> None:
            chosen = QFileDialog.getExistingDirectory(self.parent_widget, "Выберите рабочую папку проекта", initial_dir)
            self._result = chosen or None
            self._ev.set()

        def pick_blocking(self, initial_dir: str):
            self._result = None
            self._ev.clear()
            self.ask_folder.emit(initial_dir)
            self._ev.wait(timeout=120.0)
            return self._result

    class MainWindow(QMainWindow):
        def __init__(self) -> None:
            super().__init__()
            self.setWindowTitle("HELIOS // Atomic AI Studio")
            self.setWindowIcon(app_icon)
            self.resize(1460, 900)
            self.setMinimumSize(1020, 680)
            self.setStyleSheet("QMainWindow { background: #04070F; }")

            self.view = QWebEngineView(self)
            self.view.page().setBackgroundColor(QColor("#04070F"))
            settings = self.view.settings()
            settings.setAttribute(QWebEngineSettings.WebAttribute.LocalContentCanAccessRemoteUrls, True)
            settings.setAttribute(QWebEngineSettings.WebAttribute.JavascriptCanAccessClipboard, True)
            QWebEngineProfile.defaultProfile().setHttpCacheType(QWebEngineProfile.HttpCacheType.MemoryHttpCache)
            self.view.setUrl(QUrl(f"http://127.0.0.1:{port}/"))
            self.setCentralWidget(self.view)

        def showEvent(self, event) -> None:
            super().showEvent(event)
            enable_windows_dark_titlebar(int(self.winId()))

        def closeEvent(self, event) -> None:
            try:
                helios_server.big_models_engine.stop_server()
            except Exception:
                pass
            srv.should_exit = True
            super().closeEvent(event)

    window = MainWindow()
    picker = PickerBridge(window)
    helios_server.folder_picker_callback = picker.pick_blocking
    window.show()
    return app.exec()


def main() -> int:
    multiprocessing.freeze_support()
    os.environ.setdefault("QTWEBENGINE_CHROMIUM_FLAGS", "--disable-gpu-vsync=false")
    if "--smoke-test" not in sys.argv:
        threading.Thread(target=ensure_ollama_vulkan_running, daemon=True).start()

    port = find_free_port(int(os.environ.get("HELIOS_PORT", "8742")))
    srv = start_backend(port)
    url = f"http://127.0.0.1:{port}/"

    if "--smoke-test" in sys.argv:
        ok = False
        try:
            with httpx.Client(timeout=5.0) as client:
                r1 = client.get(f"{url}api/health")
                r2 = client.get(f"{url}api/big/state")
                r3 = client.get(f"{url}")
                ok = r1.status_code == 200 and r2.status_code == 200 and r3.status_code == 200
                print("SMOKE_OK:", ok, "HEALTH:", r1.status_code, "BIG:", r2.status_code, "HTML:", r3.status_code)
        finally:
            srv.should_exit = True
        return 0 if ok else 1

    if "--web" in sys.argv:
        print(f"HELIOS Atomic AI Studio running at {url}")
        webbrowser.open(url)
        try:
            while not srv.should_exit:
                time.sleep(0.5)
        except KeyboardInterrupt:
            srv.should_exit = True
        return 0

    try:
        return run_qt_window(port, srv)
    except Exception as exc:
        print(f"Qt window fallback ({exc}), opening browser at {url}")
        webbrowser.open(url)
        try:
            while not srv.should_exit:
                time.sleep(0.5)
        except KeyboardInterrupt:
            srv.should_exit = True
        return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except SystemExit:
        raise
    except Exception:
        try:
            os.makedirs(DATA_DIR, exist_ok=True)
            with open(os.path.join(DATA_DIR, "startup_error.log"), "w", encoding="utf-8") as fh:
                fh.write(traceback.format_exc())
        except Exception:
            pass
        raise
