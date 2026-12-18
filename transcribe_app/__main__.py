import multiprocessing
import logging
import os
import sys
import tkinter as tk
from pathlib import Path


def _get_logo_path() -> Path | None:
    """Return the best available path to the app logo."""
    candidates: list[Path] = []
    if getattr(sys, "frozen", False):
        meipass = getattr(sys, "_MEIPASS", None)
        if meipass:
            candidates.append(Path(meipass) / "assets" / "app_icon.png")
        candidates.append(Path(sys.executable).resolve().parent / "assets" / "app_icon.png")
        candidates.append(Path(sys.executable).resolve().parent / "logo3.png")
    project_root = Path(__file__).resolve().parent.parent
    candidates.append(project_root / "assets" / "app_icon.png")
    candidates.append(project_root / "logo3.png")
    for path in candidates:
        if path.exists():
            return path
    return None


def _apply_app_icon(root: tk.Tk) -> None:
    """Set the window/taskbar icon when logo.png is available."""
    logo_path = _get_logo_path()
    if logo_path is None:
        return
    try:
        root._app_icon_image = tk.PhotoImage(file=str(logo_path))  # type: ignore[attr-defined]
        root.iconphoto(True, root._app_icon_image)  # type: ignore[attr-defined]
    except Exception:
        pass


def _apply_windows_app_id() -> None:
    """Give the app a stable Windows AppUserModelID so the taskbar uses our icon."""
    if sys.platform != "win32":
        return
    try:
        import ctypes

        ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID(
            "whisperlivekit.gui.transcribe_app"
        )
    except Exception:
        pass


def _get_work_area(root: tk.Tk) -> tuple[int, int, int, int]:
    """Return the usable desktop work area as (left, top, width, height)."""
    if sys.platform == "win32":
        try:
            import ctypes

            class RECT(ctypes.Structure):
                _fields_ = [
                    ("left", ctypes.c_long),
                    ("top", ctypes.c_long),
                    ("right", ctypes.c_long),
                    ("bottom", ctypes.c_long),
                ]

            rect = RECT()
            if ctypes.windll.user32.SystemParametersInfoW(0x0030, 0, ctypes.byref(rect), 0):
                return rect.left, rect.top, rect.right - rect.left, rect.bottom - rect.top - 5 # margin above task bar
        except Exception:
            pass

    return 0, 0, root.winfo_screenwidth(), root.winfo_screenheight()


def _get_screen_bounds(root: tk.Tk) -> tuple[int, int]:
    """Return the full screen bounds for the monitor hosting the Tk root."""
    return root.winfo_screenwidth(), root.winfo_screenheight()


def _apply_initial_window_geometry(root: tk.Tk) -> None:
    """Open the main window centered in the visible work area with a broad aspect ratio."""
    root.update_idletasks()
    left, top, work_w, work_h = _get_work_area(root)

    screen_w, screen_h = _get_screen_bounds(root)
    min_w = 760
    min_h = 520
    ratio = 1.2
    outer_margin = 20

    # Compare the full screen size to the usable work area to estimate how much
    # space system UI such as the Windows taskbar is reserving. We keep at least
    # that much extra space on the affected edge so the app does not crowd it.
    reserved_left = max(0, left)
    reserved_top = max(0, top)
    reserved_right = max(0, screen_w - (left + work_w))
    reserved_bottom = max(0, screen_h - (top + work_h))
    taskbar_margin = max(reserved_left, reserved_top, reserved_right, reserved_bottom)
    bottom_margin = max(40, taskbar_margin)

    # Start from a comfortable target size relative to the visible desktop area.
    # We also respect the window's requested size after the UI has been built.
    target_h = max(min_h, int(work_h * 0.78))
    target_w = max(min_w, int(target_h * ratio))
    requested_w = max(root.winfo_reqwidth(), min_w)
    requested_h = max(root.winfo_reqheight(), min_h)

    # Keep a small margin on the left/top/right edges, and a larger margin above
    # the taskbar based on the actual reserved desktop area.
    width = min(work_w - (outer_margin * 2), max(requested_w, target_w))
    height = min(work_h - outer_margin - bottom_margin, max(requested_h, int(width / ratio)))

    # Center within the usable work area first, then clamp so the window always
    # stays fully visible with the configured outer and bottom margins.
    x = left + max(outer_margin, (work_w - width) // 2)
    y = top + max(outer_margin, (work_h - height) // 2)
    max_x = left + work_w - width - outer_margin
    max_y = top + work_h - height - bottom_margin
    x = min(x, max_x)
    y = min(y, max_y)
    root.geometry(f"{width}x{height}+{x}+{y}")


_LOG_LEVELS = {
    "debug":   logging.DEBUG,
    "info":    logging.INFO,
    "warning": logging.WARNING,
    "error":   logging.ERROR,
}


def _setup_logging() -> None:
    """Configure root logging from the saved log_level setting.

    For frozen (PyInstaller windowless) builds, also redirects stdout/stderr
    to a log file next to the executable so nothing is lost.
    """
    from transcribe_app.settings import load as load_settings

    try:
        settings = load_settings()
        level = _LOG_LEVELS.get(settings.log_level, logging.DEBUG)
    except Exception:
        level = logging.DEBUG

    log_file = None
    if getattr(sys, "frozen", False):
        try:
            log_dir = os.path.dirname(sys.executable)
            log_path = os.path.join(log_dir, "transcribe_app.log")
            log_file = open(log_path, "w", encoding="utf-8", buffering=1)
        except OSError:
            import io
            log_file = io.StringIO()  # type: ignore[assignment]

        if sys.stdout is None:
            sys.stdout = log_file
        if sys.stderr is None:
            sys.stderr = log_file

    fmt = logging.Formatter("%(asctime)s | %(levelname)s | %(name)s | %(message)s")

    if log_file is not None:
        handler = logging.StreamHandler(log_file)
    else:
        handler = logging.StreamHandler(sys.stderr)
    handler.setFormatter(fmt)

    root_logger = logging.getLogger()
    root_logger.addHandler(handler)
    root_logger.setLevel(level)

    # Keep noisy third-party loggers at WARNING unless the user explicitly
    # asked for debug — their DEBUG output is voluminous and rarely useful.
    if level > logging.DEBUG:
        logging.getLogger("whisperlivekit").setLevel(logging.WARNING)
        logging.getLogger("whisperlivekit.audio_processor").setLevel(logging.WARNING)
        logging.getLogger("httpx").setLevel(logging.WARNING)
        logging.getLogger("httpcore").setLevel(logging.WARNING)


def main() -> None:
    from transcribe_app.recording_cleanup import delete_all_recording_artifacts
    from transcribe_app.ui.main_window import TranscriptionApp
    delete_all_recording_artifacts()
    _apply_windows_app_id()
    root = tk.Tk()
    root.withdraw()
    _apply_app_icon(root)
    TranscriptionApp(root)
    _apply_initial_window_geometry(root)
    root.deiconify()
    root.after(0, lambda: (_apply_app_icon(root), _apply_initial_window_geometry(root)))
    root.mainloop()


if __name__ == "__main__":
    multiprocessing.freeze_support()
    _setup_logging()
    main()
