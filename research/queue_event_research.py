"""Дождаться существующего исследования и затем последовательно пересчитать локальные сценарии."""
from __future__ import annotations

import argparse
import ctypes
import os
import re
import subprocess
import sys
from ctypes import wintypes
from datetime import datetime, timezone
from pathlib import Path

from analysis.event_research import code_fingerprint

ROOT = Path(__file__).resolve().parents[1]
SYMBOLS = (
    "X5", "OZPH", "YDEX", "VSEH", "DELI", "IMOEXF", "GEMC", "OZON", "SMLT", "T", "KAZT", "ABRD",
    "SAGO", "MTLR", "SBER", "TGKA", "MGNT", "NVTK", "ROSN", "NLMK", "GAZP", "LKOH", "IMOEX2",
)


def _open_original(pid: int):
    if os.name != "nt":
        raise RuntimeError("Ожидание процесса настроено для Windows.")
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
    kernel.OpenProcess.restype = wintypes.HANDLE
    kernel.GetProcessTimes.argtypes = [wintypes.HANDLE, ctypes.POINTER(wintypes.FILETIME),
                                      ctypes.POINTER(wintypes.FILETIME), ctypes.POINTER(wintypes.FILETIME),
                                      ctypes.POINTER(wintypes.FILETIME)]
    kernel.GetProcessTimes.restype = wintypes.BOOL
    kernel.CloseHandle.argtypes = [wintypes.HANDLE]
    kernel.WaitForSingleObject.argtypes = [wintypes.HANDLE, wintypes.DWORD]
    kernel.WaitForSingleObject.restype = wintypes.DWORD
    handle = kernel.OpenProcess(0x00100000 | 0x1000, False, pid)
    if not handle:
        error = ctypes.get_last_error()
        if error == 87:  # Процесс уже завершён.
            return kernel, None, None
        raise OSError(error, "Не удалось открыть существующий процесс исследования.")
    created, exited, system, user = (wintypes.FILETIME() for _ in range(4))
    if not kernel.GetProcessTimes(handle, ctypes.byref(created), ctypes.byref(exited),
                                  ctypes.byref(system), ctypes.byref(user)):
        error = ctypes.get_last_error()
        kernel.CloseHandle(handle)
        raise OSError(error, "Не удалось проверить время запуска процесса.")
    return kernel, handle, (created.dwHighDateTime << 32) | created.dwLowDateTime


def process_start_filetime(pid: int) -> int | None:
    kernel, handle, started = _open_original(pid)
    if handle:
        kernel.CloseHandle(handle)
    return started


def wait_for_original(pid: int, expected_start: int) -> str:
    kernel, handle, started = _open_original(pid)
    if not handle:
        return "Предыдущее исследование уже завершено."
    try:
        if started != expected_start:
            raise RuntimeError("PID занят другим процессом; автоматический запуск отменён.")
        if kernel.WaitForSingleObject(handle, 0xFFFFFFFF) != 0:
            raise OSError(ctypes.get_last_error(), "Не удалось дождаться процесса исследования.")
    finally:
        kernel.CloseHandle(handle)
    return "Предыдущее исследование завершилось."


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wait-pid", type=int, required=True)
    parser.add_argument("--expected-start", type=int, required=True)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--job-id", required=True)
    parser.add_argument("--expected-code", default="", help="Отпечаток проверенного кода до начала ожидания")
    args = parser.parse_args()
    if (not re.fullmatch(r"[0-9a-f]{32}", args.job_id) or not 1 <= args.workers <= 8
            or (args.expected_code and not re.fullmatch(r"[0-9a-f]{64}", args.expected_code))):
        raise SystemExit("Некорректный идентификатор или число рабочих процессов.")
    folder = ROOT / "research" / "scenario_event_v1"
    folder.mkdir(parents=True, exist_ok=True)
    log_path = folder / f"queue-{args.job_id}.log"
    env = dict(os.environ, PYTHONIOENCODING="utf-8", PYTHONDONTWRITEBYTECODE="1")
    failures = []
    with log_path.open("x", encoding="utf-8", buffering=1) as log:
        def write(message: str) -> None:
            log.write(f"{datetime.now(timezone.utc).isoformat()} {message}\n")
            log.flush()

        expected_code = args.expected_code or code_fingerprint()
        write(f"Зафиксирована версия кода сценариев: {expected_code}.")
        write(f"Ожидание процесса {args.wait_pid}; одновременно работаем только после его завершения.")
        try:
            write(wait_for_original(args.wait_pid, args.expected_start))
        except (OSError, RuntimeError) as exc:
            write(f"Ожидание не подтверждено: {exc}. Очередь остановлена.")
            return
        for symbol in SYMBOLS:
            if code_fingerprint() != expected_code:
                write("Код изменился после начала очереди; дальнейший расчёт остановлен.")
                failures.append("изменилась версия кода")
                break
            write(f"{symbol}: начало нового исследования без срока.")
            result = subprocess.run([sys.executable, "-m", "research.run_event_research", symbol,
                                     "--workers", str(args.workers)], cwd=ROOT, env=env,
                                    stdout=log, stderr=subprocess.STDOUT, check=False)
            if result.returncode:
                failures.append(symbol)
                write(f"{symbol}: исследование не опубликовано, код {result.returncode}; перехожу к следующему.")
                continue
            for module in ("research.audit_event_outcomes",):
                result = subprocess.run([sys.executable, "-m", module, symbol], cwd=ROOT, env=env,
                                        stdout=log, stderr=subprocess.STDOUT, check=False)
                if result.returncode:
                    failures.append(f"{symbol}:{module}")
                    write(f"{symbol}: {module} завершился с кодом {result.returncode}.")
            write(f"{symbol}: обработка завершена.")
        write("Очередь завершена. Незавершённые пункты: " + (", ".join(failures) if failures else "нет"))


if __name__ == "__main__":
    main()
