import hashlib
import json
import re
import os
import shutil
import subprocess
import tempfile
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import zipfile
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

from core.storage import (
    APP_VERSION,
    get_app_install_dir,
    get_default_ollama_models_dir,
    get_embedded_ollama_dir,
)


OLLAMA_WIN_ZIP_URL = "https://github.com/ollama/ollama/releases/latest/download/ollama-windows-amd64.zip"


class TransferCancelledError(Exception):
    """Raised when the user explicitly cancels an active download or model pull."""
    pass

# Curated local offline models — 8 GB RAM champions listed FIRST!
RECOMMENDED_OLLAMA_MODELS: List[Tuple[str, str, str]] = [
    ("qwen2.5-coder:3b", "★ [8 GB RAM] Lập trình, sửa lỗi & viết App nhanh mượt", "~1.9 GB"),
    ("qwen2.5:3b", "★ [8 GB RAM] Hỏi Đáp Tiếng Việt, LOP & Dịch thuật mượt", "~1.9 GB"),
    ("gemma3:4b", "★ [8 GB RAM] Đa năng, Tiếng Việt tốt & đọc hình ảnh", "~3.3 GB"),
    ("llama3.2:3b", "★ [8 GB RAM] Siêu nhanh cho tiếng Anh hàng hải & LOP", "~2.0 GB"),
    ("qwen2.5-coder:1.5b", "★ [8 GB RAM] Siêu nhẹ, chạy tức thì khi mở nhiều cửa sổ", "~1.0 GB"),
    ("deepseek-r1:1.5b", "★ [8 GB RAM] Suy luận logic sâu (<think>), rất nhẹ RAM", "~1.1 GB"),
    ("nomic-embed-text", "★ [8 GB RAM] Tạo Vector cho Hybrid Semantic RAG (AI Data)", "~0.3 GB"),
    ("qwen2.5:7b", "[16 GB+ RAM] Tiếng Việt & Hỏi đáp chuyên sâu (chậm trên 8 GB)", "~4.7 GB"),
    ("qwen3-coder:8b", "[16 GB+ RAM] Lập trình đa tệp nâng cao", "~5.2 GB"),
    ("gemma4", "[16–24 GB RAM] Đa năng, kỹ thuật máy móc & dịch cao cấp", "~7–10 GB"),
    ("phi4", "[16 GB+ RAM] Suy luận kỹ thuật & toán học chuyên sâu", "~9.1 GB"),
    ("deepseek-r1:8b", "[16 GB+ RAM] Phân tích logic & chẩn đoán sự cố nâng cao", "~4.9 GB"),
    ("qwen3-coder:30b", "[32 GB+ RAM] Lập trình đa tệp cao cấp (cần RAM/GPU lớn)", "~18.5 GB"),
]


def _host_from_base_url(base_url: str) -> str:
    u = (base_url or "http://127.0.0.1:11434").strip()
    if "://" not in u:
        u = "http://" + u
    parsed = urllib.parse.urlparse(u)
    host = parsed.hostname or "127.0.0.1"
    port = parsed.port or 11434
    return f"{host}:{port}"


# 16 MB per HTTP Range slice -> stays far below 100 MB proxy / VPN / Cloudflare connection cutoffs!
CHUNK_SLICE_BYTES = 16 * 1024 * 1024


class _CrossHostSafeRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Strip Authorization headers when redirecting across hosts (e.g., registry.ollama.ai -> Cloudflare R2)."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        new_req = super().redirect_request(req, fp, code, msg, headers, newurl)
        if new_req is None:
            return None
        old_host = (urllib.parse.urlparse(req.full_url).hostname or "").lower()
        new_host = (urllib.parse.urlparse(newurl).hostname or "").lower()
        if old_host != new_host:
            for hdr_dict in (new_req.headers, getattr(new_req, "unredirected_hdrs", {})):
                for k in list(hdr_dict.keys()):
                    if k.lower() == "authorization":
                        hdr_dict.pop(k, None)
        return new_req


def _open_url(req: urllib.request.Request, settings: Dict[str, Any], timeout: int = 30):
    """Open external download URLs honoring configured HTTP/HTTPS proxy & cross-host-safe redirects."""
    url = req.full_url if hasattr(req, "full_url") else str(req)
    low = url.lower()
    is_local = "://localhost" in low or "://127.0.0.1" in low or "://[::1]" in low
    pcfg = (settings or {}).get("proxy") or {}
    handlers: List[Any] = [_CrossHostSafeRedirectHandler()]
    if not is_local and pcfg.get("enabled") and str(pcfg.get("url", "") or "").strip():
        p_url = str(pcfg.get("url")).strip()
        handlers.insert(0, urllib.request.ProxyHandler({"http": p_url, "https": p_url}))
    opener = urllib.request.build_opener(*handlers)
    return opener.open(req, timeout=timeout)


def parse_ollama_model_ref(model_name: str) -> Tuple[str, str, str, str]:
    """
    Parse an Ollama model reference into (registry, namespace, repo, tag).
    Examples:
      'qwen2.5:3b'         -> ('registry.ollama.ai', 'library', 'qwen2.5', '3b')
      'qwen2.5'            -> ('registry.ollama.ai', 'library', 'qwen2.5', 'latest')
      'user/model:q4_0'    -> ('registry.ollama.ai', 'user', 'model', 'q4_0')
      'hf.co/org/repo:tag' -> ('hf.co', 'org', 'repo', 'tag')
    """
    raw = (model_name or "").strip()
    if ":" in raw.split("/")[-1]:
        base, tag = raw.rsplit(":", 1)
    else:
        base, tag = raw, "latest"
    tag = tag.strip() or "latest"
    parts = [p for p in base.strip("/").split("/") if p]
    if len(parts) == 1:
        return "registry.ollama.ai", "library", parts[0].lower(), tag
    if len(parts) == 2:
        if "." in parts[0] or ":" in parts[0] or parts[0] == "localhost":
            return parts[0].lower(), "library", parts[1].lower(), tag
        return "registry.ollama.ai", parts[0].lower(), parts[1].lower(), tag
    return parts[0].lower(), parts[1].lower(), "/".join(parts[2:]).lower(), tag


class EmbeddedOllamaManager:
    """
    Manages an embedded/bundled Ollama runtime directly inside Personal AI Studio:
    - Auto-discovers bundled (<app>/ollama/ollama.exe), app-embedded (%APPDATA%/.../ollama_runtime/ollama.exe),
      or system-installed Ollama.
    - Starts and stops `ollama serve` silently in the background (no console window) with custom OLLAMA_MODELS folder.
    - Downloads or imports offline `ollama-windows-amd64.zip` directly into the software.
    - Lists, pulls (with live byte progress), deletes, and creates custom models via Ollama REST API.
    """

    def __init__(self):
        self._proc: Optional[subprocess.Popen] = None
        self._log_file = None
        self._lock = threading.Lock()
        self._managed_exe: str = ""
        self._active_resp_lock = threading.Lock()
        self._active_resp = None

    def find_ollama_executable(self, settings: Optional[Dict[str, Any]] = None) -> Tuple[str, str]:
        """
        Return (exe_path, source_label) or ("", "") if not installed yet.
        Priority: Custom Path -> Bundled inside App folder -> App Embedded Runtime -> Windows LocalAppData -> System PATH.
        """
        exe_names = ["ollama.exe", "ollama"] if os.name == "nt" else ["ollama", "ollama.exe"]
        ol_cfg = (settings or {}).get("ollama") or {}

        # 1. Explicit custom path
        custom_p = str(ol_cfg.get("custom_exe_path", "") or "").strip()
        if custom_p and os.path.isfile(custom_p):
            return os.path.abspath(custom_p), "Custom Path"

        # 2. Bundled directly inside application install directory (<app_dir>/ollama/ollama.exe)
        app_dir = get_app_install_dir()
        for nm in exe_names:
            for cand in (app_dir / "ollama" / nm, app_dir / "ollama" / "bin" / nm):
                if cand.is_file():
                    return str(cand), "Bundled in App"

        # 3. Embedded runtime inside %APPDATA%\PersonalAIStudio\ollama_runtime
        emb_dir = get_embedded_ollama_dir()
        for nm in exe_names:
            for cand in (emb_dir / nm, emb_dir / "bin" / nm):
                if cand.is_file():
                    return str(cand), "Embedded Runtime"
        # Check one level deeper in case zip extracted a versioned subfolder
        try:
            for sub in emb_dir.iterdir():
                if sub.is_dir():
                    for nm in exe_names:
                        c = sub / nm
                        if c.is_file():
                            return str(c), "Embedded Runtime"
        except Exception:
            pass

        # 4. Standard Windows Ollama user install location
        if os.name == "nt":
            local_app = os.environ.get("LOCALAPPDATA", "")
            if local_app:
                win_def = Path(local_app) / "Programs" / "Ollama" / "ollama.exe"
                if win_def.is_file():
                    return str(win_def), "System Install"

        # 5. System PATH
        found_path = shutil.which("ollama")
        if found_path and os.path.isfile(found_path):
            return os.path.abspath(found_path), "System PATH"

        return "", ""

    def get_active_models_dir(self, settings: Optional[Dict[str, Any]] = None) -> str:
        ol_cfg = (settings or {}).get("ollama") or {}
        custom = str(ol_cfg.get("models_dir", "") or "").strip()
        if custom:
            os.makedirs(custom, exist_ok=True)
            return custom
        return str(get_default_ollama_models_dir())

    def is_managed_process_alive(self) -> bool:
        with self._lock:
            return self._proc is not None and self._proc.poll() is None

    def check_server_status(self, base_url: str = "http://localhost:11434", timeout: float = 1.5) -> Tuple[bool, str]:
        """Check whether Ollama HTTP server is responsive and return (running, version_str)."""
        url = (base_url or "http://localhost:11434").strip().rstrip("/")
        try:
            req = urllib.request.Request(f"{url}/api/version", method="GET")
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                data = json.loads(resp.read().decode("utf-8"))
                return True, str(data.get("version", "ready"))
        except Exception:
            return False, ""

    def start_server(
        self,
        settings: Dict[str, Any],
        wait_seconds: float = 10.0,
    ) -> Tuple[bool, str]:
        """Start `ollama serve` silently in background if not already running."""
        ol_cfg = settings.get("ollama") or {}
        base_url = str(ol_cfg.get("base_url", "http://localhost:11434") or "http://localhost:11434").strip().rstrip("/")

        running, ver = self.check_server_status(base_url, timeout=1.2)
        if running:
            tag = "Embedded" if self.is_managed_process_alive() else "External/System"
            return True, f"Ollama đang chạy ({tag}, v{ver}) tại {base_url}."

        exe_path, source = self.find_ollama_executable(settings)
        if not exe_path:
            return False, "Chưa tìm thấy ollama.exe. Hãy bấm 'Tải & Tích hợp Ollama vào App' hoặc 'Nạp từ .ZIP'."

        from core.hardware_profile import resolve_effective_ram_profile
        hw_prof = resolve_effective_ram_profile(settings)
        env = os.environ.copy()
        env["OLLAMA_HOST"] = _host_from_base_url(base_url)
        env["OLLAMA_MAX_LOADED_MODELS"] = str(hw_prof.get("max_loaded_models", 1))
        env["OLLAMA_NUM_PARALLEL"] = str(hw_prof.get("num_parallel", 1))
        env["OLLAMA_KEEP_ALIVE"] = str(hw_prof.get("keep_alive", "3m"))
        if hw_prof.get("flash_attention", True):
            env["OLLAMA_FLASH_ATTENTION"] = "1"
        if hw_prof.get("kv_cache_type"):
            env["OLLAMA_KV_CACHE_TYPE"] = str(hw_prof["kv_cache_type"])

        # Forward configured Proxy settings to `ollama serve` (while always bypassing localhost)
        pcfg = (settings or {}).get("proxy") or {}
        if pcfg.get("enabled") and str(pcfg.get("url", "") or "").strip():
            p_url = str(pcfg.get("url")).strip()
            env["HTTP_PROXY"] = p_url
            env["HTTPS_PROXY"] = p_url
            env["ALL_PROXY"] = p_url
            env["NO_PROXY"] = "localhost,127.0.0.1,::1"

        # Configure OLLAMA_MODELS: always use custom dir if set, or app-owned dir for Bundled/Embedded runtime
        custom_mdir = str(ol_cfg.get("models_dir", "") or "").strip()
        if custom_mdir:
            os.makedirs(custom_mdir, exist_ok=True)
            env["OLLAMA_MODELS"] = custom_mdir
        elif source in ("Bundled in App", "Embedded Runtime"):
            env["OLLAMA_MODELS"] = str(get_default_ollama_models_dir())

        creation_flags = 0
        if os.name == "nt":
            creation_flags = getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000)

        log_path = get_embedded_ollama_dir() / "ollama_server.log"
        with self._lock:
            try:
                self._log_file = open(log_path, "a", encoding="utf-8", errors="replace")
                self._proc = subprocess.Popen(
                    [exe_path, "serve"],
                    cwd=os.path.dirname(exe_path),
                    env=env,
                    stdout=self._log_file,
                    stderr=subprocess.STDOUT,
                    creationflags=creation_flags,
                )
                self._managed_exe = exe_path
            except Exception as exc:
                if self._log_file:
                    try:
                        self._log_file.close()
                    except Exception:
                        pass
                    self._log_file = None
                return False, f"Không thể khởi chạy {exe_path}: {exc}"

        deadline = time.time() + max(2.0, wait_seconds)
        while time.time() < deadline:
            ok, ver = self.check_server_status(base_url, timeout=1.0)
            if ok:
                return True, f"Đã khởi động Ollama ({source}, v{ver}) chạy ngầm trong phần mềm."
            with self._lock:
                if self._proc is not None and self._proc.poll() is not None:
                    code = self._proc.returncode
                    return False, f"Tiến trình Ollama thoát sớm (mã lỗi {code}). Kiểm tra log: {log_path}"
            time.sleep(0.35)

        return False, f"Đã gọi {exe_path} nhưng chưa thấy phản hồi tại {base_url} sau {int(wait_seconds)}s."

    def stop_server(self) -> Tuple[bool, str]:
        """Gracefully stop the background `ollama serve` child process spawned by this software."""
        with self._lock:
            proc = self._proc
            self._proc = None
            lf = self._log_file
            self._log_file = None

        if proc is None:
            return False, "Không có tiến trình Ollama nội bộ nào đang do phần mềm quản lý."

        try:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait(timeout=3)
        except Exception as exc:
            return False, f"Lỗi khi dừng Ollama: {exc}"
        finally:
            if lf:
                try:
                    lf.close()
                except Exception:
                    pass
        return True, "Đã dừng tiến trình Ollama nội bộ an toàn."

    # ----------------------------------------------------------
    # RUNTIME INSTALLATION (OFFLINE ZIP OR ONLINE DOWNLOAD)
    # ----------------------------------------------------------
    def install_runtime_from_zip(
        self,
        zip_path: str,
        progress_cb: Optional[Callable[[int, int, str], None]] = None,
        cancel_event: Optional[threading.Event] = None,
    ) -> Dict[str, Any]:
        """Extract an official `ollama-windows-amd64.zip` safely into %APPDATA%\\PersonalAIStudio\\ollama_runtime."""
        if not os.path.isfile(zip_path):
            raise FileNotFoundError(f"Không tìm thấy tệp ZIP: {zip_path}")

        self.stop_server()
        target_dir = get_embedded_ollama_dir().resolve()
        extracted = 0

        with zipfile.ZipFile(zip_path, "r") as zf:
            members = [info for info in zf.infolist() if not info.is_dir()]
            total = max(1, len(members))
            for idx, info in enumerate(members, start=1):
                if cancel_event and cancel_event.is_set():
                    raise TransferCancelledError("Đã hủy giải nén Ollama theo yêu cầu.")
                dest = (target_dir / info.filename).resolve()
                if not str(dest).startswith(str(target_dir)):
                    continue  # Zip-slip guard
                dest.parent.mkdir(parents=True, exist_ok=True)
                with zf.open(info, "r") as src_f, open(dest, "wb") as dst_f:
                    shutil.copyfileobj(src_f, dst_f, length=262144)
                extracted += 1
                if progress_cb and (idx % 5 == 0 or idx == total):
                    progress_cb(idx, total, f"Đang giải nén ({idx}/{total}): {os.path.basename(info.filename)}")

        exe_path, source = self.find_ollama_executable({})
        if not exe_path:
            raise ValueError(
                "Không tìm thấy tệp 'ollama.exe' bên trong file ZIP này. "
                "Vui lòng chọn đúng gói 'ollama-windows-amd64.zip' từ trang phát hành Ollama."
            )
        return {"exe_path": exe_path, "source": source, "files_extracted": extracted}


    def _set_active_resp(self, resp) -> None:
        with self._active_resp_lock:
            self._active_resp = resp

    def abort_active_transfer(self) -> None:
        """Immediately close any active HTTP response stream so a cancelled download stops at once."""
        with self._active_resp_lock:
            resp = self._active_resp
            self._active_resp = None
        if resp is not None:
            try:
                raw_fp = getattr(resp, "fp", None)
                if raw_fp is not None:
                    raw_sock = getattr(raw_fp, "raw", None)
                    if raw_sock is not None:
                        try:
                            raw_sock.close()
                        except Exception:
                            pass
                resp.close()
            except Exception:
                pass

    @staticmethod
    def _download_state_file() -> str:
        from core.storage import get_data_dir
        return str(get_data_dir() / "download_state.json")

    @staticmethod
    def get_runtime_part_path() -> str:
        from core.storage import get_data_dir
        part_dir = get_data_dir() / "downloads"
        part_dir.mkdir(parents=True, exist_ok=True)
        return str(part_dir / "ollama-windows-amd64.zip.part")

    def load_download_state(self) -> Dict[str, Any]:
        fp = self._download_state_file()
        data: Dict[str, Any] = {}
        if os.path.exists(fp):
            try:
                loaded = json.loads(open(fp, "r", encoding="utf-8").read())
                if isinstance(loaded, dict):
                    data = loaded
            except Exception:
                data = {}
        # Always synchronize runtime downloaded size with ACTUAL bytes present on disk!
        rt = data.get("runtime")
        part_zip = self.get_runtime_part_path()
        if isinstance(rt, dict):
            p_path = str(rt.get("part_path") or part_zip)
            if os.path.isfile(p_path):
                actual_sz = os.path.getsize(p_path)
                rt["downloaded"] = actual_sz
                rt["part_path"] = p_path
                if actual_sz <= 0:
                    data.pop("runtime", None)
            else:
                data.pop("runtime", None)
        elif os.path.isfile(part_zip) and os.path.getsize(part_zip) > 0:
            data["runtime"] = {
                "url": OLLAMA_WIN_ZIP_URL,
                "downloaded": os.path.getsize(part_zip),
                "total": 0,
                "part_path": part_zip,
            }
        # Also synchronize model_pull completed bytes with ACTUAL .studio_part bytes on disk!
        mp = data.get("model_pull")
        if isinstance(mp, dict):
            part_p = str(mp.get("active_part_path") or "")
            done_prev = int(mp.get("completed_prior_layers") or 0)
            if part_p and os.path.isfile(part_p):
                mp["completed"] = done_prev + os.path.getsize(part_p)
        return data

    def save_download_state(self, state: Dict[str, Any]) -> None:
        fp = self._download_state_file()
        try:
            os.makedirs(os.path.dirname(fp), exist_ok=True)
            tmp = fp + ".tmp"
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump(state, f, indent=2, ensure_ascii=False)
            os.replace(tmp, fp)
        except Exception:
            pass

    def clear_download_state(self, kind: str = "") -> None:
        st = self.load_download_state()
        if not kind:
            st = {}
        else:
            st.pop(kind, None)
        self.save_download_state(st)

    def cancel_and_cleanup_downloads(self, remove_part_file: bool = True, settings: Optional[Dict[str, Any]] = None) -> None:
        """Abort active stream, wipe saved resume checkpoints, and remove partial files ONLY on explicit user cancel."""
        self.abort_active_transfer()
        if remove_part_file:
            part_zip = self.get_runtime_part_path()
            if os.path.exists(part_zip):
                try:
                    os.remove(part_zip)
                except Exception:
                    pass
            # Remove any active .studio_part blob files from cancelled model pull
            st = self.load_download_state()
            mp = st.get("model_pull") or {}
            cand_dirs = set()
            ap_p = str(mp.get("active_part_path") or "")
            if ap_p and os.path.isfile(ap_p):
                try:
                    os.remove(ap_p)
                except Exception:
                    pass
                cand_dirs.add(os.path.dirname(ap_p))
            if settings is not None:
                try:
                    cand_dirs.add(os.path.join(self.get_active_models_dir(settings), "blobs"))
                except Exception:
                    pass
            cand_dirs.add(os.path.join(str(get_default_ollama_models_dir()), "blobs"))
            for bd in cand_dirs:
                if bd and os.path.isdir(bd):
                    try:
                        for fn in os.listdir(bd):
                            if fn.endswith(".studio_part"):
                                os.remove(os.path.join(bd, fn))
                    except Exception:
                        pass
        self.save_download_state({})

    def download_and_install_runtime(
        self,
        settings: Dict[str, Any],
        download_url: str = OLLAMA_WIN_ZIP_URL,
        progress_cb: Optional[Callable[[int, int, str], None]] = None,
        cancel_event: Optional[threading.Event] = None,
    ) -> Dict[str, Any]:
        """
        Download official Windows Ollama ZIP with real-time checkpointing (flushed to disk
        every ~0.5s & immediately on disconnect) and HTTP Range resume from exact present bytes.
        If user cancels via cancel_event, aborts immediately, cleans partial state, and raises TransferCancelledError.
        """
        import re as _re
        part_zip = self.get_runtime_part_path()
        prev_rt = (self.load_download_state().get("runtime") or {})
        total_bytes = int(prev_rt.get("total") or 0)
        downloaded = os.path.getsize(part_zip) if os.path.isfile(part_zip) else 0

        def _persist_rt(err_msg: str = "") -> None:
            st = self.load_download_state()
            actual_d = os.path.getsize(part_zip) if os.path.isfile(part_zip) else downloaded
            st["runtime"] = {
                "url": download_url,
                "downloaded": actual_d,
                "total": total_bytes,
                "part_path": part_zip,
                "updated_at": time.strftime("%H:%M:%S"),
                "last_error": err_msg,
            }
            self.save_download_state(st)

        if cancel_event and cancel_event.is_set():
            self.cancel_and_cleanup_downloads(remove_part_file=True)
            raise TransferCancelledError("Đã hủy tải Ollama Engine.")

        # If existing .part file already reached known total_bytes, go straight to extract!
        need_download = not (total_bytes > 0 and downloaded >= total_bytes and os.path.isfile(part_zip))

        if need_download:
            headers = {"User-Agent": f"PersonalAIStudio/{APP_VERSION}"}
            mode = "wb"
            if downloaded > 0:
                headers["Range"] = f"bytes={downloaded}-"
                mode = "ab"
            req = urllib.request.Request(download_url, headers=headers)
            try:
                resp = _open_url(req, settings, timeout=35)
                self._set_active_resp(resp)
                try:
                    status_code = getattr(resp, "status", 200)
                    if status_code == 200 and downloaded > 0:
                        # Server ignored Range header -> restart cleanly from byte 0
                        downloaded = 0
                        mode = "wb"

                    cr = str(resp.headers.get("Content-Range") or "")
                    m_cr = _re.search(r"/(\d+)\s*$", cr)
                    cl = int(resp.headers.get("Content-Length") or 0)
                    if m_cr:
                        total_bytes = int(m_cr.group(1))
                    elif status_code == 206 and cl > 0:
                        total_bytes = downloaded + cl
                    elif cl > 0:
                        total_bytes = cl

                    _persist_rt()
                    with open(part_zip, mode) as out_f:
                        last_save_t = 0.0
                        while True:
                            if cancel_event and cancel_event.is_set():
                                raise TransferCancelledError("Đã hủy tải Ollama Engine.")
                            chunk = resp.read(65536)
                            if cancel_event and cancel_event.is_set():
                                raise TransferCancelledError("Đã hủy tải Ollama Engine.")
                            if not chunk:
                                out_f.flush()
                                if total_bytes > 0 and downloaded < total_bytes:
                                    raise ConnectionError(
                                        f"Mạng bị ngắt tại {downloaded/(1024*1024):.1f} / {total_bytes/(1024*1024):.1f} MB"
                                    )
                                break
                            out_f.write(chunk)
                            downloaded += len(chunk)
                            now_t = time.monotonic()
                            if now_t - last_save_t >= 0.6:
                                last_save_t = now_t
                                out_f.flush()
                                _persist_rt()
                            if progress_cb:
                                mb_d = downloaded / (1024 * 1024)
                                if total_bytes > 0:
                                    mb_t = total_bytes / (1024 * 1024)
                                    pct = min(100, int((downloaded / total_bytes) * 100))
                                    progress_cb(
                                        int(downloaded / 1024),
                                        int(total_bytes / 1024),
                                        f"Đang tải Ollama Engine: {mb_d:.1f} / {mb_t:.1f} MB ({pct}%)",
                                    )
                                else:
                                    progress_cb(0, 0, f"Đang tải Ollama Engine: {mb_d:.1f} MB...")
                        out_f.flush()
                finally:
                    self._set_active_resp(None)
                    try:
                        resp.close()
                    except Exception:
                        pass
            except urllib.error.HTTPError as he:
                if cancel_event and cancel_event.is_set():
                    self.cancel_and_cleanup_downloads(remove_part_file=True)
                    raise TransferCancelledError("Đã hủy tải Ollama Engine.")
                if he.code == 416 and downloaded > 0:
                    # Already downloaded completely on disk
                    pass
                else:
                    _persist_rt(f"HTTP {he.code}: {he.reason}")
                    raise ConnectionError(
                        f"Lỗi mạng HTTP {he.code} (đã lưu {downloaded/(1024*1024):.1f} MB để Resume)."
                    ) from he
            except TransferCancelledError:
                self.cancel_and_cleanup_downloads(remove_part_file=True)
                raise
            except Exception as exc:
                if cancel_event and cancel_event.is_set():
                    self.cancel_and_cleanup_downloads(remove_part_file=True)
                    raise TransferCancelledError("Đã hủy tải Ollama Engine.")
                _persist_rt(str(exc))
                mb_d = (os.path.getsize(part_zip) if os.path.isfile(part_zip) else downloaded) / (1024 * 1024)
                tot_s = f" / {total_bytes/(1024*1024):.1f} MB" if total_bytes > 0 else ""
                raise ConnectionError(
                    f"Mất kết nối mạng (đã giữ nguyên {mb_d:.1f}{tot_s} để tiếp tục tải): {exc}"
                ) from exc

        if cancel_event and cancel_event.is_set():
            self.cancel_and_cleanup_downloads(remove_part_file=True)
            raise TransferCancelledError("Đã hủy cài đặt Ollama Engine.")

        res = self.install_runtime_from_zip(part_zip, progress_cb=progress_cb, cancel_event=cancel_event)
        try:
            os.remove(part_zip)
        except Exception:
            pass
        self.clear_download_state("runtime")
        return res

    # ----------------------------------------------------------
    # MODEL MANAGEMENT VIA OLLAMA REST API (/api/tags, /api/pull, /api/delete, /api/create)
    # ----------------------------------------------------------
    def list_models_detailed(self, base_url: str = "http://localhost:11434", timeout: int = 4) -> List[Dict[str, Any]]:
        url = (base_url or "http://localhost:11434").strip().rstrip("/")
        req = urllib.request.Request(f"{url}/api/tags", method="GET")
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        out: List[Dict[str, Any]] = []
        for m in data.get("models") or []:
            details = m.get("details") or {}
            sz_bytes = int(m.get("size") or 0)
            mod_raw = str(m.get("modified_at") or "")
            out.append({
                "name": str(m.get("name", "")).strip(),
                "size_gb": round(sz_bytes / (1024 ** 3), 2),
                "param_size": str(details.get("parameter_size", "") or ""),
                "quantization": str(details.get("quantization_level", "") or ""),
                "family": str(details.get("family", "") or ""),
                "modified_at": mod_raw[:16].replace("T", " "),
            })
        return out

    def _resolve_target_models_dir(self, settings: Optional[Dict[str, Any]]) -> str:
        """Resolve the exact OLLAMA_MODELS folder used by the running Ollama server."""
        st = settings or {}
        ol_cfg = st.get("ollama") or {}
        custom = str(ol_cfg.get("models_dir", "") or "").strip()
        if custom:
            os.makedirs(custom, exist_ok=True)
            return custom
        if self.is_managed_process_alive():
            return str(get_default_ollama_models_dir())
        exe_p, src = self.find_ollama_executable(st)
        if src in ("Bundled in App", "Embedded Runtime"):
            return str(get_default_ollama_models_dir())
        env_dir = str(os.environ.get("OLLAMA_MODELS") or "").strip()
        if env_dir:
            os.makedirs(env_dir, exist_ok=True)
            return env_dir
        return str(Path.home() / ".ollama" / "models")

    def _fetch_oci_bearer_token(
        self,
        www_auth: str,
        settings: Dict[str, Any],
        timeout: int = 20,
    ) -> str:
        """Perform standard OCI/Docker Registry Bearer token challenge exchange if required."""
        m_realm = re.search(r'realm="([^"]+)"', www_auth)
        if not m_realm:
            return ""
        realm = m_realm.group(1)
        m_svc = re.search(r'service="([^"]+)"', www_auth)
        m_scope = re.search(r'scope="([^"]+)"', www_auth)
        q_params: Dict[str, str] = {}
        if m_svc:
            q_params["service"] = m_svc.group(1)
        if m_scope:
            q_params["scope"] = m_scope.group(1)
        tok_url = f"{realm}?{urllib.parse.urlencode(q_params)}" if q_params else realm
        req = urllib.request.Request(tok_url, headers={"User-Agent": f"PersonalAIStudio/{APP_VERSION}"})
        with _open_url(req, settings, timeout=timeout) as resp:
            tok_data = json.loads(resp.read().decode("utf-8"))
        return str(tok_data.get("token") or tok_data.get("access_token") or "").strip()

    def _fetch_registry_manifest(
        self,
        registry: str,
        namespace: str,
        repo: str,
        tag: str,
        settings: Dict[str, Any],
    ) -> Tuple[bytes, Dict[str, Any], str]:
        """Fetch OCI/Docker v2 manifest JSON from Ollama Registry (with automatic 401 Bearer handling)."""
        manifest_url = f"https://{registry}/v2/{namespace}/{repo}/manifests/{tag}"
        accept_hdr = (
            "application/vnd.docker.distribution.manifest.v2+json, "
            "application/vnd.oci.image.manifest.v1+json"
        )
        token = ""
        for _attempt in range(2):
            headers = {
                "Accept": accept_hdr,
                "User-Agent": f"PersonalAIStudio/{APP_VERSION}",
            }
            if token:
                headers["Authorization"] = f"Bearer {token}"
            req = urllib.request.Request(manifest_url, headers=headers, method="GET")
            try:
                with _open_url(req, settings, timeout=30) as resp:
                    raw = resp.read()
                return raw, json.loads(raw.decode("utf-8")), token
            except urllib.error.HTTPError as he:
                if he.code == 401 and not token:
                    www_auth = str(he.headers.get("WWW-Authenticate") or "")
                    token = self._fetch_oci_bearer_token(www_auth, settings)
                    if token:
                        continue
                raise
        raise ConnectionError(f"Không thể xác thực tải manifest từ {manifest_url}.")

    @staticmethod
    def _verify_file_sha256(filepath: str, expected_digest: str, cancel_event: Optional[threading.Event] = None) -> bool:
        if not expected_digest or not expected_digest.startswith("sha256:"):
            return True
        want_hex = expected_digest.split(":", 1)[1].strip().lower()
        h = hashlib.sha256()
        with open(filepath, "rb") as f:
            while True:
                if cancel_event and cancel_event.is_set():
                    raise TransferCancelledError("Đã hủy xác minh tệp model.")
                buf = f.read(1024 * 1024)
                if not buf:
                    break
                h.update(buf)
        return h.hexdigest().lower() == want_hex

    def _pull_model_direct_chunked(
        self,
        model_name: str,
        settings: Dict[str, Any],
        base_url: str = "http://localhost:11434",
        progress_cb: Optional[Callable[[int, int, str], None]] = None,
        cancel_event: Optional[threading.Event] = None,
        slice_bytes: int = CHUNK_SLICE_BYTES,
    ) -> Dict[str, Any]:
        """
        Anti-Reset 16 MB Chunked HTTP Range Downloader for Ollama Models:
        - Splits large multi-GB blobs into small 16 MB HTTP Range requests so proxy / VPN / Cloudflare /
          unstable Wi-Fi cutoffs at ~100 MB can NEVER drop or reset the download back to 0 MB.
        - Flushes every block to `<OLLAMA_MODELS>/blobs/sha256-<hex>.studio_part` and resumes from the
          EXACT disk byte offset across retries, network drops, or app restarts.
        - Verifies SHA-256 of every layer, renames atomically into Ollama's blobs folder, and writes
          the OCI manifest into `<OLLAMA_MODELS>/manifests/...` so Ollama immediately recognizes the model.
        """
        mname = (model_name or "").strip()
        registry, namespace, repo, tag = parse_ollama_model_ref(mname)
        models_dir = self._resolve_target_models_dir(settings)
        blobs_dir = os.path.join(models_dir, "blobs")
        manifest_file = os.path.join(models_dir, "manifests", registry, namespace, repo, tag)
        os.makedirs(blobs_dir, exist_ok=True)
        os.makedirs(os.path.dirname(manifest_file), exist_ok=True)

        if progress_cb:
            progress_cb(0, 0, f"{mname}: đang lấy thông tin manifest từ {registry}...")

        raw_manifest, manifest_obj, bearer_token = self._fetch_registry_manifest(
            registry, namespace, repo, tag, settings
        )

        # Deduplicate config + all layers while preserving order
        raw_items: List[Dict[str, Any]] = []
        cfg_obj = manifest_obj.get("config")
        if isinstance(cfg_obj, dict) and cfg_obj.get("digest"):
            raw_items.append(cfg_obj)
        for lay in manifest_obj.get("layers") or []:
            if isinstance(lay, dict) and lay.get("digest"):
                raw_items.append(lay)

        layers: List[Tuple[str, int]] = []
        seen_digests = set()
        for it in raw_items:
            dg = str(it.get("digest") or "").strip()
            sz = int(it.get("size") or 0)
            if dg and dg not in seen_digests:
                seen_digests.add(dg)
                layers.append((dg, sz))

        if not layers:
            raise ValueError(f"Manifest của '{mname}' không chứa layer dữ liệu hợp lệ.")

        total_model_bytes = sum(sz for _, sz in layers if sz > 0)
        chunk_sz = max(1024 * 1024, int(slice_bytes or CHUNK_SLICE_BYTES))

        def _calc_completed_prior(cur_digest: str) -> int:
            acc = 0
            for dg, sz in layers:
                if dg == cur_digest:
                    continue
                fp = os.path.join(blobs_dir, dg.replace(":", "-"))
                if os.path.isfile(fp):
                    acc += os.path.getsize(fp)
            return acc

        def _persist_chunk_state(
            cur_digest: str,
            cur_part_path: str,
            prior_bytes: int,
            cur_offset: int,
            status_txt: str,
            interrupted: bool = False,
            err_msg: str = "",
        ) -> None:
            st = self.load_download_state()
            st["model_pull"] = {
                "model": mname,
                "base_url": base_url,
                "status": status_txt,
                "completed": prior_bytes + cur_offset,
                "completed_prior_layers": prior_bytes,
                "active_digest": cur_digest,
                "active_part_path": cur_part_path,
                "total": total_model_bytes,
                "interrupted": interrupted,
                "updated_at": time.strftime("%H:%M:%S"),
                "last_error": err_msg,
            }
            self.save_download_state(st)

        last_save_t = 0.0
        for layer_idx, (digest, expected_size) in enumerate(layers, start=1):
            if cancel_event and cancel_event.is_set():
                raise TransferCancelledError(f"Đã hủy tải model '{mname}'.")

            short_dg = digest.split(":")[-1][:12]
            final_path = os.path.join(blobs_dir, digest.replace(":", "-"))
            part_path = final_path + ".studio_part"
            prior_bytes = _calc_completed_prior(digest)

            # Skip already-complete layer on disk!
            if os.path.isfile(final_path):
                f_sz = os.path.getsize(final_path)
                if expected_size <= 0 or f_sz == expected_size:
                    if progress_cb and total_model_bytes > 0:
                        done_now = prior_bytes + f_sz
                        mb_c = done_now / (1024 * 1024)
                        mb_t = total_model_bytes / (1024 * 1024)
                        pct = min(100, int((done_now / total_model_bytes) * 100))
                        progress_cb(
                            int(done_now / 1024),
                            int(total_model_bytes / 1024),
                            f"{mname}: đã có sẵn layer {short_dg} ({mb_c:.1f} / {mb_t:.1f} MB — {pct}%)",
                        )
                    continue

            offset = os.path.getsize(part_path) if os.path.isfile(part_path) else 0
            if expected_size > 0 and offset > expected_size:
                try:
                    os.remove(part_path)
                except Exception:
                    pass
                offset = 0

            blob_url = f"https://{registry}/v2/{namespace}/{repo}/blobs/{digest}"
            slice_num = (offset // chunk_sz) + 1
            total_slices = max(1, (expected_size + chunk_sz - 1) // chunk_sz) if expected_size > 0 else 1

            while expected_size == 0 or offset < expected_size:
                if cancel_event and cancel_event.is_set():
                    raise TransferCancelledError(f"Đã hủy tải model '{mname}'.")

                end_byte = min(offset + chunk_sz - 1, expected_size - 1) if expected_size > 0 else -1
                slice_num = (offset // chunk_sz) + 1
                slice_ok = False
                last_err = None

                for retry_i in range(1, 7):
                    if cancel_event and cancel_event.is_set():
                        raise TransferCancelledError(f"Đã hủy tải model '{mname}'.")

                    # Refresh offset from real disk size before each slice attempt
                    offset = os.path.getsize(part_path) if os.path.isfile(part_path) else 0
                    if expected_size > 0 and offset >= expected_size:
                        slice_ok = True
                        break
                    end_byte = min(offset + chunk_sz - 1, expected_size - 1) if expected_size > 0 else -1

                    headers = {
                        "Accept": "application/octet-stream",
                        "User-Agent": f"PersonalAIStudio/{APP_VERSION}",
                    }
                    if bearer_token:
                        headers["Authorization"] = f"Bearer {bearer_token}"
                    if expected_size > 0:
                        headers["Range"] = f"bytes={offset}-{end_byte}"

                    req = urllib.request.Request(blob_url, headers=headers, method="GET")
                    t_slice = time.monotonic()
                    slice_read = 0
                    try:
                        resp = _open_url(req, settings, timeout=45)
                        self._set_active_resp(resp)
                        try:
                            status_code = int(getattr(resp, "status", 200) or 200)
                            if status_code == 200 and offset > 0:
                                raise ConnectionError("Máy chủ không hỗ trợ HTTP Range (trả về 200 thay vì 206).")
                            open_mode = "ab" if (offset > 0 and status_code == 206) else "wb"
                            if open_mode == "wb":
                                offset = 0

                            expected_slice_len = (end_byte - offset + 1) if (expected_size > 0 and status_code == 206) else None
                            with open(part_path, open_mode) as out_f:
                                while True:
                                    if cancel_event and cancel_event.is_set():
                                        raise TransferCancelledError(f"Đã hủy tải model '{mname}'.")
                                    blk = resp.read(262144)
                                    if not blk:
                                        break
                                    if expected_slice_len is not None and slice_read + len(blk) > expected_slice_len:
                                        blk = blk[: expected_slice_len - slice_read]
                                    if blk:
                                        out_f.write(blk)
                                        slice_read += len(blk)
                                        offset += len(blk)
                                    if slice_read % (1024 * 1024) < 262144:
                                        out_f.flush()

                                    now_t = time.monotonic()
                                    if now_t - last_save_t >= 0.7:
                                        last_save_t = now_t
                                        _persist_chunk_state(
                                            digest, part_path, prior_bytes, offset,
                                            f"pulling {short_dg} (mảnh {slice_num}/{total_slices})",
                                            interrupted=False,
                                        )
                                    if progress_cb and total_model_bytes > 0:
                                        done_now = prior_bytes + offset
                                        mb_c = done_now / (1024 * 1024)
                                        mb_t = total_model_bytes / (1024 * 1024)
                                        pct = min(100, int((done_now / total_model_bytes) * 100))
                                        dt_s = max(0.05, now_t - t_slice)
                                        spd = (slice_read / (1024 * 1024)) / dt_s
                                        progress_cb(
                                            int(done_now / 1024),
                                            int(total_model_bytes / 1024),
                                            f"{mname}: tải mảnh {slice_num}/{total_slices} — {mb_c:.1f} / {mb_t:.1f} MB ({pct}% • {spd:.1f} MB/s)",
                                        )
                                    if expected_slice_len is not None and slice_read >= expected_slice_len:
                                        break
                                out_f.flush()
                        finally:
                            self._set_active_resp(None)
                            try:
                                resp.close()
                            except Exception:
                                pass

                        if expected_size == 0:
                            slice_ok = True
                            break
                        if slice_read > 0:
                            slice_ok = True
                            _persist_chunk_state(
                                digest, part_path, prior_bytes, offset,
                                f"pulling {short_dg} (mảnh {slice_num}/{total_slices})",
                                interrupted=False,
                            )
                            break
                        raise ConnectionError("Mảnh tải về rỗng (0 bytes).")
                    except TransferCancelledError:
                        raise
                    except urllib.error.HTTPError as he:
                        last_err = he
                        if he.code == 401:
                            # Refresh expired OCI bearer token automatically
                            www_auth = str(he.headers.get("WWW-Authenticate") or "")
                            new_tok = self._fetch_oci_bearer_token(www_auth, settings)
                            if new_tok:
                                bearer_token = new_tok
                        elif he.code == 416:
                            # Range Not Satisfiable -> already reached end of blob
                            slice_ok = True
                            break
                    except Exception as exc:
                        last_err = exc

                    # Transient drop on this 16 MB slice -> wait briefly and retry ONLY from exact saved byte offset!
                    _persist_chunk_state(
                        digest, part_path, prior_bytes, os.path.getsize(part_path) if os.path.isfile(part_path) else offset,
                        f"tạm ngắt mảnh {slice_num}/{total_slices} — thử lại ({retry_i}/6)",
                        interrupted=True,
                        err_msg=str(last_err or ""),
                    )
                    if progress_cb and total_model_bytes > 0:
                        cur_disk = prior_bytes + (os.path.getsize(part_path) if os.path.isfile(part_path) else offset)
                        mb_c = cur_disk / (1024 * 1024)
                        mb_t = total_model_bytes / (1024 * 1024)
                        pct = min(100, int((cur_disk / total_model_bytes) * 100))
                        progress_cb(
                            int(cur_disk / 1024),
                            int(total_model_bytes / 1024),
                            f"{mname}: rớt mạng ở {mb_c:.1f}/{mb_t:.1f} MB ({pct}%) — giữ nguyên dữ liệu, thử lại mảnh {slice_num} ({retry_i}/6)...",
                        )
                    wait_s = min(6, retry_i * 2)
                    for _w in range(wait_s * 5):
                        if cancel_event and cancel_event.is_set():
                            raise TransferCancelledError(f"Đã hủy tải model '{mname}'.")
                        time.sleep(0.2)

                if not slice_ok:
                    cur_disk = prior_bytes + (os.path.getsize(part_path) if os.path.isfile(part_path) else offset)
                    mb_c = cur_disk / (1024 * 1024)
                    mb_t = total_model_bytes / (1024 * 1024)
                    raise ConnectionError(
                        f"Mạng ngắt kết nối khi tải '{mname}' tại mốc {mb_c:.1f} / {mb_t:.1f} MB "
                        f"(đã lưu an toàn trên ổ đĩa — KHÔNG mất dữ liệu): {last_err}"
                    )
                if expected_size == 0:
                    break

            # Verify SHA-256 of completed blob before moving into Ollama blobs/
            if progress_cb and total_model_bytes > 0:
                done_now = prior_bytes + (os.path.getsize(part_path) if os.path.isfile(part_path) else 0)
                progress_cb(
                    int(done_now / 1024),
                    int(total_model_bytes / 1024),
                    f"{mname}: đang xác minh mã SHA-256 cho layer {short_dg} ({layer_idx}/{len(layers)})...",
                )
            if not self._verify_file_sha256(part_path, digest, cancel_event=cancel_event):
                try:
                    os.remove(part_path)
                except Exception:
                    pass
                raise ConnectionError(
                    f"Lỗi kiểm tra SHA-256 ở layer {short_dg} (gói tin bị lỗi đường truyền). Hãy bấm Resume để tải lại layer này."
                )
            os.replace(part_path, final_path)

        # Atomically write Ollama manifest JSON so `ollama list` & `/api/tags` recognize the model immediately!
        tmp_mf = manifest_file + ".tmp"
        with open(tmp_mf, "wb") as mf:
            mf.write(raw_manifest)
        os.replace(tmp_mf, manifest_file)

        self.clear_download_state("model_pull")
        if progress_cb and total_model_bytes > 0:
            mb_t = total_model_bytes / (1024 * 1024)
            progress_cb(
                int(total_model_bytes / 1024),
                int(total_model_bytes / 1024),
                f"{mname}: hoàn tất tải {mb_t:.1f} MB & xác minh SHA-256!",
            )
        return {"model": mname, "status": "success", "method": "chunked_16mb_resumable"}

    def _pull_model_via_api(
        self,
        base_url: str,
        model_name: str,
        progress_cb: Optional[Callable[[int, int, str], None]] = None,
        cancel_event: Optional[threading.Event] = None,
    ) -> Dict[str, Any]:
        """Fallback pull via Ollama's native POST /api/pull endpoint (used for private/custom registries)."""
        mname = (model_name or "").strip()
        url = (base_url or "http://localhost:11434").strip().rstrip("/")
        payload = json.dumps({"name": mname, "stream": True}).encode("utf-8")
        last_status = ""
        last_completed = 0
        last_total = 0

        prev_st = (self.load_download_state().get("model_pull") or {})
        if prev_st.get("model") == mname:
            last_completed = int(prev_st.get("completed") or 0)
            last_total = int(prev_st.get("total") or 0)
            last_status = str(prev_st.get("status") or "")

        def _persist_pull(interrupted: bool = False, err_msg: str = "") -> None:
            st = self.load_download_state()
            st["model_pull"] = {
                "model": mname,
                "base_url": url,
                "status": last_status,
                "completed": last_completed,
                "total": last_total,
                "interrupted": interrupted,
                "updated_at": time.strftime("%H:%M:%S"),
                "last_error": err_msg,
            }
            self.save_download_state(st)

        if cancel_event and cancel_event.is_set():
            self.clear_download_state("model_pull")
            raise TransferCancelledError(f"Đã hủy tải model '{mname}'.")

        req = urllib.request.Request(
            f"{url}/api/pull",
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        finished_clean = False
        last_save_t = 0.0
        try:
            resp = urllib.request.urlopen(req, timeout=180)
            self._set_active_resp(resp)
            try:
                for raw_line in resp:
                    if cancel_event and cancel_event.is_set():
                        raise TransferCancelledError(f"Đã hủy tải model '{mname}'.")
                    line = raw_line.decode("utf-8", errors="replace").strip()
                    if not line:
                        continue
                    try:
                        ev = json.loads(line)
                    except Exception:
                        continue
                    if ev.get("error"):
                        raise ConnectionError(str(ev["error"]))
                    status = str(ev.get("status", "") or "")
                    if status:
                        last_status = status
                    if ev.get("total") is not None:
                        ev_tot = int(ev.get("total") or 0)
                        ev_comp = int(ev.get("completed") or 0)
                        if ev_tot > 0:
                            last_total = ev_tot
                            last_completed = ev_comp

                    now_t = time.monotonic()
                    if now_t - last_save_t >= 0.6:
                        last_save_t = now_t
                        _persist_pull(interrupted=False)

                    if progress_cb:
                        if last_total > 0:
                            mb_c = last_completed / (1024 * 1024)
                            mb_t = last_total / (1024 * 1024)
                            pct = min(100, int((last_completed / last_total) * 100))
                            progress_cb(
                                int(last_completed / 1024),
                                int(last_total / 1024),
                                f"{mname}: {last_status} ({mb_c:.1f} / {mb_t:.1f} MB — {pct}%)",
                            )
                        else:
                            progress_cb(0, 0, f"{mname}: {last_status}")

                    if last_status.lower() == "success":
                        finished_clean = True
            finally:
                self._set_active_resp(None)
                try:
                    resp.close()
                except Exception:
                    pass

            if not finished_clean:
                raise ConnectionError("Luồng tải model bị ngắt trước khi hoàn tất.")
        except TransferCancelledError:
            self.clear_download_state("model_pull")
            raise
        except Exception as exc:
            if cancel_event and cancel_event.is_set():
                self.clear_download_state("model_pull")
                raise TransferCancelledError(f"Đã hủy tải model '{mname}'.")
            _persist_pull(interrupted=True, err_msg=str(exc))
            mb_c = last_completed / (1024 * 1024)
            mb_t = last_total / (1024 * 1024)
            sz_txt = f" ({mb_c:.1f} / {mb_t:.1f} MB)" if last_total > 0 else (f" ({mb_c:.1f} MB)" if mb_c > 0 else "")
            raise ConnectionError(f"Mạng yếu/mất kết nối khi tải '{mname}'{sz_txt}: {exc}") from exc

        self.clear_download_state("model_pull")
        return {"model": mname, "status": last_status or "success", "method": "ollama_api"}

    def pull_model(
        self,
        base_url: str,
        model_name: str,
        progress_cb: Optional[Callable[[int, int, str], None]] = None,
        cancel_event: Optional[threading.Event] = None,
        settings: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """
        Pull a model into local Ollama using our Anti-Reset 16 MB Chunked HTTP Range Downloader
        (immune to ~100 MB proxy/VPN/Cloudflare cutoffs), with automatic fallback to `/api/pull`
        for custom/local-only registries.
        """
        mname = (model_name or "").strip()
        if not mname:
            raise ValueError("Vui lòng nhập tên model Ollama cần tải (vd: qwen2.5:3b, qwen2.5-coder:3b).")

        if cancel_event and cancel_event.is_set():
            self.clear_download_state("model_pull")
            raise TransferCancelledError(f"Đã hủy tải model '{mname}'.")

        # Prefer direct 16 MB chunked resumable downloader for registry.ollama.ai / hf.co public models!
        registry, _ns, _repo, _tag = parse_ollama_model_ref(mname)
        use_direct = registry in ("registry.ollama.ai", "hf.co")
        if use_direct:
            try:
                return self._pull_model_direct_chunked(
                    model_name=mname,
                    settings=settings or {},
                    base_url=base_url,
                    progress_cb=progress_cb,
                    cancel_event=cancel_event,
                )
            except TransferCancelledError:
                self.cancel_and_cleanup_downloads(remove_part_file=True, settings=settings)
                raise
            except urllib.error.HTTPError as he:
                # 404 = model tag not found on registry; raise clear message instead of looping
                if he.code == 404:
                    self.clear_download_state("model_pull")
                    raise ValueError(f"Không tìm thấy model '{mname}' trên {registry} (HTTP 404). Kiểm tra lại tên model.")
                # Other non-network HTTP errors -> fallback to native /api/pull
                if he.code in (400, 403, 405):
                    return self._pull_model_via_api(base_url, mname, progress_cb=progress_cb, cancel_event=cancel_event)
                raise ConnectionError(f"Lỗi mạng/HTTP {he.code} khi tải '{mname}': {he.reason}") from he
            except ConnectionError:
                raise
            except Exception:
                # Unexpected manifest structure -> graceful fallback to native Ollama /api/pull
                pass

        return self._pull_model_via_api(base_url, mname, progress_cb=progress_cb, cancel_event=cancel_event)

    def get_loaded_models_ram_info(self, base_url: str = "http://localhost:11434", timeout: float = 2.0) -> List[Dict[str, Any]]:
        """Query Ollama /api/ps to inspect models currently resident in RAM/VRAM."""
        url = (base_url or "http://localhost:11434").strip().rstrip("/")
        try:
            req = urllib.request.Request(f"{url}/api/ps", method="GET")
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            out: List[Dict[str, Any]] = []
            for m in data.get("models") or []:
                sz = int(m.get("size") or 0)
                vram = int(m.get("size_vram") or 0)
                out.append({
                    "name": str(m.get("name") or "").strip(),
                    "size_gb": round(sz / (1024 ** 3), 2),
                    "vram_gb": round(vram / (1024 ** 3), 2),
                })
            return out
        except Exception:
            return []

    def unload_all_models(self, base_url: str = "http://localhost:11434", fallback_model: str = "") -> Dict[str, Any]:
        """Immediately unload all resident Ollama models from RAM (keep_alive=0) to free 2-4 GB RAM."""
        url = (base_url or "http://localhost:11434").strip().rstrip("/")
        loaded = self.get_loaded_models_ram_info(url, timeout=2.5)
        targets = [m["name"] for m in loaded if m.get("name")]
        freed_gb = round(sum(float(m.get("size_gb") or 0.0) for m in loaded), 2)
        if not targets and fallback_model:
            targets = [fallback_model]

        unloaded: List[str] = []
        for mname in targets:
            try:
                payload = json.dumps({"model": mname, "prompt": "", "keep_alive": 0, "stream": False}).encode("utf-8")
                req = urllib.request.Request(
                    f"{url}/api/generate",
                    data=payload,
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with urllib.request.urlopen(req, timeout=15) as resp:
                    resp.read()
                unloaded.append(mname)
            except Exception:
                continue
        return {"unloaded": unloaded, "freed_gb": freed_gb}

    def check_latest_ollama_release(self, settings: Dict[str, Any], base_url: str = "http://localhost:11434") -> Dict[str, Any]:
        """Check GitHub Releases of ollama/ollama to compare against the running/installed Ollama Engine."""
        running, cur_ver = self.check_server_status(base_url, timeout=1.5)
        req = urllib.request.Request(
            "https://api.github.com/repos/ollama/ollama/releases/latest",
            headers={
                "Accept": "application/vnd.github+json",
                "User-Agent": f"PersonalAIStudio/{APP_VERSION}",
            },
            method="GET",
        )
        with _open_url(req, settings, timeout=15) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        latest_tag = str(data.get("tag_name") or "").strip()
        latest_clean = latest_tag.lstrip("vV")
        dl_url = OLLAMA_WIN_ZIP_URL
        for a in data.get("assets") or []:
            if str(a.get("name") or "").lower() == "ollama-windows-amd64.zip":
                dl_url = str(a.get("browser_download_url") or OLLAMA_WIN_ZIP_URL)
                break
        from core.app_updater import is_newer_version
        has_upd = bool(latest_clean and (not cur_ver or is_newer_version(latest_clean, cur_ver)))
        return {
            "current_version": cur_ver or "Chưa chạy",
            "latest_version": latest_tag or latest_clean or "Unknown",
            "has_update": has_upd,
            "download_url": dl_url,
            "running": running,
        }

    def delete_model(self, base_url: str, model_name: str) -> None:
        mname = (model_name or "").strip()
        if not mname:
            return
        url = (base_url or "http://localhost:11434").strip().rstrip("/")
        payload = json.dumps({"name": mname}).encode("utf-8")
        req = urllib.request.Request(
            f"{url}/api/delete",
            data=payload,
            headers={"Content-Type": "application/json"},
            method="DELETE",
        )
        with urllib.request.urlopen(req, timeout=30) as resp:
            resp.read()

    def create_custom_model_from_kb(
        self,
        base_url: str,
        new_model_name: str,
        base_model: str,
        kb,
        progress_cb: Optional[Callable[[int, int, str], None]] = None,
    ) -> Dict[str, Any]:
        """Build a personalized Ollama model via POST /api/create embedding your Q&A knowledge rules."""
        target = (new_model_name or "").strip().lower().replace(" ", "-")
        base_m = (base_model or "").strip()
        if not target or not base_m:
            raise ValueError("Cần nhập Tên Model mới và Model nền (Base Model).")

        # Gather enabled Q&A rules from LocalKnowledgeBase
        qa_rules: List[str] = []
        with kb._connect() as conn:
            rows = conn.execute(
                """SELECT q.question, q.answer
                   FROM qa_pairs q JOIN documents d ON d.id = q.doc_id
                   WHERE d.enabled = 1 ORDER BY q.id LIMIT 40"""
            ).fetchall()
            for idx, r in enumerate(rows, start=1):
                qa_rules.append(f"{idx}. Q: {r['question']} -> A: {r['answer']}")

        sys_prompt = (
            "You are the user's Personal Offline AI Assistant inside Personal AI Studio, "
            "specialized in software coding, technical engineering, and maritime documentation.\n"
        )
        if qa_rules:
            sys_prompt += "\nAlways obey these verified custom Q&A rules from your owner:\n" + "\n".join(qa_rules)

        url = (base_url or "http://localhost:11434").strip().rstrip("/")
        payload = json.dumps({
            "model": target,
            "from": base_m,
            "system": sys_prompt,
            "parameters": {"temperature": 0.25},
            "stream": True,
        }).encode("utf-8")

        req = urllib.request.Request(
            f"{url}/api/create",
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        last_status = ""
        with urllib.request.urlopen(req, timeout=180) as resp:
            for raw_line in resp:
                line = raw_line.decode("utf-8", errors="replace").strip()
                if not line:
                    continue
                try:
                    ev = json.loads(line)
                except Exception:
                    continue
                if ev.get("error"):
                    raise RuntimeError(str(ev["error"]))
                last_status = str(ev.get("status", "") or "")
                if progress_cb:
                    progress_cb(0, 0, f"Đang tạo model '{target}': {last_status}")
        return {"model": target, "base_model": base_m, "qa_count": len(qa_rules), "status": last_status or "success"}
