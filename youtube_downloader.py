"""Téléchargement audio sécurisé (YouTube & YouTube Music) avec mise en cache locale."""

from __future__ import annotations

import json
import os
import re
import shutil
import tempfile
import time
import urllib.parse
from dataclasses import dataclass
from typing import Callable

CACHE_DIR = os.path.join(tempfile.gettempdir(), "bf_youtube_audio_cache")
ALLOWED_YOUTUBE_HOSTS = frozenset({
    "youtube.com",
    "www.youtube.com",
    "m.youtube.com",
    "music.youtube.com",
    "youtu.be",
    "www.youtu.be",
})
VIDEO_ID_RE = re.compile(r"^[A-Za-z0-9_-]{11}$")
MAX_DURATION_SEC = 20 * 60
MAX_FILESIZE_BYTES = 150 * 2**20
_MAX_URL_LENGTH = 2048
_TEMP_DOWNLOAD_SUFFIXES = (".part", ".ytdl", ".tmp", ".json")


class YouTubeError(Exception):
    http_status: int = 400


class InvalidYouTubeUrlError(YouTubeError):
    http_status: int = 400


class YouTubeDownloadError(YouTubeError):
    def __init__(self, message: str, http_status: int = 422):
        super().__init__(message)
        self.http_status = http_status


@dataclass
class YouTubeDownload:
    audio_path: str
    title: str
    video_id: str
    url: str
    duration_sec: float | None = None
    cached: bool = False


def _coerce_youtube_url(raw_url: str) -> str:
    url = raw_url.strip()
    if "://" not in url:
        lower = url.lower()
        for host in ALLOWED_YOUTUBE_HOSTS:
            if lower == host or lower.startswith(host + "/"):
                return f"https://{url}"
    return url


def is_youtube_url(text: str) -> bool:
    """Indique si `text` ressemble à une URL YouTube / YouTube Music."""
    if not isinstance(text, str):
        return False
    cleaned = text.strip()
    if not cleaned or len(cleaned) > _MAX_URL_LENGTH or any(ord(c) < 32 or ord(c) == 127 or c.isspace() for c in cleaned):
        return False
    parsed = urllib.parse.urlparse(_coerce_youtube_url(cleaned))
    if parsed.scheme not in ("http", "https"):
        return False
    return (parsed.hostname or "").lower() in ALLOWED_YOUTUBE_HOSTS


def normalize_youtube_url(raw_url: str) -> tuple[str, str]:
    """
    Valide un lien YouTube ou YouTube Music et retourne `(canonical_url, video_id)`.
    Supprime les paramètres de playlist (`list=`, `si=`, `t=`) pour ne traiter qu'un seul titre.
    """
    if not isinstance(raw_url, str):
        raise InvalidYouTubeUrlError("Lien YouTube invalide.")
    cleaned = raw_url.strip()
    if not cleaned:
        raise InvalidYouTubeUrlError("Veuillez coller un lien YouTube ou YouTube Music.")
    if len(cleaned) > _MAX_URL_LENGTH:
        raise InvalidYouTubeUrlError("Lien YouTube trop long.")
    if any(ord(c) < 32 or ord(c) == 127 or c.isspace() for c in cleaned):
        raise InvalidYouTubeUrlError("Lien YouTube invalide (caractères non autorisés).")

    parsed = urllib.parse.urlparse(_coerce_youtube_url(cleaned))
    host = (parsed.hostname or "").lower()
    if parsed.scheme not in ("http", "https") or parsed.username or parsed.password or host not in ALLOWED_YOUTUBE_HOSTS:
        raise InvalidYouTubeUrlError(
            "Lien non reconnu : utilisez un lien YouTube (youtube.com, youtu.be) ou YouTube Music (music.youtube.com)."
        )

    segments = [seg for seg in parsed.path.split("/") if seg]
    params = urllib.parse.parse_qs(parsed.query)
    video_id = ""

    if host in ("youtu.be", "www.youtu.be"):
        video_id = segments[0] if segments else ""
    else:
        if segments and segments[0] == "playlist" and "v" not in params:
            raise InvalidYouTubeUrlError(
                "Les playlists ne sont pas prises en charge : collez le lien d'un morceau ou d'une vidéo précise."
            )
        path_norm = parsed.path.rstrip("/")
        if path_norm == "/watch":
            video_id = params.get("v", [""])[0]
        elif len(segments) >= 2 and segments[0] in ("shorts", "embed", "live", "v"):
            video_id = segments[1]
        elif not segments and "v" in params:
            video_id = params.get("v", [""])[0]

    if not VIDEO_ID_RE.fullmatch(video_id):
        raise InvalidYouTubeUrlError("Lien YouTube invalide : identifiant de vidéo introuvable.")

    if host == "music.youtube.com":
        canonical_url = f"https://music.youtube.com/watch?v={video_id}"
    else:
        canonical_url = f"https://www.youtube.com/watch?v={video_id}"
    return canonical_url, video_id


def extract_video_id(raw_url: str) -> str | None:
    """Retourne l'identifiant vidéo YouTube (11 caractères) ou None si le lien est invalide."""
    try:
        _, video_id = normalize_youtube_url(raw_url)
        return video_id
    except InvalidYouTubeUrlError:
        return None


def _clean_text(value: object) -> str:
    if not isinstance(value, str):
        return ""
    return re.sub(r"\s+", " ", value).strip()


def _build_title(info: dict, fallback: str) -> str:
    artist = _clean_text(info.get("artist"))
    track = _clean_text(info.get("track"))
    if artist and track:
        title = track if artist.lower() in track.lower() else f"{artist} — {track}"
    else:
        title = _clean_text(info.get("title")) or fallback
    return title[:140].rstrip()


def _load_cached(entry_dir: str, video_id: str, canonical_url: str) -> YouTubeDownload | None:
    meta_path = os.path.join(entry_dir, "meta.json")
    if not os.path.isfile(meta_path):
        return None
    try:
        with open(meta_path, encoding="utf-8") as f:
            meta = json.load(f)
        filename = os.path.basename(str(meta.get("filename", "")))
        if not filename:
            return None
        audio_path = os.path.join(entry_dir, filename)
        if not os.path.isfile(audio_path) or os.path.getsize(audio_path) <= 0:
            return None
        duration = meta.get("duration_sec")
        return YouTubeDownload(
            audio_path=audio_path,
            title=_clean_text(meta.get("title")) or video_id,
            video_id=video_id,
            url=canonical_url,
            duration_sec=float(duration) if isinstance(duration, (int, float)) else None,
            cached=True,
        )
    except (OSError, ValueError, TypeError):
        return None


def _resolve_downloaded_file(ydl, result: object, tmp_dir: str) -> str | None:
    candidates: list[str] = []
    if isinstance(result, dict):
        for item in result.get("requested_downloads") or ():
            if isinstance(item, dict) and item.get("filepath"):
                candidates.append(str(item["filepath"]))
        if result.get("filepath"):
            candidates.append(str(result["filepath"]))
        try:
            prepared = ydl.prepare_filename(result)
            if prepared:
                candidates.append(str(prepared))
        except Exception:
            pass

    for cand in candidates:
        if os.path.isfile(cand) and os.path.getsize(cand) > 0:
            return cand

    for name in sorted(os.listdir(tmp_dir)):
        if name.endswith(_TEMP_DOWNLOAD_SUFFIXES):
            continue
        cand = os.path.join(tmp_dir, name)
        if os.path.isfile(cand) and os.path.getsize(cand) > 0:
            return cand
    return None


def _format_download_error(exc: Exception) -> str:
    msg = _clean_text(str(exc))
    lower = msg.lower()
    if "larger than max-filesize" in lower or "max_filesize" in lower:
        return "Le flux audio dépasse la taille maximale autorisée."
    if "private video" in lower or "this video is private" in lower:
        return "Cette vidéo YouTube est privée et ne peut pas être téléchargée."
    if "sign in" in lower or "age" in lower or "cookies" in lower:
        return "Cette vidéo nécessite une connexion ou une confirmation d'âge sur YouTube."
    if "video unavailable" in lower or "not available" in lower:
        return "Vidéo YouTube introuvable ou indisponible."
    if "timed out" in lower or "connection" in lower or "failed to resolve" in lower or "unable to download" in lower:
        return "Impossible de joindre YouTube : vérifiez votre connexion Internet."
    if msg.startswith("ERROR:"):
        msg = msg[6:].strip()
    return f"Téléchargement YouTube impossible : {msg[:220]}" if msg else "Téléchargement YouTube impossible."


def download_youtube_audio(
    raw_url: str,
    *,
    progress: Callable[[str], None] | None = None,
    cache_dir: str = CACHE_DIR,
    force_recompute: bool = False,
    max_duration_sec: int = MAX_DURATION_SEC,
    max_filesize_bytes: int = MAX_FILESIZE_BYTES,
) -> YouTubeDownload:
    """
    Télécharge la piste audio d'un titre YouTube / YouTube Music dans `cache_dir`
    (ou réutilise le cache existant) et retourne un `YouTubeDownload`.
    """
    canonical_url, video_id = normalize_youtube_url(raw_url)
    report = progress or (lambda _msg: None)
    entry_dir = os.path.join(cache_dir, video_id)

    if not force_recompute:
        cached = _load_cached(entry_dir, video_id, canonical_url)
        if cached is not None:
            report("Audio récupéré depuis le cache YouTube")
            return cached

    try:
        import yt_dlp
    except ImportError as exc:
        raise YouTubeDownloadError(
            "Le module yt-dlp n'est pas installé (.venv/bin/pip install yt-dlp).",
            http_status=503,
        ) from exc

    os.makedirs(cache_dir, exist_ok=True)
    last_pct = -10
    last_ts = 0.0

    def _on_progress(status_dict: dict) -> None:
        nonlocal last_pct, last_ts
        status = status_dict.get("status")
        if status == "downloading":
            downloaded = status_dict.get("downloaded_bytes") or 0
            total = status_dict.get("total_bytes") or status_dict.get("total_bytes_estimate") or 0
            now = time.monotonic()
            if total > 0:
                pct = max(0, min(100, int(downloaded * 100 / total)))
                if pct - last_pct >= 5 or now - last_ts >= 0.5:
                    last_pct = pct
                    last_ts = now
                    report(f"Téléchargement YouTube ({pct} %)")
            elif now - last_ts >= 0.8:
                last_ts = now
                mb = downloaded / (1024 * 1024)
                report(f"Téléchargement YouTube ({mb:.1f} Mo)")
        elif status == "finished":
            report("Téléchargement terminé")

    with tempfile.TemporaryDirectory(dir=cache_dir, prefix=f".tmp_{video_id}_") as tmp_dir:
        ydl_opts: dict = {
            "format": "bestaudio[ext=m4a]/bestaudio[ext=webm]/bestaudio/best",
            "noplaylist": True,
            "outtmpl": os.path.join(tmp_dir, "audio.%(ext)s"),
            "quiet": True,
            "no_warnings": True,
            "noprogress": True,
            "socket_timeout": 20,
            "retries": 2,
            "max_filesize": max_filesize_bytes,
            "progress_hooks": [_on_progress],
        }
        if shutil.which("node"):
            ydl_opts["js_runtimes"] = {"node": {}}

        yt_errors = (OSError,)
        ydl_utils = getattr(yt_dlp, "utils", None)
        for err_name in ("DownloadError", "ExtractorError"):
            err_cls = getattr(ydl_utils, err_name, None)
            if isinstance(err_cls, type) and issubclass(err_cls, BaseException):
                yt_errors = yt_errors + (err_cls,)

        try:
            with yt_dlp.YoutubeDL(ydl_opts) as ydl:
                report("Récupération des informations YouTube")
                info = ydl.extract_info(canonical_url, download=False)
                if not isinstance(info, dict):
                    raise YouTubeDownloadError("Impossible de lire les métadonnées de cette vidéo.")
                if info.get("is_live"):
                    raise YouTubeDownloadError("Les diffusions en direct ne peuvent pas être analysées.")

                duration = info.get("duration")
                if isinstance(duration, (int, float)) and duration > max_duration_sec:
                    mins = max(1, int(round(duration / 60)))
                    max_mins = max(1, int(max_duration_sec // 60))
                    raise YouTubeDownloadError(
                        f"Morceau trop long ({mins} min ; maximum {max_mins} min)."
                    )

                filesize = info.get("filesize") or info.get("filesize_approx")
                if isinstance(filesize, (int, float)) and filesize > max_filesize_bytes:
                    max_mb = max(1, int(max_filesize_bytes // (1024 * 1024)))
                    raise YouTubeDownloadError(
                        f"Fichier audio trop volumineux (maximum {max_mb} Mo)."
                    )

                title = _build_title(info, video_id)
                report(f"Téléchargement de « {title} »")
                result = ydl.process_ie_result(info, download=True)
                downloaded_path = _resolve_downloaded_file(ydl, result, tmp_dir)
                if not downloaded_path:
                    raise YouTubeDownloadError("Aucun flux audio téléchargé depuis ce lien.")
        except YouTubeError:
            raise
        except yt_errors as exc:
            raise YouTubeDownloadError(_format_download_error(exc)) from exc

        os.makedirs(entry_dir, exist_ok=True)
        _, ext = os.path.splitext(downloaded_path)
        ext = ext if re.fullmatch(r"\.[A-Za-z0-9]{1,8}", ext or "") else ".m4a"
        target_name = f"audio{ext.lower()}"
        target_path = os.path.join(entry_dir, target_name)

        for existing in os.listdir(entry_dir):
            if existing.startswith("audio.") and existing != target_name:
                try:
                    os.remove(os.path.join(entry_dir, existing))
                except OSError:
                    pass

        shutil.move(downloaded_path, target_path)
        duration_sec = float(duration) if isinstance(duration, (int, float)) else None
        meta_payload = {
            "video_id": video_id,
            "url": canonical_url,
            "title": title,
            "filename": target_name,
            "duration_sec": duration_sec,
        }
        tmp_meta = os.path.join(entry_dir, "meta.json.tmp")
        meta_path = os.path.join(entry_dir, "meta.json")
        with open(tmp_meta, "w", encoding="utf-8") as f:
            json.dump(meta_payload, f, ensure_ascii=False)
        os.replace(tmp_meta, meta_path)

    return YouTubeDownload(
        audio_path=target_path,
        title=title,
        video_id=video_id,
        url=canonical_url,
        duration_sec=duration_sec,
        cached=False,
    )
