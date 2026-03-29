"""
Input Processor — Multi-format lecture ingestion for RAG-Quiz System
Optimized for Windows with Deno, FFmpeg, and Whisper.
"""

import os
import re
import tempfile
import shutil
import subprocess
import yt_dlp as _ytdlp
from typing import Optional, Dict, List

# ── Optional imports — graceful fallback ──────────────────────────────────────

try:
    import fitz  # PyMuPDF
    _PDF_AVAILABLE = True
except ImportError:
    _PDF_AVAILABLE = False

try:
    import whisper as _whisper
    _WHISPER_AVAILABLE = True
except ImportError:
    _WHISPER_AVAILABLE = False

try:
    import ffmpeg as _ffmpeg
    _FFMPEG_AVAILABLE = True
except ImportError:
    _FFMPEG_AVAILABLE = False

try:
    import yt_dlp as _ytdlp
    _YTDLP_AVAILABLE = True
except ImportError:
    _YTDLP_AVAILABLE = False


# ══════════════════════════════════════════════════════════════════════════════
# WHISPER MODEL CACHE
# ══════════════════════════════════════════════════════════════════════════════

_whisper_model = None

def _get_whisper(model_size: str = "base"):
    global _whisper_model
    if _whisper_model is None and _WHISPER_AVAILABLE:
        print(f"[Whisper] Loading '{model_size}' model...")
        _whisper_model = _whisper.load_model(model_size)
        print(f"[Whisper] ✓ Model ready")
    return _whisper_model


def _format_timestamp(seconds: float) -> str:
    seconds = int(seconds)
    h = seconds // 3600
    m = (seconds % 3600) // 60
    s = seconds % 60
    return f"{h}:{m:02d}:{s:02d}" if h > 0 else f"{m}:{s:02d}"


# ══════════════════════════════════════════════════════════════════════════════
# PROCESSED RESULT CLASS
# ══════════════════════════════════════════════════════════════════════════════

class ProcessedInput:
    def __init__(
        self,
        text: str,
        source_type: str,
        title: Optional[str] = None,
        segments: Optional[List[dict]] = None,
        source_url: Optional[str] = None,
        duration: Optional[float] = None,
        pages: Optional[int] = None,
    ):
        self.text = text
        self.source_type = source_type  # text|pdf|audio|video|youtube
        self.title = title or "Untitled Lecture"
        self.segments = segments or []
        self.source_url = source_url
        self.duration = duration
        self.pages = pages

    def get_timestamp_for_text(self, search_text: str) -> Optional[str]:
        if not self.segments: return None
        search_words = set(search_text.lower().split())
        best_overlap, best_ts = 0, None

        for seg in self.segments:
            seg_words = set(seg.get("text", "").lower().split())
            overlap = len(search_words & seg_words)
            if overlap > best_overlap:
                best_overlap, best_ts = overlap, seg.get("start", 0)

        return _format_timestamp(best_ts) if (best_ts is not None and best_overlap >= 2) else None

    def to_dict(self) -> dict:
        return {
            "title": self.title,
            "text_length": len(self.text),
            "source_type": self.source_type,
            "source_url": self.source_url,
            "duration": self.duration,
            "pages": self.pages,
            "has_timestamps": len(self.segments) > 0,
        }


# ══════════════════════════════════════════════════════════════════════════════
# PROCESSORS
# ══════════════════════════════════════════════════════════════════════════════

def process_pdf(file_bytes: bytes, filename: str = "document.pdf") -> ProcessedInput:
    if not _PDF_AVAILABLE: raise RuntimeError("Install PyMuPDF: pip install pymupdf")
    pages_text = []
    doc = fitz.open(stream=file_bytes, filetype="pdf")
    for i, page in enumerate(doc):
        text = re.sub(r'\s+', ' ', page.get_text("text")).strip()
        if len(text) > 10: pages_text.append(f"[Page {i+1}] {text}")
    doc.close()
    return ProcessedInput(text="\n\n".join(pages_text), source_type="pdf", pages=len(pages_text), title=filename)

def process_audio(audio_bytes: bytes, filename: str = "audio.mp3") -> ProcessedInput:
    """
    Transcribes audio using Whisper and ensures segments are strings.
    """
    import whisper
    import io

    # 1. Load the model (use 'tiny' for faster demo, 'base' for better accuracy)
    model = whisper.load_model("base")
    
    # Write bytes to a temporary file because Whisper needs a path
    with tempfile.NamedTemporaryFile(delete=False, suffix=".mp3") as tmp:
        tmp.write(audio_bytes)
        tmp_path = tmp.name

    try:
        print(f"[Whisper] Processing {filename}...")
        result = model.transcribe(tmp_path)
        
        full_text = str(result["text"]).strip()
        segments = []

        # 2. THE CRITICAL FIX FOR THE "TUPLE" ERROR
        # Whisper segments can sometimes contain complex objects. 
        # We force them into the format our TextProcessor expects.
        for s in result.get("segments", []):
            segments.append({
                "start": float(s["start"]),
                "end":   float(s["end"]),
                "text":  str(s["text"]).strip() # Force string conversion here
            })

        print(f"[Whisper] ✓ Transcription complete: {len(segments)} segments")

        from input_processor import ProcessedInput
        return ProcessedInput(
            text=full_text,
            segments=segments,
            source_type="audio",
            duration=result.get("duration", 0)
        )

    finally:
        if os.path.exists(tmp_path):
            os.unlink(tmp_path)

def process_video(file_bytes: bytes, filename: str) -> ProcessedInput:
    """
    Extracts audio from an uploaded MP4 file and transcribes it.
    Bypasses the Windows 'tuple' concatenation bug.
    """
    import uuid
    
    # 1. Create a clean, unique string for the filename
    temp_id = str(uuid.uuid4())[:8]
    temp_dir = tempfile.gettempdir()
    
    # We use absolute string paths to avoid the Windows path-merging error
    video_path = os.path.join(temp_dir, f"input_{temp_id}.mp4")
    audio_path = os.path.join(temp_dir, f"output_{temp_id}.mp3")

    # 2. Save the uploaded bytes to a physical file
    with open(video_path, "wb") as f:
        f.write(file_bytes)

    try:
        # 3. Use FFmpeg to extract audio
        # We use a direct list of strings for the command
        import subprocess
        cmd = [
            'ffmpeg', '-y', 
            '-i', str(video_path), 
            '-vn', 
            '-acodec', 'libmp3lame', 
            str(audio_path)
        ]
        
        print(f"[Video] Extracting audio: {filename} -> {audio_path}")
        subprocess.run(cmd, check=True, capture_output=True)

        # 4. Read the resulting MP3
        with open(audio_path, "rb") as f:
            audio_bytes = f.read()

        # 5. Send to your fixed Whisper processor
        res = process_audio(audio_bytes, filename)
        res.source_type = "video"
        res.title = filename
        
        return res

    except Exception as e:
        print(f"⚠ Video Processing Error: {e}")
        raise RuntimeError(f"Video ingestion failed: {e}")

    finally:
        # 6. Cleanup both temp files
        for p in [video_path, audio_path]:
            if os.path.exists(p):
                try: os.unlink(p)
                except: pass

def process_youtube(url: str) -> ProcessedInput:
    import yt_dlp
    import uuid
    
    # 1. Force a clean URL
    clean_url = url.split('&list=') if '&list=' in url else url
    
    # 2. Generate a random temporary filename to avoid ANY path concatenation logic
    temp_id = str(uuid.uuid4())[:8]
    temp_dir = tempfile.gettempdir()
    # Hard-coded absolute path string
    final_mp3_path = os.path.join(temp_dir, f"yt_{temp_id}.mp3")

    ydl_opts = {
        'format': 'bestaudio/best',
        'noplaylist': True,
        'nocheckcertificate': True,
        'quiet': False,
        'no_warnings': True,
        # WE SPECIFY THE EXACT EXTENSION IN THE TEMPLATE TO BYPASS THE BUG
        'outtmpl': os.path.join(temp_dir, f"yt_{temp_id}.%(ext)s"),
        'postprocessors': [{
            'key': 'FFmpegExtractAudio',
            'preferredcodec': 'mp3',
        }],
    }

    print(f"[YouTube] Starting Ingestion: {clean_url}")
    
    try:
        with yt_dlp.YoutubeDL(ydl_opts) as ydl:
            # Plan B: Just the basics. No Deno, No Impersonate. 
            # This is what worked in your terminal logs.
            info = ydl.extract_info(clean_url, download=True)
            title = info.get('title', 'YouTube Video')

            # Verification: Ensure FFmpeg actually made the file
            if not os.path.exists(final_mp3_path):
                # If it used the original ID instead of our UUID
                video_id = info.get('id')
                final_mp3_path = os.path.join(temp_dir, f"{video_id}.mp3")

            # 3. Read the file into memory
            with open(final_mp3_path, "rb") as f:
                audio_bytes = f.read()

            # 4. Pass to Whisper (process_audio function)
            print(f"[Whisper] Transcribing: {title}...")
            res = process_audio(audio_bytes, f"yt_{temp_id}.mp3")
            
            res.source_type = "youtube"
            res.source_url = clean_url
            res.title = title

            # 5. Cleanup temp files
            if os.path.exists(final_mp3_path):
                os.unlink(final_mp3_path)
                
            return res

    except Exception as e:
        print(f"⚠ YouTube Critical Error: {e}")
        raise RuntimeError(f"YouTube ingestion failed: {e}")

def process_input(source_type: str, **kwargs) -> ProcessedInput:
    handlers = {
        "text": lambda: ProcessedInput(text=kwargs.get("text"), source_type="text"),
        "pdf": lambda: process_pdf(kwargs.get("file_bytes"), kwargs.get("filename")),
        "audio": lambda: process_audio(kwargs.get("file_bytes"), kwargs.get("filename")),
        "video": lambda: process_video(kwargs.get("file_bytes"), kwargs.get("filename")),
        "youtube": lambda: process_youtube(kwargs.get("url"))
    }
    if source_type not in handlers: raise ValueError(f"Invalid source: {source_type}")
    return handlers[source_type]()

def check_availability():
    return {
        "ffmpeg": shutil.which("ffmpeg") is not None,
        "deno": shutil.which("deno") is not None,
        "whisper": _WHISPER_AVAILABLE,
        "yt-dlp": _YTDLP_AVAILABLE
    }