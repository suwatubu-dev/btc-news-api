import asyncio
import shutil
import subprocess
import tempfile
import time
import urllib.parse
import uuid
from pathlib import Path
from typing import Optional

import edge_tts
import httpx
from fastapi import BackgroundTasks, FastAPI, HTTPException, Request, Response
from fastapi.responses import FileResponse, JSONResponse
from gtts import gTTS
from PIL import Image, ImageDraw, ImageFilter
from pydantic import BaseModel

app = FastAPI(title="BTC News API - Multiscene Video", version="2.3.0")

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
FFMPEG_TIMEOUT = 180  # วินาทีต่อคลิป
TTS_TIMEOUT = 60  # วินาทีต่อ scene
JOB_TTL = 30 * 60  # เก็บ job/ไฟล์ไว้ 30 นาที
FPS = 30

# เรนเดอร์ได้ทีละ 1 งานเท่านั้น กัน RAM เต็ม (OOM) บน instance เล็ก
RENDER_SEM = asyncio.Semaphore(1)

# เก็บสถานะ job ใน memory (ใช้ได้เมื่อรัน worker เดียว: uvicorn ไม่ต้องใส่ --workers)
JOBS: dict[str, dict] = {}


class MultisceneRequest(BaseModel):
    topic: Optional[str] = "จับตา BTC & คริปโต รายวัน"
    article_url: Optional[str] = ""
    news_image_url: Optional[str] = ""
    scene1_text: str
    scene1_prompt: Optional[str] = ""
    scene1_image_url: Optional[str] = ""
    scene2_text: str
    scene2_prompt: Optional[str] = ""
    scene2_image_url: Optional[str] = ""
    scene3_text: str
    scene3_prompt: Optional[str] = ""
    scene3_image_url: Optional[str] = ""
    scene4_text: str
    scene4_prompt: Optional[str] = ""
    scene4_image_url: Optional[str] = ""
    voice: Optional[str] = "th-TH-NiwatNeural"
    rate: Optional[str] = "+5%"


# ---------------------------------------------------------------------------
# Health (รองรับทั้ง GET และ HEAD กัน 405 Method Not Allowed)
# ---------------------------------------------------------------------------
@app.api_route("/", methods=["GET", "HEAD"])
@app.api_route("/health", methods=["GET", "HEAD"])
async def health_check(request: Request):
    if request.method == "HEAD":
        return Response(status_code=200)
    return JSONResponse(
        status_code=200,
        content={"status": "ok", "service": "btc-news-api"},
    )


# ---------------------------------------------------------------------------
# Image helpers
# ---------------------------------------------------------------------------
def build_flux_fallback(prompt: str, seed: int) -> str:
    base_prompt = (
        prompt.strip()
        or "Bitcoin cryptocurrency market analytics, dark studio, cinematic lighting, 8k, no text"
    )
    encoded = urllib.parse.quote(
        f"{base_prompt}, photorealistic, vertical 9:16, 8k, no text, no watermark"
    )
    return (
        f"https://pollinations.ai/p/{encoded}"
        f"?model=flux&width=1080&height=1920&seed={seed}&nologo=true"
    )


async def download_image(client: httpx.AsyncClient, url: str, dest: Path) -> bool:
    if not url or not url.startswith("http"):
        return False
    try:
        resp = await client.get(url, follow_redirects=True, timeout=25.0)
        if resp.status_code == 200 and len(resp.content) > 2048:
            ctype = resp.headers.get("content-type", "").lower()
            if (
                "image" in ctype
                or url.lower().endswith((".jpg", ".jpeg", ".png", ".webp"))
                or "pollinations.ai" in url
            ):
                dest.write_bytes(resp.content)
                with Image.open(dest) as img:
                    img.verify()
                return True
    except Exception:
        pass
    return False


def create_fallback_card(dest: Path):
    img = Image.new("RGB", (1080, 1920), color=(15, 23, 42))
    draw = ImageDraw.Draw(img)
    for y in range(0, 1920, 4):
        shade = int(15 + (y / 1920) * 25)
        draw.line([(0, y), (1080, y)], fill=(shade, shade + 8, shade + 24))
    img.save(dest, "JPEG", quality=92)


def format_vertical_9_16(raw_path: Path, out_path: Path):
    with Image.open(raw_path) as im:
        im = im.convert("RGB")
        target_w, target_h = 1080, 1920

        bg_ratio = max(target_w / im.width, target_h / im.height)
        bg = im.resize(
            (int(im.width * bg_ratio), int(im.height * bg_ratio)),
            Image.Resampling.LANCZOS,
        )
        left = (bg.width - target_w) // 2
        top = (bg.height - target_h) // 2
        bg = bg.crop((left, top, left + target_w, top + target_h)).filter(
            ImageFilter.GaussianBlur(radius=28)
        )

        if im.height > im.width:
            fg_ratio = max(target_w / im.width, target_h / im.height)
        else:
            fg_ratio = min(target_w / im.width, target_h / im.height)
        fg = im.resize(
            (int(im.width * fg_ratio), int(im.height * fg_ratio)),
            Image.Resampling.LANCZOS,
        )

        if fg.width > target_w or fg.height > target_h:
            l2 = max(0, (fg.width - target_w) // 2)
            t2 = max(0, (fg.height - target_h) // 2)
            fg = fg.crop((l2, t2, l2 + target_w, t2 + target_h))
            bg.paste(fg, (0, 0))
        else:
            x = (target_w - fg.width) // 2
            y = (target_h - fg.height) // 2
            bg.paste(fg, (x, y))

        bg.save(out_path, "JPEG", quality=92)


# ---------------------------------------------------------------------------
# Audio helpers
# ---------------------------------------------------------------------------
async def generate_tts_audio(text: str, voice: str, rate: str, out_mp3: Path):
    clean_text = " ".join(text.strip().split())
    if not clean_text:
        clean_text = "ติดตามสรุปข่าวและมุมมองตลาดคริปโตประจำวัน"

    out_mp3.unlink(missing_ok=True)

    # 1) ลองใช้ edge_tts ก่อน
    try:
        communicate = edge_tts.Communicate(clean_text, voice=voice, rate=rate)
        await asyncio.wait_for(communicate.save(str(out_mp3)), timeout=TTS_TIMEOUT)
        if out_mp3.exists() and out_mp3.stat().st_size > 1024:
            return
        raise RuntimeError("edge_tts สร้างไฟล์เสียงว่างหรือขนาดเล็กผิดปกติ")
    except Exception as e:
        print(f"[TTS] edge_tts failed ({e}), falling back to gTTS...")
        out_mp3.unlink(missing_ok=True)

    # 2) Fallback ไปใช้ gTTS เมื่อ edge_tts โดนบล็อกหรือเกิดข้อผิดพลาด
    def _run_gtts():
        tts = gTTS(text=clean_text, lang="th")
        tts.save(str(out_mp3))

    await asyncio.to_thread(_run_gtts)

    if not out_mp3.exists() or out_mp3.stat().st_size == 0:
        raise RuntimeError("ทั้ง edge_tts และ gTTS ไม่สามารถสร้างไฟล์เสียงได้")


def run_cmd(cmd: list[str], timeout: int) -> subprocess.CompletedProcess:
    """รันคำสั่งและโยน error ที่อ่านรู้เรื่อง (มี stderr ท้ายๆ ของ ffmpeg)"""
    try:
        return subprocess.run(
            cmd, check=True, capture_output=True, text=True, timeout=timeout
        )
    except FileNotFoundError:
        raise RuntimeError(f"ไม่พบโปรแกรม '{cmd[0]}' ใน server (ต้องติดตั้ง ffmpeg ผ่าน Docker)")
    except subprocess.TimeoutExpired:
        raise RuntimeError(f"{cmd[0]} timeout หลัง {timeout}s")
    except subprocess.CalledProcessError as e:
        raise RuntimeError(f"{cmd[0]} failed: {(e.stderr or '')[-800:]}")


def get_audio_duration(audio_path: Path) -> float:
    cmd = [
        "ffprobe",
        "-v",
        "error",
        "-show_entries",
        "format=duration",
        "-of",
        "default=noprint_wrappers=1:nokey=1",
        str(audio_path),
    ]
    res = run_cmd(cmd, timeout=30)
    return max(2.0, float(res.stdout.strip()))


# ---------------------------------------------------------------------------
# Video helpers
# ---------------------------------------------------------------------------
def render_scene_clip(img_path: Path, audio_path: Path, out_mp4: Path, duration: float):
    total_frames = int(duration * FPS) + 15
    # หมายเหตุ: ไม่ใช้ -loop 1 เพราะ zoompan จะสร้าง d เฟรมต่อ 1 เฟรมอินพุต
    # ทำให้เฟรมบวมมหาศาลและกิน CPU/RAM ใช้รูปเดียว แล้วให้ zoompan สร้างเฟรมเอง
    vf = (
        "scale=1188:2112,"
        f"zoompan=z='min(zoom+0.0008,1.10)':d={total_frames}"
        ":x='iw/2-(iw/zoom/2)':y='ih/2-(ih/zoom/2)'"
        f":s=1080x1920:fps={FPS}"
    )
    cmd = [
        "ffmpeg",
        "-y",
        "-threads",
        "1",
        "-i",
        str(img_path),
        "-i",
        str(audio_path),
        "-vf",
        vf,
        "-t",
        f"{duration:.2f}",
        "-c:v",
        "libx264",
        "-preset",
        "ultrafast",
        "-crf",
        "26",
        "-pix_fmt",
        "yuv420p",
        "-c:a",
        "aac",
        "-b:a",
        "128k",
        "-ar",
        "44100",
        "-shortest",
        str(out_mp4),
    ]
    run_cmd(cmd, timeout=FFMPEG_TIMEOUT)


def concat_clips(clip_paths: list[Path], final_mp4: Path, work_dir: Path):
    list_file = work_dir / "concat.txt"
    list_file.write_text(
        "\n".join(f"file '{p.as_posix()}'" for p in clip_paths), encoding="utf-8"
    )
    cmd = [
        "ffmpeg",
        "-y",
        "-f",
        "concat",
        "-safe",
        "0",
        "-i",
        str(list_file),
        "-c",
        "copy",
        "-movflags",
        "+faststart",
        str(final_mp4),
    ]
    run_cmd(cmd, timeout=FFMPEG_TIMEOUT)


# ---------------------------------------------------------------------------
# Core pipeline
# ---------------------------------------------------------------------------
async def build_video(req: MultisceneRequest, work_dir: Path) -> Path:
    scenes = [
        (1, req.scene1_text, req.scene1_image_url, req.scene1_prompt),
        (2, req.scene2_text, req.scene2_image_url, req.scene2_prompt),
        (3, req.scene3_text, req.scene3_image_url, req.scene3_prompt),
        (4, req.scene4_text, req.scene4_image_url, req.scene4_prompt),
    ]
    headers = {
        "User-Agent": (
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
            "AppleWebKit/537.36 Chrome/124.0.0.0 Safari/537.36"
        )
    }
    voice = req.voice or "th-TH-NiwatNeural"
    rate = req.rate or "+5%"

    clip_paths: list[Path] = []
    async with httpx.AsyncClient(headers=headers, timeout=45.0) as client:
        for idx, text, img_url, prompt in scenes:
            raw_img = work_dir / f"raw_{idx}.jpg"
            formatted_img = work_dir / f"scene_{idx}.jpg"
            audio_mp3 = work_dir / f"audio_{idx}.mp3"
            clip_mp4 = work_dir / f"clip_{idx}.mp4"

            ok = await download_image(client, img_url or "", raw_img)
            if not ok and req.news_image_url:
                ok = await download_image(client, req.news_image_url, raw_img)
            if not ok:
                flux_url = build_flux_fallback(prompt or "", 200 + idx)
                ok = await download_image(client, flux_url, raw_img)
            if not ok:
                create_fallback_card(raw_img)

            # งานหนัก (Pillow/ffmpeg/ffprobe) ย้ายไป thread เพื่อไม่บล็อก event loop
            await asyncio.to_thread(format_vertical_9_16, raw_img, formatted_img)
            await generate_tts_audio(text, voice, rate, audio_mp3)
            duration = await asyncio.to_thread(get_audio_duration, audio_mp3)
            await asyncio.to_thread(
                render_scene_clip, formatted_img, audio_mp3, clip_mp4, duration
            )
            clip_paths.append(clip_mp4)

            # ลบไฟล์ชั่วคราวของ scene นี้ ลดพื้นที่ดิสก์
            raw_img.unlink(missing_ok=True)
            formatted_img.unlink(missing_ok=True)
            audio_mp3.unlink(missing_ok=True)

    final_video = work_dir / "final_reels.mp4"
    await asyncio.to_thread(concat_clips, clip_paths, final_video, work_dir)
    return final_video


# ---------------------------------------------------------------------------
# Endpoint 1: แบบเดิม (sync) - เข้ากับ workflow n8n เดิมได้ทันที
# ---------------------------------------------------------------------------
@app.post("/v1/video/multiscene")
async def create_multiscene_video(
    req: MultisceneRequest, background_tasks: BackgroundTasks
):
    work_dir = Path(tempfile.mkdtemp(prefix="reels_"))
    try:
        async with RENDER_SEM:
            final_video = await build_video(req, work_dir)
        background_tasks.add_task(shutil.rmtree, work_dir, True)
        return FileResponse(
            path=str(final_video),
            media_type="video/mp4",
            filename="crypto_reels_multiscene.mp4",
        )
    except Exception as e:
        shutil.rmtree(work_dir, ignore_errors=True)
        raise HTTPException(status_code=500, detail=f"Render failed: {e}")


# ---------------------------------------------------------------------------
# Endpoint 2: แบบ async job - ตอบทันที แล้วให้ client/n8n poll สถานะ
# ---------------------------------------------------------------------------
def cleanup_old_jobs():
    now = time.time()
    for job_id in list(JOBS.keys()):
        job = JOBS[job_id]
        if now - job["created"] > JOB_TTL:
            shutil.rmtree(job["work_dir"], ignore_errors=True)
            JOBS.pop(job_id, None)


async def run_job(job_id: str, req: MultisceneRequest):
    job = JOBS[job_id]
    try:
        async with RENDER_SEM:
            job["status"] = "processing"
            job["path"] = str(await build_video(req, Path(job["work_dir"])))
        job["status"] = "done"
    except Exception as e:
        job["status"] = "failed"
        job["error"] = str(e)


@app.post("/v1/video/multiscene/async")
async def create_multiscene_job(req: MultisceneRequest):
    cleanup_old_jobs()
    job_id = uuid.uuid4().hex
    JOBS[job_id] = {
        "status": "queued",
        "created": time.time(),
        "work_dir": tempfile.mkdtemp(prefix="reels_"),
        "path": None,
        "error": None,
    }
    asyncio.create_task(run_job(job_id, req))
    return {
        "job_id": job_id,
        "status": "queued",
        "status_url": f"/v1/video/status/{job_id}",
        "download_url": f"/v1/video/download/{job_id}",
    }


@app.get("/v1/video/status/{job_id}")
async def job_status(job_id: str):
    job = JOBS.get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="job not found (หมดอายุหรือ service restart)")
    return {"job_id": job_id, "status": job["status"], "error": job["error"]}


@app.get("/v1/video/download/{job_id}")
async def job_download(job_id: str):
    job = JOBS.get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="job not found")
    if job["status"] == "failed":
        raise HTTPException(status_code=500, detail=job["error"])
    if job["status"] != "done" or not job["path"]:
        raise HTTPException(status_code=409, detail=f"not ready: {job['status']}")
    return FileResponse(
        path=job["path"],
        media_type="video/mp4",
        filename="crypto_reels_multiscene.mp4",
    )
