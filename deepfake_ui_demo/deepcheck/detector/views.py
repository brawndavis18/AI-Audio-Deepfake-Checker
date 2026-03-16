
from django.shortcuts import render, redirect, get_object_or_404
from django.urls import reverse
from django.http import JsonResponse, HttpResponseBadRequest
from django.views.decorators.http import require_http_methods
from django.views.decorators.http import require_POST
import tempfile
from pydub import AudioSegment
from .models import Sample
from .serializers import SampleSerializer
from .inference import predict_proba
import os
import subprocess
import shutil

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("IMAGEIO_USERDIR", os.path.join(BASE_DIR, ".imageio-cache"))

_CONDA_FFMPEG = r"C:\Users\15173\.conda\envs\deepcheck311\Library\bin\ffmpeg.EXE"
if os.path.exists(_CONDA_FFMPEG):
    # Let both pydub and imageio know where to find it
    os.environ["FFMPEG_BINARY"] = _CONDA_FFMPEG
    os.environ["IMAGEIO_FFMPEG_EXE"] = _CONDA_FFMPEG

    # Ensure Windows can resolve dependent DLLs in that folder
    try:
        # Python 3.8+ only; harmless if it fails on older versions
        os.add_dll_directory(os.path.dirname(_CONDA_FFMPEG))
    except Exception:
        pass
def home(request):
    return render(request, 'detector/home.html')

def _pick_ffmpeg():
    # Prefer explicit env var
    cand = os.environ.get("IMAGEIO_FFMPEG_EXE")
    if cand and os.path.isfile(cand):
        return cand

    # Prefer well-known system installs
    known = [
        r"C:\ffmpeg\bin\ffmpeg.exe",
        r"C:\Program Files\ffmpeg\bin\ffmpeg.exe",
        r"C:\Program Files (x86)\ffmpeg\bin\ffmpeg.exe",
    ]
    for p in known:
        if os.path.isfile(p):
            return p

    # Fallback to PATH
    which = shutil.which("ffmpeg")
    if which:
        return which

    # As a last resort, let imageio-ffmpeg decide (may point to conda’s binary)
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return None
    
@require_POST
def upload(request):
    f = request.FILES.get('file')
    if not f:
        return HttpResponseBadRequest("Missing file field 'file'.")

    # persist upload to a temp file
    ext = os.path.splitext(f.name or 'upload.wav')[1] or '.wav'
    with tempfile.NamedTemporaryFile(suffix=ext, delete=False) as tmp:
        for chunk in f.chunks():
            tmp.write(chunk)
        path = tmp.name

    try:
        # predict (handles audio or video via inference.py)
        proba = predict_proba(path)

        # optional: transcribe + explain
        transcript, language, explanation = "", "unknown", ""
        try:
            from .transcriber import transcribe, explain
            # You can pass the same path; OpenAI can accept common audio/video containers.
            transcript, language = transcribe(path)
            explanation = explain(proba, transcript)
        except Exception:
            pass

        return JsonResponse({
            'ok': True,
            'proba': proba,
            'transcript': transcript,
            'language': language,
            'explanation': explanation,
        })

    finally:
        try:
            os.remove(path)
        except Exception:
            pass

def _static_ffmpeg_or_none():
    try:
        import imageio_ffmpeg
        exe = imageio_ffmpeg.get_ffmpeg_exe()
        if exe and os.path.exists(exe):
            return exe
    except Exception as e:
        print("[api_record] imageio-ffmpeg import/path failed:", e)
    return None

_FFMPEG_EXE = _static_ffmpeg_or_none()

# Make pydub use the same ffmpeg (avoids it picking up the crashing conda one)
if _FFMPEG_EXE:
    AudioSegment.converter = _FFMPEG_EXE
    # Also prepend to PATH so any child process sees it first
    os.environ["PATH"] = os.path.dirname(_FFMPEG_EXE) + os.pathsep + os.environ.get("PATH", "")


@require_POST
def api_record(request):
    f = request.FILES.get('audio_file')
    if not f:
        return HttpResponseBadRequest('Missing file field "audio_file"')

    # --- choose ffmpeg path (prefer system install) ---
    ffmpeg_candidates = []
    # 1) env var (session/user)
    env_ffmpeg = os.environ.get('IMAGEIO_FFMPEG_EXE')
    if env_ffmpeg:
        ffmpeg_candidates.append(env_ffmpeg)
    # 2) well-known system install
    sys_ffmpeg = r"C:\ffmpeg\bin\ffmpeg.exe"
    if os.path.exists(sys_ffmpeg):
        ffmpeg_candidates.append(sys_ffmpeg)
    # 3) conda one (fallback)
    conda_ffmpeg = os.path.join(
        os.environ.get("CONDA_PREFIX", r"C:\Users\15173\.conda\envs\deepcheck311"),
        "Library", "bin", "ffmpeg.EXE"
    )
    if os.path.exists(conda_ffmpeg):
        ffmpeg_candidates.append(conda_ffmpeg)

    ffmpeg_path = next((p for p in ffmpeg_candidates if p and os.path.exists(p)), None)
    # Tell pydub just in case
    if ffmpeg_path:
        os.environ["FFMPEG_BINARY"] = ffmpeg_path

    # --- save upload to a temp file ---
    original_name = f.name or 'recording.webm'
    ext = os.path.splitext(original_name)[1].lower().lstrip('.') or 'webm'

    with tempfile.NamedTemporaryFile(suffix=f'.{ext}', delete=False) as tmp_in:
        for chunk in f.chunks():
            tmp_in.write(chunk)
        in_path = tmp_in.name
    print(f"[api_record] Saved upload to {in_path} ({os.path.getsize(in_path)} bytes)")

    out_path = None
    try:
        # If ffmpeg is available, use it explicitly (more robust on Windows)
        if ffmpeg_path:
            with tempfile.NamedTemporaryFile(suffix='.wav', delete=False) as tmp_out:
                out_path = tmp_out.name

            base_cmd = [
                ffmpeg_path, "-y", "-hide_banner", "-loglevel", "info",
                "-fflags", "+genpts", "-use_wallclock_as_timestamps", "1",
                "-i", in_path, "-vn", "-sn", "-map", "0:a:0?",
                "-ac", "1", "-ar", "16000", out_path
            ]
            print(f"[api_record] Using ffmpeg: {ffmpeg_path}")
            print(f"[api_record] Running: {' '.join(base_cmd)}")
            proc = subprocess.run(base_cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, shell=False)

            if proc.returncode != 0:
                simple_cmd = [ffmpeg_path, "-y", "-hide_banner", "-loglevel", "info",
                              "-i", in_path, "-ac", "1", "-ar", "16000", out_path]
                print(f"[api_record] First attempt failed (code {proc.returncode}). stderr:\n{proc.stderr.decode(errors='ignore')}")
                print(f"[api_record] Retrying: {' '.join(simple_cmd)}")
                proc2 = subprocess.run(simple_cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, shell=False)
                if proc2.returncode != 0:
                    err = proc2.stderr.decode(errors="ignore")
                    print(f"[api_record] Second attempt failed (code {proc2.returncode}). stderr:\n{err}")
                    return HttpResponseBadRequest("ffmpeg failed to convert recording.\n\n" + err[:500])

        else:
            # No ffmpeg path found – try pydub fallback
            print("[api_record] WARNING: no ffmpeg_path found; using pydub fallback")
            with tempfile.NamedTemporaryFile(suffix='.wav', delete=False) as tmp_out:
                out_path = tmp_out.name
            try:
                AudioSegment.from_file(in_path).set_channels(1).set_frame_rate(16000)\
                           .export(out_path, format='wav')
            except Exception as e:
                return HttpResponseBadRequest("No ffmpeg available and pydub conversion failed: " + str(e))

        # --- Run your model ---
        proba = predict_proba(out_path)

        # --- Transcribe + explain (best-effort; won't crash your flow) ---
        transcript, language, explanation = "", "unknown", ""
        try:
            from .transcriber import transcribe, explain
            transcript, language = transcribe(out_path)
            explanation = explain(proba, transcript)
        except Exception as _:
            pass

        return JsonResponse({
            'ok': True,
            'proba': proba,
            'transcript': transcript,
            'language': language,
            'explanation': explanation,
        })

    finally:
        for p in (in_path, out_path):
            try:
                if p and os.path.exists(p):
                    os.remove(p)
            except Exception:
                pass



def detail(request, pk):
    s = get_object_or_404(Sample, pk=pk)
    return render(request, 'detector/detail.html', {'s': s})

# --- Simple API
from rest_framework.decorators import api_view, parser_classes
from rest_framework.parsers import MultiPartParser, FormParser

@api_view(['POST'])
@parser_classes([MultiPartParser, FormParser])
def api_predict(request):
    f = request.FILES.get('file')
    if not f:
        return JsonResponse({'error': 'file is required'}, status=400)
    is_video = os.path.splitext(f.name)[1].lower() not in ['.wav', '.mp3', '.flac', '.ogg', '.m4a']
    s = Sample.objects.create(file=f, is_video=is_video)
    proba = predict_proba(s.file.path)
    s.probability_ai = proba
    # attempt to transcribe so we can include a short transcript in the label
    try:
        from .transcriber import transcribe
        tx, lang = transcribe(s.file.path)
    except Exception:
        tx = ''

    def _short_label(proba, transcript, max_len=80):
        label = 'AI' if proba >= 0.5 else 'Human'
        if not transcript:
            return label
        one_line = ' '.join(transcript.split())
        if len(one_line) > max_len:
            one_line = one_line[:max_len-3].rstrip() + '...'
        return f"{label}: {one_line}"

    s.label = _short_label(proba, tx)
    s.save()
    return JsonResponse(SampleSerializer(s).data, status=200)
