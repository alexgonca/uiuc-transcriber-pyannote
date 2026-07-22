import os
import sys
import re
import subprocess
import difflib
import logging
import warnings
warnings.filterwarnings("ignore", message=r"\ntorchcodec is not installed")
warnings.filterwarnings("ignore", message=r"TensorFloat-32")
warnings.filterwarnings("ignore", message=r"std\(\): degrees of freedom is <= 0")
class _SuppressFilter(logging.Filter):
    _patterns = ["automatically upgraded your loaded checkpoint"]
    def filter(self, record):
        return not any(p in record.getMessage() for p in self._patterns)
logging.getLogger().addFilter(_SuppressFilter())
mem_gb = int(os.environ.get('MEM_LIMIT')) / (1024**3)
cpu_cores = os.environ.get('CPU_LIMIT')
print(f"memory = {mem_gb}GB")
print(f"cores  = {cpu_cores}")
# Make torch's device indices match nvidia-smi's (PCI bus order) so the GPU
# we pick via NVML below is the one torch.cuda.set_device() actually selects.
os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
import torch
print("PyTorch Version:", torch.__version__)
print("GPU Available:", torch.cuda.is_available())

import time
import yaml
import pypandoc
import whisperx
from whisperx.diarize import DiarizationPipeline
import gc
import torch

# --- 1. CONFIGURATION ---
if len(sys.argv) < 2:
    print("Usage: transcribe.py <audio-folder>")
    sys.exit(1)

audio_folder = sys.argv[1]
config_path = os.path.join(audio_folder, "session.yml")

with open(config_path, "r") as f:
    cfg = yaml.safe_load(f)

original_audio = os.path.join(audio_folder, cfg["audio-file"])
_tmp_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".local", "tmp")
os.makedirs(_tmp_dir, exist_ok=True)
audio_file = os.path.join(_tmp_dir, os.path.splitext(os.path.basename(original_audio))[0] + ".wav")
language_code = cfg["language"]
num_speakers = len(cfg["participants"])
my_prompt = cfg["prompt"]
transcript_path = os.path.join(audio_folder, os.path.basename(os.path.abspath(audio_folder)) + ".md")

# Minimum run of consecutive words shared with the prompt to treat as leakage.
# Whisper regurgitates the initial_prompt on low-confidence chunks; real speech
# almost never reproduces this many consecutive words from the prompt verbatim.
PROMPT_LEAK_MIN_RUN = int(cfg.get("prompt-leak-min-run", 5))

MIN_FREE_VRAM_GB = 4.0


def _query_gpu_memory():
    """Return [(index, free_gb, total_gb), ...] read from NVML via nvidia-smi.

    We deliberately avoid torch.cuda.mem_get_info() here: the first CUDA call
    touching a device initializes a context on it, which needs a few hundred MB
    of VRAM. On a shared node a fully-occupied GPU makes that context creation
    OOM, and the exception aborts the whole probe before we can skip that GPU
    and find a free one. nvidia-smi reads the driver's stats without ever
    creating a CUDA context, so a full GPU is just another row we can reject.
    """
    out = subprocess.check_output(
        [
            "nvidia-smi",
            "--query-gpu=index,memory.free,memory.total",
            "--format=csv,noheader,nounits",
        ],
        text=True,
    )
    gpus = []
    for line in out.strip().splitlines():
        idx, free_mib, total_mib = (p.strip() for p in line.split(","))
        gpus.append((int(idx), int(free_mib) / 1024, int(total_mib) / 1024))
    return gpus


if torch.cuda.is_available():
    best_idx, best_free_gb, best_total_gb = None, 0.0, 0.0
    for idx, free_gb, total_gb in _query_gpu_memory():
        print(f"gpu    = {idx} ({total_gb:.1f}GB total, {free_gb:.1f}GB free)")
        if free_gb > best_free_gb:
            best_idx, best_free_gb, best_total_gb = idx, free_gb, total_gb
    if best_idx is None or best_free_gb < MIN_FREE_VRAM_GB:
        best_desc = (
            f"GPU {best_idx} with {best_free_gb:.1f}GB"
            if best_idx is not None else "none"
        )
        print(f"ERROR: No GPU has {MIN_FREE_VRAM_GB}GB free VRAM. Best available: {best_desc}. Try again later.")
        sys.exit(1)
    device_idx = best_idx
    torch.cuda.set_device(device_idx)
    batch_size = max(4, min(32, int(best_free_gb / 2)))
    print(f"Using GPU {device_idx} with {best_free_gb:.1f}GB free — batch_size = {batch_size}")
else:
    device_idx = None
    batch_size = 4
    print(f"batch_size = {batch_size}")

device = "cuda" if device_idx is not None else "cpu"
compute_type = "float16"
settings_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "settings.yml")
with open(settings_path, "r") as f:
    settings = yaml.safe_load(f)
hf_token = settings["hf_token"]

# --- 1.5 AUTO-CONVERT TO WAV ---
if not os.path.exists(audio_file):
    print("Converting audio to WAV format...")
    os.system(
        f'ffmpeg -y -i "{original_audio}" -ar 16000 -ac 1 -c:a pcm_s16le "{audio_file}"'
    )
    print("Conversion complete!")

# --- 2. MODEL SETUP ---
my_asr_options = {"initial_prompt": my_prompt, "beam_size": 10}

_TOKEN_RE = re.compile(r"\S+")


def _normalize_token(tok):
    # Lowercase and drop punctuation; keeps accented letters (Unicode \w).
    return re.sub(r"[^\w]", "", tok.lower())


def _normalize_prompt(prompt):
    return [t for t in (_normalize_token(w) for w in _TOKEN_RE.findall(prompt)) if t]


def _strip_prompt_leak(text, prompt_words, min_run):
    """Remove runs of >= min_run consecutive words that match the prompt.

    Handles leaks that appear on their own or embedded inside otherwise-real
    speech, by excising only the matched span rather than dropping the segment.
    """
    if not prompt_words or not text.strip():
        return text
    tokens = _TOKEN_RE.findall(text)
    norm = [_normalize_token(t) for t in tokens]
    matcher = difflib.SequenceMatcher(a=norm, b=prompt_words, autojunk=False)
    drop = set()
    for a, _b, size in matcher.get_matching_blocks():
        if size >= min_run:
            drop.update(range(a, a + size))
    if not drop:
        return text
    return " ".join(tokens[i] for i in range(len(tokens)) if i not in drop)

# --- 3. TRANSCRIPTION ---
t_start = time.time()
print("Loading transcription model on GPU...")
model = whisperx.load_model(
    "large-v3",
    device,
    compute_type=compute_type,
    language=language_code,
    asr_options=my_asr_options
)

print("Loading audio...")
audio = whisperx.load_audio(audio_file)
audio_duration = len(audio) / 16000

print("Transcribing...")
result = model.transcribe(audio, batch_size=batch_size)
print("Transcription complete!")
t_after_transcription = time.time()

# --- 3.5 STRIP INITIAL-PROMPT LEAKAGE ---
# WhisperX prepends initial_prompt to every VAD chunk in batched mode, so
# low-confidence chunks sometimes echo the prompt verbatim. Remove those runs
# before alignment/diarization so downstream stages only see real speech.
_prompt_words = _normalize_prompt(my_prompt)
_cleaned = 0
for _seg in result["segments"]:
    _orig = _seg.get("text", "")
    _new = _strip_prompt_leak(_orig, _prompt_words, PROMPT_LEAK_MIN_RUN)
    if _new != _orig:
        _cleaned += 1
        _seg["text"] = _new
result["segments"] = [s for s in result["segments"] if s.get("text", "").strip()]
if _cleaned:
    print(f"Removed prompt-leak text from {_cleaned} segment(s).")

del model
gc.collect()
torch.cuda.empty_cache()

# --- 4. ALIGNMENT ---
print("Loading alignment model...")
model_a, metadata = whisperx.load_align_model(language_code=language_code, device=device)

print("Aligning...")
result = whisperx.align(result["segments"], model_a, metadata, audio, device, return_char_alignments=False)
t_after_alignment = time.time()

del model_a
gc.collect()
torch.cuda.empty_cache()

# --- 5. DIARIZATION ---
print("Loading diarization model...")
diarize_model = DiarizationPipeline(token=hf_token, device=device)

print("Diarizing (this may take a moment)...")
diarize_segments = diarize_model(audio, min_speakers=num_speakers, max_speakers=num_speakers)

print("Assigning speakers to text...")
result = whisperx.assign_word_speakers(diarize_segments, result)
t_after_diarization = time.time()

# --- 6. SAVE RESULTS ---

def _fmt_duration(seconds):
    h = int(seconds // 3600)
    m = int((seconds % 3600) // 60)
    s = int(seconds % 60)
    return f"{h}:{m:02d}:{s:02d}"


def _fmt_ts(seconds):
    h = int(seconds // 3600)
    m = int((seconds % 3600) // 60)
    s = seconds % 60
    return f"{h}:{m:02d}:{s:04.1f}"


speakers_found = sorted({seg.get("speaker", "UNKNOWN") for seg in result["segments"]})
participants = cfg["participants"]

# YAML front matter with speaker mapping
dur_transcription = t_after_transcription - t_start
dur_alignment = t_after_alignment - t_after_transcription
dur_diarization = t_after_diarization - t_after_alignment
dur_total = t_after_diarization - t_start

front_matter_lines = [
    "---",
    "system:",
    f"  memory: {mem_gb:.1f}GB",
    f"  cores: {cpu_cores}",
    f"audio_duration: {_fmt_duration(audio_duration)}",
    "timing:",
    f"  transcription: {_fmt_duration(dur_transcription)}",
    f"  alignment: {_fmt_duration(dur_alignment)}",
    f"  diarization: {_fmt_duration(dur_diarization)}",
    f"  total: {_fmt_duration(dur_total)}",
    "speakers:",
]
for i, speaker in enumerate(speakers_found):
    guess = participants[i] if i < len(participants) else "?"
    front_matter_lines.append(f"  {speaker}: {guess}?")
front_matter_lines.append("---")

# Merge consecutive segments from the same speaker into paragraphs
paragraphs = []
for segment in result["segments"]:
    speaker = segment.get("speaker", "UNKNOWN")
    text = segment.get("text", "").strip()
    end = segment.get("end", 0.0)
    if paragraphs and paragraphs[-1]["speaker"] == speaker:
        paragraphs[-1]["text"] += " " + text
        paragraphs[-1]["end"] = end
    else:
        paragraphs.append({"speaker": speaker, "text": text, "end": end})


body_lines = []
for para in paragraphs:
    ts = _fmt_ts(para["end"])
    body_lines.append(f"**{para['speaker']}:** {para['text']} [{ts}]")

transcript = "\n".join(front_matter_lines) + "\n\n" + "\n\n".join(body_lines)

with open(transcript_path, "w", encoding="utf-8") as f:
    f.write(transcript + "\n")

docx_path = os.path.splitext(transcript_path)[0] + ".docx"
pypandoc.convert_file(transcript_path, "docx", outputfile=docx_path)
print(f"\nTranscript saved successfully:\n  {transcript_path}\n  {docx_path}")

os.remove(audio_file)
print("Temporary WAV file removed.")
