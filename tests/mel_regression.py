"""Linux CPU microbenchmark. Run with the baseline git revision and optional mono 16k PCM16 WAV."""
import ctypes as c
import pathlib
import random
import statistics
import subprocess
import sys
import tempfile
import time
import wave

src = pathlib.Path("src/backend/qwen_cpu")
libc = c.CDLL(None)
libc.free.argtypes = [c.c_void_p]


def build(tmp, name, source):
    obj = tmp / (name + ".so")
    subprocess.run(["cc", "-shared", "-fPIC", "-O3", "-ffast-math", "-I", src,
                    "-x", "c", "-", "-pthread", "-lm", "-o", obj],
                   input=source + b"\nint qwen_verbose;\n", check=True)
    fn = c.CDLL(str(obj)).qwen_mel_spectrogram
    fn.argtypes = [c.POINTER(c.c_float), c.c_int, c.POINTER(c.c_int)]
    fn.restype = c.POINTER(c.c_float)
    return fn


def bench(fn, audio):
    frames = c.c_int()
    times = []
    for i in range(21):
        start = time.perf_counter()
        p = fn(audio, len(audio), c.byref(frames))
        times.append(1000 * (time.perf_counter() - start))
        assert p and frames.value == len(audio) // 160
        if not i:
            values = p[:128 * frames.value]
        libc.free(p)
    return statistics.median(times[1:]), values


with tempfile.TemporaryDirectory() as folder:
    path = src / "qwen_asr_audio.c"
    old = build(pathlib.Path(folder), "old", subprocess.check_output(
        ["git", "show", f"{sys.argv[1]}:{path}"]))
    new = build(pathlib.Path(folder), "new", path.read_bytes())
    rng = random.Random(42)
    cases = {"noise": [rng.uniform(-0.5, 0.5) for _ in range(16000)],
             "silence": [0.0] * 3200}
    if len(sys.argv) > 2:
        with wave.open(sys.argv[2]) as wav:
            assert wav.getparams()[:3] == (1, 2, 16000)
            cases["wav"] = [x / 32768 for x in memoryview(wav.readframes(wav.getnframes())).cast("h")]
    for label, data in cases.items():
        audio = (c.c_float * len(data))(*data)
        before, ref = bench(old, audio)
        after, result = bench(new, audio)
        errors = [abs(a-b) for a, b in zip(ref, result)]
        print(f"{label}: {before:.3f} -> {after:.3f} ms, max={max(errors):.6g}, mean={statistics.mean(errors):.6g}")
        assert max(errors) < 1e-4
