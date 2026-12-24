/*
 * qwen_asr_audio.c - WAV loading and mel spectrogram computation
 *
 * Mel spectrogram parameters (WhisperFeatureExtractor):
 *   Sample rate: 16000 Hz
 *   Mel bins: 128
 *   Hop length: 160 (10ms)
 *   Window size: 400 (25ms)
 *
 * Key difference from Voxtral: uses dynamic maximum for clamping
 * instead of a fixed global_log_mel_max = 1.5.
 */

#include "qwen_asr_audio.h"
#include "qwen_asr_kernels.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <limits.h>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

#define SAMPLE_RATE  16000
#define N_MEL        128
#define HOP_LENGTH   160
#define WIN_LENGTH   400
#define N_FFT        400
#define N_FREQ       (N_FFT / 2 + 1)    /* 201 bins */

/* Modified Bessel function of the first kind, order 0.
 * Power-series approximation; converges fast for beta <= 10. */
static double bessel_i0(double x) {
    double sum = 1.0, term = 1.0, xx = x * x;
    for (int k = 1; k <= 20; k++) {
        term *= xx / (4.0 * (double)k * (double)k);
        sum += term;
    }
    return sum;
}

/* ========================================================================
 * WAV File Loading (adapted from voxtral)
 * ======================================================================== */

static uint16_t read_u16(const uint8_t *p) { return p[0] | (p[1] << 8); }
static uint32_t read_u32(const uint8_t *p) { return p[0] | (p[1] << 8) | (p[2] << 16) | (p[3] << 24); }

float *qwen_parse_wav_buffer(const uint8_t *data, size_t file_size, int *out_n_samples) {
    if (file_size < 44 || memcmp(data, "RIFF", 4) != 0 || memcmp(data + 8, "WAVE", 4) != 0) {
        fprintf(stderr, "parse_wav_buffer: not a valid WAV file\n");
        return NULL;
    }

    int channels = 0, sample_rate = 0, bits_per_sample = 0;
    int audio_format = 0;
    const uint8_t *pcm_data = NULL;
    int pcm_size = 0;

    const uint8_t *p = data + 12;
    const uint8_t *end = data + file_size;

    while (p + 8 <= end) {
        uint32_t chunk_size = read_u32(p + 4);
        if (p + 8 + chunk_size > end) break;
        if (memcmp(p, "fmt ", 4) == 0 && chunk_size >= 16) {
            audio_format = read_u16(p + 8);
            channels = read_u16(p + 10);
            sample_rate = read_u32(p + 12);
            bits_per_sample = read_u16(p + 22);
        } else if (memcmp(p, "data", 4) == 0) {
            pcm_data = p + 8;
            pcm_size = chunk_size;
            if (pcm_data + pcm_size > end) pcm_size = (int)(end - pcm_data);
        }
        p += 8 + chunk_size;
        if (chunk_size & 1) p++;
    }

    if (audio_format != 1 || bits_per_sample != 16 || pcm_data == NULL || channels < 1) {
        fprintf(stderr, "parse_wav_buffer: unsupported format (need 16-bit PCM, got fmt=%d bits=%d)\n",
                audio_format, bits_per_sample);
        return NULL;
    }

    int n_frames = pcm_size / (channels * 2);
    float *samples = (float *)malloc(n_frames * sizeof(float));
    if (!samples) return NULL;

    const int16_t *src = (const int16_t *)pcm_data;
    for (int i = 0; i < n_frames; i++) {
        if (channels == 1) {
            samples[i] = src[i] / 32768.0f;
        } else {
            float sum = 0;
            for (int c = 0; c < channels; c++) {
                int16_t val;
                memcpy(&val, &src[i * channels + c], sizeof(int16_t));
                sum += val;
            }
            samples[i] = (sum / channels) / 32768.0f;
        }
    }

    /* Resample to 16kHz if needed — windowed-sinc interpolation with
     * Kaiser window for proper anti-aliasing when downsampling. */
    if (sample_rate != SAMPLE_RATE) {
        int new_n = (int)((long long)n_frames * SAMPLE_RATE / sample_rate);
        float *resampled = (float *)malloc(new_n * sizeof(float));
        if (!resampled) { free(samples); return NULL; }

        /* Sinc resampler parameters */
        const int SINC_HALF = 16;          /* zero-crossings per side */
        const double KAISER_BETA = 6.0;    /* sidelobe suppression */
        /* Cutoff at the lower Nyquist to prevent aliasing */
        double ratio = (double)SAMPLE_RATE / (double)sample_rate;
        double cutoff = (ratio < 1.0) ? ratio : 1.0;

        /* Precompute Kaiser window: I0(beta * sqrt(1 - (n/N)^2)) / I0(beta)
         * I0 approximation via power series (converges fast for beta <= 10). */
        double inv_I0_beta = 1.0 / bessel_i0(KAISER_BETA);

        for (int i = 0; i < new_n; i++) {
            double src_pos = (double)i / ratio;
            int center = (int)src_pos;
            double acc = 0.0;
            double wsum = 0.0;

            int j_lo = center - SINC_HALF + 1;
            int j_hi = center + SINC_HALF;
            for (int j = j_lo; j <= j_hi; j++) {
                double d = (double)j - src_pos;        /* distance in source samples */
                double x = d * cutoff;                  /* scale by cutoff */

                /* Sinc value */
                double s;
                if (fabs(x) < 1e-9) {
                    s = 1.0;
                } else {
                    s = sin(M_PI * x) / (M_PI * x);
                }

                /* Kaiser window over the support [-SINC_HALF, SINC_HALF] */
                double npos = d / SINC_HALF;  /* normalized to [-1, 1] */
                double w;
                if (npos <= -1.0 || npos >= 1.0) {
                    w = 0.0;
                } else {
                    w = bessel_i0(KAISER_BETA * sqrt(1.0 - npos * npos)) * inv_I0_beta;
                }

                double coeff = s * w * cutoff;
                if (j >= 0 && j < n_frames) {
                    acc += samples[j] * coeff;
                }
                wsum += coeff;
            }
            /* Normalize to handle edge effects at boundaries */
            resampled[i] = (wsum > 1e-9) ? (float)(acc / wsum) : 0.0f;
        }
        free(samples);
        samples = resampled;
        n_frames = new_n;
    }

    *out_n_samples = n_frames;
    return samples;
}

float *qwen_load_wav(const char *path, int *out_n_samples) {
    FILE *f = fopen(path, "rb");
    if (!f) {
        fprintf(stderr, "qwen_load_wav: cannot open %s\n", path);
        return NULL;
    }
    fseek(f, 0, SEEK_END);
    long file_size = ftell(f);
    if (file_size <= 0) { fclose(f); return NULL; }
    fseek(f, 0, SEEK_SET);
    uint8_t *data = (uint8_t *)malloc(file_size);
    if (!data || fread(data, 1, file_size, f) != (size_t)file_size) {
        fclose(f); free(data); return NULL;
    }
    fclose(f);
    float *samples = qwen_parse_wav_buffer(data, (size_t)file_size, out_n_samples);
    free(data);
    return samples;
}

float *qwen_read_pcm_stdin(int *out_n_samples) {
    size_t capacity = 1024 * 1024;
    size_t size = 0;
    uint8_t *buf = (uint8_t *)malloc(capacity);
    if (!buf) return NULL;
    while (1) {
        if (size == capacity) {
            capacity *= 2;
            uint8_t *tmp = (uint8_t *)realloc(buf, capacity);
            if (!tmp) { free(buf); return NULL; }
            buf = tmp;
        }
        size_t n = fread(buf + size, 1, capacity - size, stdin);
        if (n == 0) break;
        size += n;
    }
    if (size < 4) {
        fprintf(stderr, "qwen_read_pcm_stdin: no data on stdin\n");
        free(buf); return NULL;
    }
    if (qwen_verbose >= 2)
        fprintf(stderr, "Read %zu bytes from stdin\n", size);
    if (memcmp(buf, "RIFF", 4) == 0) {
        if (qwen_verbose >= 2)
            fprintf(stderr, "Detected WAV format on stdin\n");
        float *samples = qwen_parse_wav_buffer(buf, size, out_n_samples);
        free(buf);
        return samples;
    }
    /* Raw s16le 16kHz mono */
    if (qwen_verbose >= 2)
        fprintf(stderr, "Treating stdin as raw s16le 16kHz mono\n");
    int n_frames = (int)(size / 2);
    float *samples = (float *)malloc(n_frames * sizeof(float));
    if (!samples) { free(buf); return NULL; }
    const int16_t *src = (const int16_t *)buf;
    for (int i = 0; i < n_frames; i++) samples[i] = src[i] / 32768.0f;
    free(buf);
    *out_n_samples = n_frames;
    return samples;
}

/* ========================================================================
 * Mel Filter Bank (Slaney-style)
 * ======================================================================== */

static float hertz_to_mel(float freq) {
    const float min_log_hertz = 1000.0f;
    const float min_log_mel = 15.0f;
    const float logstep = 27.0f / logf(6.4f);
    float mels = 3.0f * freq / 200.0f;
    if (freq >= min_log_hertz) mels = min_log_mel + logf(freq / min_log_hertz) * logstep;
    return mels;
}

static float mel_to_hertz(float mels) {
    const float min_log_hertz = 1000.0f;
    const float min_log_mel = 15.0f;
    const float logstep = logf(6.4f) / 27.0f;
    float freq = 200.0f * mels / 3.0f;
    if (mels >= min_log_mel) freq = min_log_hertz * expf(logstep * (mels - min_log_mel));
    return freq;
}

static void build_mel_filters(float *filters) {
    float fft_freqs[N_FREQ];
    for (int i = 0; i < N_FREQ; i++)
        fft_freqs[i] = (float)i * ((float)SAMPLE_RATE / 2.0f) / (float)(N_FREQ - 1);

    float mel_min = hertz_to_mel(0.0f);
    float mel_max = hertz_to_mel((float)SAMPLE_RATE / 2.0f);

    float filter_freqs[N_MEL + 2];
    float filter_diff[N_MEL + 1];
    for (int i = 0; i < N_MEL + 2; i++) {
        float mel = mel_min + (mel_max - mel_min) * (float)i / (float)(N_MEL + 1);
        filter_freqs[i] = mel_to_hertz(mel);
    }
    for (int i = 0; i < N_MEL + 1; i++) {
        filter_diff[i] = filter_freqs[i + 1] - filter_freqs[i];
        if (filter_diff[i] == 0.0f) filter_diff[i] = 1e-6f;
    }

    for (int m = 0; m < N_MEL; m++) {
        float enorm = 2.0f / (filter_freqs[m + 2] - filter_freqs[m]);
        for (int f = 0; f < N_FREQ; f++) {
            float down = (fft_freqs[f] - filter_freqs[m]) / filter_diff[m];
            float up = (filter_freqs[m + 2] - fft_freqs[f]) / filter_diff[m + 1];
            float val = fminf(down, up);
            if (val < 0.0f) val = 0.0f;
            filters[(size_t)m * N_FREQ + f] = val * enorm;
        }
    }
}

typedef struct { float re, im; } fft_complex;
static float window[WIN_LENGTH], mel_filters[N_MEL * N_FREQ];
static int first_bin[N_MEL], end_bin[N_MEL];
static fft_complex roots[N_FFT];
/* The legacy float-angle table leaks a small amount of energy into
 * quiet bins. Log compression magnifies that difference. */
static float legacy_cos[N_FREQ][N_FFT], legacy_sin[N_FREQ][N_FFT];

static void init_mel_tables(void) {
    build_mel_filters(mel_filters);
    for (int k = 0; k < N_FREQ; ++k) {
        for (int n = 0; n < N_FFT; ++n) {
            float angle = 2.0f * (float)M_PI * (float)k * (float)n / (float)N_FFT;
            legacy_cos[k][n] = cosf(angle);
            legacy_sin[k][n] = sinf(angle);
        }
    }
    for (int m = 0; m < N_MEL; ++m) {
        const float *row = mel_filters + m * N_FREQ;
        int start = 0, end = N_FREQ;
        while (start < end && row[start] == 0) ++start;
        while (end > start && row[end - 1] == 0) --end;
        first_bin[m] = start;
        end_bin[m] = end;
    }
    for (int i = 0; i < WIN_LENGTH; ++i)
        window[i] = 0.5f * (1.0f - cosf(2.0f * (float)M_PI * (float)i / (float)WIN_LENGTH));
    for (int i = 0; i < N_FFT; ++i) {
        double angle = -2.0 * M_PI * i / N_FFT;
        roots[i].re = (float)cos(angle);
        roots[i].im = (float)sin(angle);
    }
}

#ifdef _WIN32
static BOOL CALLBACK init_mel_once(PINIT_ONCE once, PVOID param, PVOID *context) {
    (void)once; (void)param; (void)context;
    init_mel_tables();
    return TRUE;
}
#endif

static inline fft_complex rotate(fft_complex x, int phase) {
    fft_complex w = roots[phase];
    fft_complex y = {x.re*w.re - x.im*w.im, x.re*w.im + x.im*w.re};
    return y;
}

/* Cooley-Tukey for 200 = 2^3 * 5^2 packed complex samples. Each
 * butterfly reads all its inputs before overwriting the same slots. */
static void fft_packed(fft_complex *out, const fft_complex *in, int n, int stride) {
    if (n == 1) { *out = *in; return; }
    int radix = n % 2 == 0 ? 2 : 5;
    int part = n / radix;
    for (int j = 0; j < radix; ++j)
        fft_packed(out + j*part, in + j*stride, part, stride*radix);
    for (int k = 0; k < part; ++k) {
        fft_complex a = out[k];
        if (radix == 2) {
            fft_complex b = rotate(out[k+part], k*(N_FFT/n));
            out[k].re = a.re + b.re;
            out[k].im = a.im + b.im;
            out[k+part].re = a.re - b.re;
            out[k+part].im = a.im - b.im;
        } else {
            fft_complex tmp[5];
            for (int i = 0; i < 5; ++i) {
                int phase = (k + i*part)*(N_FFT/n);
                tmp[i] = a;
                for (int j = 1; j < 5; ++j) {
                    fft_complex b = rotate(out[k+j*part], (phase*j) % N_FFT);
                    tmp[i].re += b.re;
                    tmp[i].im += b.im;
                }
            }
            for (int i = 0; i < 5; ++i) out[k+i*part] = tmp[i];
        }
    }
}

static void frame_power(const float *samples, float *power) {
    enum { half = N_FFT / 2 };
    fft_complex pairs[half], spectrum[half];
    float windowed[N_FFT];
    for (int i = 0; i < N_FFT; ++i) windowed[i] = samples[i] * window[i];
    for (int i = 0; i < half; ++i) {
        pairs[i].re = windowed[2*i];
        pairs[i].im = windowed[2*i+1];
    }
    fft_packed(spectrum, pairs, half, 1);
    /* Recover even and odd transforms from Z[k] and conj(Z[-k]).
     * Keep the original unnormalized 400-point grid, including Nyquist. */
    for (int k = 0; k <= half; ++k) {
        fft_complex a = spectrum[k % half], b = spectrum[(half-k) % half];
        fft_complex odd = {a.im + b.im, b.re - a.re};
        fft_complex t = rotate(odd, k);
        float re = (a.re + b.re + t.re)*0.5f;
        float im = (a.im - b.im + t.im)*0.5f;
        power[k] = re*re + im*im;
    }
    float energy = 0;
    for (int i = 0; i < half; ++i)
        energy += pairs[i].re*pairs[i].re + pairs[i].im*pairs[i].im;
    if (energy == 0) return;
    /* Only correct quiet bins, prioritizing high frequencies where the
     * legacy float angle had the largest rounding error. The power cutoff
     * grows quadratically with frequency, with a floor near DC. Cap the
     * extra dot products per frame even for nearly pure tones. */
    int budget = 160;
    for (int k = half-1; k > 0 && budget; --k) {
        if (power[k] >= energy * 0.009f * (float)(k*k + 100) / (half*half)) continue;
        --budget;
        float re = 0, im = 0;
        for (int i = 0; i < N_FFT; ++i) {
            re += windowed[i] * legacy_cos[k][i];
            im += windowed[i] * legacy_sin[k][i];
        }
        power[k] = re*re + im*im;
    }
}

/* ========================================================================
 * Mel Spectrogram (dynamic max, returns [128, n_frames])
 * ======================================================================== */

float *qwen_mel_spectrogram(const float *samples, int n_samples, int *out_frames) {
    if (!samples || !out_frames || n_samples < HOP_LENGTH ||
        n_samples > INT_MAX - N_FFT || (size_t)n_samples + N_FFT > SIZE_MAX / sizeof(float))
        return NULL;
#ifdef _WIN32
    static INIT_ONCE once = INIT_ONCE_STATIC_INIT;
    if (!InitOnceExecuteOnce(&once, init_mel_once, NULL, NULL)) return NULL;
#else
    static pthread_once_t once = PTHREAD_ONCE_INIT;
    if (pthread_once(&once, init_mel_tables) != 0) return NULL;
#endif
    int n_fft = N_FFT;
    int n_freqs = N_FREQ;
    int pad_len = n_fft / 2; /* center=True padding (reflect) */

    /* Reflect-pad the signal */
    int padded_len = n_samples + 2 * pad_len;
    float *padded = (float *)malloc(padded_len * sizeof(float));
    if (!padded) return NULL;
    for (int i = 0; i < pad_len; i++) {
        int src = pad_len - i;
        padded[i] = (src < n_samples) ? samples[src] : 0.0f;
    }
    memcpy(padded + pad_len, samples, n_samples * sizeof(float));
    for (int i = 0; i < pad_len; i++) {
        int src = n_samples - 2 - i;
        padded[pad_len + n_samples + i] = (src >= 0) ? samples[src] : 0.0f;
    }

    int n_frames = n_samples / HOP_LENGTH; /* drop last frame */

    /* First pass: compute mel values and find global max.
     * Store as [n_frames, N_MEL] temporarily for convenient max search. */
    float *mel_tmp = (float *)malloc((size_t)n_frames * N_MEL * sizeof(float));
    if (!mel_tmp) { free(padded); return NULL; }
    float power[N_FREQ];
    float global_max = -1e30f;

    for (int t = 0; t < n_frames; t++) {
        frame_power(padded + t * HOP_LENGTH, power);
        for (int m = 0; m < N_MEL; m++) {
            float sum = 0.0f;
            const float *filt = mel_filters + (size_t)m * n_freqs;
            for (int k = first_bin[m]; k < end_bin[m]; k++) sum += filt[k] * power[k];
            if (sum < 1e-10f) sum = 1e-10f;
            float val = log10f(sum);
            mel_tmp[t * N_MEL + m] = val;
            if (val > global_max) global_max = val;
        }
    }

    /* Second pass: clamp with dynamic max and normalize.
     * Output layout: [N_MEL, n_frames] for Conv2D compatibility. */
    float *mel = (float *)malloc((size_t)N_MEL * n_frames * sizeof(float));
    if (!mel) { free(mel_tmp); free(padded); return NULL; }
    float min_val = global_max - 8.0f;

    for (int t = 0; t < n_frames; t++) {
        for (int m = 0; m < N_MEL; m++) {
            float val = mel_tmp[t * N_MEL + m];
            if (val < min_val) val = min_val;
            /* Store as [mel_bin, frame] for Conv2D input */
            mel[m * n_frames + t] = (val + 4.0f) / 4.0f;
        }
    }

    free(mel_tmp);
    free(padded);

    *out_frames = n_frames;
    return mel;
}

/* ========================================================================
 * Live Audio: stdin reader thread for incremental streaming
 * ======================================================================== */

/* Threading compatibility macros */
#ifdef _WIN32
#define LA_LOCK(la)        EnterCriticalSection(&(la)->mutex)
#define LA_UNLOCK(la)      LeaveCriticalSection(&(la)->mutex)
#define LA_SIGNAL(la)      WakeConditionVariable(&(la)->cond)
#define LA_WAIT(la)        SleepConditionVariableCS(&(la)->cond, &(la)->mutex, INFINITE)
#else
#include <pthread.h>
#define LA_LOCK(la)        pthread_mutex_lock(&(la)->mutex)
#define LA_UNLOCK(la)      pthread_mutex_unlock(&(la)->mutex)
#define LA_SIGNAL(la)      pthread_cond_signal(&(la)->cond)
#define LA_WAIT(la)        pthread_cond_wait(&(la)->cond, &(la)->mutex)
#endif

/* Append n_new float samples to la->samples under mutex + signal condvar. */
static void live_audio_append(qwen_live_audio_t *la, const float *data, int n_new) {
    if (!la || !data || n_new <= 0) return;

    LA_LOCK(la);
    int64_t need = la->n_samples + (int64_t)n_new;
    if (need > la->capacity) {
        int64_t new_cap = la->capacity > 0 ? la->capacity : 32000;
        while (new_cap < need) new_cap *= 2;
        if ((uint64_t)new_cap > (uint64_t)(SIZE_MAX / sizeof(float))) {
            LA_UNLOCK(la);
            return;
        }
        float *tmp = (float *)realloc(la->samples, (size_t)new_cap * sizeof(float));
        if (!tmp) {
            LA_UNLOCK(la);
            return;
        }
        la->samples = tmp;
        la->capacity = new_cap;
    }
    memcpy(la->samples + (size_t)la->n_samples, data, (size_t)n_new * sizeof(float));
    la->n_samples += n_new;
    LA_SIGNAL(la);
    /* TODO(oom-audit-C1): la->samples grows monotonically; live_reader_thread
     * drains via sample_offset but the underlying buffer is never shrunk.
     * See docs/AUDIT_C1.md §4.1 for the same OOM risk in the per-session
     * AppendManualLiveAudio path. */
    LA_UNLOCK(la);
}

/* Convert a chunk of s16le bytes to float samples and append. */
static void live_audio_convert_and_append(qwen_live_audio_t *la,
                                          const uint8_t *buf, size_t n_bytes) {
    int n_frames = (int)(n_bytes / 2);
    if (n_frames <= 0) return;
    float *tmp = (float *)malloc((size_t)n_frames * sizeof(float));
    if (!tmp) return;
    const int16_t *src = (const int16_t *)buf;
    for (int i = 0; i < n_frames; i++) tmp[i] = src[i] / 32768.0f;
    live_audio_append(la, tmp, n_frames);
    free(tmp);
}

typedef struct {
    qwen_live_audio_t *la;
    int is_wav;
    int data_remaining;  /* bytes remaining in WAV data chunk, -1 if raw */
} live_reader_ctx_t;

#ifdef _WIN32
static DWORD WINAPI live_reader_thread(LPVOID arg) {
#else
static void *live_reader_thread(void *arg) {
#endif
    live_reader_ctx_t *rctx = (live_reader_ctx_t *)arg;
    qwen_live_audio_t *la = rctx->la;
    int is_wav = rctx->is_wav;
    int data_remaining = rctx->data_remaining;
    free(rctx);

    /* Read stdin in ~2s chunks: 32000 samples * 2 bytes = 64000 bytes */
    const size_t READ_SIZE = 64000;
    uint8_t *buf = (uint8_t *)malloc(READ_SIZE);
    if (!buf) {
        LA_LOCK(la);
        la->eof = 1;
        LA_SIGNAL(la);
        LA_UNLOCK(la);
#ifdef _WIN32
        return 0;
#else
        return NULL;
#endif
    }

    while (1) {
        size_t want = READ_SIZE;
        if (is_wav && data_remaining >= 0) {
            if (data_remaining == 0) break;
            if (want > (size_t)data_remaining) want = (size_t)data_remaining;
        }
        size_t n = fread(buf, 1, want, stdin);
        if (n == 0) break;
        if (is_wav && data_remaining >= 0) data_remaining -= (int)n;
        live_audio_convert_and_append(la, buf, n);
    }

    free(buf);
    LA_LOCK(la);
    la->eof = 1;
    LA_SIGNAL(la);
    LA_UNLOCK(la);
#ifdef _WIN32
    return 0;
#else
    return NULL;
#endif
}

qwen_live_audio_t *qwen_live_audio_start_stdin(void) {
    /* Read enough to detect WAV vs raw: we need at least 12 bytes for RIFF+WAVE,
     * but a full WAV header is typically 44 bytes. Read up to 4096 to cover
     * any extended header chunks before the data chunk. */
    uint8_t header[4096];
    size_t hdr_read = fread(header, 1, sizeof(header), stdin);
    if (hdr_read < 4) {
        fprintf(stderr, "qwen_live_audio_start_stdin: no data on stdin\n");
        return NULL;
    }

    int is_wav = 0;
    int wav_sample_rate = 0;
    int wav_channels = 0;
    int wav_bits = 0;
    int wav_format = 0;
    int data_chunk_size = -1;
    size_t data_chunk_offset = 0; /* offset into header[] where PCM data starts */
    size_t pcm_in_header = 0;     /* how many PCM bytes are in the header buffer */

    if (hdr_read >= 44 && memcmp(header, "RIFF", 4) == 0 && memcmp(header + 8, "WAVE", 4) == 0) {
        is_wav = 1;
        /* Parse WAV chunks */
        const uint8_t *p = header + 12;
        const uint8_t *end = header + hdr_read;
        while (p + 8 <= end) {
            uint32_t chunk_size = read_u32(p + 4);
            if (memcmp(p, "fmt ", 4) == 0 && chunk_size >= 16) {
                wav_format = read_u16(p + 8);
                wav_channels = read_u16(p + 10);
                wav_sample_rate = read_u32(p + 12);
                wav_bits = read_u16(p + 22);
            } else if (memcmp(p, "data", 4) == 0) {
                data_chunk_size = (int)chunk_size;
                data_chunk_offset = (size_t)(p + 8 - header);
                pcm_in_header = hdr_read - data_chunk_offset;
                if (pcm_in_header > (size_t)data_chunk_size)
                    pcm_in_header = (size_t)data_chunk_size;
                break; /* data chunk found, start streaming */
            }
            p += 8 + chunk_size;
            if (chunk_size & 1) p++;
        }

        if (wav_format != 1 || wav_bits != 16 || wav_channels < 1) {
            fprintf(stderr, "qwen_live_audio_start_stdin: unsupported WAV format "
                    "(need 16-bit PCM, got fmt=%d bits=%d)\n", wav_format, wav_bits);
            return NULL;
        }
        if (wav_sample_rate != SAMPLE_RATE) {
            fprintf(stderr, "qwen_live_audio_start_stdin: WAV sample rate is %d Hz, "
                    "but live streaming requires 16000 Hz.\n"
                    "  Hint: pipe through ffmpeg first:\n"
                    "    ... | ffmpeg -i pipe:0 -ar 16000 -ac 1 -f s16le pipe:1 | "
                    "./qwen_asr --stdin --stream\n", wav_sample_rate);
            return NULL;
        }
        if (wav_channels != 1) {
            fprintf(stderr, "qwen_live_audio_start_stdin: WAV has %d channels, "
                    "but live streaming requires mono.\n"
                    "  Hint: pipe through ffmpeg first:\n"
                    "    ... | ffmpeg -i pipe:0 -ar 16000 -ac 1 -f s16le pipe:1 | "
                    "./qwen_asr --stdin --stream\n", wav_channels);
            return NULL;
        }
        if (data_chunk_offset == 0) {
            fprintf(stderr, "qwen_live_audio_start_stdin: WAV data chunk not found in header\n");
            return NULL;
        }
        if (qwen_verbose >= 2)
            fprintf(stderr, "Live stdin: WAV detected (%d Hz, %d-bit, %d ch, data=%d bytes)\n",
                    wav_sample_rate, wav_bits, wav_channels, data_chunk_size);
    } else {
        if (qwen_verbose >= 2)
            fprintf(stderr, "Live stdin: treating as raw s16le 16kHz mono\n");
    }

    /* Allocate live audio context */
    qwen_live_audio_t *la = (qwen_live_audio_t *)calloc(1, sizeof(qwen_live_audio_t));
    if (!la) return NULL;
#ifdef _WIN32
    InitializeCriticalSection(&la->mutex);
    InitializeConditionVariable(&la->cond);
#else
    pthread_mutex_init(&la->mutex, NULL);
    pthread_cond_init(&la->cond, NULL);
#endif

    /* Convert and append any PCM data already read in the header buffer */
    if (is_wav && pcm_in_header > 0) {
        live_audio_convert_and_append(la, header + data_chunk_offset, pcm_in_header);
    } else if (!is_wav) {
        /* Raw: everything we read is PCM data */
        live_audio_convert_and_append(la, header, hdr_read);
    }

    /* Spawn reader thread */
    live_reader_ctx_t *rctx = (live_reader_ctx_t *)malloc(sizeof(live_reader_ctx_t));
    if (!rctx) {
        qwen_live_audio_free(la);
        return NULL;
    }
    rctx->la = la;
    rctx->is_wav = is_wav;
    rctx->data_remaining = is_wav ? (data_chunk_size - (int)pcm_in_header) : -1;

#ifdef _WIN32
    la->thread = CreateThread(NULL, 0, live_reader_thread, rctx, 0, NULL);
    if (!la->thread) {
        fprintf(stderr, "qwen_live_audio_start_stdin: failed to create reader thread\n");
        free(rctx);
        qwen_live_audio_free(la);
        return NULL;
    }
#else
    if (pthread_create(&la->thread, NULL, live_reader_thread, rctx) != 0) {
        fprintf(stderr, "qwen_live_audio_start_stdin: failed to create reader thread\n");
        free(rctx);
        qwen_live_audio_free(la);
        return NULL;
    }
#endif

    return la;
}

void qwen_live_audio_free(qwen_live_audio_t *la) {
    if (!la) return;
    /* If thread was started, wait for it to finish */
#ifdef _WIN32
    if (la->thread) {
        WaitForSingleObject(la->thread, INFINITE);
        CloseHandle(la->thread);
    }
    DeleteCriticalSection(&la->mutex);
    /* CONDITION_VARIABLE doesn't need explicit destruction on Windows */
#else
    if (la->thread) {
        pthread_join(la->thread, NULL);
    }
    pthread_mutex_destroy(&la->mutex);
    pthread_cond_destroy(&la->cond);
#endif
    free(la->samples);
    free(la);
}
