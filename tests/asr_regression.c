/* Link with -Wl,--wrap=qwen_decoder_forward to compare actual decoded IDs
 * across two Release builds. Usage: asr_regression MODEL WAV [stream] */
#include "qwen_asr.h"
#include "qwen_asr_kernels.h"
#include "qwen_asr_audio.h"
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

int __real_qwen_decoder_forward(qwen_ctx_t *, const float *);
int __wrap_qwen_decoder_forward(qwen_ctx_t *ctx, const float *x) {
    int id = __real_qwen_decoder_forward(ctx, x);
    printf(" %d", id);
    return id;
}

static double now_ms(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return 1000.0 * t.tv_sec + 1e-6 * t.tv_nsec;
}

int main(int argc, char **argv) {
    if (argc < 3) return 2;
    int n = 0;
    float *samples = qwen_load_wav(argv[2], &n);
    if (!samples) return 1;
    qwen_verbose = 0;
    qwen_set_threads(4);
    double start = now_ms();
    qwen_ctx_t *ctx = qwen_load(argv[1]);
    double loaded = now_ms();
    if (!ctx) { free(samples); return 1; }
    ctx->decode_temperature = 0.0f;
    char *text = argc > 3 ? qwen_transcribe_stream(ctx, samples, n)
                          : qwen_transcribe_audio(ctx, samples, n);
    double done = now_ms();
    fprintf(stderr, "threads=%d load=%.3f transcribe=%.3f ms\n",
            qwen_get_threads(), loaded-start, done-loaded);
    int ok = text != NULL;
    if (ok) printf("\n%s\n", text);
    free(text);
    free(samples);
    qwen_free(ctx);
    qwen_set_threads(1);
    return !ok;
}
