/* Terminal front end for the engine; also used to test it without Qt.
 * Usage: shitgpt-cli model.bin "prompt" [max_tokens] [temperature] [seed] */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "shitgpt.h"

static int put(unsigned char b, void *user) {
    (void)user;
    fputc(b, stdout);
    fflush(stdout);
    return 0;
}

int main(int argc, char **argv) {
    if (argc < 3) {
        fprintf(stderr, "usage: %s model.bin \"prompt\" [max_tokens] [temperature] [seed]\n", argv[0]);
        return 1;
    }
    char err[256];
    sg_model *m = sg_load(argv[1], err, sizeof err);
    if (!m) { fprintf(stderr, "error: %s\n", err); return 1; }

    sg_params p = sg_default_params();
    if (argc > 3) p.max_tokens = atoi(argv[3]);
    if (argc > 4) p.temperature = (float)atof(argv[4]);
    if (argc > 5) p.seed = atoll(argv[5]);

    struct timespec a, b;
    clock_gettime(CLOCK_MONOTONIC, &a);
    int n = sg_generate(m, argv[2], strlen(argv[2]), &p, put, NULL);
    clock_gettime(CLOCK_MONOTONIC, &b);
    double s = (b.tv_sec - a.tv_sec) + (b.tv_nsec - a.tv_nsec) / 1e9;
    fprintf(stderr, "\n[%d tokens, %.0f tok/s]\n", n, n / s);
    sg_free(m);
    return 0;
}
