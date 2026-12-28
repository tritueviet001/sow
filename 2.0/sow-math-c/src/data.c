/* Data: mmap the uint16 token stream and sample windows from it.
 *
 * Same .bin the PyTorch trainer consumes (sow-math/data_pkg/math_add8m.bin,
 * 145.479.034 uint16 tokens), so no tokenizer is needed on this path at all --
 * the corpus is already tokenised and EOD-0 separated.
 *
 * The offset RNG is splitmix64 keyed by (seed, step), NOT the reference's
 * np.random.default_rng([seed, step]). Batch ORDER therefore differs from the
 * PyTorch trainer; the two are comparable statistically, not bit-for-bit. This
 * is a documented deviation (see README).
 */
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "sow.h"

typedef struct {
    const uint16_t *tok;
    int64_t n;
    int ctx, bsz, seed;
    int fd;
    size_t map_len;
    void *map;
} SowData;

int sow_data_open(SowData *d, const char *path, int ctx, int bsz, int seed) {
    memset(d, 0, sizeof(*d));
    d->ctx = ctx;
    d->bsz = bsz;
    d->seed = seed;
    d->fd = open(path, O_RDONLY);
    if (d->fd < 0) { perror("[data] open"); return -1; }
    struct stat st;
    if (fstat(d->fd, &st) != 0 || st.st_size < 1024) {
        fprintf(stderr, "[data] %s: too small or unreadable\n", path);
        return -1;
    }
    d->map_len = (size_t)st.st_size;
    d->map = mmap(NULL, d->map_len, PROT_READ, MAP_PRIVATE, d->fd, 0);
    if (d->map == MAP_FAILED) { perror("[data] mmap"); return -1; }
    d->tok = (const uint16_t *)d->map;
    d->n = (int64_t)(d->map_len / 2);
    if (d->n <= ctx + 2) { fprintf(stderr, "[data] %s: %lld tokens is too few\n", path, (long long)d->n); return -1; }
    printf("[data] %s: %lld tokens\n", path, (long long)d->n);
    return 0;
}

void sow_data_close(SowData *d) {
    if (d->map && d->map != MAP_FAILED) munmap(d->map, d->map_len);
    if (d->fd >= 0) close(d->fd);
    d->map = NULL;
    d->fd = -1;
}

/* One deterministic batch. Writes [bsz, ctx] of x and y into host int32 arrays
 * (int32 rather than int64 because the embedding indices are < 65536). */
void sow_data_batch(SowData *d, long long step, int32_t *x, int32_t *y) {
    uint64_t rng = sow_rng_seed((uint64_t)d->seed, (uint64_t)step);
    int64_t span = d->n - d->ctx - 1;
    for (int b = 0; b < d->bsz; b++) {
        int64_t off = (int64_t)(sow_splitmix64(&rng) % (uint64_t)span);
        for (int t = 0; t < d->ctx; t++) {
            x[(size_t)b * d->ctx + t] = (int32_t)d->tok[off + t];
            y[(size_t)b * d->ctx + t] = (int32_t)d->tok[off + t + 1];
        }
    }
}
