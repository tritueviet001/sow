/* Host-side helpers: fatal errors and plain file IO. Deliberately free of any
 * CUDA call so that `--plan` keeps working on a machine with no GPU. */
#include "sow.h"
#include <stdarg.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

void sow_die(const char *fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    fputs("[fatal] ", stderr);
    vfprintf(stderr, fmt, ap);
    fputc('\n', stderr);
    va_end(ap);
    exit(1);
}

/* Tensor constructors. They only fill the struct -- allocation is a separate
 * sow_dev_alloc() call, so the same helpers describe device and host layouts. */
SowT sow_t2(SowDtype dt, int64_t rows, int64_t cols, const char *name) {
    SowT t;
    memset(&t, 0, sizeof(t));
    t.dt = dt;
    t.ndim = 2;
    t.ne[0] = rows;
    t.ne[1] = cols;
    snprintf(t.name, sizeof(t.name), "%s", name);
    return t;
}

SowT sow_t3(SowDtype dt, int64_t b, int64_t tt, int64_t c, const char *name) {
    SowT t;
    memset(&t, 0, sizeof(t));
    t.dt = dt;
    t.ndim = 3;
    t.ne[0] = b;
    t.ne[1] = tt;
    t.ne[2] = c;
    snprintf(t.name, sizeof(t.name), "%s", name);
    return t;
}

int64_t sow_file_size(const char *path) {
    struct stat st;
    if (stat(path, &st) != 0) return -1;
    return (int64_t)st.st_size;
}

char *sow_read_file(const char *path, size_t *out_len) {
    int64_t n = sow_file_size(path);
    if (n < 0) return NULL;
    FILE *f = fopen(path, "rb");
    if (!f) return NULL;
    char *buf = (char *)malloc((size_t)n + 1);
    if (!buf) { fclose(f); return NULL; }
    if (n > 0 && fread(buf, 1, (size_t)n, f) != (size_t)n) { free(buf); fclose(f); return NULL; }
    buf[n] = '\0';
    fclose(f);
    if (out_len) *out_len = (size_t)n;
    return buf;
}

/* Atomic write: a partial file must never be mistaken for a good checkpoint,
 * which is the same rule sow_math_train.py follows for its .pt files. */
int sow_write_file_atomic(const char *path, const void *data, size_t len) {
    char tmp[1200];
    snprintf(tmp, sizeof(tmp), "%s.tmp", path);
    FILE *f = fopen(tmp, "wb");
    if (!f) return -1;
    if (len && fwrite(data, 1, len, f) != len) { fclose(f); unlink(tmp); return -1; }
    if (fflush(f) != 0) { fclose(f); unlink(tmp); return -1; }
    fclose(f);
    if (rename(tmp, path) != 0) { unlink(tmp); return -1; }
    return 0;
}
