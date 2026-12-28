/* Device plumbing: allocation, host<->device copies, error handling, device info.
 * Kept intentionally small: this trainer owns its memory explicitly instead of
 * having a caching allocator, because the whole point is a deterministic VRAM
 * peak that can be predicted before the run (see plan.c). */
#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>

#include "sow.h"
#include "kernels.h"

static cublasHandle_t g_blas = nullptr;
static std::string    g_dev_name;
static size_t         g_live_bytes = 0;
static size_t         g_peak_bytes = 0;

cublasHandle_t sow_blas(void) {
    if (!g_blas) {
        if (cublasCreate(&g_blas) != CUBLAS_STATUS_SUCCESS) sow_die("cublasCreate failed");
        cublasSetMathMode(g_blas, CUBLAS_DEFAULT_MATH);
    }
    return g_blas;
}

const char *sow_dev_name(void) { return g_dev_name.c_str(); }

size_t sow_dtype_size(SowDtype dt) {
    switch (dt) {
    case SOW_I8:  return 1;
    case SOW_F16: return 2;
    case SOW_F32: return 4;
    case SOW_I32: return 4;
    }
    return 0;
}

const char *sow_dtype_name(SowDtype dt) {
    switch (dt) {
    case SOW_I8:  return "int8";
    case SOW_F16: return "fp16";
    case SOW_F32: return "fp32";
    case SOW_I32: return "int32";
    }
    return "?";
}

void sow_check(int code, const char *what, const char *file, int line) {
    if (code == (int)cudaSuccess) return;
    fprintf(stderr, "[cuda] %s failed at %s:%d: %s\n", what, file, line,
            cudaGetErrorString((cudaError_t)code));
    exit(1);
}

/* cuBLAS has its own status enum. Passing it to sow_check() decodes it with
 * cudaGetErrorString, which happened to render CUBLAS_STATUS_INVALID_VALUE (9) as
 * "profiler already started" -- a cudaError_t value that means something entirely
 * different. Keep the two namespaces apart. */
void sow_check_blas(int code, const char *what, const char *file, int line) {
    if (code == (int)CUBLAS_STATUS_SUCCESS) return;
    const char *s = "?";
    switch (code) {
    case CUBLAS_STATUS_NOT_INITIALIZED: s = "NOT_INITIALIZED"; break;
    case CUBLAS_STATUS_ALLOC_FAILED:    s = "ALLOC_FAILED"; break;
    case CUBLAS_STATUS_INVALID_VALUE:   s = "INVALID_VALUE (bad dim or leading dimension)"; break;
    case CUBLAS_STATUS_ARCH_MISMATCH:   s = "ARCH_MISMATCH"; break;
    case CUBLAS_STATUS_MAPPING_ERROR:   s = "MAPPING_ERROR"; break;
    case CUBLAS_STATUS_EXECUTION_FAILED: s = "EXECUTION_FAILED"; break;
    case CUBLAS_STATUS_NOT_SUPPORTED:   s = "NOT_SUPPORTED"; break;
    case CUBLAS_STATUS_LICENSE_ERROR:   s = "LICENSE_ERROR"; break;
    }
    fprintf(stderr, "[cublas] %s failed at %s:%d: %s\n", what, file, line, s);
    exit(1);
}

void sow_dev_init(int device_index) {
    int ndev = 0;
    SOW_OK(cudaGetDeviceCount(&ndev));
    if (ndev == 0) sow_die("no CUDA device found");
    if (device_index < 0 || device_index >= ndev) {
        printf("[env] requested device %d but only %d present -> using 0\n", device_index, ndev);
        device_index = 0;
    }
    SOW_OK(cudaSetDevice(device_index));
    cudaDeviceProp p;
    SOW_OK(cudaGetDeviceProperties(&p, device_index));
    g_dev_name = p.name;
    size_t free_b = 0, total_b = 0;
    SOW_OK(cudaMemGetInfo(&free_b, &total_b));
    printf("[env] GPU %d: %s  sm_%d%d  %.2f GiB total, %.2f GiB free, %d SMs\n",
           device_index, p.name, p.major, p.minor,
           total_b / 1073741824.0, free_b / 1073741824.0, p.multiProcessorCount);
    if (p.major < 7)
        printf("[env] WARNING: sm_%d%d has no fp16 tensor cores; fp16 will only save memory here\n",
               p.major, p.minor);
}

void sow_dev_alloc(SowT *t) {
    size_t esz = sow_dtype_size(t->dt);
    int64_t n = 1;
    for (int i = 0; i < t->ndim; i++) n *= t->ne[i];
    t->bytes = (size_t)n * esz;
    if (t->bytes == 0) { t->ptr = nullptr; return; }
    SOW_OK(cudaMalloc(&t->ptr, t->bytes));
    g_live_bytes += t->bytes;
    if (g_live_bytes > g_peak_bytes) g_peak_bytes = g_live_bytes;
}

void sow_dev_free(SowT *t) {
    if (t->ptr) {
        SOW_OK(cudaFree(t->ptr));
        if (t->bytes <= g_live_bytes) g_live_bytes -= t->bytes;
        t->ptr = nullptr;
        t->bytes = 0;
    }
}

void sow_dev_zero(SowT *t) {
    if (t->ptr && t->bytes) SOW_OK(cudaMemset(t->ptr, 0, t->bytes));
}

void sow_dev_upload(SowT *t, const void *host_src, size_t bytes) {
    if (bytes > t->bytes)
        sow_die("upload into '%s' overflow: %zu > %zu", t->name, bytes, t->bytes);
    SOW_OK(cudaMemcpy(t->ptr, host_src, bytes, cudaMemcpyHostToDevice));
}

void sow_dev_download(SowT *t, void *host_dst, size_t bytes) {
    if (bytes > t->bytes)
        sow_die("download from '%s' overflow: %zu > %zu", t->name, bytes, t->bytes);
    SOW_OK(cudaMemcpy(host_dst, t->ptr, bytes, cudaMemcpyDeviceToHost));
}

void sow_dev_sync(void) { SOW_OK(cudaDeviceSynchronize()); }

void sow_dev_reset_peak(void) { g_peak_bytes = g_live_bytes; }

/* Own-accounting peak. cudaMemGetInfo-based watermarks cannot tell "this process
 * owns it" from "the context/workspaces own it", and the whole budget argument in
 * plan.c depends on knowing which is which. */
double sow_dev_peak_gb(void) { return (double)g_peak_bytes / 1e9; }
double sow_dev_used_gb(void) { return (double)g_live_bytes / 1e9; }
