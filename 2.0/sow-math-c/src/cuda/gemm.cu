/* GEMM wrappers over cuBLAS.
 *
 * Both operands and the output are ROW-major, which cuBLAS does not speak, so the
 * mapping has to be explicit. Rather than a pair of `trans` flags -- the usual way
 * this gets silently transposed -- the API takes the STORED row/col counts of each
 * operand, which fixes the leading dimensions unambiguously:
 *
 *   C_row[M,N] = alpha * op(A) @ op(B) + beta * C_row[M,N]
 *   (a_rows,a_cols) is (M,K) or (K,M)
 *   (b_rows,b_cols) is (K,N) or (N,K)
 *   lda = b_cols, ldb = a_cols, ldc = N, and both ops are CUBLAS_OP_N.
 *
 * The reasoning: a row-major r x c array reinterpreted column-major IS its own
 * transpose, r x c -> c x r, with leading dimension c. So the object cuBLAS sees
 * is already the orientation we want, and the only free parameter left is the
 * leading dimension, which is just the stored column count.
 *
 * `--selftest` checks this against a CPU triple loop; see main.c.
 */
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cublas_v2.h>
#include <cstdio>

#include "sow.h"
#include "kernels.h"

extern cublasHandle_t sow_blas(void);

/* Row-major r x c array, declared to a column-major BLAS routine with
 * dims P x Q and leading dimension L: declared(p,q) = array(q,p), P = c, Q = r,
 * L = c. I.e. the declared matrix IS the transpose, and the only free parameter
 * is the leading dimension, which is the STORED ROW LENGTH.
 *
 * Target: C_col(N x M) = op(X)(N x K) @ op(Y)(K x M), where
 *   op(X) must equal B_op^T  and  op(Y) must equal A_op^T
 * because C_col = (A_row @ B_row)^T = B_row^T @ A_row^T.
 *
 *   B stored [K,N], B_op = B_stored      -> declared = B_stored^T (N x K) = op(X)  -> OP_N, lda=N
 *   B stored [N,K], B_op = B_stored^T    -> declared = B_stored^T (K x N)          -> OP_T, lda=K
 * and symmetrically for A. Either way lda/ldb is the stored row length, and the
 * trans flag is NOT inferable from the shape alone when K == N -- which is why
 * the caller passes it explicitly rather than the wrapper guessing.
 */
void sow_gemm_f16(const SowT *A, int a_cols, int aT,
                  const SowT *B, int b_cols, int bT,
                  SowT *C, int M, int N, int K, float alpha, float beta) {
    int lda = b_cols, ldb = a_cols, ldc = N;
    SOW_OK_BLAS(cublasGemmEx(sow_blas(), bT ? CUBLAS_OP_T : CUBLAS_OP_N,
                             aT ? CUBLAS_OP_T : CUBLAS_OP_N,
                             N, M, K,
                             &alpha,
                             B->ptr, CUDA_R_16F, lda,
                             A->ptr, CUDA_R_16F, ldb,
                             &beta,
                             C->ptr, CUDA_R_16F, ldc,
                             CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
}

/* fp32 operands with fp32 accumulation, for the parts the reference keeps in full
 * precision (and for the self-test's reference cross-check). */
void sow_gemm_f32(const SowT *A, int a_cols, int aT,
                  const SowT *B, int b_cols, int bT,
                  SowT *C, int M, int N, int K, float alpha, float beta) {
    int lda = b_cols, ldb = a_cols, ldc = N;
    SOW_OK_BLAS(cublasGemmEx(sow_blas(), bT ? CUBLAS_OP_T : CUBLAS_OP_N,
                             aT ? CUBLAS_OP_T : CUBLAS_OP_N,
                             N, M, K,
                             &alpha,
                             B->ptr, CUDA_R_32F, lda,
                             A->ptr, CUDA_R_32F, ldb,
                             &beta,
                             C->ptr, CUDA_R_32F, ldc,
                             CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));
}

/* int8 x int8 -> int32. The forward pass multiplies int8 activation codes by
 * ternary weight codes {-1,0,+1}, so the product is EXACT in integers -- this is
 * the one place where narrowing actually costs nothing, and Turing's int8 tensor
 * cores run it at twice the fp16 rate. */
void sow_gemm_i8(const SowT *A, int a_cols, int aT,
                 const SowT *B, int b_cols, int bT,
                 SowT *C, int M, int N, int K) {
    int lda = b_cols, ldb = a_cols, ldc = N;
    const int32_t one = 1, zero = 0;
    SOW_OK_BLAS(cublasGemmEx(sow_blas(), bT ? CUBLAS_OP_T : CUBLAS_OP_N,
                             aT ? CUBLAS_OP_T : CUBLAS_OP_N,
                             N, M, K,
                             &one,
                             B->ptr, CUDA_R_8I, lda,
                             A->ptr, CUDA_R_8I, ldb,
                             &zero,
                             C->ptr, CUDA_R_32I, ldc,
                             CUBLAS_COMPUTE_32I, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
}
