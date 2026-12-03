#include "sparse_gemm.h"
#include <stdio.h>
#include <arm_neon.h>

int gemm_sparse_neon(const float *a, const sparse_weights *w, float *c, size_t m)
{
    // Sanity check for input pointers
    if (!a || !w || !c)
        return SPARSE_ERROR;

    const size_t k      = w->k;       // Dimension K: columns of A, rows of W
    const size_t n      = w->n;       // Dimension N: total columns of W and C 
    const size_t groups = n / 4;      // Number of 4-column groups 

    // For each row of output matrix C (dimension M) 
    for (size_t i = 0; i < m; ++i) {
        // Pointers for row i of matrices A and C
        const float *a_row = a + i * k;
        float       *c_row = c + i * n;

        // For each group of 4 output columns
        for (size_t g = 0; g < groups; ++g) {
            // Vector of 4 float accumulators initialized to 0.0f (one per column in the group) 
            float32x4_t acc = vdupq_n_f32(0.0f);

            // Start and end indices of the non-zero blocks belonging to column group g
            const uint32_t p_begin = w->block_col_ptr[g];
            const uint32_t p_end   = w->block_col_ptr[g + 1];

            // Loop over non-zero 4x4 blocks stored in W for this column group 
            for (uint32_t p = p_begin; p < p_end; ++p) {
                // Pointer to the 4 elements of A for this block-row 
                const float *a_blk = a_row + 4 * (size_t)w->block_row_idx[p];
                // Pointer to the 16 float weights of block p
                const float *w_blk = w->block_values + 16 * (size_t)p;

                // Process the 4 rows of the 4x4 block (r = 0,..,3) 
                // 1) vdupq_n_f32: broadcast scalar A into all 4 vector lanes
                // 2) vld1q_f32: load 4 contiguous weights of block row r
                // 3) vfmaq_f32: Fused Multiply-Accumulate 
                 
                acc = vfmaq_f32(acc, vdupq_n_f32(a_blk[0]), vld1q_f32(w_blk +  0));
                acc = vfmaq_f32(acc, vdupq_n_f32(a_blk[1]), vld1q_f32(w_blk +  4));
                acc = vfmaq_f32(acc, vdupq_n_f32(a_blk[2]), vld1q_f32(w_blk +  8));
                acc = vfmaq_f32(acc, vdupq_n_f32(a_blk[3]), vld1q_f32(w_blk + 12));
            }

            // Store the 4 accumulated floats directly into matrix C 
            vst1q_f32(c_row + 4 * g, acc);
        }
    }
    return SPARSE_OK;
}
