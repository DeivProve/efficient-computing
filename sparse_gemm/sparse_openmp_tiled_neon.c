#include <stdio.h>
#include "sparse_gemm.h"
#include <arm_neon.h>
#include <stddef.h>
#include <stdint.h>

int gemm_sparse_openmp_tiled_neon(const float *a, const sparse_weights *w,
                                  float *c, size_t m)
{
    // Sanity check for input pointers
    if (!a || !w || !c)
        return SPARSE_ERROR;

    const size_t k      = w->k;       // Dimension K: columns of A, rows of W
    const size_t n      = w->n;       // Dimension N: total columns of W and C
    const size_t groups = n / 4;      // Number of 4-column groups

// Parallelizing the loop through OpenMP
#ifdef _OPENMP
#pragma omp parallel for
#endif

    // Process 4 rows of A at a time
    for (size_t ii = 0; ii < m; ii += 4) {

        // Determine how many rows can be processed
        size_t rows_to_process;

        if (ii + 4 <= m)
            rows_to_process = 4;
        else
            rows_to_process = m - ii;

        // For each group of 4 columns in W and C
        for (size_t g = 0; g < groups; ++g) {

            // 4 NEON accumulators, one for each row of A
            // Each accumulator contains 4 float
            float32x4_t acc[4] = {
                vdupq_n_f32(0.0f),
                vdupq_n_f32(0.0f),
                vdupq_n_f32(0.0f),
                vdupq_n_f32(0.0f)
            };

            // Initial and final index of non-zero blocks belonging to g
            const uint32_t p_begin = w->block_col_ptr[g];
            const uint32_t p_end   = w->block_col_ptr[g + 1];

            // For each non-zero block of W
            for (uint32_t p = p_begin; p < p_end; ++p) {

                // Pointer to the 16 weights of the current 4x4 block
                const float *w_blk = w->block_values + 16 * (size_t)p;

                // Load the 4 rows of the block in NEON registers
                const float32x4_t w_row0 = vld1q_f32(w_blk + 0);
                const float32x4_t w_row1 = vld1q_f32(w_blk + 4);
                const float32x4_t w_row2 = vld1q_f32(w_blk + 8);
                const float32x4_t w_row3 = vld1q_f32(w_blk + 12);

                // Identify the 4 columns of A corresponding to the 4 rows
                // of the current block of W
                const uint32_t a_col = w->block_row_idx[p] * 4;

                // For each row of the current tile of A
                for (size_t i = 0; i < rows_to_process; ++i) {

                    // Pointer to the corresponding 4 values of A
                    const float *a_ptr = a + (ii + i) * k + a_col;

                    // NEON multiplication and accumulation
                    // Each value of A is replicated in 4 lanes and multiplied
                    // by a row of W
                    acc[i] = vfmaq_f32(
                        acc[i], vdupq_n_f32(a_ptr[0]), w_row0);

                    acc[i] = vfmaq_f32(
                        acc[i], vdupq_n_f32(a_ptr[1]), w_row1);

                    acc[i] = vfmaq_f32(
                        acc[i], vdupq_n_f32(a_ptr[2]), w_row2);

                    acc[i] = vfmaq_f32(
                        acc[i], vdupq_n_f32(a_ptr[3]), w_row3);
                }
            }

            // Write results of each row in C
            for (size_t i = 0; i < rows_to_process; ++i) {

                vst1q_f32(
                    c + (ii + i) * n + 4 * g,
                    acc[i]);
            }
        }
    }

    return SPARSE_OK;
}