#include "sparse_gemm.h"
#include <stdio.h>

int gemm_sparse_tiled(const float *a, const sparse_weights *w, float *c,
                        size_t m)
{
    // Sanity check for input pointers
    if (!a || !w || !c)
        return SPARSE_ERROR;

    const size_t k      = w->k;       // Dimension K: columns of A, rows of W
    const size_t n      = w->n;       // Dimension N: total columns of W and C
    const size_t groups = n / 4;      // Number of 4-column groups

    // Process 4 rows of A and C at a time
    for (size_t ii = 0; ii < m; ii += 4) {

        // Determine how many rows can actually be processed
        // (4 normally, fewer for the last tile if m is not divisible by 4)
        size_t rows_to_process;
        if (ii + 4 <= m) {
            rows_to_process = 4;
        } else {
            rows_to_process = m - ii;
        }

        // For each group of 4 output columns
        for (size_t g = 0; g < groups; ++g) {

            // 4x4 tile of accumulators:
            // 4 rows of C x 4 columns of C
            float acc[4][4] = {{0.0f}};

            // Start and end indices of non-zero blocks belonging to column group g
            const uint32_t p_begin = w->block_col_ptr[g];
            const uint32_t p_end   = w->block_col_ptr[g + 1];

            // Iterate over non-zero 4x4 blocks belonging to group g
            for (uint32_t p = p_begin; p < p_end; ++p) {

                // Pointer to the 16 weights of the current 4x4 block in W
                const float *w_blk = w->block_values + 16 * p;

                // Load the 16 weights of the block into scalar variables
                float w00 = w_blk[0],  w01 = w_blk[1];
                float w02 = w_blk[2],  w03 = w_blk[3];

                float w10 = w_blk[4],  w11 = w_blk[5];
                float w12 = w_blk[6],  w13 = w_blk[7];

                float w20 = w_blk[8],  w21 = w_blk[9];
                float w22 = w_blk[10], w23 = w_blk[11];

                float w30 = w_blk[12], w31 = w_blk[13];
                float w32 = w_blk[14], w33 = w_blk[15];

                // Determine the corresponding 4 input columns in A
                uint32_t a_col = w->block_row_idx[p] * 4;

                // Process each of the rows in the current row tile
                for (size_t i = 0; i < rows_to_process; ++i) {

                    // Pointer to the 4 input values in row (ii + i) of A
                    const float *a_ptr = a + (ii + i) * k + a_col;

                    // Load the 4 input values from A
                    float a0 = a_ptr[0];
                    float a1 = a_ptr[1];
                    float a2 = a_ptr[2];
                    float a3 = a_ptr[3];

                    // Multiply and accumulate the contribution of the current block
                    // into the 4 output columns of the current row
                    acc[i][0] += a0 * w00 + a1 * w10 + a2 * w20 + a3 * w30;
                    acc[i][1] += a0 * w01 + a1 * w11 + a2 * w21 + a3 * w31;
                    acc[i][2] += a0 * w02 + a1 * w12 + a2 * w22 + a3 * w32;
                    acc[i][3] += a0 * w03 + a1 * w13 + a2 * w23 + a3 * w33;
                }
            }

            // Store the 4x4 tile of results into the corresponding positions in C
            for (size_t i = 0; i < rows_to_process; ++i) {

                float *c_ptr = c + (ii + i) * n + 4 * g;

                c_ptr[0] = acc[i][0];
                c_ptr[1] = acc[i][1];
                c_ptr[2] = acc[i][2];
                c_ptr[3] = acc[i][3];
            }
        }
    }

    return SPARSE_OK;
}