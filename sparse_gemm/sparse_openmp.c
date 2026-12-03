#include "sparse_gemm.h"
#include <stdio.h>

int gemm_sparse_openmp(const float *a, const sparse_weights *w, float *c, size_t m)
{
    // Sanity check for input pointers
    if (!a || !w || !c)
        return SPARSE_ERROR;

    const size_t k        = w->k;      // Dimension K: columns of A, rows of W
    const size_t n        = w->n;      // Dimension N: total columns of W and C
    const size_t n_groups = n / 4;     // Number of 4-column groups

// Directive to parallelize loops across OpenMP threads
#ifdef _OPENMP
#pragma omp parallel for
#endif
    // For each row of output matrix C (dimension M)
    for (size_t i = 0; i < m; ++i) {
        // For each group of 4 output columns
        for (size_t g = 0; g < n_groups; ++g) {
            // Vector of 4 float accumulators initialized to 0.0f
            // (one per column in the group)
            float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

            // Loop over non-zero 4x4 blocks stored in W for this column group
            for (size_t p = w->block_col_ptr[g]; p < w->block_col_ptr[g + 1]; ++p) {
                // Starting index of the 4 elements of A for this block-row
                const size_t k0 = 4 * (size_t)w->block_row_idx[p];

                // Loop over the 4 rows of the 4x4 block of W
                for (size_t r = 0; r < 4; ++r) {
                    // Load input element A[i, k0 + r]
                    const float av = a[i * k + k0 + r];

                    // Multiply av by the 4 weights of row r and accumulate
                    // into acc[0..3]
                    for (size_t col = 0; col < 4; ++col)
                        acc[col] += av * w->block_values[16 * p + 4 * r + col];
                }
            }

            // Store the 4 final results in C[i, 4g .. 4g+3]
            for (size_t col = 0; col < 4; ++col)
                c[i * n + 4 * g + col] = acc[col];
        }
    }

    return SPARSE_OK;
}