/*!
* This file is part of GPBoost a C++ library for combining
*	boosting with Gaussian process and mixed effects models
*
* Copyright (c) 2020 Fabio Sigrist. All rights reserved.
*
* Licensed under the Apache License Version 2.0. See LICENSE file in the project root for license information.
*/
#ifndef GPB_CUDA_MATRIX_KERNELS_H_
#define GPB_CUDA_MATRIX_KERNELS_H_
// Matrix operations on the device that several CUDA sources use (src/GPBoost/*.cu), defined in cuda_kernel.cu
#ifdef USE_CUDA_GP
#include <cstdint>
#include <cuda_runtime.h>

namespace GPBoost {

    /*!
    * \brief Y = diag(d) X on 'stream' for an n x (size / n) column-major matrix X with 'size' entries (Y = X is allowed)
    * \return False if the kernel cannot be launched
    */
    bool ScaleRowsColumnMajorOnDevice(int64_t n,
        int64_t size,
        const double* d,
        const double* X,
        double* Y,
        cudaStream_t stream);

    /*!
    * \brief Y = A X on 'stream' for a CSR matrix A with 'num_rows' rows and 'num_rows_X' columns and column-major matrices X
    *       and Y with 'num_cols' columns. Every entry of Y is summed in the order of the entries of its row of A and without
    *       fused multiply-adds, as by Eigen for a row-major sparse matrix times a vector, which gives the same results as on
    *       the CPU in every run
    * \return False if the kernel cannot be launched
    */
    bool CsrTimesDenseOnDevice(int num_rows,
        int num_cols,
        int num_rows_X,
        const int* row_ptr,
        const int* col_idx,
        const double* values,
        const double* X,
        double* Y,
        cudaStream_t stream);

}  // namespace GPBoost

#endif  // USE_CUDA_GP
#endif  // GPB_CUDA_MATRIX_KERNELS_H_
