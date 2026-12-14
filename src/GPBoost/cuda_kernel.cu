/*!
* This file is part of GPBoost a C++ library for combining
*	boosting with Gaussian process and mixed effects models
*
* Copyright (c) 2020 Fabio Sigrist. All rights reserved.
*
* Licensed under the Apache License Version 2.0. See LICENSE file in the project root for license information.
*/
#ifdef USE_CUDA_GP
#include <algorithm>
#include <atomic>
#include <climits>
#include <cstdint>
#include <limits>
#include <math.h>
#include <memory>
#include <mutex>
#include <vector>
#include <GPBoost/GP_utils.h>
#include <GPBoost/cov_fcts_scalar.h>
#include <GPBoost/kd_tree.h>
#include <GPBoost/cuda_context.h>
#include <GPBoost/cuda_matrix_kernels.h>
#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <cusparse.h>
#include <device_launch_parameters.h>
#include <LightGBM/utils/log.h>
using LightGBM::Log;

namespace GPBoost {

    bool gpu_context_available() {
        return GPUContext::Get().Available();
    }

    /*! \brief Descriptors of a sparse-sparse product, destroyed at the end of the scope */
    struct SpGEMMDescriptors {
        cusparseSpMatDescr_t A = nullptr;
        cusparseSpMatDescr_t B = nullptr;
        cusparseSpMatDescr_t C = nullptr;
        cusparseSpGEMMDescr_t spgemm = nullptr;

        ~SpGEMMDescriptors() {
            if (spgemm != nullptr) {
                cusparseSpGEMM_destroyDescr(spgemm);
            }
            if (C != nullptr) {
                cusparseDestroySpMat(C);
            }
            if (B != nullptr) {
                cusparseDestroySpMat(B);
            }
            if (A != nullptr) {
                cusparseDestroySpMat(A);
            }
        }
    };


    /*!
    * \brief 'space_time_gneiting' covariance with nu = 0.5, 1.5, or 2.5 with the same operations as
    *		'SpaceTimeGneitingCovariance_vec' in cov_fcts.h. Eigen sums the squares of the spatial differences in another order
    *		for more than two spatial coordinates
    * \param coords_candidate Time (first coordinate) and spatial coordinates of the candidate neighbor
    * \param coords_query Time and spatial coordinates of the point whose neighbors are searched
    */
    __device__ double SpaceTimeGneitingCovarianceDevice(const double* coords_candidate,
        const double* coords_query,
        int dim,
        const double* pars,
        int half_integer_order) {
        const int dim_space = dim - 1;
        const double dist_time = fabs(coords_candidate[0] - coords_query[0]);
        const double dist_space = sqrt(SquaredDistance(coords_candidate + 1, coords_query + 1, dim_space));
        double psi, scaled_dist, scaled_var;
        SpaceTimeGneitingTerms(dist_time, dist_space, dim_space, pars, psi, scaled_dist, scaled_var);
        return MaternCovariance(scaled_dist, scaled_var, half_integer_order);
    }

    /*!
    * \brief Covariance of a candidate neighbor and a point for 'score_type' 1 (Matern), 2 ('space_time_gneiting'), 3 (Gaussian),
    *		or 4 (powered exponential), see 'find_nearest_neighbors_bruteforce_GPU'
    */
    __device__ double CovarianceDevice(int score_type,
        const double* coords_candidate,
        const double* coords_query,
        int dim,
        const double* cov_pars,
        int half_integer_order) {
        if (score_type == 2) {
            return SpaceTimeGneitingCovarianceDevice(coords_candidate, coords_query, dim, cov_pars, half_integer_order);
        }
        const double dist = sqrt(SquaredDistance(coords_candidate, coords_query, dim));
        if (score_type == 1) {
            return MaternCovariance(cov_pars[1] * dist, cov_pars[0], half_integer_order);
        }
        if (score_type == 3) {
            return GaussianCovariance(dist, cov_pars[0], cov_pars[1]);
        }
        return PoweredExponentialCovariance(dist, cov_pars[0], cov_pars[1], cov_pars[2]);
    }

    /*!
    * \brief 'CovarianceDevice' in single precision, from the differences of the coordinates in double precision. Its absolute
    *		error is a few units in the last place times the variance: the relative errors of the distances and of the factor
    *		of the Gneiting function are multiplied by the derivatives of x -> x^-e and of the Matern function, which are bounded
    * \param cov_pars The parameters of 'CovarianceDevice' in single precision
    */
    __device__ float CovarianceFloat(int score_type,
        const double* coords_candidate,
        const double* coords_query,
        int dim,
        const float* cov_pars,
        int half_integer_order) {
        int first_space = 1;
        if (score_type == 1) {
            first_space = 0;
        }
        float squared_dist_space = 0.f;
        for (int k = first_space; k < dim; ++k) {
            const float diff = (float)(coords_candidate[k] - coords_query[k]);
            squared_dist_space += diff * diff;
        }
        if (score_type == 1) {
            return MaternCovariance(cov_pars[1] * sqrtf(squared_dist_space), cov_pars[0], half_integer_order);
        }
        const float dist_time = fabsf((float)(coords_candidate[0] - coords_query[0]));
        float psi, scaled_dist, scaled_var;
        SpaceTimeGneitingTerms(dist_time, sqrtf(squared_dist_space), dim - 1, cov_pars, psi, scaled_dist, scaled_var);
        return MaternCovariance(scaled_dist, scaled_var, half_integer_order);
    }

    /*!
    * \brief Brute-force search with one block per point, see 'find_nearest_neighbors_bruteforce_GPU'. Every thread keeps a sorted
    *		list of the neighbors among its candidates in shared memory, and the first thread merges these lists
    */
    __global__ void knn_bruteforce_kernel(int first_i,
        int num_candidates,
        int dim,
        int num_neighbors,
        int score_type,
        const double* coords,// num_data x dim, row-major
        const double* cov_pars,
        int half_integer_order,
        const double* corr_diag,
        const double* chol_ip_cross_cov,// num_ip x num_data, column-major
        int num_ip,
        int* neighbors_out) {// (num_data - first_i) x num_neighbors, row-major
        const int i = first_i + blockIdx.x;
        extern __shared__ double shared_mem[];
        double* scores_all = shared_mem;
        int* neighbors_all = (int*)&scores_all[(size_t)blockDim.x * num_neighbors];
        double* scores = &scores_all[(size_t)threadIdx.x * num_neighbors];
        int* neighbors = &neighbors_all[(size_t)threadIdx.x * num_neighbors];
        for (int k = 0; k < num_neighbors; ++k) {
            scores[k] = INFINITY;
            neighbors[k] = INT_MAX;
        }
        const double* coords_i = &coords[(size_t)i * dim];
        const double* col_i = &chol_ip_cross_cov[(size_t)i * num_ip];
        const int end_j = min(i, num_candidates);
        for (int j = threadIdx.x; j < end_j; j += blockDim.x) {
            const double* coords_j = &coords[(size_t)j * dim];
            double score;
            if (score_type == 0) {
                score = SquaredDistance(coords_j, coords_i, dim);
            }
            else {
                const double cov = CovarianceDevice(score_type, coords_j, coords_i, dim, cov_pars, half_integer_order);
                // the CPU calculates these inner products in a matrix product, which sums in another order
                const double* col_j = &chol_ip_cross_cov[(size_t)j * num_ip];
                double inner_product = 0.;
                for (int k = 0; k < num_ip; ++k) {
                    inner_product += col_j[k] * col_i[k];
                }
                score = CorrelationDistance(cov - inner_product, corr_diag[i], corr_diag[j]);
            }
            InsertNeighbor(score, j, num_neighbors, neighbors, scores);
        }
        __syncthreads();
        if (threadIdx.x == 0) {
            for (int t = 1; t < (int)blockDim.x; ++t) {
                for (int k = 0; k < num_neighbors && neighbors_all[(size_t)t * num_neighbors + k] != INT_MAX; ++k) {
                    InsertNeighbor(scores_all[(size_t)t * num_neighbors + k], neighbors_all[(size_t)t * num_neighbors + k],
                        num_neighbors, neighbors, scores);
                }
            }
            for (int k = 0; k < num_neighbors; ++k) {
                neighbors_out[(size_t)blockIdx.x * num_neighbors + k] = neighbors[k];
            }
        }
    }

    // Tiles of 'correlation_neighbors_tiled_kernel': points per block, candidates per tile, rows of 'chol_ip_cross_cov' in
    //	shared memory at a time, and threads per block (16 x 16 threads with 2 points and 4 candidates each)
    constexpr int kTilePoints = 32;
    constexpr int kTileCandidates = 64;
    constexpr int kTileRows = 16;
    constexpr int kTileThreads = 256;

    /*! \brief Shared memory of a block of 'correlation_neighbors_tiled_kernel' */
    size_t TiledKernelSharedMemory(int num_neighbors) {
        return (size_t)(kTileRows * kTilePoints + kTileRows * kTileCandidates + kTilePoints * kTileCandidates) * sizeof(double) +
            (size_t)kTilePoints * num_neighbors * (sizeof(double) + sizeof(int));
    }

    /*!
    * \brief Brute-force search for the correlation-based neighbors ('score_type' 1 to 4) of 'kTilePoints' points per block,
    *		see 'find_nearest_neighbors_bruteforce_GPU'. The candidates are processed in tiles of 'kTileCandidates' points. The
    *		inner products of the columns of 'chol_ip_cross_cov' are calculated from blocks of rows in shared memory, which
    *		every thread uses for 2 points and 4 candidates, and every thread of the first warp then inserts the candidates of
    *		one point into its list. The inner products are summed in the same order as in 'knn_bruteforce_kernel', so that
    *		both kernels find the same neighbors. The blocks with the most candidates start first
    * \param points Increasing points whose neighbors are searched, 'kTilePoints' per block, and 'num_data' is their number; if null,
    *		the points first_i, ..., num_data - 1
    */
    __global__ void correlation_neighbors_tiled_kernel(int first_i,
        int num_data,
        int num_candidates,
        int dim,
        int num_neighbors,
        int score_type,
        const double* coords,// num_data x dim, row-major
        const double* cov_pars,
        int half_integer_order,
        const double* corr_diag,
        const double* chol_ip_cross_cov,// num_ip x num_data, column-major
        int num_ip,
        const int* points,
        int* neighbors_out) {// one row of num_neighbors per point, in the order of the points
        extern __shared__ double shared_mem[];
        double* rows_points = shared_mem;// kTileRows x kTilePoints
        double* rows_candidates = &rows_points[kTileRows * kTilePoints];// kTileRows x kTileCandidates
        double* tile_scores = &rows_candidates[kTileRows * kTileCandidates];// kTilePoints x kTileCandidates
        double* list_scores = &tile_scores[kTilePoints * kTileCandidates];// kTilePoints x num_neighbors
        int* list_neighbors = (int*)&list_scores[(size_t)kTilePoints * num_neighbors];
        // position of the first point of the block among the points and number of points of the block
        int first_position = (gridDim.x - 1 - blockIdx.x) * kTilePoints;
        if (points == nullptr) {
            first_position += first_i;
        }
        const int num_block_points = min(kTilePoints, num_data - first_position);
        // the point at a position of the block, and the last point for the positions after it
        auto point_at = [&](int position) {
            const int clamped = first_position + min(position, num_block_points - 1);
            if (points == nullptr) {
                return clamped;
            }
            return points[clamped];
        };
        // thread (tx, ty) calculates the points ty and ty + 16 and the candidates tx, tx + 16, tx + 32, and tx + 48 of a tile
        const int tx = threadIdx.x % 16;
        const int ty = threadIdx.x / 16;
        for (int e = threadIdx.x; e < kTilePoints * num_neighbors; e += blockDim.x) {
            list_scores[e] = INFINITY;
            list_neighbors[e] = INT_MAX;
        }
        const int end_candidates = min(point_at(kTilePoints - 1), num_candidates);
        for (int first_candidate = 0; first_candidate < end_candidates; first_candidate += kTileCandidates) {
            double inner_products[2][4] = {};
            for (int first_row = 0; first_row < num_ip; first_row += kTileRows) {
                const int num_rows = min(kTileRows, num_ip - first_row);
                __syncthreads();
                for (int e = threadIdx.x; e < kTileRows * kTilePoints; e += blockDim.x) {
                    const int row = e % kTileRows;
                    const int i = point_at(e / kTileRows);
                    double value = 0.;
                    if (row < num_rows) {
                        value = chol_ip_cross_cov[(size_t)i * num_ip + first_row + row];
                    }
                    rows_points[row * kTilePoints + e / kTileRows] = value;
                }
                for (int e = threadIdx.x; e < kTileRows * kTileCandidates; e += blockDim.x) {
                    const int row = e % kTileRows;
                    const int j = min(first_candidate + e / kTileRows, end_candidates - 1);
                    double value = 0.;
                    if (row < num_rows) {
                        value = chol_ip_cross_cov[(size_t)j * num_ip + first_row + row];
                    }
                    rows_candidates[row * kTileCandidates + e / kTileRows] = value;
                }
                __syncthreads();
                for (int row = 0; row < num_rows; ++row) {
                    for (int p = 0; p < 2; ++p) {
                        const double value_point = rows_points[row * kTilePoints + ty + 16 * p];
                        for (int c = 0; c < 4; ++c) {
                            inner_products[p][c] = fma(rows_candidates[row * kTileCandidates + tx + 16 * c], value_point,
                                inner_products[p][c]);
                        }
                    }
                }
            }
            for (int p = 0; p < 2; ++p) {
                const int position = ty + 16 * p;
                const int i = point_at(position);
                for (int c = 0; c < 4; ++c) {
                    const int j = first_candidate + tx + 16 * c;
                    double score = INFINITY;
                    if (position < num_block_points && j < min(i, num_candidates)) {
                        const double cov = CovarianceDevice(score_type, &coords[(size_t)j * dim], &coords[(size_t)i * dim], dim,
                            cov_pars, half_integer_order);
                        score = CorrelationDistance(cov - inner_products[p][c], corr_diag[i], corr_diag[j]);
                    }
                    tile_scores[position * kTileCandidates + tx + 16 * c] = score;
                }
            }
            __syncthreads();
            if ((int)threadIdx.x < num_block_points) {
                const int point = threadIdx.x;
                const int end_c = min(kTileCandidates, min(point_at(point), num_candidates) - first_candidate);
                for (int c = 0; c < end_c; ++c) {
                    InsertNeighbor(tile_scores[point * kTileCandidates + c], first_candidate + c, num_neighbors,
                        &list_neighbors[point * num_neighbors], &list_scores[point * num_neighbors]);
                }
            }
            __syncthreads();
        }
        // also needed if the block has no candidates, since other threads initialized the lists
        __syncthreads();
        int first_row_out = first_position;
        if (points == nullptr) {
            first_row_out -= first_i;
        }
        for (int e = threadIdx.x; e < kTilePoints * num_neighbors; e += blockDim.x) {
            if (e / num_neighbors < num_block_points) {
                neighbors_out[(size_t)first_row_out * num_neighbors + e] = list_neighbors[e];
            }
        }
    }

    // Rows of 'chol_ip_cross_cov' whose products 'correlation_neighbors_single_kernel' sums in single precision before it adds
    //	the sum in double precision (a multiple of 'kTileRows')
    constexpr int kSingleSumRows = 64;
    // Bound of the absolute error of 'CovarianceFloat' relative to the variance: 512 units in the last place of single
    //	precision, about ten times the largest error of the Matern and Gneiting covariance functions
    constexpr double kCovarianceErrorFloat = 512. / 16777216.;

    /*! \brief Shared memory of the tiles of 'correlation_neighbors_single_kernel', later used for the rescored scores */
    constexpr size_t kSingleTileBytes = (size_t)(kTileRows * kTilePoints + kTileRows * kTileCandidates +
        2 * kTilePoints * kTileCandidates) * sizeof(float);

    /*! \brief Shared memory of a block of 'correlation_neighbors_single_kernel' that keeps 'capacity' candidates per point */
    size_t SingleKernelSharedMemory(int num_neighbors,
        int capacity) {
        return kSingleTileBytes + (size_t)kTilePoints * num_neighbors * sizeof(float) +
            (size_t)kTilePoints * capacity * (sizeof(int) + sizeof(float)) + (size_t)4 * kTilePoints * sizeof(int);
    }

    /*! \brief Largest number of candidates per point that 'correlation_neighbors_single_kernel' can keep */
    int SingleKernelCapacity(int num_neighbors,
        size_t shared_mem_per_block) {
        const size_t fixed = SingleKernelSharedMemory(num_neighbors, 0);
        if (fixed >= shared_mem_per_block) {
            return 0;
        }
        const size_t capacity = std::min((shared_mem_per_block - fixed) / (kTilePoints * (sizeof(int) + sizeof(float))),
            kSingleTileBytes / (kTilePoints * sizeof(double)));
        return (int)capacity;
    }

    /*! \brief Inserts a value into the decreasingly sorted k largest values */
    __device__ void InsertLargest(float value,
        int k,
        float* values) {
        if (!(value > values[k - 1])) {
            return;
        }
        int t = k - 1;
        while (t > 0 && value > values[t - 1]) {
            values[t] = values[t - 1];
            --t;
        }
        values[t] = value;
    }

    /*!
    * \brief A candidate whose upper bound of the absolute residual correlation is below this threshold has a larger correlation
    *		distance in double precision than the 'num_neighbors' candidates whose lower bounds are at least 'kth_lower'. The
    *		margin keeps the distances apart by much more than their rounding errors, also where absolute correlations above one
    *		are set to one
    */
    __device__ float RescoringThreshold(float kth_lower) {
        const float capped = fminf(kth_lower, 1.f);
        if (!(capped > 1e-6f)) {
            return -INFINITY;
        }
        return capped * (1.f - 2e-6f);
    }

    /*!
    * \brief The search of 'correlation_neighbors_tiled_kernel' with the absolute residual correlations of the candidates in single
    *		precision and bounds of their errors. The products of the columns of 'chol_ip_cross_cov' are summed in single
    *		precision over 'kSingleSumRows' rows at a time and these sums in double precision. The error of an inner product is at
    *		most 'inner_product_error' times the product of the norms of the columns, the error of the covariance at most
    *		'covariance_error' (both include the rounding errors of the double-precision search). Every point keeps up to
    *		'capacity' candidates with the largest upper bounds among those whose upper bound is not below the threshold of the
    *		'num_neighbors' largest lower bounds so far ('RescoringThreshold'). The threshold increases during the search, so that
    *		the candidates that are dropped for lack of space cannot be neighbors if their upper bounds are below the final
    *		threshold; otherwise the point is marked in 'overflow_out' and has to be searched again in double precision. The kept
    *		candidates above the final threshold are rescored with the operations of 'correlation_neighbors_tiled_kernel', so that
    *		both kernels find the same neighbors
    */
    __global__ void correlation_neighbors_single_kernel(int first_i,
        int num_data,
        int num_candidates,
        int dim,
        int num_neighbors,
        int score_type,
        const double* coords,// num_data x dim, row-major
        const double* cov_pars,
        const float* cov_pars_float,
        int half_integer_order,
        const double* corr_diag,
        const double* chol_ip_cross_cov,// num_ip x num_data, column-major
        const float* chol_ip_cross_cov_float,
        const float* norms,// norms of the columns of 'chol_ip_cross_cov', rounded up
        const float* inv_sd,// 1 / sqrt(corr_diag), 0 where 'corr_diag' is not positive
        int num_ip,
        float inner_product_error,
        float covariance_error,
        int capacity,
        int* neighbors_out,// (num_data - first_i) x num_neighbors, row-major
        int* overflow_out) {// num_data - first_i
        extern __shared__ double shared_mem[];
        float* rows_points = (float*)shared_mem;// kTileRows x kTilePoints
        float* rows_candidates = &rows_points[kTileRows * kTilePoints];// kTileRows x kTileCandidates
        float* tile_lower = &rows_candidates[kTileRows * kTileCandidates];// kTilePoints x kTileCandidates
        float* tile_upper = &tile_lower[kTilePoints * kTileCandidates];// kTilePoints x kTileCandidates
        double* rescored = shared_mem;// kTilePoints x capacity, after the tiles
        float* largest_lower = &tile_upper[kTilePoints * kTileCandidates];// kTilePoints x num_neighbors, decreasing
        int* kept = (int*)&largest_lower[kTilePoints * num_neighbors];// kTilePoints x capacity
        float* kept_upper = (float*)&kept[kTilePoints * capacity];// kTilePoints x capacity
        int* num_kept = (int*)&kept_upper[kTilePoints * capacity];// kTilePoints
        int* smallest_kept = &num_kept[kTilePoints];// kTilePoints, position of the smallest kept upper bound
        float* largest_dropped = (float*)&smallest_kept[kTilePoints];// kTilePoints, largest upper bound of a dropped candidate
        int* overflow = (int*)&largest_dropped[kTilePoints];// kTilePoints
        const int first_point = first_i + (gridDim.x - 1 - blockIdx.x) * kTilePoints;
        const int end_point = min(first_point + kTilePoints, num_data);
        // thread (tx, ty) calculates the points ty and ty + 16 and the candidates tx, tx + 16, tx + 32, and tx + 48 of a tile
        const int tx = threadIdx.x % 16;
        const int ty = threadIdx.x / 16;
        for (int e = threadIdx.x; e < kTilePoints * num_neighbors; e += blockDim.x) {
            largest_lower[e] = -INFINITY;
        }
        if (threadIdx.x < kTilePoints) {
            num_kept[threadIdx.x] = 0;
            smallest_kept[threadIdx.x] = 0;
            largest_dropped[threadIdx.x] = -INFINITY;
        }
        const int end_candidates = min(end_point - 1, num_candidates);
        for (int first_candidate = 0; first_candidate < end_candidates; first_candidate += kTileCandidates) {
            double inner_products[2][4] = {};
            float partial_sums[2][4] = {};
            for (int first_row = 0; first_row < num_ip; first_row += kTileRows) {
                const int num_rows = min(kTileRows, num_ip - first_row);
                __syncthreads();
                for (int e = threadIdx.x; e < kTileRows * kTilePoints; e += blockDim.x) {
                    const int row = e % kTileRows;
                    const int i = min(first_point + e / kTileRows, num_data - 1);
                    float value = 0.f;
                    if (row < num_rows) {
                        value = chol_ip_cross_cov_float[(size_t)i * num_ip + first_row + row];
                    }
                    rows_points[row * kTilePoints + e / kTileRows] = value;
                }
                for (int e = threadIdx.x; e < kTileRows * kTileCandidates; e += blockDim.x) {
                    const int row = e % kTileRows;
                    const int j = min(first_candidate + e / kTileRows, num_data - 1);
                    float value = 0.f;
                    if (row < num_rows) {
                        value = chol_ip_cross_cov_float[(size_t)j * num_ip + first_row + row];
                    }
                    rows_candidates[row * kTileCandidates + e / kTileRows] = value;
                }
                __syncthreads();
                for (int row = 0; row < num_rows; ++row) {
                    for (int p = 0; p < 2; ++p) {
                        const float value_point = rows_points[row * kTilePoints + ty + 16 * p];
                        for (int c = 0; c < 4; ++c) {
                            partial_sums[p][c] = fmaf(rows_candidates[row * kTileCandidates + tx + 16 * c], value_point,
                                partial_sums[p][c]);
                        }
                    }
                }
                if ((first_row + kTileRows) % kSingleSumRows == 0 || first_row + kTileRows >= num_ip) {
                    for (int p = 0; p < 2; ++p) {
                        for (int c = 0; c < 4; ++c) {
                            inner_products[p][c] += partial_sums[p][c];
                            partial_sums[p][c] = 0.f;
                        }
                    }
                }
            }
            for (int p = 0; p < 2; ++p) {
                const int i = first_point + ty + 16 * p;
                for (int c = 0; c < 4; ++c) {
                    const int j = first_candidate + tx + 16 * c;
                    float lower = -INFINITY;
                    float upper = -INFINITY;
                    if (i < end_point && j < min(i, num_candidates)) {
                        const float cov = CovarianceFloat(score_type, &coords[(size_t)j * dim], &coords[(size_t)i * dim], dim,
                            cov_pars_float, half_integer_order);
                        const float resid_cov = cov - (float)inner_products[p][c];
                        const float scale = inv_sd[i] * inv_sd[j];
                        // the last term covers the rounding of the residual covariance and of the products with 'inv_sd'
                        const float error = (covariance_error + inner_product_error * norms[i] * norms[j] + 1e-6f * fabsf(resid_cov)) *
                            scale * 1.001f;
                        lower = fabsf(resid_cov) * scale - error;
                        upper = fabsf(resid_cov) * scale + error;
                    }
                    tile_lower[(ty + 16 * p) * kTileCandidates + tx + 16 * c] = lower;
                    tile_upper[(ty + 16 * p) * kTileCandidates + tx + 16 * c] = upper;
                }
            }
            __syncthreads();
            if (threadIdx.x < kTilePoints && first_point + (int)threadIdx.x < end_point) {
                const int point = threadIdx.x;
                float* largest_point = &largest_lower[point * num_neighbors];
                int* kept_point = &kept[point * capacity];
                float* kept_upper_point = &kept_upper[point * capacity];
                int count = num_kept[point];
                int smallest = smallest_kept[point];
                float dropped = largest_dropped[point];
                const int end_c = min(kTileCandidates, min(first_point + point, num_candidates) - first_candidate);
                for (int c = 0; c < end_c; ++c) {
                    InsertLargest(tile_lower[point * kTileCandidates + c], num_neighbors, largest_point);
                    const float upper = tile_upper[point * kTileCandidates + c];
                    if (upper < RescoringThreshold(largest_point[num_neighbors - 1])) {
                        continue;
                    }
                    if (count < capacity) {
                        kept_point[count] = first_candidate + c;
                        kept_upper_point[count] = upper;
                        if (upper < kept_upper_point[smallest]) {
                            smallest = count;
                        }
                        ++count;
                    }
                    else if (upper > kept_upper_point[smallest]) {
                        // the candidate replaces the one with the smallest upper bound
                        dropped = fmaxf(dropped, kept_upper_point[smallest]);
                        kept_point[smallest] = first_candidate + c;
                        kept_upper_point[smallest] = upper;
                        for (int e = 0; e < count; ++e) {
                            if (kept_upper_point[e] < kept_upper_point[smallest]) {
                                smallest = e;
                            }
                        }
                    }
                    else {
                        dropped = fmaxf(dropped, upper);
                    }
                }
                num_kept[point] = count;
                smallest_kept[point] = smallest;
                largest_dropped[point] = dropped;
            }
            __syncthreads();
        }
        // also needed if the block has no candidates, since other threads initialized the lists
        __syncthreads();
        if (threadIdx.x < kTilePoints) {
            overflow[threadIdx.x] = 0;
            if (largest_dropped[threadIdx.x] >= RescoringThreshold(largest_lower[threadIdx.x * num_neighbors + num_neighbors - 1])) {
                overflow[threadIdx.x] = 1;
            }
        }
        __syncthreads();
        for (int e = threadIdx.x; e < kTilePoints * capacity; e += blockDim.x) {
            const int point = e / capacity;
            const int i = first_point + point;
            double score = INFINITY;
            if (i < end_point && overflow[point] == 0 && e % capacity < num_kept[point] &&
                kept_upper[e] >= RescoringThreshold(largest_lower[point * num_neighbors + num_neighbors - 1])) {
                const int j = kept[e];
                const double* col_i = &chol_ip_cross_cov[(size_t)i * num_ip];
                const double* col_j = &chol_ip_cross_cov[(size_t)j * num_ip];
                double inner_product = 0.;
                for (int k = 0; k < num_ip; ++k) {
                    inner_product = fma(col_j[k], col_i[k], inner_product);
                }
                const double cov = CovarianceDevice(score_type, &coords[(size_t)j * dim], &coords[(size_t)i * dim], dim, cov_pars,
                    half_integer_order);
                score = CorrelationDistance(cov - inner_product, corr_diag[i], corr_diag[j]);
            }
            rescored[e] = score;
        }
        __syncthreads();
        if (threadIdx.x < kTilePoints && first_point + (int)threadIdx.x < end_point) {
            const int point = threadIdx.x;
            const int i = first_point + point;
            overflow_out[i - first_i] = overflow[point];
            if (overflow[point] == 0) {
                // the 'num_neighbors' smallest scores, ties broken by the index as in 'InsertNeighbor'
                double* scores_point = &rescored[point * capacity];
                const int* kept_point = &kept[point * capacity];
                for (int t = 0; t < num_neighbors; ++t) {
                    int best = -1;
                    for (int e = 0; e < num_kept[point]; ++e) {
                        if (scores_point[e] == INFINITY) {
                            continue;
                        }
                        if (best < 0 || scores_point[e] < scores_point[best] ||
                            (scores_point[e] == scores_point[best] && kept_point[e] < kept_point[best])) {
                            best = e;
                        }
                    }
                    int neighbor = INT_MAX;
                    if (best >= 0) {
                        neighbor = kept_point[best];
                        scores_point[best] = INFINITY;
                    }
                    neighbors_out[(size_t)(i - first_i) * num_neighbors + t] = neighbor;
                }
            }
        }
    }

    /*!
    * \brief Single-precision copy of 'chol_ip_cross_cov', the norms of its columns rounded up, and 1 / sqrt(corr_diag), which is
    *		0 where 'corr_diag' is not positive
    */
    __global__ void prepare_single_search_kernel(int num_data,
        int num_ip,
        const double* chol_ip_cross_cov,
        const double* corr_diag,
        float* chol_ip_cross_cov_float,
        float* norms,
        float* inv_sd) {
        const int j = blockIdx.x * blockDim.x + threadIdx.x;
        if (j >= num_data) {
            return;
        }
        double squared_norm = 0.;
        for (int k = 0; k < num_ip; ++k) {
            const double value = chol_ip_cross_cov[(size_t)j * num_ip + k];
            chol_ip_cross_cov_float[(size_t)j * num_ip + k] = (float)value;
            squared_norm += value * value;
        }
        norms[j] = (float)sqrt(squared_norm) * (1.f + 1e-6f);
        inv_sd[j] = 0.f;
        if (corr_diag[j] > 0.) {
            inv_sd[j] = (float)(1. / sqrt(corr_diag[j]));
        }
    }

    bool find_nearest_neighbors_bruteforce_GPU(const den_mat_t& coords,
        int num_data,
        int first_i,
        int num_candidates,
        int num_neighbors,
        int score_type,
        const vec_t& cov_pars,
        int half_integer_order,
        const vec_t& corr_diag,
        const den_mat_t& chol_ip_cross_cov,
        int start_at,
        std::vector<std::vector<int>>& neighbors) {
        GPUContext& context = GPUContext::Get();
        // the sorted lists of 32 threads, one warp, need to fit into the shared memory of a block
        const size_t shared_mem_per_thread = (size_t)num_neighbors * (sizeof(double) + sizeof(int));
        if (!context.Available() || 32 * shared_mem_per_thread > context.SharedMemPerBlock()) {
            return false;
        }
        const int num_queries = num_data - first_i;
        if (num_queries <= 0) {
            return true;
        }
        std::lock_guard<std::mutex> lock(context.Mutex());
        cudaStream_t stream = context.Stream();
        const size_t num_neighbor_entries = (size_t)num_queries * num_neighbors;
        const int num_ip = (int)chol_ip_cross_cov.rows();
        Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor> coords_row = coords;
        DeviceBuffer d_coords(stream), d_cov_pars(stream), d_corr_diag(stream), d_chol_ip_cross_cov(stream), d_neighbors(stream);
        if (!d_coords.Allocate(coords_row.size() * sizeof(double)) || !d_neighbors.Allocate(num_neighbor_entries * sizeof(int))) {
            return false;
        }
        CUDA_CHECK(cudaMemcpyAsync(d_coords.Get<double>(), coords_row.data(), coords_row.size() * sizeof(double), cudaMemcpyHostToDevice, stream));
        if (score_type != 0) {
            if (!d_cov_pars.Allocate(cov_pars.size() * sizeof(double)) || !d_corr_diag.Allocate(corr_diag.size() * sizeof(double))) {
                return false;
            }
            CUDA_CHECK(cudaMemcpyAsync(d_cov_pars.Get<double>(), cov_pars.data(), cov_pars.size() * sizeof(double), cudaMemcpyHostToDevice, stream));
            CUDA_CHECK(cudaMemcpyAsync(d_corr_diag.Get<double>(), corr_diag.data(), corr_diag.size() * sizeof(double), cudaMemcpyHostToDevice, stream));
            if (num_ip > 0) {
                if (!d_chol_ip_cross_cov.Allocate(chol_ip_cross_cov.size() * sizeof(double))) {
                    return false;
                }
                CUDA_CHECK(cudaMemcpyAsync(d_chol_ip_cross_cov.Get<double>(), chol_ip_cross_cov.data(), chol_ip_cross_cov.size() * sizeof(double), cudaMemcpyHostToDevice, stream));
            }
        }
        // single precision with double-precision rescoring on devices with slow double precision, for the covariance functions of
        //	'CovarianceFloat' and if a point can keep at least twice as many candidates as it has neighbors
        const int capacity = SingleKernelCapacity(num_neighbors, context.SharedMemPerBlock());
        std::vector<int> h_overflow;
        // tiled search of the points first_point, ..., end_point - 1, false if the kernel cannot be launched
        auto search_tiled = [&](int first_point, int end_point) {
            correlation_neighbors_tiled_kernel << <(end_point - first_point + kTilePoints - 1) / kTilePoints, kTileThreads,
                TiledKernelSharedMemory(num_neighbors), stream >> > (first_point, end_point, num_candidates, (int)coords.cols(), num_neighbors,
                score_type, d_coords.Get<double>(), d_cov_pars.Get<double>(), half_integer_order, d_corr_diag.Get<double>(),
                d_chol_ip_cross_cov.Get<double>(), num_ip, nullptr, d_neighbors.Get<int>() + (size_t)(first_point - first_i) * num_neighbors);
            CUDA_CHECK(cudaGetLastError());
            return true;
        };
        if ((score_type == 1 || score_type == 2) && context.SingleToDoublePrecisionPerfRatio() >= 8 && capacity >= 2 * num_neighbors) {
            DeviceBuffer d_chol_ip_cross_cov_float(stream), d_norms(stream), d_inv_sd(stream), d_cov_pars_float(stream), d_overflow(stream);
            if (!d_chol_ip_cross_cov_float.Allocate(chol_ip_cross_cov.size() * sizeof(float)) || !d_norms.Allocate(num_data * sizeof(float)) ||
                !d_inv_sd.Allocate(num_data * sizeof(float)) || !d_cov_pars_float.Allocate(cov_pars.size() * sizeof(float)) ||
                !d_overflow.Allocate(num_queries * sizeof(int))) {
                return false;
            }
            std::vector<float> cov_pars_float(cov_pars.data(), cov_pars.data() + cov_pars.size());
            CUDA_CHECK(cudaMemcpyAsync(d_cov_pars_float.Get<float>(), cov_pars_float.data(), cov_pars_float.size() * sizeof(float), cudaMemcpyHostToDevice, stream));
            prepare_single_search_kernel << <(num_data + 255) / 256, 256, 0, stream >> > (num_data, num_ip, d_chol_ip_cross_cov.Get<double>(),
                d_corr_diag.Get<double>(), d_chol_ip_cross_cov_float.Get<float>(), d_norms.Get<float>(), d_inv_sd.Get<float>());
            CUDA_CHECK(cudaGetLastError());
            // Products of single-precision numbers (relative error u = 2^-24 each) summed over 'kSingleSumRows' rows in single
            //	precision (relative error at most kSingleSumRows * u / (1 - kSingleSumRows * u)), these sums in double precision, and
            //	the conversion of the result, and the rounding errors of the double-precision search
            const double u = std::ldexp(1., -24);
            const float inner_product_error = (float)(3. * u + kSingleSumRows * u / (1. - kSingleSumRows * u) + 1e-12);
            // the variance is the first parameter of both covariance functions
            const float covariance_error = (float)(kCovarianceErrorFloat * cov_pars[0]);
            const size_t shared_mem_size = SingleKernelSharedMemory(num_neighbors, capacity);
            // single-precision search of the points first_point, ..., end_point - 1, false if the kernel cannot be launched
            auto search_single = [&](int first_point, int end_point) {
                correlation_neighbors_single_kernel << <(end_point - first_point + kTilePoints - 1) / kTilePoints, kTileThreads,
                    shared_mem_size, stream >> > (first_point, end_point, num_candidates, (int)coords.cols(), num_neighbors, score_type,
                    d_coords.Get<double>(), d_cov_pars.Get<double>(), d_cov_pars_float.Get<float>(), half_integer_order,
                    d_corr_diag.Get<double>(), d_chol_ip_cross_cov.Get<double>(), d_chol_ip_cross_cov_float.Get<float>(), d_norms.Get<float>(),
                    d_inv_sd.Get<float>(), num_ip, inner_product_error, covariance_error, capacity,
                    d_neighbors.Get<int>() + (size_t)(first_point - first_i) * num_neighbors, d_overflow.Get<int>() + (first_point - first_i));
                CUDA_CHECK(cudaGetLastError());
                return true;
            };
            // The last points, which have the most candidates, are searched first. If more than half of them have to be searched again
            //	in double precision, the bounds are too wide for single precision to pay off, and the tiled kernel searches the others
            const int first_sample = std::max(first_i, num_data - 64 * kTilePoints);
            CUDA_CHECK(cudaMemsetAsync(d_overflow.Get<int>(), 0, num_queries * sizeof(int), stream));
            if (!search_single(first_sample, num_data)) {
                return false;
            }
            h_overflow.resize(num_queries);
            CUDA_CHECK(cudaMemcpyAsync(&h_overflow[first_sample - first_i], d_overflow.Get<int>() + (first_sample - first_i),
                (num_data - first_sample) * sizeof(int), cudaMemcpyDeviceToHost, stream));
            CUDA_CHECK(cudaStreamSynchronize(stream));
            const int num_sample_overflow = (int)std::count(h_overflow.begin() + (first_sample - first_i), h_overflow.end(), 1);
            const bool single_for_others = 2 * num_sample_overflow <= num_data - first_sample;
            Log::REDebug("Single-precision brute-force neighbor search on the GPU with double-precision rescoring (%d bytes of shared "
                "memory per block, up to %d candidates per point): %d of the last %d points need double precision, the other points are "
                "searched in %s precision", (int)shared_mem_size, capacity, num_sample_overflow, num_data - first_sample,
                single_for_others ? "single" : "double");
            if (first_sample > first_i) {
                if (single_for_others) {
                    if (!search_single(first_i, first_sample)) {
                        return false;
                    }
                    CUDA_CHECK(cudaMemcpyAsync(h_overflow.data(), d_overflow.Get<int>(), (first_sample - first_i) * sizeof(int),
                        cudaMemcpyDeviceToHost, stream));
                }
                else if (!search_tiled(first_i, first_sample)) {
                    return false;
                }
            }
        }
        else if (score_type != 0 && TiledKernelSharedMemory(num_neighbors) <= context.SharedMemPerBlock()) {
            Log::REDebug("Tiled brute-force neighbor search on the GPU: %d blocks of %d threads, %d bytes of shared memory per block",
                (num_queries + kTilePoints - 1) / kTilePoints, kTileThreads, (int)TiledKernelSharedMemory(num_neighbors));
            if (!search_tiled(first_i, num_data)) {
                return false;
            }
        }
        else {
            // largest multiple of the warp size for which the lists of the threads fit into shared memory
            int threads = (context.MaxThreadsPerBlock() / 32) * 32;
            while (threads > 32 && threads * shared_mem_per_thread > context.SharedMemPerBlock()) {
                threads /= 2;
            }
            const size_t shared_mem_size = threads * shared_mem_per_thread;
            Log::REDebug("Brute-force neighbor search on the GPU: %d blocks of %d threads, %d bytes of shared memory per block",
                num_queries, threads, (int)shared_mem_size);
            knn_bruteforce_kernel << <num_queries, threads, shared_mem_size, stream >> > (first_i, num_candidates, (int)coords.cols(),
                num_neighbors, score_type, d_coords.Get<double>(), d_cov_pars.Get<double>(), half_integer_order, d_corr_diag.Get<double>(),
                d_chol_ip_cross_cov.Get<double>(), num_ip, d_neighbors.Get<int>());
        }
        CUDA_CHECK(cudaGetLastError());
        std::vector<int> h_neighbors(num_neighbor_entries);
        CUDA_CHECK(cudaMemcpyAsync(h_neighbors.data(), d_neighbors.Get<int>(), num_neighbor_entries * sizeof(int), cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
        // points with too many candidates within the error bounds of single precision are searched again in double precision
        std::vector<int> overflow_points;
        for (int q = 0; q < (int)h_overflow.size(); ++q) {
            if (h_overflow[q] != 0) {
                overflow_points.push_back(first_i + q);
            }
        }
        if (!overflow_points.empty()) {
            const int num_overflow = (int)overflow_points.size();
            Log::REDebug("%d of %d points are searched again in double precision", num_overflow, num_queries);
            DeviceBuffer d_points(stream), d_rows(stream);
            if (!d_points.Allocate(num_overflow * sizeof(int)) || !d_rows.Allocate((size_t)num_overflow * num_neighbors * sizeof(int))) {
                return false;
            }
            CUDA_CHECK(cudaMemcpyAsync(d_points.Get<int>(), overflow_points.data(), num_overflow * sizeof(int), cudaMemcpyHostToDevice, stream));
            // the tiled kernel fits into the shared memory whenever the single-precision kernel does (up to 41 neighbors)
            correlation_neighbors_tiled_kernel << <(num_overflow + kTilePoints - 1) / kTilePoints, kTileThreads,
                TiledKernelSharedMemory(num_neighbors), stream >> > (0, num_overflow, num_candidates, (int)coords.cols(), num_neighbors,
                score_type, d_coords.Get<double>(), d_cov_pars.Get<double>(), half_integer_order, d_corr_diag.Get<double>(),
                d_chol_ip_cross_cov.Get<double>(), num_ip, d_points.Get<int>(), d_rows.Get<int>());
            CUDA_CHECK(cudaGetLastError());
            std::vector<int> h_rows((size_t)num_overflow * num_neighbors);
            CUDA_CHECK(cudaMemcpyAsync(h_rows.data(), d_rows.Get<int>(), h_rows.size() * sizeof(int), cudaMemcpyDeviceToHost, stream));
            CUDA_CHECK(cudaStreamSynchronize(stream));
            for (int r = 0; r < num_overflow; ++r) {
                std::copy(&h_rows[(size_t)r * num_neighbors], &h_rows[(size_t)(r + 1) * num_neighbors],
                    &h_neighbors[(size_t)(overflow_points[r] - first_i) * num_neighbors]);
            }
        }
#pragma omp parallel for schedule(static)
        for (int i = first_i; i < num_data; ++i) {
            std::copy(&h_neighbors[(size_t)(i - first_i) * num_neighbors], &h_neighbors[(size_t)(i - first_i + 1) * num_neighbors],
                neighbors[i - start_at].begin());
        }
        return true;
    }


    bool try_matmul_gpu(const den_mat_t& A, bool transpose_A, const den_mat_t& B, den_mat_t& C) {
        GPUContext& context = GPUContext::Get();
        // op(A) = A or A^T is M x K
        const int M = (int)(transpose_A ? A.cols() : A.rows());
        const int K = (int)(transpose_A ? A.rows() : A.cols());
        const int N = (int)B.cols();
        if (!context.Available() || K != B.rows()) {
            return false;
        }
        std::lock_guard<std::mutex> lock(context.Mutex());
        cudaStream_t stream = context.Stream();
        const size_t size_A = (size_t)M * K * sizeof(double);
        const size_t size_B = (size_t)K * N * sizeof(double);
        const size_t size_C = (size_t)M * N * sizeof(double);
        DeviceBuffer d_A(stream), d_B(stream), d_C(stream);
        if (!d_A.Allocate(size_A) || !d_B.Allocate(size_B) || !d_C.Allocate(size_C)) {
            return false;
        }
        CUDA_CHECK(cudaMemcpyAsync(d_A.Get<double>(), A.data(), size_A, cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(d_B.Get<double>(), B.data(), size_B, cudaMemcpyHostToDevice, stream));
        const double alpha = 1.0;
        const double beta = 0.0;
        // column-major: C (M x N) = op(A) (M x K) * B (K x N); the leading dimension of A is its number of rows
        const cublasOperation_t op_A = transpose_A ? CUBLAS_OP_T : CUBLAS_OP_N;
        CUBLAS_CHECK(cublasDgemm(context.Cublas(), op_A, CUBLAS_OP_N, M, N, K,
            &alpha, d_A.Get<double>(), (int)A.rows(), d_B.Get<double>(), K, &beta, d_C.Get<double>(), M));
        C.resize(M, N);
        CUDA_CHECK(cudaMemcpyAsync(C.data(), d_C.Get<double>(), size_C, cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
        return true;
    }

    namespace {

        __global__ void ScaleRowsColumnMajor(int64_t n,
            int64_t size,
            const double* d,
            const double* X,
            double* Y) {
            const int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
            if (idx < size) {
                Y[idx] = d[idx % n] * X[idx];
            }
        }

    }  // namespace

    bool ScaleRowsColumnMajorOnDevice(int64_t n,
        int64_t size,
        const double* d,
        const double* X,
        double* Y,
        cudaStream_t stream) {
        const int threads = 256;
        ScaleRowsColumnMajor<<<(unsigned int)((size + threads - 1) / threads), threads, 0, stream>>>(n, size, d, X, Y);
        CUDA_CHECK(cudaGetLastError());
        return true;
    }

    namespace {

        /*! \brief Copy on the GPU of a matrix with a version from NewMatrixVersion() */
        struct KeptMatrix {
            KeptMatrix(int64_t version_, cudaStream_t stream) : version(version_), data(stream) {
            }
            int64_t version;
            DeviceBuffer data;
            uint64_t last_use = 0;
        };

        // Matrices kept on the GPU for later products (e.g., the cross-covariances of FITC and of its preconditioner, and
        //	Sigma_nm Sigma_m^-1 in the gradient of FITC); the one that was used least recently is released when another one is
        //	added. The vector is used with the mutex of the GPU context held, and it is never destroyed, since releasing a
        //	matrix at the exit of the process could come after its destruction
        constexpr size_t kMaxKeptMatrices = 2;
        std::vector<std::unique_ptr<KeptMatrix>>& KeptMatrices() {
            static std::vector<std::unique_ptr<KeptMatrix>>* kept = new std::vector<std::unique_ptr<KeptMatrix>>();
            return *kept;
        }
        uint64_t num_uses_kept_matrices = 0;
        // false as long as no matrix has been kept, so that releasing one does not start the GPU context
        std::atomic<bool> any_kept_matrix(false);

        /*! \brief The kept matrix with version 'version', which is then the most recently used one, or nullptr if there is none */
        double* FindKeptMatrix(int64_t version) {
            for (const std::unique_ptr<KeptMatrix>& matrix : KeptMatrices()) {
                if (matrix->version == version) {
                    matrix->last_use = ++num_uses_kept_matrices;
                    return matrix->data.Get<double>();
                }
            }
            return nullptr;
        }

        /*!
        * \brief Memory of 'bytes' bytes for a matrix that is kept with version 'version', after releasing the least recently used
        *       kept matrix if the maximal number of them is kept. nullptr if the memory cannot be allocated
        */
        double* NewKeptMatrix(int64_t version,
            size_t bytes,
            cudaStream_t stream) {
            std::vector<std::unique_ptr<KeptMatrix>>& kept = KeptMatrices();
            if (kept.size() == kMaxKeptMatrices) {
                auto least_recent = std::min_element(kept.begin(), kept.end(),
                    [](const std::unique_ptr<KeptMatrix>& a, const std::unique_ptr<KeptMatrix>& b) { return a->last_use < b->last_use; });
                kept.erase(least_recent);
            }
            std::unique_ptr<KeptMatrix> matrix(new KeptMatrix(version, stream));
            if (!matrix->data.Allocate(bytes)) {
                return nullptr;
            }
            matrix->last_use = ++num_uses_kept_matrices;
            kept.push_back(std::move(matrix));
            any_kept_matrix = true;
            return kept.back()->data.Get<double>();
        }

        void EraseKeptMatrix(int64_t version) {
            std::vector<std::unique_ptr<KeptMatrix>>& kept = KeptMatrices();
            kept.erase(std::remove_if(kept.begin(), kept.end(),
                [version](const std::unique_ptr<KeptMatrix>& matrix) { return matrix->version == version; }), kept.end());
        }

        /*!
        * \brief The copy of A on the GPU: the kept copy with version 'A_version', uploaded first if it is not there, or, for
        *       A_version < 0, a copy in 'temporary'. nullptr if the memory cannot be allocated
        */
        const double* DeviceCopy(const den_mat_t& A,
            int64_t A_version,
            DeviceBuffer& temporary,
            cudaStream_t stream) {
            const size_t bytes = sizeof(double) * (size_t)A.rows() * (size_t)A.cols();
            if (A_version < 0) {
                if (!temporary.Allocate(bytes) ||
                    cudaMemcpyAsync(temporary.Get<double>(), A.data(), bytes, cudaMemcpyHostToDevice, stream) != cudaSuccess) {
                    return nullptr;
                }
                return temporary.Get<double>();
            }
            double* kept_copy = FindKeptMatrix(A_version);
            if (kept_copy != nullptr) {
                return kept_copy;
            }
            kept_copy = NewKeptMatrix(A_version, bytes, stream);
            if (kept_copy == nullptr) {
                return nullptr;
            }
            if (cudaMemcpyAsync(kept_copy, A.data(), bytes, cudaMemcpyHostToDevice, stream) != cudaSuccess) {
                EraseKeptMatrix(A_version);
                return nullptr;
            }
            return kept_copy;
        }

    }  // namespace

    void ReleaseMatrixOnGPU(int64_t version) {
        if (version < 0 || !any_kept_matrix) {
            return;
        }
        GPUContext& context = GPUContext::Get();
        std::lock_guard<std::mutex> lock(context.Mutex());
        EraseKeptMatrix(version);
    }

    void ReleaseUnusedGPUMemory() {
        GPUContext& context = GPUContext::Get();
        if (!context.Available()) {
            return;
        }
        std::lock_guard<std::mutex> lock(context.Mutex());
        context.ReleaseUnusedMemory();
    }

    bool try_matmul_AtDB_gpu(const den_mat_t& A,
        int64_t A_version,
        const vec_t* d,
        const den_mat_t* B,
        den_mat_t& C) {
        GPUContext& context = GPUContext::Get();
        const den_mat_t& B_mat = (B == nullptr) ? A : *B;
        if (!context.Available() || A.rows() != B_mat.rows()) {
            return false;
        }
        std::lock_guard<std::mutex> lock(context.Mutex());
        cudaStream_t stream = context.Stream();
        const int n = (int)A.rows();
        const int k = (int)A.cols();
        const int l = (int)B_mat.cols();
        DeviceBuffer A_temporary(stream), B_copy(stream), d_copy(stream), d_C(stream);
        const double* d_A = DeviceCopy(A, A_version, A_temporary, stream);
        if (d_A == nullptr) {
            return false;
        }
        // diag(d) B is formed on the GPU from the copy of B, or of A if B = A
        const double* d_B = d_A;
        if (B != nullptr || d != nullptr) {
            const int64_t size_B = (int64_t)n * l;
            if (!B_copy.Allocate(sizeof(double) * size_B)) {
                return false;
            }
            if (B != nullptr) {
                CUDA_CHECK(cudaMemcpyAsync(B_copy.Get<double>(), B->data(), sizeof(double) * size_B, cudaMemcpyHostToDevice, stream));
            }
            else {
                CUDA_CHECK(cudaMemcpyAsync(B_copy.Get<double>(), d_A, sizeof(double) * size_B, cudaMemcpyDeviceToDevice, stream));
            }
            if (d != nullptr) {
                if (!d_copy.Allocate(sizeof(double) * n)) {
                    return false;
                }
                CUDA_CHECK(cudaMemcpyAsync(d_copy.Get<double>(), d->data(), sizeof(double) * n, cudaMemcpyHostToDevice, stream));
                if (!ScaleRowsColumnMajorOnDevice(n, size_B, d_copy.Get<double>(), B_copy.Get<double>(), B_copy.Get<double>(), stream)) {
                    return false;
                }
            }
            d_B = B_copy.Get<double>();
        }
        if (!d_C.Allocate(sizeof(double) * k * l)) {
            return false;
        }
        const double alpha = 1.0;
        const double beta = 0.0;
        // column-major: C (k x l) = A^T (k x n) * diag(d) B (n x l)
        CUBLAS_CHECK(cublasDgemm(context.Cublas(), CUBLAS_OP_T, CUBLAS_OP_N, k, l, n, &alpha, d_A, n, d_B, n, &beta, d_C.Get<double>(), k));
        C.resize(k, l);
        CUDA_CHECK(cudaMemcpyAsync(C.data(), d_C.Get<double>(), sizeof(double) * k * l, cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
        return true;
    }

    namespace {

        /*! \brief Squared norms of the rows of an n x k column-major matrix X with leading dimension n */
        __global__ void RowSquaredNorms(int64_t n,
            int k,
            const double* X,
            double* norms) {
            const int64_t row = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
            if (row < n) {
                double sum = 0.;
                for (int j = 0; j < k; ++j) {
                    const double x = X[row + j * n];
                    sum += x * x;
                }
                norms[row] = sum;
            }
        }

        /*!
        * \brief terms[i] = 2 a_i^T c_i - a_i^T h_i for the rows a_i, c_i, and h_i of the n x k column-major matrices A, C, and H with
        *       the leading dimensions lda, ldc, and ldh
        */
        __global__ void FITCDiagGradTerms(int64_t n,
            int k,
            const double* A,
            int64_t lda,
            const double* C,
            int64_t ldc,
            const double* H,
            int64_t ldh,
            double* terms) {
            const int64_t row = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
            if (row < n) {
                double a_c = 0.;
                double a_h = 0.;
                for (int j = 0; j < k; ++j) {
                    const double a = A[row + j * lda];
                    a_c += a * C[row + j * ldc];
                    a_h += a * H[row + j * ldh];
                }
                terms[row] = 2 * a_c - a_h;
            }
        }

        /*! \brief Number of rows of a block of an n x k matrix of doubles of at most about 1 GB */
        int RowsPerBlock(int n,
            int k) {
            const int64_t max_block_bytes = (int64_t)1 << 30;
            return (int)std::max<int64_t>(1, std::min<int64_t>(n, max_block_bytes / ((int64_t)k * (int64_t)sizeof(double))));
        }

        /*! \brief X = Sigma_nm Sigma_m^-1 = Sigma_nm L^-T L^-1 for the n x k copy of Sigma_nm on the GPU and the Cholesky factor L of Sigma_m */
        bool CrossCovTimesInverse(const den_mat_t& L_host,
            const double* d_cross_cov,
            int n,
            int k,
            double* d_X,
            GPUContext& context,
            cudaStream_t stream) {
            DeviceBuffer d_L(stream);
            if (!d_L.Allocate(sizeof(double) * (size_t)k * k)) {
                return false;
            }
            CUDA_CHECK(cudaMemcpyAsync(d_L.Get<double>(), L_host.data(), sizeof(double) * (size_t)k * k, cudaMemcpyHostToDevice, stream));
            CUDA_CHECK(cudaMemcpyAsync(d_X, d_cross_cov, sizeof(double) * (size_t)n * k, cudaMemcpyDeviceToDevice, stream));
            const double one = 1.0;
            CUBLAS_CHECK(cublasDtrsm(context.Cublas(), CUBLAS_SIDE_RIGHT, CUBLAS_FILL_MODE_LOWER, CUBLAS_OP_T, CUBLAS_DIAG_NON_UNIT,
                n, k, &one, d_L.Get<double>(), k, d_X, n));
            CUBLAS_CHECK(cublasDtrsm(context.Cublas(), CUBLAS_SIDE_RIGHT, CUBLAS_FILL_MODE_LOWER, CUBLAS_OP_N, CUBLAS_DIAG_NON_UNIT,
                n, k, &one, d_L.Get<double>(), k, d_X, n));
            return true;
        }

    }  // namespace

    bool try_predictive_process_variance_gpu(const chol_den_mat_t& chol,
        const den_mat_t& cross_cov,
        int64_t cross_cov_version,
        vec_t& variance) {
        GPUContext& context = GPUContext::Get();
        const den_mat_t L_host = chol.matrixL();
        const int n = (int)cross_cov.rows();
        const int k = (int)cross_cov.cols();
        if (!context.Available() || L_host.rows() != k) {
            return false;
        }
        std::lock_guard<std::mutex> lock(context.Mutex());
        cudaStream_t stream = context.Stream();
        const int block_rows = RowsPerBlock(n, k);
        DeviceBuffer cross_cov_temporary(stream), d_L(stream), d_X(stream), d_variance(stream);
        const double* d_cross_cov = DeviceCopy(cross_cov, cross_cov_version, cross_cov_temporary, stream);
        if (d_cross_cov == nullptr || !d_L.Allocate(sizeof(double) * (size_t)k * k) ||
            !d_X.Allocate(sizeof(double) * (size_t)block_rows * k) || !d_variance.Allocate(sizeof(double) * (size_t)n)) {
            return false;
        }
        CUDA_CHECK(cudaMemcpyAsync(d_L.Get<double>(), L_host.data(), sizeof(double) * (size_t)k * k, cudaMemcpyHostToDevice, stream));
        const double one = 1.0;
        const int threads = 256;
        for (int first_row = 0; first_row < n; first_row += block_rows) {
            const int num_rows = std::min(block_rows, n - first_row);
            // X = (rows of Sigma_nm) L^-T, whose squared row norms are the variances
            CUDA_CHECK(cudaMemcpy2DAsync(d_X.Get<double>(), sizeof(double) * num_rows, d_cross_cov + first_row, sizeof(double) * n,
                sizeof(double) * num_rows, k, cudaMemcpyDeviceToDevice, stream));
            CUBLAS_CHECK(cublasDtrsm(context.Cublas(), CUBLAS_SIDE_RIGHT, CUBLAS_FILL_MODE_LOWER, CUBLAS_OP_T, CUBLAS_DIAG_NON_UNIT,
                num_rows, k, &one, d_L.Get<double>(), k, d_X.Get<double>(), num_rows));
            RowSquaredNorms<<<(unsigned int)((num_rows + threads - 1) / threads), threads, 0, stream>>>(num_rows, k, d_X.Get<double>(),
                d_variance.Get<double>() + first_row);
            CUDA_CHECK(cudaGetLastError());
        }
        variance.resize(n);
        CUDA_CHECK(cudaMemcpyAsync(variance.data(), d_variance.Get<double>(), sizeof(double) * (size_t)n, cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
        return true;
    }

    bool try_fitc_grad_terms_gpu(const chol_den_mat_t& chol,
        const den_mat_t& cross_cov,
        int64_t cross_cov_version,
        int64_t cross_cov_sigma_ip_inv_version,
        const den_mat_t& sigma_ip_grad,
        const den_mat_t& cross_cov_grad,
        const vec_t& d,
        vec_t& diag_terms,
        den_mat_t& cross_cov_d_cross_cov_grad) {
        GPUContext& context = GPUContext::Get();
        const int n = (int)cross_cov.rows();
        const int k = (int)cross_cov.cols();
        if (!context.Available() || cross_cov_grad.rows() != n || cross_cov_grad.cols() != k || sigma_ip_grad.rows() != k ||
            sigma_ip_grad.cols() != k || d.size() != n) {
            return false;
        }
        std::lock_guard<std::mutex> lock(context.Mutex());
        cudaStream_t stream = context.Stream();
        const int64_t size = (int64_t)n * k;
        DeviceBuffer cross_cov_temporary(stream), d_cross_cov_grad(stream), d_sigma_ip_grad(stream), d_d(stream), d_AG(stream),
            d_terms(stream), d_product(stream);
        const double* d_cross_cov = DeviceCopy(cross_cov, cross_cov_version, cross_cov_temporary, stream);
        if (d_cross_cov == nullptr) {
            return false;
        }
        // A = Sigma_nm Sigma_m^-1 is calculated in the first call for its version and then kept. The copy of Sigma_nm has just
        //	been used, so that it is not the kept matrix that is released for A
        const double* d_A = FindKeptMatrix(cross_cov_sigma_ip_inv_version);
        if (d_A == nullptr) {
            double* d_new_A = NewKeptMatrix(cross_cov_sigma_ip_inv_version, sizeof(double) * size, stream);
            if (d_new_A == nullptr) {
                return false;
            }
            if (!CrossCovTimesInverse(chol.matrixL(), d_cross_cov, n, k, d_new_A, context, stream)) {
                EraseKeptMatrix(cross_cov_sigma_ip_inv_version);
                return false;
            }
            d_A = d_new_A;
        }
        const int block_rows = RowsPerBlock(n, k);
        if (!d_cross_cov_grad.Allocate(sizeof(double) * size) || !d_sigma_ip_grad.Allocate(sizeof(double) * (size_t)k * k) ||
            !d_d.Allocate(sizeof(double) * (size_t)n) || !d_AG.Allocate(sizeof(double) * (size_t)block_rows * k) ||
            !d_terms.Allocate(sizeof(double) * (size_t)n) || !d_product.Allocate(sizeof(double) * (size_t)k * k)) {
            return false;
        }
        CUDA_CHECK(cudaMemcpyAsync(d_cross_cov_grad.Get<double>(), cross_cov_grad.data(), sizeof(double) * size, cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(d_sigma_ip_grad.Get<double>(), sigma_ip_grad.data(), sizeof(double) * (size_t)k * k, cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(d_d.Get<double>(), d.data(), sizeof(double) * (size_t)n, cudaMemcpyHostToDevice, stream));
        const double one = 1.0;
        const double zero = 0.0;
        const int threads = 256;
        for (int first_row = 0; first_row < n; first_row += block_rows) {
            const int num_rows = std::min(block_rows, n - first_row);
            // the rows of A G for the rows of the block
            CUBLAS_CHECK(cublasDgemm(context.Cublas(), CUBLAS_OP_N, CUBLAS_OP_N, num_rows, k, k, &one, d_A + first_row, n,
                d_sigma_ip_grad.Get<double>(), k, &zero, d_AG.Get<double>(), num_rows));
            FITCDiagGradTerms<<<(unsigned int)((num_rows + threads - 1) / threads), threads, 0, stream>>>(num_rows, k, d_A + first_row, n,
                d_cross_cov_grad.Get<double>() + first_row, n, d_AG.Get<double>(), num_rows, d_terms.Get<double>() + first_row);
            CUDA_CHECK(cudaGetLastError());
        }
        // Sigma_mn diag(d) (derivative of Sigma_nm), with the copy of the derivative scaled in place
        if (!ScaleRowsColumnMajorOnDevice(n, size, d_d.Get<double>(), d_cross_cov_grad.Get<double>(), d_cross_cov_grad.Get<double>(), stream)) {
            return false;
        }
        CUBLAS_CHECK(cublasDgemm(context.Cublas(), CUBLAS_OP_T, CUBLAS_OP_N, k, k, n, &one, d_cross_cov, n, d_cross_cov_grad.Get<double>(), n,
            &zero, d_product.Get<double>(), k));
        diag_terms.resize(n);
        cross_cov_d_cross_cov_grad.resize(k, k);
        CUDA_CHECK(cudaMemcpyAsync(diag_terms.data(), d_terms.Get<double>(), sizeof(double) * (size_t)n, cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaMemcpyAsync(cross_cov_d_cross_cov_grad.data(), d_product.Get<double>(), sizeof(double) * (size_t)k * k,
            cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
        return true;
    }

    namespace {

        /*! \brief Copy on the GPU of a compressed row-major sparse matrix */
        struct DeviceCsr {
            explicit DeviceCsr(cudaStream_t stream) : row_ptr(stream), col_idx(stream), values(stream) {
            }

            bool Upload(const sp_mat_rm_t& M, cudaStream_t stream) {
                num_rows = (int)M.rows();
                num_cols = (int)M.cols();
                nnz = (int)M.nonZeros();
                if (!row_ptr.Allocate(sizeof(int) * (num_rows + 1)) || !col_idx.Allocate(sizeof(int) * nnz) ||
                    !values.Allocate(sizeof(double) * nnz)) {
                    return false;
                }
                CUDA_CHECK(cudaMemcpyAsync(row_ptr.Get<int>(), M.outerIndexPtr(), sizeof(int) * (num_rows + 1), cudaMemcpyHostToDevice, stream));
                CUDA_CHECK(cudaMemcpyAsync(col_idx.Get<int>(), M.innerIndexPtr(), sizeof(int) * nnz, cudaMemcpyHostToDevice, stream));
                CUDA_CHECK(cudaMemcpyAsync(values.Get<double>(), M.valuePtr(), sizeof(double) * nnz, cudaMemcpyHostToDevice, stream));
                return true;
            }

            int num_rows = 0;
            int num_cols = 0;
            int nnz = 0;
            DeviceBuffer row_ptr;
            DeviceBuffer col_idx;
            DeviceBuffer values;
        };

        __global__ void CsrTimesDense(int num_rows,
            int num_cols,
            int num_rows_X,
            const int* row_ptr,
            const int* col_idx,
            const double* values,
            const double* X,
            double* Y) {
            const int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
            if (idx >= (int64_t)num_rows * num_cols) {
                return;
            }
            const int row = (int)(idx % num_rows);
            const double* x = X + (idx / num_rows) * num_rows_X;
            double sum = 0.;
            for (int p = row_ptr[row]; p < row_ptr[row + 1]; ++p) {
                sum = __dadd_rn(sum, __dmul_rn(values[p], x[col_idx[p]]));
            }
            Y[idx] = sum;
        }

    }  // namespace

    bool CsrTimesDenseOnDevice(int num_rows,
        int num_cols,
        int num_rows_X,
        const int* row_ptr,
        const int* col_idx,
        const double* values,
        const double* X,
        double* Y,
        cudaStream_t stream) {
        const int64_t size = (int64_t)num_rows * num_cols;
        const int threads = 256;
        CsrTimesDense<<<(unsigned int)((size + threads - 1) / threads), threads, 0, stream>>>(num_rows, num_cols, num_rows_X,
            row_ptr, col_idx, values, X, Y);
        CUDA_CHECK(cudaGetLastError());
        return true;
    }

    namespace {

        bool MultiplySparseDense(const DeviceCsr& A,
            const double* X,
            double* Y,
            int num_cols,
            cudaStream_t stream) {
            return CsrTimesDenseOnDevice(A.num_rows, num_cols, A.num_cols, A.row_ptr.Get<int>(), A.col_idx.Get<int>(),
                A.values.Get<double>(), X, Y, stream);
        }

    }  // namespace

    bool try_vecchia_cross_cov_products_gpu(const sp_mat_rm_t& B,
        const vec_t& D_inv_diag,
        const sp_mat_rm_t& Bt_D_inv,
        const den_mat_t& cross_cov,
        int64_t cross_cov_version,
        den_mat_t& D_inv_B_cross_cov,
        den_mat_t& Bt_D_inv_B_cross_cov,
        den_mat_t& gram) {
        GPUContext& context = GPUContext::Get();
        const int n = (int)cross_cov.rows();
        const int k = (int)cross_cov.cols();
        // cuSPARSE reads the arrays of compressed matrices
        if (!context.Available() || !B.isCompressed() || !Bt_D_inv.isCompressed() || B.rows() != n || B.cols() != n ||
            Bt_D_inv.rows() != n || Bt_D_inv.cols() != n || D_inv_diag.size() != n) {
            return false;
        }
        std::lock_guard<std::mutex> lock(context.Mutex());
        cudaStream_t stream = context.Stream();
        // the columns of Sigma_nm are processed in blocks, so that the two n x w matrices of a block take at most about 1 GB
        const int64_t max_block_bytes = (int64_t)1 << 30;
        const int width = (int)std::max<int64_t>(1, std::min<int64_t>(k, max_block_bytes / (2 * (int64_t)n * (int64_t)sizeof(double))));
        DeviceCsr d_B(stream), d_Bt_D_inv(stream);
        DeviceBuffer cross_cov_temporary(stream), d_D_inv(stream), d_X(stream), d_Z(stream), d_gram(stream);
        const double* d_cross_cov = DeviceCopy(cross_cov, cross_cov_version, cross_cov_temporary, stream);
        if (d_cross_cov == nullptr || !d_B.Upload(B, stream) || !d_Bt_D_inv.Upload(Bt_D_inv, stream) ||
            !d_D_inv.Allocate(sizeof(double) * n) || !d_X.Allocate(sizeof(double) * (size_t)n * width) ||
            !d_Z.Allocate(sizeof(double) * (size_t)n * width) || !d_gram.Allocate(sizeof(double) * (size_t)k * k)) {
            return false;
        }
        CUDA_CHECK(cudaMemcpyAsync(d_D_inv.Get<double>(), D_inv_diag.data(), sizeof(double) * n, cudaMemcpyHostToDevice, stream));
        D_inv_B_cross_cov.resize(n, k);
        Bt_D_inv_B_cross_cov.resize(n, k);
        const double one = 1.0;
        const double zero = 0.0;
        for (int first_col = 0; first_col < k; first_col += width) {
            const int num_cols = std::min(width, k - first_col);
            const int64_t block_size = (int64_t)n * num_cols;
            const size_t offset = (size_t)n * first_col;
            // B Sigma_nm and B^T D^-1 B Sigma_nm for the columns of the block
            if (!MultiplySparseDense(d_B, d_cross_cov + offset, d_X.Get<double>(), num_cols, stream) ||
                !MultiplySparseDense(d_Bt_D_inv, d_X.Get<double>(), d_Z.Get<double>(), num_cols, stream)) {
                return false;
            }
            CUDA_CHECK(cudaMemcpyAsync(Bt_D_inv_B_cross_cov.data() + offset, d_Z.Get<double>(), sizeof(double) * block_size,
                cudaMemcpyDeviceToHost, stream));
            // the columns of the block of Sigma_nm^T (B^T D^-1 B Sigma_nm)
            CUBLAS_CHECK(cublasDgemm(context.Cublas(), CUBLAS_OP_T, CUBLAS_OP_N, k, num_cols, n, &one, d_cross_cov, n, d_Z.Get<double>(), n,
                &zero, d_gram.Get<double>() + (size_t)k * first_col, k));
            if (!ScaleRowsColumnMajorOnDevice(n, block_size, d_D_inv.Get<double>(), d_X.Get<double>(), d_X.Get<double>(), stream)) {
                return false;
            }
            CUDA_CHECK(cudaMemcpyAsync(D_inv_B_cross_cov.data() + offset, d_X.Get<double>(), sizeof(double) * block_size,
                cudaMemcpyDeviceToHost, stream));
        }
        gram.resize(k, k);
        CUDA_CHECK(cudaMemcpyAsync(gram.data(), d_gram.Get<double>(), sizeof(double) * (size_t)k * k, cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
        // symmetric up to rounding; the Cholesky factorization reads the lower triangle, which is copied to the upper one as on the CPU
        gram.triangularView<Eigen::StrictlyUpper>() = gram.transpose();
        return true;
    }

    bool try_spmatmul_gpu(const sp_mat_rm_t& A, const sp_mat_rm_t& B, sp_mat_rm_t& C) {
        GPUContext& context = GPUContext::Get();
        // cuSPARSE reads the arrays of compressed matrices
        if (!context.Available() || A.cols() != B.rows() || !A.isCompressed() || !B.isCompressed()) {
            return false;
        }
        std::lock_guard<std::mutex> lock(context.Mutex());
        cudaStream_t stream = context.Stream();
        cusparseHandle_t handle = context.Cusparse();
        const int m = (int)A.rows();
        const int k = (int)A.cols();
        const int n = (int)B.cols();
        const int A_nnz = (int)A.nonZeros();
        const int B_nnz = (int)B.nonZeros();
        DeviceBuffer d_A_rowPtr(stream), d_A_colInd(stream), d_A_values(stream);
        DeviceBuffer d_B_rowPtr(stream), d_B_colInd(stream), d_B_values(stream);
        DeviceBuffer d_C_rowPtr(stream), d_C_colInd(stream), d_C_values(stream);
        DeviceBuffer d_buffer1(stream), d_buffer2(stream);
        if (!d_A_rowPtr.Allocate((m + 1) * sizeof(int)) || !d_A_colInd.Allocate(A_nnz * sizeof(int)) ||
            !d_A_values.Allocate(A_nnz * sizeof(double)) || !d_B_rowPtr.Allocate((k + 1) * sizeof(int)) ||
            !d_B_colInd.Allocate(B_nnz * sizeof(int)) || !d_B_values.Allocate(B_nnz * sizeof(double)) ||
            !d_C_rowPtr.Allocate((m + 1) * sizeof(int))) {
            return false;
        }
        CUDA_CHECK(cudaMemcpyAsync(d_A_rowPtr.Get<int>(), A.outerIndexPtr(), (m + 1) * sizeof(int), cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(d_A_colInd.Get<int>(), A.innerIndexPtr(), A_nnz * sizeof(int), cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(d_A_values.Get<double>(), A.valuePtr(), A_nnz * sizeof(double), cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(d_B_rowPtr.Get<int>(), B.outerIndexPtr(), (k + 1) * sizeof(int), cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(d_B_colInd.Get<int>(), B.innerIndexPtr(), B_nnz * sizeof(int), cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(d_B_values.Get<double>(), B.valuePtr(), B_nnz * sizeof(double), cudaMemcpyHostToDevice, stream));
        SpGEMMDescriptors descriptors;
        CUSPARSE_CHECK(cusparseSpGEMM_createDescr(&descriptors.spgemm));
        CUSPARSE_CHECK(cusparseCreateCsr(&descriptors.A, m, k, A_nnz, d_A_rowPtr.Get<int>(), d_A_colInd.Get<int>(), d_A_values.Get<double>(),
            CUSPARSE_INDEX_32I, CUSPARSE_INDEX_32I, CUSPARSE_INDEX_BASE_ZERO, CUDA_R_64F));
        CUSPARSE_CHECK(cusparseCreateCsr(&descriptors.B, k, n, B_nnz, d_B_rowPtr.Get<int>(), d_B_colInd.Get<int>(), d_B_values.Get<double>(),
            CUSPARSE_INDEX_32I, CUSPARSE_INDEX_32I, CUSPARSE_INDEX_BASE_ZERO, CUDA_R_64F));
        CUSPARSE_CHECK(cusparseCreateCsr(&descriptors.C, m, n, 0, nullptr, nullptr, nullptr,
            CUSPARSE_INDEX_32I, CUSPARSE_INDEX_32I, CUSPARSE_INDEX_BASE_ZERO, CUDA_R_64F));
        const double alpha = 1.0;
        const double beta = 0.0;
        const cusparseOperation_t op = CUSPARSE_OPERATION_NON_TRANSPOSE;
        size_t buffer_size1 = 0;
        size_t buffer_size2 = 0;
        CUSPARSE_CHECK(cusparseSpGEMM_workEstimation(handle, op, op, &alpha, descriptors.A, descriptors.B, &beta, descriptors.C,
            CUDA_R_64F, CUSPARSE_SPGEMM_DEFAULT, descriptors.spgemm, &buffer_size1, nullptr));
        if (!d_buffer1.Allocate(buffer_size1)) {
            return false;
        }
        CUSPARSE_CHECK(cusparseSpGEMM_workEstimation(handle, op, op, &alpha, descriptors.A, descriptors.B, &beta, descriptors.C,
            CUDA_R_64F, CUSPARSE_SPGEMM_DEFAULT, descriptors.spgemm, &buffer_size1, d_buffer1.Get<void>()));
        CUSPARSE_CHECK(cusparseSpGEMM_compute(handle, op, op, &alpha, descriptors.A, descriptors.B, &beta, descriptors.C,
            CUDA_R_64F, CUSPARSE_SPGEMM_DEFAULT, descriptors.spgemm, &buffer_size2, nullptr));
        if (!d_buffer2.Allocate(buffer_size2)) {
            return false;
        }
        CUSPARSE_CHECK(cusparseSpGEMM_compute(handle, op, op, &alpha, descriptors.A, descriptors.B, &beta, descriptors.C,
            CUDA_R_64F, CUSPARSE_SPGEMM_DEFAULT, descriptors.spgemm, &buffer_size2, d_buffer2.Get<void>()));
        int64_t C_num_rows, C_num_cols, C_nnz;
        CUSPARSE_CHECK(cusparseSpMatGetSize(descriptors.C, &C_num_rows, &C_num_cols, &C_nnz));
        if (C_nnz > INT_MAX || !d_C_colInd.Allocate(C_nnz * sizeof(int)) || !d_C_values.Allocate(C_nnz * sizeof(double))) {
            return false;
        }
        CUSPARSE_CHECK(cusparseCsrSetPointers(descriptors.C, d_C_rowPtr.Get<int>(), d_C_colInd.Get<int>(), d_C_values.Get<double>()));
        CUSPARSE_CHECK(cusparseSpGEMM_copy(handle, op, op, &alpha, descriptors.A, descriptors.B, &beta, descriptors.C,
            CUDA_R_64F, CUSPARSE_SPGEMM_DEFAULT, descriptors.spgemm));
        C.resize(m, n);
        C.resizeNonZeros((Eigen::Index)C_nnz);
        CUDA_CHECK(cudaMemcpyAsync(C.outerIndexPtr(), d_C_rowPtr.Get<int>(), (m + 1) * sizeof(int), cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaMemcpyAsync(C.innerIndexPtr(), d_C_colInd.Get<int>(), C_nnz * sizeof(int), cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaMemcpyAsync(C.valuePtr(), d_C_values.Get<double>(), C_nnz * sizeof(double), cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
        return true;
    }

    /*!
    * \brief X = L^-1 R for the Cholesky factor L of 'chol', and X = (L L^T)^-1 R if 'solve_transposed' is true
    */
    bool try_triangular_solves_gpu(const chol_den_mat_t& chol, const den_mat_t& R_host, den_mat_t& X_host, bool solve_transposed) {
        GPUContext& context = GPUContext::Get();
        const den_mat_t L_host = chol.matrixL();
        const int n = (int)L_host.rows();
        const int m = (int)R_host.cols();
        if (!context.Available() || R_host.rows() != n) {
            return false;
        }
        std::lock_guard<std::mutex> lock(context.Mutex());
        cudaStream_t stream = context.Stream();
        const size_t size_L = (size_t)n * n * sizeof(double);
        const size_t size_X = (size_t)n * m * sizeof(double);
        DeviceBuffer d_L(stream), d_X(stream);
        if (!d_L.Allocate(size_L) || !d_X.Allocate(size_X)) {
            return false;
        }
        CUDA_CHECK(cudaMemcpyAsync(d_L.Get<double>(), L_host.data(), size_L, cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(d_X.Get<double>(), R_host.data(), size_X, cudaMemcpyHostToDevice, stream));
        const double alpha = 1.0;
        CUBLAS_CHECK(cublasDtrsm(context.Cublas(), CUBLAS_SIDE_LEFT, CUBLAS_FILL_MODE_LOWER, CUBLAS_OP_N, CUBLAS_DIAG_NON_UNIT,
            n, m, &alpha, d_L.Get<double>(), n, d_X.Get<double>(), n));
        if (solve_transposed) {
            CUBLAS_CHECK(cublasDtrsm(context.Cublas(), CUBLAS_SIDE_LEFT, CUBLAS_FILL_MODE_LOWER, CUBLAS_OP_T, CUBLAS_DIAG_NON_UNIT,
                n, m, &alpha, d_L.Get<double>(), n, d_X.Get<double>(), n));
        }
        // R_host and X_host can be the same matrix; it is only written after R_host has been copied
        X_host.resize(n, m);
        CUDA_CHECK(cudaMemcpyAsync(X_host.data(), d_X.Get<double>(), size_X, cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
        return true;
    }

    bool try_solve_lower_triangular_gpu(const chol_den_mat_t& chol, const den_mat_t& R_host, den_mat_t& X_host) {
        return try_triangular_solves_gpu(chol, R_host, X_host, false);
    }

    bool try_solve_cholesky_gpu(const chol_den_mat_t& chol, const den_mat_t& R_host, den_mat_t& X_host) {
        return try_triangular_solves_gpu(chol, R_host, X_host, true);
    }

}  // namespace GPBoost

#endif  // USE_CUDA_GP
