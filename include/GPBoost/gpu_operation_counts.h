/*!
* This file is part of GPBoost a C++ library for combining
*	boosting with Gaussian process and mixed effects models
*
* Copyright (c) 2020 Fabio Sigrist. All rights reserved.
*
* Licensed under the Apache License Version 2.0. See LICENSE file in the project root for license information.
*/
#ifndef GPB_GPU_OPERATION_COUNTS_H_
#define GPB_GPU_OPERATION_COUNTS_H_
#include <atomic>
#include <cstdint>
#include <string>

namespace GPBoost {

	/*! \brief Kinds of operations that models with GPU_use = true compute on the GPU, and on the CPU if this fails */
	enum class GPUOperation : int {
		kNeighborSearch = 0,
		kMatrixProducts,
		kTriangularSolves,
		kSparseCholesky,
		kSparseOperatorAssembly,
		kCG,
		kSLQ,
		kNumOperations
	};

	/*! \brief Names of the kinds of operations, in the order of GPUOperation */
	inline const char* const GPU_OPERATION_NAMES[] = { "neighbor_search", "matrix_products", "triangular_solves", "sparse_cholesky",
		"sparse_operator_assembly", "cg", "slq" };
	static_assert(sizeof(GPU_OPERATION_NAMES) / sizeof(GPU_OPERATION_NAMES[0]) == (size_t)GPUOperation::kNumOperations,
		"every kind of operation needs a name");

	/*!
	* \brief Numbers of operations that have been attempted on the GPU and completed there since the start of the process or the
	*		last reset, per kind of operation. An operation that has been attempted but not completed has been computed on the CPU
	*/
	struct GPUOperationCounts {
		std::atomic<int64_t> attempted[(int)GPUOperation::kNumOperations];
		std::atomic<int64_t> completed[(int)GPUOperation::kNumOperations];
	};

	inline GPUOperationCounts& GetGPUOperationCounts() {
		static GPUOperationCounts counts{};
		return counts;
	}

	/*!
	* \brief An attempt of an operation on the GPU, counted when it is constructed, i.e., when it has been decided that the GPU
	*		computes the operation. Completed() counts its completion; every return without it means that the CPU computes it
	*/
	class GPUOperationAttempt {
	public:
		explicit GPUOperationAttempt(GPUOperation operation) : index_((int)operation) {
			GetGPUOperationCounts().attempted[index_].fetch_add(1, std::memory_order_relaxed);
		}

		/*! \brief Counts the completion of the operation on the GPU and returns true */
		bool Completed() {
			GetGPUOperationCounts().completed[index_].fetch_add(1, std::memory_order_relaxed);
			return true;
		}

	private:
		int index_;
	};

	/*! \brief One line "<operation> <attempted> <completed>" per kind of operation */
	inline std::string GPUOperationCountsDescription() {
		const GPUOperationCounts& counts = GetGPUOperationCounts();
		std::string description;
		for (int i = 0; i < (int)GPUOperation::kNumOperations; ++i) {
			description += std::string(GPU_OPERATION_NAMES[i]) + " " + std::to_string(counts.attempted[i].load()) + " " +
				std::to_string(counts.completed[i].load()) + "\n";
		}
		return description;
	}

	inline void ResetGPUOperationCounts() {
		GPUOperationCounts& counts = GetGPUOperationCounts();
		for (int i = 0; i < (int)GPUOperation::kNumOperations; ++i) {
			counts.attempted[i].store(0);
			counts.completed[i].store(0);
		}
	}

}  // namespace GPBoost

#endif  // GPB_GPU_OPERATION_COUNTS_H_
