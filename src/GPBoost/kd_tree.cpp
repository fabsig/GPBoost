/*!
* This file is part of GPBoost a C++ library for combining
*	boosting with Gaussian process and mixed effects models
*
* Copyright (c) 2026 Fabio Sigrist. All rights reserved.
*
* Licensed under the Apache License Version 2.0. See LICENSE file in the project root for license information.
*/
#include <GPBoost/kd_tree.h>
#include <LightGBM/utils/log.h>

#include <algorithm>
#include <numeric>

using LightGBM::Log;

namespace GPBoost {

	KdTree::KdTree(const double* coords,
		int num_points,
		int dim,
		const int* point_indices,
		const double* split_scales,
		int leaf_size) : dim_(dim) {
		CHECK(num_points > 0);
		std::vector<double> scales(dim_, 1.);
		if (split_scales != nullptr) {
			scales.assign(split_scales, split_scales + dim_);
		}
		index_.resize(num_points);
		std::iota(index_.begin(), index_.end(), 0);
		nodes_.push_back(Node{ 0, num_points, -1, -1, 0 });
		// The nodes are created level by level, and the nodes of a level are split in parallel. Every node is split at the
		//	median of the coordinate in which its bounding box is widest after multiplying the extents with 'scales'
		int level_begin = 0;
		while (level_begin < (int)nodes_.size()) {
			const int level_end = (int)nodes_.size();
			box_lower_.resize((size_t)level_end * dim_);
			box_upper_.resize((size_t)level_end * dim_);
#pragma omp parallel for schedule(dynamic)
			for (int node = level_begin; node < level_end; ++node) {
				const int begin = nodes_[node].begin;
				const int end = nodes_[node].end;
				double* lower = &box_lower_[(size_t)node * dim_];
				double* upper = &box_upper_[(size_t)node * dim_];
				for (int k = 0; k < dim_; ++k) {
					lower[k] = coords[(size_t)index_[begin] * dim_ + k];
					upper[k] = lower[k];
				}
				for (int j = begin + 1; j < end; ++j) {
					const double* point = &coords[(size_t)index_[j] * dim_];
					for (int k = 0; k < dim_; ++k) {
						lower[k] = std::min(lower[k], point[k]);
						upper[k] = std::max(upper[k], point[k]);
					}
				}
				if (end - begin > leaf_size) {
					int split_dim = 0;
					for (int k = 1; k < dim_; ++k) {
						if ((upper[k] - lower[k]) * scales[k] > (upper[split_dim] - lower[split_dim]) * scales[split_dim]) {
							split_dim = k;
						}
					}
					std::nth_element(index_.begin() + begin, index_.begin() + begin + (end - begin) / 2, index_.begin() + end,
						[coords, dim, split_dim](int a, int b) {
							return coords[(size_t)a * dim + split_dim] < coords[(size_t)b * dim + split_dim];
						});
				}
			}
			for (int node = level_begin; node < level_end; ++node) {
				const int begin = nodes_[node].begin;
				const int end = nodes_[node].end;
				if (end - begin > leaf_size) {
					const int mid = begin + (end - begin) / 2;
					nodes_[node].left = (int)nodes_.size();
					nodes_.push_back(Node{ begin, mid, -1, -1, 0 });
					nodes_[node].right = (int)nodes_.size();
					nodes_.push_back(Node{ mid, end, -1, -1, 0 });
				}
			}
			level_begin = level_end;
		}
		coords_.resize((size_t)num_points * dim_);
#pragma omp parallel for schedule(static)
		for (int j = 0; j < num_points; ++j) {
			for (int k = 0; k < dim_; ++k) {
				coords_[(size_t)j * dim_ + k] = coords[(size_t)index_[j] * dim_ + k];
			}
		}
		if (point_indices != nullptr) {
			for (int j = 0; j < num_points; ++j) {
				index_[j] = point_indices[index_[j]];
			}
		}
		// The children of a node come after it
		for (int node = (int)nodes_.size() - 1; node >= 0; --node) {
			Node& nd = nodes_[node];
			if (nd.left < 0) {
				nd.min_index = *std::min_element(index_.begin() + nd.begin, index_.begin() + nd.end);
			}
			else {
				nd.min_index = std::min(nodes_[nd.left].min_index, nodes_[nd.right].min_index);
			}
		}
	}//end KdTree

}  // namespace GPBoost
