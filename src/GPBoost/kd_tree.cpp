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
#include <limits>
#include <numeric>

using LightGBM::Log;

namespace GPBoost {

	KdTree::KdTree(const double* coords,
		int num_points,
		int dim) : dim_(dim) {
		CHECK(num_points > 0);
		index_.resize(num_points);
		std::iota(index_.begin(), index_.end(), 0);
		nodes_.push_back(Node{ 0, num_points, -1, -1, 0 });
		// The nodes are created level by level, and the nodes of a level are split in parallel. Every node is split at the
		//	median of the coordinate in which its bounding box is widest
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
				if (end - begin > LEAF_SIZE_) {
					int split_dim = 0;
					for (int k = 1; k < dim_; ++k) {
						if (upper[k] - lower[k] > upper[split_dim] - lower[split_dim]) {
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
				if (end - begin > LEAF_SIZE_) {
					const int mid = begin + (end - begin) / 2;
					nodes_[node].left = (int)nodes_.size();
					nodes_.push_back(Node{ begin, mid, -1, -1, 0 });
					nodes_[node].right = (int)nodes_.size();
					nodes_.push_back(Node{ mid, end, -1, -1, 0 });
				}
			}
			level_begin = level_end;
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
		coords_.resize((size_t)num_points * dim_);
#pragma omp parallel for schedule(static)
		for (int j = 0; j < num_points; ++j) {
			for (int k = 0; k < dim_; ++k) {
				coords_[(size_t)j * dim_ + k] = coords[(size_t)index_[j] * dim_ + k];
			}
		}
	}//end KdTree

	double KdTree::BoxSquaredDistance(int node,
		const double* query) const {
		const double* lower = &box_lower_[(size_t)node * dim_];
		const double* upper = &box_upper_[(size_t)node * dim_];
		// the same operations as in 'SquaredDistance' for the point of the box that is nearest to the query point
		double squared_distance = 0.;
		for (int k = 0; k < dim_; ++k) {
			double nearest = query[k];
			if (query[k] < lower[k]) {
				nearest = lower[k];
			}
			else if (query[k] > upper[k]) {
				nearest = upper[k];
			}
			const double diff = nearest - query[k];
			squared_distance += diff * diff;
		}
		return squared_distance;
	}//end BoxSquaredDistance

	void KdTree::FindNearestNeighbors(const double* query,
		int bound,
		int k,
		int* neighbors,
		double* squared_distances) const {
		for (int t = 0; t < k; ++t) {
			neighbors[t] = std::numeric_limits<int>::max();
			squared_distances[t] = std::numeric_limits<double>::infinity();
		}
		if (nodes_[0].min_index < bound) {
			SearchSubtree(0, BoxSquaredDistance(0, query), query, bound, k, neighbors, squared_distances);
		}
	}//end FindNearestNeighbors

	void KdTree::SearchSubtree(int node,
		double node_squared_distance,
		const double* query,
		int bound,
		int k,
		int* neighbors,
		double* squared_distances) const {
		// a box at the same squared distance as the last neighbor can contain a point with the same squared distance and a smaller index
		if (node_squared_distance > squared_distances[k - 1]) {
			return;
		}
		const Node& nd = nodes_[node];
		if (nd.left < 0) {
			for (int j = nd.begin; j < nd.end; ++j) {
				if (index_[j] < bound) {
					InsertNeighbor(SquaredDistance(&coords_[(size_t)j * dim_], query, dim_), index_[j], k, neighbors, squared_distances);
				}
			}
			return;
		}
		// The nearer child is searched first. Children without candidates are skipped
		const bool search_left = nodes_[nd.left].min_index < bound;
		const bool search_right = nodes_[nd.right].min_index < bound;
		double left_squared_distance = std::numeric_limits<double>::infinity();
		double right_squared_distance = std::numeric_limits<double>::infinity();
		if (search_left) {
			left_squared_distance = BoxSquaredDistance(nd.left, query);
		}
		if (search_right) {
			right_squared_distance = BoxSquaredDistance(nd.right, query);
		}
		if (left_squared_distance <= right_squared_distance) {
			if (search_left) {
				SearchSubtree(nd.left, left_squared_distance, query, bound, k, neighbors, squared_distances);
			}
			if (search_right) {
				SearchSubtree(nd.right, right_squared_distance, query, bound, k, neighbors, squared_distances);
			}
		}
		else {
			if (search_right) {
				SearchSubtree(nd.right, right_squared_distance, query, bound, k, neighbors, squared_distances);
			}
			if (search_left) {
				SearchSubtree(nd.left, left_squared_distance, query, bound, k, neighbors, squared_distances);
			}
		}
	}//end SearchSubtree

}  // namespace GPBoost
