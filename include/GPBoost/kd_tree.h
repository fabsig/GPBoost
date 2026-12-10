/*!
* This file is part of GPBoost a C++ library for combining
*	boosting with Gaussian process and mixed effects models
*
* Copyright (c) 2026 Fabio Sigrist. All rights reserved.
*
* Licensed under the Apache License Version 2.0. See LICENSE file in the project root for license information.
*/
#ifndef GPB_KD_TREE_H_
#define GPB_KD_TREE_H_

#include <cmath>
#include <cstddef>
#include <limits>
#include <vector>

#include <GPBoost/host_device.h>

namespace GPBoost {

	/*!
	* \brief Squared Euclidean distance between two points with 'dim' coordinates each. All nearest-neighbor searches of the
	*		Vecchia approximation, on the CPU and on the GPU, calculate the squared distances with this function, such that they
	*		find the same neighbors
	*/
	GPB_HOST_DEVICE inline double SquaredDistance(const double* a,
		const double* b,
		int dim) {
		double squared_distance = 0.;
		for (int k = 0; k < dim; ++k) {
			const double diff = a[k] - b[k];
#ifdef __CUDA_ARCH__
			// nvcc would otherwise contract the multiplication and the addition to a fused multiply-add, which rounds differently
			squared_distance = __dadd_rn(squared_distance, __dmul_rn(diff, diff));
#else
			squared_distance += diff * diff;
#endif
		}
		return squared_distance;
	}

	/*!
	* \brief Inserts a point into the list of the k neighbors with the smallest scores (e.g., squared distances) found so far,
	*		which is sorted by increasing score and, for equal scores, by increasing index. The point is not inserted if it comes
	*		after the last point of the list in this order, which is otherwise dropped
	* \param score Score of the point
	* \param index Index of the point
	* \param k Length of the list
	* \param[out] neighbors Indices of the neighbors, initialized with the largest int
	* \param[out] scores Scores of the neighbors, initialized with infinity
	*/
	GPB_HOST_DEVICE inline void InsertNeighbor(double score,
		int index,
		int k,
		int* neighbors,
		double* scores) {
		if (score > scores[k - 1] || (score == scores[k - 1] && index > neighbors[k - 1])) {
			return;
		}
		int t = k - 1;
		while (t > 0 && (score < scores[t - 1] || (score == scores[t - 1] && index < neighbors[t - 1]))) {
			scores[t] = scores[t - 1];
			neighbors[t] = neighbors[t - 1];
			--t;
		}
		scores[t] = score;
		neighbors[t] = index;
	}

	/*!
	* \brief Correlation distance sqrt(1 - |cov| / sqrt(var_i * var_j)) of two points, which all correlation-based searches of the
	*		Vecchia approximation, on the CPU and on the GPU, use. A point with a variance that is not positive (e.g., at the origin
	*		of a 'hurst' covariance, or a residual variance that is zero up to rounding errors) has the largest distance, 1, to all
	*		points, and an absolute correlation that is larger than one due to rounding errors (e.g., for duplicate coordinates) is
	*		set to one
	*/
	GPB_HOST_DEVICE inline double CorrelationDistance(double cov,
		double var_i,
		double var_j) {
		if (var_i <= 0. || var_j <= 0.) {
			return 1.;
		}
		double abs_corr = fabs(cov / sqrt(var_i * var_j));
		if (abs_corr > 1.) {
			abs_corr = 1.;
		}
		return sqrt(1. - abs_corr);
	}

	/*!
	* \brief k-d tree for the k points with the smallest scores (e.g., the squared distances to a query point) among the points
	*		with an index smaller than a bound, which are the candidate neighbors of the Vecchia approximation. Every node stores
	*		the bounding box of its points and the smallest index among them, so that subtrees without candidates are skipped.
	*		Ties are broken by the index. The search is exact if the lower bound of the scores of the points in a box does not
	*		exceed the score of any of these points, also in floating point arithmetic
	*/
	class KdTree {
	public:
		/*!
		* \brief Builds the tree
		* \param coords Coordinates of the points, the coordinates of one point after another ('num_points' x 'dim', row-major)
		* \param num_points Number of points
		* \param dim Number of coordinates of a point
		* \param point_indices Indices of the points, which are compared with the bound and returned as neighbors (length
		*		'num_points'). If nullptr, the indices are 0, ..., num_points - 1
		* \param split_scales Factors of the coordinates (length 'dim'): a node is split at the median of the coordinate
		*		whose extent times its factor is largest. If nullptr, all factors are one
		* \param leaf_size Number of points up to which a node is not split
		*/
		KdTree(const double* coords,
			int num_points,
			int dim,
			const int* point_indices = nullptr,
			const double* split_scales = nullptr,
			int leaf_size = 16);

		/*!
		* \brief Finds the k nearest neighbors of a point, i.e., the points with the smallest squared distances, see 'FindSmallestScores'
		* \param query Coordinates of the point
		*/
		void FindNearestNeighbors(const double* query,
			int bound,
			int k,
			int* neighbors,
			double* squared_distances) const {
			FindSmallestScores(bound, k,
				[query, this](const double* point, int) { return SquaredDistance(point, query, dim_); },
				[query, this](const double* lower, const double* upper) { return BoxSquaredDistance(lower, upper, query, dim_); },
				neighbors, squared_distances);
		}

		/*!
		* \brief Finds the k points with the smallest scores among the points of the tree with an index smaller than 'bound'
		* \param bound Only points with an index smaller than this are neighbors. If there are fewer than k of them, the
		*		remaining entries of 'neighbors' and 'scores' are the largest int and infinity
		* \param k Number of neighbors
		* \param point_score Score of a point, called as point_score(coordinates of the point, index of the point)
		* \param box_bound Lower bound of the scores of the points in a box, called as box_bound(smallest coordinates,
		*		largest coordinates)
		* \param[out] neighbors Indices of the neighbors (length k), sorted by increasing score and index
		* \param[out] scores Scores of the neighbors (length k)
		*/
		template <class PointScore, class BoxBound>
		void FindSmallestScores(int bound,
			int k,
			const PointScore& point_score,
			const BoxBound& box_bound,
			int* neighbors,
			double* scores) const {
			for (int t = 0; t < k; ++t) {
				neighbors[t] = std::numeric_limits<int>::max();
				scores[t] = std::numeric_limits<double>::infinity();
			}
			if (nodes_[0].min_index < bound) {
				SearchSubtree(0, box_bound(&box_lower_[0], &box_upper_[0]), bound, k, point_score, box_bound, neighbors, scores);
			}
		}

		int NumNodes() const {
			return (int)nodes_.size();
		}

		/*! \brief True if a node has no children. The children of a node have larger numbers than the node */
		bool IsLeaf(int node) const {
			return nodes_[node].left < 0;
		}

		int LeftChild(int node) const {
			return nodes_[node].left;
		}

		int RightChild(int node) const {
			return nodes_[node].right;
		}

		/*! \brief Number of points of a node */
		int NodeSize(int node) const {
			return nodes_[node].end - nodes_[node].begin;
		}

		/*! \brief Indices of the points of a node (length 'NodeSize(node)') */
		const int* NodePoints(int node) const {
			return &index_[nodes_[node].begin];
		}

		/*! \brief Coordinates of the points of a node, one point after another ('NodeSize(node)' x dim, row-major) */
		const double* NodeCoords(int node) const {
			return &coords_[(std::size_t)nodes_[node].begin * dim_];
		}

		/*! \brief Smallest index of the points of a node */
		int NodeSmallestIndex(int node) const {
			return nodes_[node].min_index;
		}

		/*! \brief Smallest coordinates of the points of a node */
		const double* BoxLower(int node) const {
			return &box_lower_[(std::size_t)node * dim_];
		}

		/*! \brief Largest coordinates of the points of a node */
		const double* BoxUpper(int node) const {
			return &box_upper_[(std::size_t)node * dim_];
		}

		/*!
		* \brief Lower bound of the squared distances of a query point to the points in a box. It is calculated with the same
		*		operations as 'SquaredDistance' for the point of the box that is nearest to the query point and is thus not
		*		larger than the squared distance of any point in the box
		*/
		static double BoxSquaredDistance(const double* lower,
			const double* upper,
			const double* query,
			int dim) {
			double squared_distance = 0.;
			for (int k = 0; k < dim; ++k) {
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
		}

		/*!
		* \brief Upper bound of the squared distances of a query point to the points in a box, calculated with the same
		*		operations as 'SquaredDistance' for the corner of the box that is farthest from the query point
		*/
		static double BoxFarthestSquaredDistance(const double* lower,
			const double* upper,
			const double* query,
			int dim) {
			double squared_distance = 0.;
			for (int k = 0; k < dim; ++k) {
				double farthest = lower[k];
				if (upper[k] - query[k] > query[k] - lower[k]) {
					farthest = upper[k];
				}
				const double diff = farthest - query[k];
				squared_distance += diff * diff;
			}
			return squared_distance;
		}

	private:
		struct Node {
			/*! \brief Range of the points of the node in 'index_' and 'coords_' */
			int begin;
			int end;
			/*! \brief Children (-1 for a leaf) */
			int left;
			int right;
			/*! \brief Smallest index of the points of the node */
			int min_index;
		};
		int dim_;
		std::vector<Node> nodes_;
		/*! \brief Bounding boxes of the nodes: smallest and largest coordinates (num_nodes x dim, row-major) */
		std::vector<double> box_lower_;
		std::vector<double> box_upper_;
		/*! \brief Indices of the points, ordered such that the points of every node are contiguous */
		std::vector<int> index_;
		/*! \brief Coordinates of the points in the order of 'index_' (row-major) */
		std::vector<double> coords_;

		template <class PointScore, class BoxBound>
		void SearchSubtree(int node,
			double node_bound,
			int bound,
			int k,
			const PointScore& point_score,
			const BoxBound& box_bound,
			int* neighbors,
			double* scores) const {
			// a box with the same bound as the last neighbor can contain a point with the same score and a smaller index
			if (node_bound > scores[k - 1]) {
				return;
			}
			const Node& nd = nodes_[node];
			if (nd.left < 0) {
				for (int j = nd.begin; j < nd.end; ++j) {
					if (index_[j] < bound) {
						InsertNeighbor(point_score(&coords_[(std::size_t)j * dim_], index_[j]), index_[j], k, neighbors, scores);
					}
				}
				return;
			}
			// The child with the smaller bound is searched first. Children without candidates are skipped
			const bool search_left = nodes_[nd.left].min_index < bound;
			const bool search_right = nodes_[nd.right].min_index < bound;
			double left_bound = std::numeric_limits<double>::infinity();
			double right_bound = std::numeric_limits<double>::infinity();
			if (search_left) {
				left_bound = box_bound(&box_lower_[(std::size_t)nd.left * dim_], &box_upper_[(std::size_t)nd.left * dim_]);
			}
			if (search_right) {
				right_bound = box_bound(&box_lower_[(std::size_t)nd.right * dim_], &box_upper_[(std::size_t)nd.right * dim_]);
			}
			if (left_bound <= right_bound) {
				if (search_left) {
					SearchSubtree(nd.left, left_bound, bound, k, point_score, box_bound, neighbors, scores);
				}
				if (search_right) {
					SearchSubtree(nd.right, right_bound, bound, k, point_score, box_bound, neighbors, scores);
				}
			}
			else {
				if (search_right) {
					SearchSubtree(nd.right, right_bound, bound, k, point_score, box_bound, neighbors, scores);
				}
				if (search_left) {
					SearchSubtree(nd.left, left_bound, bound, k, point_score, box_bound, neighbors, scores);
				}
			}
		}//end SearchSubtree
	};

}  // namespace GPBoost

#endif   // GPB_KD_TREE_H_
