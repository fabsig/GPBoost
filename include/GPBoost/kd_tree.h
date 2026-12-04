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

#include <vector>

namespace GPBoost {

	/*!
	* \brief Squared Euclidean distance between two points with 'dim' coordinates each. All nearest-neighbor searches of the
	*		Vecchia approximation calculate the squared distances with this function, such that they find the same neighbors
	*/
	inline double SquaredDistance(const double* a,
		const double* b,
		int dim) {
		double squared_distance = 0.;
		for (int k = 0; k < dim; ++k) {
			const double diff = a[k] - b[k];
			squared_distance += diff * diff;
		}
		return squared_distance;
	}

	/*!
	* \brief Inserts a point into the list of the k nearest neighbors found so far, which is sorted by increasing squared
	*		distance and, for equal squared distances, by increasing index. The point is not inserted if it comes after the
	*		last point of the list in this order, which is otherwise dropped
	* \param squared_distance Squared distance of the point
	* \param index Index of the point
	* \param k Length of the list
	* \param[out] neighbors Indices of the neighbors, initialized with the largest int
	* \param[out] squared_distances Squared distances of the neighbors, initialized with infinity
	*/
	inline void InsertNeighbor(double squared_distance,
		int index,
		int k,
		int* neighbors,
		double* squared_distances) {
		if (squared_distance > squared_distances[k - 1] ||
			(squared_distance == squared_distances[k - 1] && index > neighbors[k - 1])) {
			return;
		}
		int t = k - 1;
		while (t > 0 && (squared_distance < squared_distances[t - 1] ||
			(squared_distance == squared_distances[t - 1] && index < neighbors[t - 1]))) {
			squared_distances[t] = squared_distances[t - 1];
			neighbors[t] = neighbors[t - 1];
			--t;
		}
		squared_distances[t] = squared_distance;
		neighbors[t] = index;
	}

	/*!
	* \brief k-d tree for the k nearest neighbors of a point among the points with an index smaller than a bound, which are the
	*		candidate neighbors of the Vecchia approximation. Every node stores the bounding box of its points and the smallest
	*		index among them, so that subtrees without candidates are skipped. The neighbors are the k candidates with the
	*		smallest squared distances, and ties are broken by the index. The search is exact also in floating point arithmetic:
	*		the lower bound of the squared distances of the points in a box is calculated with the same operations as the
	*		squared distance of a point and is thus not larger than the squared distance of any point in the box
	*/
	class KdTree {
	public:
		/*!
		* \brief Builds the tree
		* \param coords Coordinates of the points, the coordinates of one point after another ('num_points' x 'dim', row-major)
		* \param num_points Number of points
		* \param dim Number of coordinates of a point
		*/
		KdTree(const double* coords,
			int num_points,
			int dim);

		/*!
		* \brief Finds the k nearest neighbors of a point among the points of the tree with an index smaller than 'bound'
		* \param query Coordinates of the point
		* \param bound Only points with an index smaller than this are neighbors. There need to be at least k of them
		* \param k Number of neighbors
		* \param[out] neighbors Indices of the neighbors (length k), sorted by increasing squared distance and index
		* \param[out] squared_distances Squared distances of the neighbors (length k)
		*/
		void FindNearestNeighbors(const double* query,
			int bound,
			int k,
			int* neighbors,
			double* squared_distances) const;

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
		/*! \brief Number of points up to which a node is not split */
		static constexpr int LEAF_SIZE_ = 16;
		int dim_;
		std::vector<Node> nodes_;
		/*! \brief Bounding boxes of the nodes: smallest and largest coordinates (num_nodes x dim, row-major) */
		std::vector<double> box_lower_;
		std::vector<double> box_upper_;
		/*! \brief Indices of the points, ordered such that the points of every node are contiguous */
		std::vector<int> index_;
		/*! \brief Coordinates of the points in the order of 'index_' (row-major) */
		std::vector<double> coords_;

		/*! \brief Lower bound of the squared distances of the query point to the points in the bounding box of a node */
		double BoxSquaredDistance(int node,
			const double* query) const;

		void SearchSubtree(int node,
			double node_squared_distance,
			const double* query,
			int bound,
			int k,
			int* neighbors,
			double* squared_distances) const;
	};

}  // namespace GPBoost

#endif   // GPB_KD_TREE_H_
