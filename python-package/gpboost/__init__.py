# coding: utf-8
""" GPBoost
 Original work Copyright (c) 2016 Microsoft Corporation. All rights reserved.
 Modified work Copyright (c) 2020 - 2024 Fabio Sigrist. All rights reserved.
"""
from .basic import Booster, Dataset, register_logger, GPModel, get_nested_categories, \
    get_num_threads, set_num_threads, get_default_num_threads, set_default_num_threads, \
    tune_num_threads, get_blas, set_blas, cuda_available, gpu_operation_counts
from .callback import (early_stopping, print_evaluation, record_evaluation,
                       reset_parameter)
from .engine import cv, train, CVBooster, grid_search_tune_parameters, tune_pars_TPE_algorithm_optuna, tune_pars_SMAC

import os

try:
    from .sklearn import GPBoostModel, GPBoostRegressor, GPBoostClassifier, GPBoostRanker
except ImportError:
    pass
try:
    from .plotting import (plot_importance, plot_split_value_histogram, plot_metric,
                           plot_tree, create_tree_digraph)
except ImportError:
    pass


dir_path = os.path.dirname(os.path.realpath(__file__))

if os.path.isfile(os.path.join(dir_path, 'VERSION.txt')):
    with open(os.path.join(dir_path, 'VERSION.txt')) as version_file:
        __version__ = version_file.read().strip()

__all__ = ['Dataset', 'Booster', 'CVBooster', 'GPModel', 'get_nested_categories',
           'get_num_threads', 'set_num_threads',
           'get_default_num_threads', 'set_default_num_threads', 'tune_num_threads',
           'get_blas', 'set_blas', 'cuda_available', 'gpu_operation_counts',
           'register_logger',
           'train', 'cv', 'grid_search_tune_parameters', 'tune_pars_TPE_algorithm_optuna', 'tune_pars_SMAC',
           'GPBoostModel', 'GPBoostRegressor', 'GPBoostClassifier', 'GPBoostRanker',
           'print_evaluation', 'record_evaluation', 'reset_parameter', 'early_stopping',
           'plot_importance', 'plot_split_value_histogram', 'plot_metric', 'plot_tree', 'create_tree_digraph']
