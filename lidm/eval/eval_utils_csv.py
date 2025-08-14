"""
@Author: Haoxi Ran (Modified for CSV export)
@Date: 01/03/2024
@Citation: Towards Realistic Scene Generation with LiDAR Diffusion Models

Modified to return metric values instead of just printing them.
"""
import multiprocessing
from functools import partial

import numpy as np
from scipy.spatial.distance import jensenshannon
from tqdm import tqdm

from .metric_utils import compute_logits, compute_pairwise_cd, \
    compute_pairwise_emd, pcd2bev_sum, compute_pairwise_cd_batch, pcd2bev_bin
from .fid_score import calculate_frechet_distance


def evaluate_with_results(reference, samples, metrics, data):
    """
    Evaluate metrics and return results as a dictionary instead of just printing.
    """
    results = {}

    # perceptual
    if 'frid' in metrics:
        results['frid'] = compute_frid_with_result(reference, samples, data)
    if 'fsvd' in metrics:
        results['fsvd'] = compute_fsvd_with_result(reference, samples, data)
    if 'fpvd' in metrics:
        results['fpvd'] = compute_fpvd_with_result(reference, samples, data)

    # reconstruction
    if 'cd' in metrics:
        results['cd'] = compute_cd_with_result(reference, samples)
    if 'emd' in metrics:
        results['emd'] = compute_emd_with_result(reference, samples)

    # statistical
    if 'jsd' in metrics:
        results['jsd'] = compute_jsd_with_result(reference, samples, data)
    if 'mmd' in metrics:
        results['mmd'] = compute_mmd_with_result(reference, samples, data)

    return results


def compute_cd_with_result(reference, samples):
    """
    Calculate score of Chamfer Distance (CD)
    """
    print('Evaluating (CD) ...')
    results = []
    for x, y in zip(reference, samples):
        d = compute_pairwise_cd(x, y)
        results.append(d)
    score = sum(results) / len(results)
    print(f'CD   : {score:.6f}')
    return score


def compute_emd_with_result(reference, samples):
    """
    Calculate score of Earth Mover's Distance (EMD)
    """
    print('Evaluating (EMD) ...')
    results = []
    for x, y in zip(reference, samples):
        d = compute_pairwise_emd(x, y)
        results.append(d)
    score = sum(results) / len(results)
    print(f'EMD  : {score:.6f}')
    return score


def compute_mmd_with_result(reference, samples, data, dist='cd', verbose=True):
    """
    Calculate the score of Minimum Matching Distance (MMD)
    """
    print('Evaluating (MMD) ...')
    assert dist in ['cd', 'emd']
    reference, samples = pcd2bev_bin(data, reference, samples)
    compute_dist_func = compute_pairwise_cd_batch if dist == 'cd' else compute_pairwise_emd
    results = []
    for r in tqdm(reference, disable=not verbose):
        dists = compute_dist_func(r, samples)
        results.append(min(dists))
    score = sum(results) / len(results)
    print(f'MMD  : {score:.6f}')
    return score


def compute_jsd_with_result(reference, samples, data):
    """
    Calculate the score of Jensen-Shannon Divergence (JSD)
    """
    print('Evaluating (JSD) ...')
    reference, samples = pcd2bev_sum(data, reference, samples)
    reference = (reference / np.sum(reference)).flatten()
    samples = (samples / np.sum(samples)).flatten()
    score = jensenshannon(reference, samples)
    print(f'JSD  : {score:.6f}')
    return score


def compute_fd(reference, samples):
    mu1, mu2 = np.mean(reference, axis=0), np.mean(samples, axis=0)
    sigma1, sigma2 = np.cov(reference, rowvar=False), np.cov(samples, rowvar=False)
    distance = calculate_frechet_distance(mu1, sigma1, mu2, sigma2)
    return distance


def compute_frid_with_result(reference, samples, data):
    """
    Calculate the score of Fréchet Range Image Distance (FRID)
    """
    print('Evaluating (FRID) ...')
    gt_logits, samples_logits = compute_logits(data, 'range', reference, samples)
    score = compute_fd(gt_logits, samples_logits)
    print(f'FRID : {score:.6f}')
    return score


def compute_fsvd_with_result(reference, samples, data):
    """
    Calculate the score of Fréchet Sparse Volume Distance (FSVD)
    """
    print('Evaluating (FSVD) ...')
    gt_logits, samples_logits = compute_logits(data, 'voxel', reference, samples)
    score = compute_fd(gt_logits, samples_logits)
    print(f'FSVD : {score:.6f}')
    return score


def compute_fpvd_with_result(reference, samples, data):
    """
    Calculate the score of Fréchet Point-based Volume Distance (FPVD)
    """
    print('Evaluating (FPVD) ...')
    gt_logits, samples_logits = compute_logits(data, 'point_voxel', reference, samples)
    score = compute_fd(gt_logits, samples_logits)
    print(f'FPVD : {score:.6f}')
    return score
