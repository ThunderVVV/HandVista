from __future__ import print_function, unicode_literals
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

import argparse
import base64
import json
import multiprocessing as mp
import os

import numpy as np
from scipy.linalg import orthogonal_procrustes
from tqdm import tqdm

from .data import HO3D_SIZES, json_load
from .eval_util import EvalUtil


def calculate_fscore(gt, pr, th=0.01):
    d1 = np.min(np.linalg.norm(np.expand_dims(gt, axis=-2) - np.expand_dims(pr, axis=-3),axis=-1),axis=-1)
    d2 = np.min(np.linalg.norm(np.expand_dims(pr, axis=-2) - np.expand_dims(gt, axis=-3),axis=-1),axis=-1)
    if len(d1) and len(d2):
        recall = float(sum(d < th for d in d2)) / float(len(d2))  # how many of our predicted points lie close to a gt point?
        precision = float(sum(d < th for d in d1)) / float(len(d1))  # how many of gt points are matched?

        if recall+precision > 0:
            fscore = 2 * recall * precision / (recall + precision)
        else:
            fscore = 0
    else:
        fscore = 0
        precision = 0
        recall = 0
    return fscore, precision, recall

def align_sc_tr(mtx1, mtx2):
    """ Align the 3D joint location with the ground truth by scaling and translation """

    predCurr = mtx2.copy()
    # normalize the predictions
    s = np.sqrt(np.sum(np.square(predCurr[4] - predCurr[0])))
    if s>0:
        predCurr = predCurr / s

    # get the scale of the ground truth
    sGT = np.sqrt(np.sum(np.square(mtx1[4] - mtx1[0])))

    # make predictions scale same as ground truth scale
    predCurr = predCurr * sGT

    # make preditions translation of the wrist joint same as ground truth
    predCurrRel = predCurr - predCurr[0:1, :]
    preds_sc_tr_al = predCurrRel + mtx1[0:1, :]

    return preds_sc_tr_al




def align_w_scale(mtx1, mtx2, return_trafo=False):
    """ Align the predicted entity in some optimality sense with the ground truth. """
    # center
    t1 = mtx1.mean(0)
    t2 = mtx2.mean(0)
    mtx1_t = mtx1 - t1
    mtx2_t = mtx2 - t2

    # scale
    s1 = np.linalg.norm(mtx1_t) + 1e-8
    mtx1_t /= s1
    s2 = np.linalg.norm(mtx2_t) + 1e-8
    mtx2_t /= s2

    # orth alignment
    R, s = orthogonal_procrustes(mtx1_t, mtx2_t)

    # apply trafos to the second matrix
    mtx2_t = np.dot(mtx2_t, R.T) * s
    mtx2_t = mtx2_t * s1 + t1
    if return_trafo:
        return R, s, s1, t1 - t2
    else:
        return mtx2_t


def align_by_trafo(mtx, trafo):
    t2 = mtx.mean(0)
    mtx_t = mtx - t2
    R, s, s1, t1 = trafo
    return np.dot(mtx_t, R.T) * s * s1 + t1 + t2


# Workers inherit the input arrays via fork instead of serializing them.
_MP_XYZ = None
_MP_VERTS = None
_MP_PRED = None
_MP_SHAPE_IS_MANO = None
_MP_F_THRESHS = [0.005, 0.015]


def _euclidean(gt, pred):
    """Pointwise Euclidean distance, equivalent to EvalUtil.feed with all points visible."""
    diff = gt - pred
    return np.sqrt(np.sum(np.square(diff), axis=1))


def _process_chunk(indices):
    """Return per-sample distances and F-scores for a chunk."""
    out_xyz, out_mesh, out_sc_tr, out_proc, out_mesh_al = [], [], [], [], []
    out_f, out_fa = [], []
    for idx in indices:
        xyz = np.array(_MP_XYZ[idx])
        verts = np.array(_MP_VERTS[idx])
        xyz_pred = np.array(_MP_PRED[0][idx])
        verts_pred = np.array(_MP_PRED[1][idx])

        # Unaligned joints
        out_xyz.append(_euclidean(xyz, xyz_pred))

        if _MP_SHAPE_IS_MANO:
            out_mesh.append(_euclidean(verts, verts_pred))

        # Scale and translation alignment
        xyz_pred_sc_tr_aligned = align_sc_tr(xyz, xyz_pred)
        out_sc_tr.append(_euclidean(xyz, xyz_pred_sc_tr_aligned))

        # Procrustes alignment
        xyz_pred_aligned = align_w_scale(xyz, xyz_pred)
        if _MP_SHAPE_IS_MANO:
            verts_pred_aligned = align_w_scale(verts, verts_pred)
        else:
            trafo = align_w_scale(xyz, xyz_pred, return_trafo=True)
            verts_pred_aligned = align_by_trafo(verts_pred, trafo)

        out_proc.append(_euclidean(xyz, xyz_pred_aligned))
        if _MP_SHAPE_IS_MANO:
            out_mesh_al.append(_euclidean(verts, verts_pred_aligned))

        # F-scores
        l, la = list(), list()
        for t in _MP_F_THRESHS:
            f, _, _ = calculate_fscore(verts, verts_pred, t)
            l.append(f)
            f, _, _ = calculate_fscore(verts, verts_pred_aligned, t)
            la.append(f)
        out_f.append(l)
        out_fa.append(la)

    return {
        'xyz': out_xyz,
        'mesh': out_mesh,
        'sc_tr': out_sc_tr,
        'proc': out_proc,
        'mesh_al': out_mesh_al,
        'f': out_f,
        'fa': out_fa,
    }


class curve:
    def __init__(self, x_data, y_data, x_label, y_label, text):
        self.x_data = x_data
        self.y_data = y_data
        self.x_label = x_label
        self.y_label = y_label
        self.text = text


def createHTML(outputDir, curve_list):
    curve_data_list = list()
    for item in curve_list:
        fig1 = plt.figure()
        ax = fig1.add_subplot(111)
        ax.plot(item.x_data, item.y_data)
        ax.set_xlabel(item.x_label)
        ax.set_ylabel(item.y_label)
        img_path = os.path.join(outputDir, "img_path_path.png")
        plt.savefig(img_path, bbox_inches=0, dpi=300)

        # write image and create html embedding
        data_uri1 = base64.b64encode(open(img_path, 'rb').read()).replace(b'\n', b'')
        img_tag1 = 'src="data:image/png;base64,{0}"'.format(data_uri1)
        curve_data_list.append((item.text, img_tag1))

        os.remove(img_path)

    htmlString = '''<!DOCTYPE html>
    <html>
    <body>
    <h1>Detailed results:</h1>'''

    for i, (text, img_embed) in enumerate(curve_data_list):
        htmlString += '''
        <h2>%s</h2>
        <p>
        <img border="0" %s alt="FROC" width="576pt" height="432pt">
        </p>
        <p>Raw curve data:</p>

        <p>x_axis: <small>%s</small></p>
        <p>y_axis: <small>%s</small></p>

        ''' % (text, img_embed, curve_list[i].x_data, curve_list[i].y_data)

    htmlString += '''
    </body>
    </html>'''

    htmlfile = open(os.path.join(outputDir, "scores.html"), "w")
    htmlfile.write(htmlString)
    htmlfile.close()


def _search_pred_file(pred_path, pred_file_name):
    """ Tries to select the prediction file. Useful, in case people deviate from the canonical prediction file name. """
    pred_file = os.path.join(pred_path, pred_file_name)
    if os.path.exists(pred_file):
        # if the given prediction file exists we are happy
        return pred_file

    print('Predition file "%s" was NOT found' % pred_file_name)

    # search for a file to use
    print('Trying to locate the prediction file automatically ...')
    files = [os.path.join(pred_path, x) for x in os.listdir(pred_path) if x.endswith('.json')]
    if len(files) == 1:
        pred_file_name = files[0]
        print('Found file "%s"' % pred_file_name)
        return pred_file_name
    else:
        print('Found %d candidate files for evaluation' % len(files))
        raise Exception('Giving up, because its not clear which file to evaluate.')


def main(gt_path, pred_path, output_dir, version, pred_file_name=None, set_name=None, workers=16):
    if pred_file_name is None:
        pred_file_name = 'pred.json'
    if set_name is None:
        set_name = 'evaluation'

    os.makedirs(output_dir, exist_ok=True)

    # load eval annotations
    xyz_list, verts_list = json_load(os.path.join(gt_path, '%s_xyz.json' % set_name)), json_load(os.path.join(gt_path, '%s_verts.json' % set_name))


    # load predicted values
    pred_file = _search_pred_file(pred_path, pred_file_name)
    print('Loading predictions from %s' % pred_file)
    with open(pred_file, 'r') as fi:
        pred = json.load(fi)

    assert len(pred) == 2, 'Expected format mismatch.'
    assert len(pred[0]) == len(xyz_list), 'Expected format mismatch.'
    assert len(pred[1]) == len(xyz_list), 'Expected format mismatch.'
    assert len(pred[0]) == len(verts_list) == HO3D_SIZES[version], 'Expected full HO-3D evaluation split.'


    # init eval utils
    eval_xyz, eval_xyz_procrustes_aligned, eval_xyz_sc_tr_aligned = EvalUtil(), EvalUtil(), EvalUtil()
    eval_mesh_err, eval_mesh_err_aligned = EvalUtil(num_kp=778), EvalUtil(num_kp=778)
    f_score, f_score_aligned = list(), list()
    f_threshs = [0.005, 0.015]

    N = HO3D_SIZES[version]

    # Check the first sample for MANO topology.
    shape_is_mano = np.array(pred[1][0]).shape[0] == np.array(verts_list[0]).shape[0]

    # Set the inputs inherited by forked workers.
    global _MP_XYZ, _MP_VERTS, _MP_PRED, _MP_SHAPE_IS_MANO, _MP_F_THRESHS
    _MP_XYZ, _MP_VERTS, _MP_PRED = xyz_list, verts_list, pred
    _MP_SHAPE_IS_MANO = shape_is_mano
    _MP_F_THRESHS = f_threshs

    # Use small chunks for load balancing and progress reporting.
    chunk_size = 32
    chunks = [list(range(i, min(i + chunk_size, N))) for i in range(0, N, chunk_size)]

    print('Evaluating %d samples with %d parallel workers ...' % (N, workers))
    results = []
    with mp.get_context('fork').Pool(processes=workers) as pool:
        it = tqdm(pool.imap(_process_chunk, chunks), total=len(chunks))
        for r in it:
            results.append(r)

    # Fill EvalUtil with the collected per-point distances.
    def _fill(eu, key):
        arr = np.array([d for r in results for d in r[key]])  # (N, num_kp)
        for i in range(eu.num_kp):
            eu.data[i] = arr[:, i]

    _fill(eval_xyz, 'xyz')
    _fill(eval_xyz_sc_tr_aligned, 'sc_tr')
    _fill(eval_xyz_procrustes_aligned, 'proc')
    if shape_is_mano:
        _fill(eval_mesh_err, 'mesh')
        _fill(eval_mesh_err_aligned, 'mesh_al')

    f_score = [l for r in results for l in r['f']]
    f_score_aligned = [l for r in results for l in r['fa']]

    # Calculate results
    xyz_mean3d, _, xyz_auc3d, pck_xyz, thresh_xyz = eval_xyz.get_measures(0.0, 0.05, 100)
    print('Evaluation 3D KP results:')
    print('auc=%.3f, mean_kp3d_avg=%.2f cm' % (xyz_auc3d, xyz_mean3d * 100.0))

    xyz_procrustes_al_mean3d, _, xyz_procrustes_al_auc3d, pck_xyz_procrustes_al, thresh_xyz_procrustes_al = eval_xyz_procrustes_aligned.get_measures(0.0, 0.05, 100)
    print('Evaluation 3D KP PROCRUSTES ALIGNED results:')
    print('auc=%.3f, mean_kp3d_avg=%.2f cm' % (xyz_procrustes_al_auc3d, xyz_procrustes_al_mean3d * 100.0))

    xyz_sc_tr_al_mean3d, _, xyz_sc_tr_al_auc3d, pck_xyz_sc_tr_al, thresh_xyz_sc_tr_al = eval_xyz_sc_tr_aligned.get_measures(0.0, 0.05, 100)
    print('Evaluation 3D KP SCALE-TRANSLATION ALIGNED results:')
    print('auc=%.3f, mean_kp3d_avg=%.2f cm\n' % (xyz_sc_tr_al_auc3d, xyz_sc_tr_al_mean3d * 100.0))


    if shape_is_mano:
        mesh_mean3d, _, mesh_auc3d, pck_mesh, thresh_mesh = eval_mesh_err.get_measures(0.0, 0.05, 100)
        print('Evaluation 3D MESH results:')
        print('auc=%.3f, mean_kp3d_avg=%.2f cm' % (mesh_auc3d, mesh_mean3d * 100.0))

        mesh_al_mean3d, _, mesh_al_auc3d, pck_mesh_al, thresh_mesh_al = eval_mesh_err_aligned.get_measures(0.0, 0.05, 100)
        print('Evaluation 3D MESH ALIGNED results:')
        print('auc=%.3f, mean_kp3d_avg=%.2f cm\n' % (mesh_al_auc3d, mesh_al_mean3d * 100.0))
    else:
        mesh_mean3d, mesh_auc3d, mesh_al_mean3d, mesh_al_auc3d = -1.0, -1.0, -1.0, -1.0

        pck_mesh, thresh_mesh = np.array([-1.0, -1.0]), np.array([0.0, 1.0])
        pck_mesh_al, thresh_mesh_al = np.array([-1.0, -1.0]), np.array([0.0, 1.0])

    print('F-scores')
    f_out = list()
    f_score, f_score_aligned = np.array(f_score).T, np.array(f_score_aligned).T
    for f, fa, t in zip(f_score, f_score_aligned, f_threshs):
        print('F@%.1fmm = %.3f' % (t*1000, f.mean()), '\tF_aligned@%.1fmm = %.3f' % (t*1000, fa.mean()))
        f_out.append('f_score_%d: %.17g' % (round(t*1000), f.mean()))
        f_out.append('f_al_score_%d: %.17g' % (round(t*1000), fa.mean()))

    # Dump results
    score_path = os.path.join(output_dir, 'scores.txt')
    with open(score_path, 'w') as fo:
        xyz_mean3d *= 100
        xyz_procrustes_al_mean3d *= 100
        xyz_sc_tr_al_mean3d *= 100
        fo.write('xyz_mean3d: %.17g\n' % xyz_mean3d)
        fo.write('xyz_auc3d: %.17g\n' % xyz_auc3d)
        fo.write('xyz_procrustes_al_mean3d: %.17g\n' % xyz_procrustes_al_mean3d)
        fo.write('xyz_procrustes_al_auc3d: %.17g\n' % xyz_procrustes_al_auc3d)
        fo.write('xyz_scale_trans_al_mean3d: %.17g\n' % xyz_sc_tr_al_mean3d)
        fo.write('xyz_scale_trans_al_auc3d: %.17g\n' % xyz_sc_tr_al_auc3d)

        mesh_mean3d *= 100
        mesh_al_mean3d *= 100
        fo.write('mesh_mean3d: %.17g\n' % mesh_mean3d)
        fo.write('mesh_auc3d: %.17g\n' % mesh_auc3d)
        fo.write('mesh_al_mean3d: %.17g\n' % mesh_al_mean3d)
        fo.write('mesh_al_auc3d: %.17g\n' % mesh_al_auc3d)
        for t in f_out:
            fo.write('%s\n' % t)
    print('Scores written to: %s' % score_path)

    createHTML(
        output_dir,
        [
            curve(thresh_xyz*100, pck_xyz, 'Distance in cm', 'Percentage of correct keypoints', 'PCK curve for aligned keypoint error'),
            curve(thresh_xyz_procrustes_al*100, pck_xyz_procrustes_al, 'Distance in cm', 'Percentage of correct keypoints', 'PCK curve for procrustes aligned keypoint error'),
            curve(thresh_xyz_sc_tr_al * 100, pck_xyz_sc_tr_al, 'Distance in cm',
                  'Percentage of correct keypoints', 'PCK curve for scale-translation aligned keypoint error'),
            curve(thresh_mesh*100, pck_mesh, 'Distance in cm', 'Percentage of correct vertices', 'PCV curve for mesh error'),
            curve(thresh_mesh_al*100, pck_mesh_al, 'Distance in cm', 'Percentage of correct vertices', 'PCV curve for aligned mesh error')
        ]
    )

    print('Evaluation complete.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Score HO-3D evaluation predictions.')
    parser.add_argument('input_dir', type=str,
                        help='Path to where prediction the submited result and the ground truth is.')
    parser.add_argument('output_dir', type=str,
                        help='Path to where the eval result should be.')
    parser.add_argument('--pred_file_name', type=str, default='pred.json',
                        help='Name of the eval file.')
    parser.add_argument('--version', type=str, choices=['v2', 'v3'],
                        help='HO3D version', default='v2')
    parser.add_argument('--workers', type=int, default=16,
                        help='Number of CPU worker processes.')
    args = parser.parse_args()

    # call eval
    main(
        os.path.join(args.input_dir),
        os.path.join(args.input_dir),
        args.output_dir,
        pred_file_name=args.pred_file_name,
        version=args.version,
        set_name='evaluation',
        workers=args.workers,
    )
