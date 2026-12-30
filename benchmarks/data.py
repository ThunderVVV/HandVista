import json
import os
import pickle


FREIHAND_SIZE = 3960
HO3D_SIZES = {'v2': 11524, 'v3': 20137}


def json_load(path):
    with open(path) as stream:
        return json.load(stream)


def read_RGB_img(base_dir, seq_name, file_id, split):
    """Read an HO-3D image using the original PNG-first lookup."""
    import cv2

    img_filename = os.path.join(base_dir, split, seq_name, 'rgb', file_id + '.png')
    if not os.path.exists(img_filename):
        img_filename = os.path.join(base_dir, split, seq_name, 'rgb', file_id + '.jpg')
    img = cv2.imread(img_filename)
    if img is None:
        raise OSError(f'Could not read HO-3D image: {img_filename}')
    return img


def read_annotation(base_dir, seq_name, file_id, split):
    meta_filename = os.path.join(base_dir, split, seq_name, 'meta', file_id + '.pkl')
    with open(meta_filename, 'rb') as stream:
        return pickle.load(stream, encoding='latin1')
