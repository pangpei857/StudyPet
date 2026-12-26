"""Train on labelled, grouped phone candidates, and export only the ONNX scorer.

Run from the repo root: python -m tools.train_phone_fusion. See
docs/手机使用判断.md for provenance, label semantics and development dependencies.
The normal camera process never calls this module or saves training data.
"""
import argparse
import csv
from pathlib import Path

import numpy as np

from study_pet.perception import Box
from study_pet.phone_attention import FEATURES, FUSION_FILE, PhoneSample, decide


def read_splits(path):
    with path.open(encoding='utf-8-sig', newline='') as src:
        records = list(csv.DictReader(src))
    splits = {}
    owners = {}
    for row in records:
        group, split = row['group'].strip(), row['split']
        if not group or split not in {'train','test'} or owners.setdefault(group, split) != split:
            raise ValueError('Every subject or source image must belong to a single split.')
        if row['looking'] not in {'0', '1'} or row['ear'] not in {'0', '1'}:
            raise ValueError('Expected binary looking/ear labels.')
        splits.setdefault(split, []).append(row)
    if set(splits) != {'train', 'test'}:
        raise ValueError('Both training and independent test samples are required.')
    for split in ('train', 'test'):
        rows = splits[split]
        x = np.array([[float(r[key]) for key in FEATURES] for r in rows], np.float32)
        y = np.array([int(r['looking']) for r in rows])
        if not np.isfinite(x).all() or len(set(y)) != 2:
            raise ValueError(f'Check features and positive/negative coverage in {split}.')
        yield x, y, [r['ear']=='1' for r in rows]


def evaluate(x, y, ears, scores):
    decisions = []
    for row, ear, score in zip(x, ears, scores, strict=True):
        det, inside, peak, align, distance, contact, held, down, pitch, yaw, dy, dx, up = map(float, row)
        sample = PhoneSample(Box(0, 0, 1, 1, det), (0., 0.), inside, peak, align, distance,
                             bool(contact), None if held < 0 else held, down, ear, pitch, yaw, dy, dx, up)
        decisions.append(decide(sample, score)[0])
    positive = np.array([v is True for v in decisions])
    hits = int(y[positive].sum())
    print(f'test candidates={len(y)}, TP={hits}, FP={int(positive.sum())-hits}, '
          f'FN (incl. uncertain)={int(y.sum())-hits}, uncertain={decisions.count(None)}')


def train(source, target):
    import lightgbm as lgb
    import onnxruntime as ort
    from onnxmltools import convert_lightgbm
    from onnxmltools.convert.common.data_types import FloatTensorType

    (x, y, _), (test, labels, ears) = read_splits(source)
    model = lgb.LGBMClassifier(n_estimators=48, num_leaves=6, max_depth=3, learning_rate=.085,
                               reg_lambda=1., min_child_samples=10, colsample_bytree=.82,
                               n_jobs=1, random_state=14, verbosity=-1)
    model.fit(x, y, feature_name=list(FEATURES))
    graph = convert_lightgbm(model, name='StudyPetPhoneFusion',
                             initial_types=[('features', FloatTensorType([1, len(FEATURES)]))],
                             target_opset=15, zipmap=False)
    graph.doc_string = ','.join(FEATURES)
    blob = graph.SerializeToString()
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1
    session = ort.InferenceSession(blob, sess_options=opts, providers=['CPUExecutionProvider'])
    combined = np.concatenate([x, test])
    scores = [float(session.run(['probabilities'], {'features': row[None]})[0][0,1])
              for row in combined]
    np.testing.assert_allclose(model.booster_.predict(combined, num_threads=1), scores, atol=2e-6)
    print(f'train={len(y)}, positive={y.sum()}, exported ONNX verified on {len(combined)} candidates')
    evaluate(test, labels, ears, scores[len(y):])
    target.write_bytes(blob)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, default=Path(__file__).with_name('phone_fusion_samples.csv'))
    parser.add_argument('--output', type=Path, default=Path('assets/models') / FUSION_FILE)
    args = parser.parse_args()
    train(args.source, args.output)
