"""Common prediction artifacts and the existing per-aspect macro metric."""

import json
from pathlib import Path


def write_predictions(output_dir, split, truth, predictions, gates=None):
    import numpy as np

    aspects = list(truth)
    y = {a: np.concatenate(truth[a]).tolist() for a in aspects}
    p = {a: np.concatenate(predictions[a]).tolist() for a in aspects}
    lengths = {len(v) for v in (*y.values(), *p.values())}
    if len(lengths) != 1:
        raise ValueError("Prediction lengths differ")
    path = Path(output_dir) / f"{split}_predictions.jsonl"
    with path.open("w", encoding="utf-8") as stream:
        for i in range(len(y[aspects[0]])):
            row = {
                "sample_index": i,
                "truth": {a: y[a][i] for a in aspects},
                "predictions": {a: p[a][i] for a in aspects},
            }
            if gates is not None:
                row["gates"] = gates[i]
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")


def metric_record(truth, predictions):
    import numpy as np
    from sklearn.metrics import precision_recall_fscore_support
    from sklearn.metrics import confusion_matrix
    from research_protocol import VERSION, LABELS

    aspects = {}
    details = {}
    observed = []
    for a in truth:
        y, pred = np.concatenate(truth[a]), np.concatenate(predictions[a])
        p, r, f, _ = precision_recall_fscore_support(
            y, pred, labels=LABELS, average="macro", zero_division=0
        )
        aspects[a] = [float(p), float(r), float(f)]
        cp, cr, cf, support = precision_recall_fscore_support(
            y, pred, labels=LABELS, zero_division=0
        )
        details[a] = dict(
            labels=LABELS,
            precision=cp.tolist(),
            recall=cr.tolist(),
            f1=cf.tolist(),
            support=support.tolist(),
            confusion_matrix=confusion_matrix(y, pred, labels=LABELS).tolist(),
        )
        observed.append(
            float(precision_recall_fscore_support(y, pred, average="macro", zero_division=0)[2])
        )
    means = np.mean(list(aspects.values()), axis=0)
    return dict(
        aspects=aspects,
        precision_score=float(means[0]),
        recall_score=float(means[1]),
        f_score=float(means[2]),
        metric_protocol=VERSION,
        class_details=details,
        observed_macro_f1=float(np.mean(observed)),
    )
