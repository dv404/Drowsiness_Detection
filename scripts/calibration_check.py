"""Check personal calibration on existing EAR/MAR windows from the repository root.
Usage: drowsy_env/bin/python -B /path/to/calibration_check.py
Reads only the local feature cache. Outputs JSON to stdout. No model is saved.
"""
import os
for key in ("OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[key] = "1"

import json
import hashlib
from pathlib import Path
import numpy as np
import sklearn
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.metrics import confusion_matrix, roc_auc_score

def featurize(X):
    a = X.astype('float64')
    vel = np.diff(a,axis=1)
    std=a.std(1)
    f=[a.mean(1),std, a.min(1),a.max(1),np.abs(vel).mean(1),
       np.abs(vel).max(1),vel.std(1),np.abs(np.diff(vel,axis=1)).mean(1)]
    for t in [1,2,4,8,12]:
        delta=a[:,t:]-a[:,:-t]
        f.append(np.abs(delta).mean(1)/(std+1e-4))
        f.append(np.abs(delta).mean(1))
    f.append(((a-a.mean(1,keepdims=True))**3).mean(1)/(std+1e-4)**3)
    f.append(((a-a.mean(1,keepdims=True))**4).mean(1)/(std+1e-4)**4)
    for b in (a,vel):
        c=b-b.mean(1,keepdims=True)
        f.append((c[:,:,0]*c[:,:,1]).mean(1,keepdims=True)/(c.std(1).prod(1,keepdims=True)+1e-6))
    return np.hstack(f)


def summarize(rows):
    return {key: float(np.mean([row[key] for row in rows]))
            for key in ("accuracy", "balanced_accuracy", "recall", "false_positive_rate", "auc")}


def compare(features, ids, labels, include):
    results = []
    for person in np.unique(ids):
        test = include & (ids == person)
        train = include & (ids != person)
        assert not set(ids[train]).intersection(ids[test])
        model = ExtraTreesClassifier(n_estimators=80, min_samples_leaf=5,
                                     class_weight="balanced", random_state=42, n_jobs=1)
        model.fit(features[train], labels[train])
        predictions = model.predict(features[test])
        scores = model.predict_proba(features[test])[:, 1]
        tn, fp, fn, tp = confusion_matrix(labels[test], predictions, labels=[0,1]).ravel().tolist()
        recall = tp / (tp + fn)
        fpr = fp / (tn + fp)
        results.append(dict(person=str(person), tn=tn, fp=fp, fn=fn, tp=tp,
                            accuracy=(tn+tp)/(tn+tp+fn+fp), balanced_accuracy=(recall+1-fpr)/2,
                            recall=recall, false_positive_rate=fpr,
                            auc=float(roc_auc_score(labels[test], scores))))
    return {"mean_over_people": summarize(results), "individual_results": results}


def main():
    path = Path("data/processed/nthuddd_features.npz")
    with np.load(path, allow_pickle=False) as data:
        x, labels, groups = data["X"], data["y"], data["groups"].astype(str)
    ids = np.array([group.split("_")[0] for group in groups])
    conditions = np.array([group.rsplit("_", 1)[0] for group in groups])
    reference_sessions = np.char.endswith(groups, "_nonsleepyCombination")
    features = featurize(x)
    baseline = np.zeros_like(features)
    calibration = np.zeros(len(labels), dtype=bool)
    for condition in np.unique(conditions):
        same_condition = conditions == condition
        # Simulates a known awake setup recording per person and eyewear condition.
        # Cache order is not verified chronological. Do not filter on individual labels.
        indices = np.flatnonzero(same_condition & reference_sessions)[:20]
        if len(indices) < 20:
            raise ValueError(f"Too few reference windows for {condition}")
        calibration[indices] = True
        baseline[same_condition] = np.median(features[indices], axis=0)
    augmented = np.column_stack((features, features - baseline))
    report = dict(numpy=np.__version__, sklearn=sklearn.__version__,
                  sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                  calibration_windows=int(calibration.sum()),
                  positive_reference_labels=int(labels[calibration].sum()),
                  assumptions="20 cached windows per person and eyewear condition from a named reference session. One seed. Exploratory only.")
    for mode, include in [("exclude_reference_windows", ~calibration),
                          ("exclude_whole_reference_sessions", ~reference_sessions)]:
        assert not (include & calibration).any()
        report[mode] = dict(class_counts=np.bincount(labels[include]).tolist(),
                            generic=compare(features, ids, labels, include),
                            personalized=compare(augmented, ids, labels, include))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
