import argparse
import hashlib
import json
import math
import pickle
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument('directory', type=Path)
parser.add_argument('--output', type=Path, required=True)
args = parser.parse_args()
metrics_path = args.directory / 'metrics_summary.json'
predictions_path = args.directory / 'results_nusc.json'
with metrics_path.open() as stream:
    metrics = json.load(stream)
with predictions_path.open() as stream:
    predictions = json.load(stream)
with Path('data/nuScenes/nuscenes_infos_val.pkl').open('rb') as stream:
    infos = pickle.load(stream)
expected = {info['sample_token'] for info in infos}
actual = set(predictions['results'])
missing, extra = expected - actual, actual - expected
if len(infos) != 6019 or len(expected) != 6019 or missing or extra:
    raise ValueError(f"Invalid val tokens: infos={len(infos)} expected={len(expected)} missing={len(missing)} extra={len(extra)}")
for score in ('mean_ap', 'nd_score'):
    if not 0 <= metrics[score] <= 1:
        raise ValueError(f"Invalid {score}")
for error in ('trans_err', 'scale_err', 'orient_err', 'vel_err', 'attr_err'):
    if not math.isfinite(metrics['tp_errors'][error]):
        raise ValueError(f"Invalid {error}")
summary = {
    'directory': str(args.directory.resolve()), 'prediction_samples': len(actual),
    'expected_samples': len(expected), 'missing_samples': len(missing), 'extra_samples': len(extra),
    'metrics': metrics, 'artifact_sha256': {},
}
for path in [metrics_path, predictions_path]:
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            digest.update(chunk)
    summary['artifact_sha256'][path.name] = digest.hexdigest()
with args.output.open('x') as stream:
    json.dump(summary, stream, indent=2)
print(json.dumps({'samples': len(actual), 'mAP': metrics['mean_ap'], 'NDS': metrics['nd_score']}))
