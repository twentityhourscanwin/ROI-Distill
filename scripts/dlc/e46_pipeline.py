"""在冻结教师采样计划就绪后，执行一次 E46 训练及其完整验证。"""

from pathlib import Path

from distill_pipeline import DistillPipeline, base


class E46Pipeline(DistillPipeline):
    def run(self, *, config, config_path, eval_only=False):
        inputs = {
            'configs/experiments/e46_matched_object_sampling.yaml',
            'labeldistill/datasets/e46_sampling.py', 'scripts/dlc/e46_pipeline.py',
            'scripts/dlc/e46_prepare.py', 'scripts/dlc/e46_capture.py',
            'scripts/dlc/e46_train.py', 'scripts/dlc/train_e46.sh',
        }
        tracked = set(self._git('ls-tree', '-r', '--name-only', 'HEAD', '--', *sorted(inputs)).splitlines())
        if missing := inputs - tracked:
            raise ValueError(f'E46 source files missing from HEAD: {sorted(missing)}')
        official = self.root / 'configs/experiments/e46_matched_object_sampling.yaml'
        if not eval_only and (self.root / config_path).resolve() != official.resolve():
            raise ValueError('E46 formal train requires the released E46 config')
        nas = Path('/mnt/nas_data').resolve()
        for name in (config['runtime']['output_dir'], config['checkpoint']['root_dir']):
            if nas not in Path(name).resolve().parents:
                raise ValueError(f'E46 artifacts must be under NAS: {name}')
        return super().run(config=config, config_path=config_path, eval_only=eval_only)

    def _validate_config(self, config):
        super()._validate_config(config)
        if (config['experiment']['name'] != 'e46_matched_object_sampling'
                or config['experiment']['seed'] != 0
                or config['runtime']['max_epochs'] != 36
                or config['data']['use_cbgs']
                or config['data']['train_info'] != 'nuscenes_infos_train.pkl'
                or config['data']['val_info'] != 'nuscenes_infos_val.pkl'):
            raise ValueError('E46 requires the seed-0 train-only E37 recipe and its original splits')

    def _stage(self, name, argv):
        if name == 'train':
            if argv[2:4] != ['tools/train.py', '--config']:
                raise RuntimeError('Unexpected base training command')
            destination = self.output / 'sampling'
            super()._stage('prepare_sampling', [
                self.python, '-u', 'scripts/dlc/e46_prepare.py',
                '--config', argv[4], '--output', str(destination),
            ])
            digest = base.file_sha(destination / 'manifest.json')
            self.state['sampling_manifest_sha256'] = digest
            argv = [*argv[:2], 'scripts/dlc/e46_train.py',
                    '--sampling-manifest-sha', digest, *argv[3:]]
        return super()._stage(name, argv)


if __name__ == '__main__':
    raise SystemExit(base.main(pipeline_class=E46Pipeline,
                               config_name='e46_matched_object_sampling.yaml',
                               description=__doc__))
