"""The executed RGB300 nnU-Net trainer, with a separate bounded technical mode."""
from __future__ import annotations

import os
import random
from pathlib import Path

from livervision.config import preset
from livervision.data.prepare_data import load_manifest,segmentation_records
from livervision.io import ExperimentPaths,read_json,require,write_json,file_sha256
from livervision.segmentation.prepare_nnunet import environment,identity


def train(manifest,work,condition,fold,*,config=None,technical_updates=None):
    value = load_manifest(manifest)
    require(not value.get('technical_only') or technical_updates, 'Technical fixtures need a bounded technical run')
    layout = ExperimentPaths(Path(work),value['dataset'])
    env = environment(layout)
    os.environ.update(env)
    import numpy as np
    import torch
    from nnunetv2.training.nnUNetTrainer.nnUNetTrainer import nnUNetTrainer

    settings = preset(value['dataset'],config)['segmentation']
    number,name = identity(value['dataset'],condition,fold)
    pre = layout.nnunet()/'preprocessed'/name
    proof = read_json(pre/'verified.json')
    require(proof['dataset_manifest_sha256'] == file_sha256(manifest),'Source manifest changed')
    require(proof['plan_sha256'] == file_sha256(pre/'nnUNetPlans.json'),'Plan changed')
    require(technical_updates or not proof['technical_only'],'Technical plan cannot be a paper result')
    require(torch.cuda.is_available(),'nnU-Net training requires a CUDA GPU')

    class PaperTrainer(nnUNetTrainer):
        def __init__(self,plans,configuration,fold,dataset_json,device=torch.device('cuda')):
            super().__init__(plans,configuration,fold,dataset_json,device)
            self.num_epochs = 1 if technical_updates else settings['epochs']
            self.num_iterations_per_epoch = technical_updates or settings['batches_per_epoch']
            self.num_val_iterations_per_epoch = 1 if technical_updates else settings['monitor_batches_per_epoch']

        def configure_optimizers(self):
            cap = self.num_epochs
            self.num_epochs = settings['epochs']
            try:
                return super().configure_optimizers()
            finally:
                self.num_epochs = cap

    plans = read_json(pre/'nnUNetPlans.json')
    plans['continue_training'] = False
    expected = layout.nnunet()/'models'/name/'PaperTrainer__nnUNetPlans__2d/fold_all'
    require(not expected.exists(),'Partial/existing training: do not restart blindly')
    random.seed(settings['seed']);np.random.seed(settings['seed'])
    torch.manual_seed(settings['seed']);torch.cuda.manual_seed_all(settings['seed'])
    torch.set_num_threads(8)
    trainer = PaperTrainer(plans,'2d','all',read_json(pre/'dataset.json'),torch.device('cuda',0))
    require(Path(trainer.output_folder) == expected,'Unexpected output location')
    trainer.initialize()
    first = next(m for m in trainer.network.modules() if isinstance(m,torch.nn.Conv2d))
    require(first.in_channels == 3,'The network does not receive RGB')
    write_json(expected/'run.json',dict(dataset=value['dataset'],condition=condition,fold=fold,channels=3,
        epochs=trainer.num_epochs,schedule_epochs=settings['epochs'],initial_lr=trainer.initial_lr,
        batch_size=trainer.configuration_manager.batch_size,seed=settings['seed'],
        batches_per_epoch=trainer.num_iterations_per_epoch,technical_only=bool(technical_updates),
        training_monitor='fold=all uses training cases, not an independent validation set',
        manifest_sha256=file_sha256(manifest),plan_sha256=file_sha256(pre/'nnUNetPlans.json')))
    trainer.run_training()
    final = expected/'checkpoint_final.pth'
    require(final.is_file(),'Missing final checkpoint')
    history = trainer.logger.get_checkpoint()
    require(len(history['epoch_start_timestamps']) == trainer.num_epochs,'Training epoch coverage differs')
    write_json(expected/'training_complete.json',dict(checkpoint=str(final),checkpoint_sha256=file_sha256(final),
         epochs=trainer.num_epochs,technical_only=bool(technical_updates),final_test_used=False))
    trainer.load_checkpoint(str(final))
    records = segmentation_records(manifest,fold,training=bool(technical_updates))
    if technical_updates:
        allowed = set(read_json(layout.nnunet()/'raw'/name/'inputs.json')['roles']['A'])
        records = [r for r in records if r['patient_id'] in allowed][:2]
    from livervision.segmentation.evaluate_nnunet import predict,evaluate_predictions
    output_dir = layout.segmenter(condition,fold)
    prediction = predict(trainer,records,output_dir/'predictions')
    evaluate_predictions(records,prediction,output_dir,dataset=value['dataset'],condition=condition,
                         fold=fold,checkpoint=final,technical=bool(technical_updates))
    return final
