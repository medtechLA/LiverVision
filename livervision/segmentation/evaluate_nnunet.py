"""Final-checkpoint RGB prediction and independent Dice cross-checks."""
from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image

from livervision.io import create_new_directory, read_json, require, write_json, file_sha256, write_csv
from livervision.metrics.segmentation import dice, nsd


def predict(trainer,records,destination):
    from nnunetv2.inference.predict_from_raw_data import nnUNetPredictor
    trainer.set_deep_supervision_enabled(False)
    trainer.network.eval()
    predictor = nnUNetPredictor(tile_step_size=0.5,use_gaussian=True,use_mirroring=True,
        perform_everything_on_device=True,device=trainer.device,verbose=False,
        verbose_preprocessing=False,allow_tqdm=False)
    predictor.manual_initialization(trainer.network,trainer.plans_manager,trainer.configuration_manager,
        [trainer.network.state_dict()],trainer.dataset_json,trainer.__class__.__name__,trainer.inference_allowed_mirroring_axes)
    destination = create_new_directory(destination)
    predictor.predict_from_files([[r['rgb_image']] for r in records],
        [str(destination/r['case_id']) for r in records],save_probabilities=False,overwrite=False,
        num_processes_preprocessing=4,num_processes_segmentation_export=4)
    return destination


def evaluate_predictions(records,predictions,output,*,dataset,condition,fold,checkpoint,technical=False):
    from nnunetv2.imageio.natural_image_reader_writer import NaturalImage2DIO
    from nnunetv2.evaluation.evaluate_predictions import compute_metrics_on_folder
    predictions,output = Path(predictions),Path(output)
    require({p.stem for p in predictions.glob('*.png')} == {x['case_id'] for x in records},'Prediction coverage differs')
    reference_dir = create_new_directory(output/'references')
    for row in records:
        (reference_dir/f"{row['case_id']}.png").symlink_to(Path(row['rgb_label']).resolve())
    compute_metrics_on_folder(str(reference_dir),str(predictions),str(output/'nnunet_summary.json'),
        NaturalImage2DIO(),'.png',[1],num_processes=4,chill=False)
    nnunet_dice_scores = {Path(x['prediction_file']).stem:x['metrics']['1']['Dice']
                   for x in read_json(output/'nnunet_summary.json')['metric_per_case']}
    require(set(nnunet_dice_scores) == {x['case_id'] for x in records},'nnU-Net summary coverage differs')
    rows=[]
    for row in records:
        case = row['case_id']
        with Image.open(reference_dir/f'{case}.png') as im:ground_truth_mask=np.asarray(im)
        with Image.open(predictions/f'{case}.png') as im:prediction_mask=np.asarray(im)
        require(ground_truth_mask.ndim == prediction_mask.ndim == 2 and ground_truth_mask.shape == prediction_mask.shape,'Prediction/reference grid mismatch')
        require(set(np.unique(ground_truth_mask)) <= {0,1} and set(np.unique(prediction_mask)) <= {0,1},'Nonbinary label')
        ground_truth_mask,prediction_mask = ground_truth_mask.astype(bool),prediction_mask.astype(bool)
        dice_score = dice(prediction_mask,ground_truth_mask)
        union = int((prediction_mask|ground_truth_mask).sum())
        iou = int((prediction_mask & ground_truth_mask).sum())/union if union else 1.
        boundary = nsd(prediction_mask,ground_truth_mask,2.)
        require(np.isfinite([dice_score,iou,boundary]).all(),'Nonfinite segmentation metric')
        require(abs(dice_score-nnunet_dice_scores[case]) < 1e-6,'Dice disagrees with nnU-Net')
        rows.append(dict(dataset=dataset,condition=condition,fold=fold,case_id=case,patient_id=row['patient_id'],
            dice=dice_score,iou=iou,nsd_2px=boundary,nnunet_dice=nnunet_dice_scores[case],
            prediction=str(predictions/f'{case}.png'),prediction_sha256=file_sha256(predictions/f'{case}.png')))
    write_csv(output/'per_image.csv',rows)
    write_json(output/'complete.json',dict(dataset=dataset,condition=condition,fold=fold,n_images=len(rows),
        checkpoint_sha256=file_sha256(checkpoint),nnunet_dice_crosscheck=True,technical_only=technical,
        final_test_used=not technical,nsd_tolerance_pixels=2))
    return rows
