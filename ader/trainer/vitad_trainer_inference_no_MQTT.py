import time
import torch
import numpy as np
import os
from datetime import datetime
from PIL import Image, ImageDraw
from torchvision import transforms
from scipy.ndimage import label, find_objects

from ._base_trainer import BaseTrainer
from . import TRAINER
from util.metric import get_evaluator
from util.vis import vis_rgb_gt_amp
from util.util import update_log_term

@TRAINER.register_module
class ViTADTrainer(BaseTrainer):
    def __init__(self, cfg):
        super(ViTADTrainer, self).__init__(cfg)
        self.amp_autocast = lambda: (yield)  # 빈 컨텍스트 매니저 (CPU 전용)
        self.cfg.dist = False
        print("Model is loaded on: CPU")
    
    def forward(self, image):
        return self.net(image)

    @torch.no_grad()
    def test(self):
        def get_latest_images(folder_path, extensions=('png', 'jpg', 'jpeg')):
            from os import listdir, path
            files = [path.join(folder_path, f) for f in listdir(folder_path) if f.lower().endswith(extensions)]
            return sorted(files, key=path.getmtime, reverse=True)[:1]

        def preprocess_image(image_path):
            transform = transforms.Compose([
                transforms.Resize((256, 256)),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
            ])
            image = Image.open(image_path).convert("RGB")
            return transform(image)

        def process_anomaly(self, anomaly_map, latest_images):
            threshold = 0.029
            binary_mask = (np.mean(anomaly_map, axis=0) > threshold).astype(np.float32)
            indices = np.argwhere(binary_mask > 0)
            if len(indices) == 0:
                print("이상 탐지 결과: 0")
                return 0, None
            
            labeled_array, num_features = label(binary_mask)
            objects = find_objects(labeled_array)
            print("이상 탐지 결과: 1")
            
            original_image = Image.open(latest_images[0])
            draw = ImageDraw.Draw(original_image)
            scale_x, scale_y = original_image.size[0] / 256, original_image.size[1] / 256
            box_centers = []
            
            for obj_slice in objects:
                y_min, y_max = obj_slice[0].start, obj_slice[0].stop
                x_min, x_max = obj_slice[1].start, obj_slice[1].stop
                x_center, y_center = (x_min + x_max) / 2 * scale_x, (y_min + y_max) / 2 * scale_y
                box_centers.append((x_center, y_center))
                draw.rectangle((x_min * scale_x, y_min * scale_y, x_max * scale_x, y_max * scale_y), outline="red", width=3)
            
            output_dir = "output"
            os.makedirs(output_dir, exist_ok=True)
            output_filename = os.path.join(output_dir, f"{datetime.now().strftime('%Y-%m-%d_%H-%M-%S')}_boxed.png")
            original_image.save(output_filename)
            print(f"이상 탐지 결과 저장: {output_filename}")
            return 1, output_filename

        def run_inference(self, preprocessed_image, latest_images):
            feats_t, feats_s = self.forward(preprocessed_image.unsqueeze(0).cpu())
            anomaly_map, _ = self.evaluator.cal_anomaly_map(feats_t, feats_s, [256, 256])
            process_anomaly(self, anomaly_map, latest_images)

        folder_path = 'data/beat'
        latest_images = get_latest_images(folder_path)
        if not latest_images:
            return None
        print(f'추론 대상: {latest_images[0]}')
        preprocessed_image = preprocess_image(latest_images[0])
        result, output_filename = run_inference(self, preprocessed_image, latest_images)