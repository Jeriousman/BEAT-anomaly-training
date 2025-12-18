import os
import copy
import glob
import shutil
import datetime
import time

import tabulate
import torch
from util.util import makedirs, log_cfg, able, log_msg, get_log_terms, update_log_term
from util.net import trans_state_dict, print_networks, get_timepc, reduce_tensor
from util.net import get_loss_scaler, get_autocast, distribute_bn
from optim.scheduler import get_scheduler
from data import get_loader
from model import get_model
from optim import get_optim
from loss import get_loss_terms
from util.metric import get_evaluator
from timm.data import Mixup

import os
import time
from datetime import datetime
from data.utils import get_transforms
from data.ad_dataset import DefaultAD, get_data_transforms
from scipy.ndimage import label, find_objects
from PIL import Image, ImageDraw
from torchvision import datasets, transforms

import numpy as np
from torch.nn.parallel import DistributedDataParallel as NativeDDP

try:
    from apex import amp
    from apex.parallel import DistributedDataParallel as ApexDDP
    from apex.parallel import convert_syncbn_model as ApexSyncBN
except:
    from timm.layers.norm_act import convert_sync_batchnorm as ApexSyncBN
from timm.layers.norm_act import convert_sync_batchnorm as TIMMSyncBN
from timm.utils import dispatch_clip_grad

from ._base_trainer import BaseTrainer
from . import TRAINER
from util.vis import vis_rgb_gt_amp

import cv2
import numpy as np

#(수정)
from contextlib import contextmanager
@contextmanager
def amp_autocast():
    yield

@TRAINER.register_module
class ViTADTrainer(BaseTrainer):
    def __init__(self, cfg):
        super(ViTADTrainer, self).__init__(cfg)

        #(수정)
        # device = next(self.net.parameters()).device
        self.amp_autocast = amp_autocast  # GPU 의존성 제거
        device = torch.device('cpu')  # 강제로 CPU 사용
        self.cfg.dist = False  # 분산 학습 비활성화
        print(f"Model is loaded on: {device}")
        print("#############################################################")
    

    def set_input(self, inputs):
        self.imgs = inputs['img']
        self.imgs_mask = inputs['img_mask']
        self.cls_name = inputs['cls_name']
        self.anomaly = inputs['anomaly']
        self.img_path = inputs['img_path']
        self.bs = self.imgs.shape[0]

    def forward(self):
        self.feats_t, self.feats_s = self.net(self.imgs)

        #(수정)
        # device = next(self.net.parameters()).device
        device = torch.device('cpu')
        # print(f"Forward pass on device: {device}")
        # print("#############################################################")


    def optimize_parameters(self):
        if self.mixup_fn is not None:
            
            #(수정)
            # self.imgs, _ = self.mixup_fn(self.imgs, torch.ones(self.imgs.shape[0], device=self.imgs.device))
            self.imgs, _ = self.mixup_fn(self.imgs, torch.ones(self.imgs.shape[0], device='cpu'))  # 강제 CPU

        #(수정)
        # with self.amp_autocast():
        #     self.forward()
        #     loss_cos = self.loss_terms['cos'](self.feats_t, self.feats_s)
        # 빈 컨텍스트 매니저로 amp_autocast 대체 (CPU 전용)
        with self.amp_autocast():
            self.forward()
            # 손실 계산
            loss_cos = self.loss_terms['cos'](self.feats_t, self.feats_s)

        self.backward_term(loss_cos, self.optim)

        #(수정)
        # update_log_term(self.log_terms.get('cos'), reduce_tensor(loss_cos, self.world_size).clone().detach().item(), 1, self.master)
        update_log_term(self.log_terms.get('cos'), loss_cos.clone().detach().item(), 1, self.master)

    @torch.no_grad()
    def test(self):

        def setup_temp_dir(self):
            """임시 디렉토리 초기화 및 리셋"""
            if self.master:
                if os.path.exists(self.tmp_dir):
                    shutil.rmtree(self.tmp_dir)
                os.makedirs(self.tmp_dir, exist_ok=True)
            self.reset(isTrain=False)

        def get_latest_images(folder_path, extensions=('png', 'jpg', 'jpeg'), num_files=1):
            """지정된 폴더에서 최신 이미지 파일 경로를 num_files 개 반환"""
            files = [
                os.path.join(folder_path, f)
                for f in os.listdir(folder_path)
                if os.path.isfile(os.path.join(folder_path, f)) and f.lower().endswith(extensions)
            ]
            if not files:
                print("폴더에 이미지 파일이 없습니다.")
                return []
            sorted_files = sorted(files, key=os.path.getmtime, reverse=True)
            return sorted_files[:num_files]

        def get_transform_pipeline():
            """전처리 파이프라인 정의: 리사이즈, 텐서 변환, 정규화"""
            transform = transforms.Compose([
                transforms.Resize((256, 256)),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
            ])
            return transform

        def preprocess_image(image_path, transform):
            """이미지 파일을 불러와 전처리 파이프라인 적용"""
            image = Image.open(image_path).convert("RGB")
            return transform(image)

        def visualize_and_save(reference_image, corner_points, test_points, is_any_point_inside, output_dir, output_filename):
            """
            참조 이미지 위에 다각형과 테스트 포인트를 시각화하고 저장합니다.
            내부 포인트가 있다면 붉은색, 아니면 초록색으로 표시합니다.
            """
            cv2.polylines(reference_image, [np.array(corner_points, np.int32)], isClosed=True, color=(255, 0, 0), thickness=5)
            for point in test_points:
                point_int = (int(point[0]), int(point[1]))
                color = (0, 0, 255) if is_any_point_inside else (0, 255, 0)
                cv2.circle(reference_image, point_int, 10, color, -1)
            if not os.path.exists(output_dir):
                os.makedirs(output_dir)
            output_path = os.path.join(output_dir, output_filename)
            cv2.imwrite(output_path, reference_image)
            print(f"이상 영역 시각화: {output_path}")

        def check_points_in_polygon(test_points, reference_image_path, output_dir="output", output_filename="annotated_image.png"):
            """
            참조 이미지의 네 모서리를 기준으로 다각형을 구성하고,
            테스트 포인트 중 하나라도 내부에 있는지 확인 후 결과를 시각화합니다.
            """
            reference_image = cv2.imread(reference_image_path, cv2.IMREAD_COLOR)
            if reference_image is None:
                raise ValueError("참조 이미지를 로드할 수 없습니다. 경로를 확인하세요.")
            reference_height, reference_width = reference_image.shape[:2]
            corner_points = [
                (0, 0), 
                (reference_width, 0), 
                (reference_width, reference_height), 
                (0, reference_height)
            ]
            contour_array = np.array(corner_points, dtype=np.int32)
            is_any_point_inside = False
            for point in test_points:
                point_int = (int(point[0]), int(point[1]))
                result = cv2.pointPolygonTest(contour_array, point_int, False)
                if result >= 0:
                    print(f'이상 영역 중심 좌표: {point_int}')
                    is_any_point_inside = True
            visualize_and_save(reference_image, corner_points, test_points, is_any_point_inside, output_dir, output_filename)
            return corner_points, is_any_point_inside

        def process_anomaly(self, anomaly_map, latest_images):
            """
            anomaly_map을 기반으로 이상 영역 탐지 및 연결 영역(Connected Components) 분석 후
            원본 이미지에 박스와 중심점을 표시하고 부스 내부에 이상이 있는지 판단합니다.
            """
            threshold = 0.029
            binary_mask = (np.mean(anomaly_map, axis=0) > threshold).astype(np.float32)
            indices = np.argwhere(binary_mask > 0)
            
            if len(indices) == 0:
                print("이상 탐지 결과: 0")
                return
            else:
                labeled_array, num_features = label(binary_mask)
                objects = find_objects(labeled_array)
                print("이상 탐지 결과: 1")
                
                # 원본 이미지와 이미지 크기 관련 정보
                original_image = Image.open(self.img_path[0])
                original_width, original_height = original_image.size
                resized_width, resized_height = self.imgs.shape[2], self.imgs.shape[3]
                draw = ImageDraw.Draw(original_image)
                scale_x = original_width / resized_width
                scale_y = original_height / resized_height

                box_centers = []
                for obj_slice in objects:
                    y_min, y_max = obj_slice[0].start, obj_slice[0].stop
                    x_min, x_max = obj_slice[1].start, obj_slice[1].stop
                    x_center = (x_min + x_max) / 2 * scale_x
                    y_center = (y_min + y_max) / 2 * scale_y
                    box_centers.append((x_center, y_center))
                    box_coords = (x_min * scale_x, y_min * scale_y, x_max * scale_x, y_max * scale_y)
                    draw.rectangle(box_coords, outline="red", width=3)
                    draw.ellipse(
                        (x_center - 5, y_center - 5, x_center + 5, y_center + 5),
                        fill="blue",
                        outline="blue"
                    )
                
                # 박스가 그려진 결과 이미지를 저장
                output_dir = "testdataset_boxes"
                os.makedirs(output_dir, exist_ok=True)
                output_filename = f"{datetime.now().strftime('%Y-%m-%d_%H-%M-%S')}_{os.path.splitext(os.path.basename(latest_images[0]))[0]}_boxed_points.png"
                _, is_any_point_inside = check_points_in_polygon(box_centers, latest_images[0], output_dir, output_filename)
                
                if is_any_point_inside:
                    print(">> 부스 안을 청소하세요! <<")
                else:
                    print(">> 부스 안이 깨끗합니다! <<")

        def run_inference(self, preprocessed_image, latest_images):
            """
            전처리된 이미지와 기타 데이터를 이용하여 추론을 수행하고,
            추론 시간 기록, 결과 시각화 및 이상 영역 처리를 진행합니다.
            """
            batch_idx = 0
            test_length = 1  # 혹은 self.cfg.data.test_size
            inference_times = []

            while batch_idx < test_length:
                t1 = time.perf_counter()
                batch_idx += 1

                test_data = {
                    "img": preprocessed_image.unsqueeze(0).cpu(),
                    "img_mask": torch.zeros((1, 256, 256), dtype=torch.float32).unsqueeze(0).cpu(),
                    "cls_name": ['candle'],
                    "anomaly": torch.tensor([0], dtype=torch.float32).cpu(),
                    "img_path": latest_images,
                }
                
                start_time = time.time()
                self.set_input(test_data)
                self.forward()
                loss_cos = self.loss_terms['cos'](self.feats_t, self.feats_s)
                update_log_term(self.log_terms.get('cos'), loss_cos.clone().detach().item(), 1, self.master)
                
                # anomaly map 계산
                anomaly_map, _ = self.evaluator.cal_anomaly_map(
                    self.feats_t, self.feats_s,
                    [self.imgs.shape[2], self.imgs.shape[3]],
                    uni_am=False, amap_mode='add', gaussian_sigma=4
                )
                
                # 시각화 옵션이 켜져 있을 경우 처리
                if self.cfg.vis:
                    root_out = self.cfg.vis_dir if self.cfg.vis_dir is not None else self.writer.logdir
                    vis_rgb_gt_amp(
                        self.img_path, self.imgs,
                        self.imgs_mask.cpu().numpy().astype(int),
                        anomaly_map, self.cfg.model.name,
                        root_out, self.cfg.data.root.split('/')[1]
                    )
                
                end_time = time.time()
                elapsed_time = end_time - start_time
                inference_times.append(elapsed_time)
                print(f'추론 시간: {elapsed_time:.4f}초')
                
                # 이상 영역 처리 및 부스 내부 판단
                process_anomaly(self, anomaly_map, latest_images)
                
                t2 = time.perf_counter()
                update_log_term(self.log_terms.get('batch_t'), t2 - t1, 1, self.master)
                if self.master:
                    if batch_idx % self.cfg.logging.test_log_per == 0 or batch_idx == test_length:
                        msg = able(self.progress.get_msg(batch_idx, test_length, 0, 0, prefix='Test'), self.master, None)
                        log_msg(self.logger, msg)
            
            self.cfg.dist = False
            # 추후 필요에 따라 imgs_masks, anomaly_maps, cls_names, anomalys 리스트에 데이터를 추가하여 반환할 수 있음.
            return dict(imgs_masks=[], anomaly_maps=[], cls_names=[], anomalys=[])


        """
        전체 테스트 프로세스를 실행합니다.
        1. 임시 디렉토리 설정 및 리셋
        2. 최신 이미지 불러오기 및 전처리
        3. 추론 실행 및 결과 처리
        """
        setup_temp_dir(self)
        
        folder_path = 'data/beat'
        latest_images = get_latest_images(folder_path, num_files=1)
        if not latest_images:
            return None
        print(f'추론 대상: {latest_images[0]}')
        
        transform = get_transform_pipeline()
        preprocessed_image = preprocess_image(latest_images[0], transform)
        
        results = run_inference(self, preprocessed_image, latest_images)
        return results