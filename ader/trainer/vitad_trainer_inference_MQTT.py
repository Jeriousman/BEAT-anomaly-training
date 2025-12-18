import time
import torch
import numpy as np
import os
import json
import logging
import datetime
import xml.etree.ElementTree as ET
import paho.mqtt.client as mqtt
from datetime import datetime
from PIL import Image
from torchvision import transforms
from scipy.ndimage import label, find_objects

from ._base_trainer import BaseTrainer
from . import TRAINER
from util.metric import get_evaluator

# 로깅 설정
log_file = "inference.log"
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(message)s', filename=log_file, filemode='a')
logger = logging.getLogger(__name__)

# XML 설정 로드
tree = ET.parse('./conf.xml')
root = tree.getroot()
booth_id = root.find('booth_id').text
mqtt_host = root.find('mqtt_url').text
port = int(root.find('port').text)
topic = root.find('topic').text
threshold = float(root.find('threshold').text)

# MQTT 전송 함수 추가
def mqtt_publish(booth_id, topic, host, port, anomaly_flag):
    client = mqtt.Client()
    client.connect(host, port)
    client.loop_start()
    
    message = {
        'anomaly': anomaly_flag,  # 1: 이상 감지, 0: 정상
    }
    
    messageJson = json.dumps(message)
    result = client.publish(topic, messageJson, 1)
    success = result.rc == mqtt.MQTT_ERR_SUCCESS
    
    # 로그 기록
    logger.info(f"[MQTT Publish] Booth: {booth_id} | Topic: {topic} | Message: {messageJson} | Success: {success}")
    
    client.loop_stop()
    client.disconnect()

@TRAINER.register_module
class ViTADTrainer(BaseTrainer):
    def __init__(self, cfg):
        super(ViTADTrainer, self).__init__(cfg)
        self.amp_autocast = lambda: (yield)  # 빈 컨텍스트 매니저 (CPU 전용)
        self.cfg.dist = False
        self.model_name = cfg.model.name if hasattr(cfg, 'model') else "UnknownModel"
        self.checkpoint_path = cfg.logdir if hasattr(cfg, 'logdir') else "UnknownCheckpoint"
        
        # 모델 로드 시 로그 기록
        logger.info(f"[Model Load] Model: {self.model_name} | Checkpoint: {self.checkpoint_path}")
    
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

        def process_anomaly(self, anomaly_map):
            binary_mask = (np.mean(anomaly_map, axis=0) > threshold).astype(np.float32)
            indices = np.argwhere(binary_mask > 0)
            return 1 if len(indices) > 0 else 0

        def run_inference(self, preprocessed_image, latest_images):
            inference_time = datetime.now()
            feats_t, feats_s = self.forward(preprocessed_image.unsqueeze(0).cpu())
            anomaly_map, _ = self.evaluator.cal_anomaly_map(feats_t, feats_s, [256, 256])
            anomaly_flag = process_anomaly(self, anomaly_map)
            
            # 로그 기록 (모델 이름과 체크포인트 포함, 인퍼런스 결과 기록)
            logger.info(f"[Inference] Booth: {booth_id} | Time: {inference_time} | Model: {self.model_name} | Checkpoint: {self.checkpoint_path} | Inference result: {anomaly_flag}")
            
            # MQTT 메시지 발행 (결과 기록 포함)
            mqtt_publish(booth_id, topic, mqtt_host, port, anomaly_flag)

        folder_path = 'data/beat'
        latest_images = get_latest_images(folder_path)
        if not latest_images:
            return None
        preprocessed_image = preprocess_image(latest_images[0])
        run_inference(self, preprocessed_image, latest_images)
