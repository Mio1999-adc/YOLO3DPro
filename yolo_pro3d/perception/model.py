"""Inference-only inputs to the shared backbone and perception branches."""
from torch import nn

from yolo_pro3d.models.sparse_backbone import YOLOPro3DFeatureExtractor
from .heads import DetectionHead, PerceptionPredictions, PointHead


class YOLOPro3DPerception(nn.Module):
    def __init__(self, feature_names, num_classes, semantic_classes, *, channels=(32, 64, 128, 256),
                 depths=(2, 2, 2), block_type="residual", neck_mode="fpn_pan", neck_channels=128,
                 head_width=64, embedding_dim=16):
        super().__init__()
        self.extractor = YOLOPro3DFeatureExtractor(feature_names, channels=channels, depths=depths,
                                                   block_type=block_type, neck_mode=neck_mode,
                                                   neck_channels=neck_channels)
        detection_channels = channels[1:] if neck_mode == "none" else (neck_channels,) * 3
        self.detection = DetectionHead(detection_channels, num_classes, head_width)
        self.segmentation = PointHead(channels[0], semantic_classes, head_width, embedding_dim)

    def forward(self, inference_batch):
        features = self.extractor(inference_batch)
        levels = features.neck_features if features.neck_features else features.backbone_features
        names = ("P1", "P2", "P3") if features.neck_features else ("F1", "F2", "F3")
        detection = self.detection([levels[name] for name in names])
        return PerceptionPredictions(detection, self.segmentation(features), features)
