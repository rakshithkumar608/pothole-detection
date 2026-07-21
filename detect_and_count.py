"""
Pothole Detection & Counting Script
Uses YOLO model to detect potholes, overlay bounding boxes, and display live pothole counts.
"""

import os
import argparse
from pathlib import Path
import cv2
import numpy as np
import yaml
from ultralytics import YOLO

def configure_dataset_paths(dataset_dir: Path):
    orig_yaml = dataset_dir / "data.yaml"
    config_yaml = dataset_dir / "data_configured.yaml"
    if not orig_yaml.exists():
        raise FileNotFoundError(f"data.yaml not found in {dataset_dir}")
    
    with open(orig_yaml, 'r') as f:
        data_cfg = yaml.safe_load(f)
        
    data_cfg['path'] = str(dataset_dir.resolve())
    data_cfg['train'] = "train/images"
    data_cfg['val'] = "valid/images"
    data_cfg['test'] = "test/images"
    
    with open(config_yaml, 'w') as f:
        yaml.dump(data_cfg, f, default_flow_style=False)
        
    return config_yaml

def detect_and_count(image_path: str, model, conf_thresh=0.25):
    img = cv2.imread(image_path)
    if img is None:
        print(f"Error loading image: {image_path}")
        return
        
    results = model.predict(source=image_path, conf=conf_thresh, verbose=False)[0]
    boxes = results.boxes.xyxy.cpu().numpy() if results.boxes is not None else []
    confidences = results.boxes.conf.cpu().numpy() if results.boxes is not None else []
    
    count = len(boxes)
    height, width, _ = img.shape
    
    # Draw boxes
    for i, box in enumerate(boxes):
        x1, y1, x2, y2 = map(int, box)
        cv2.rectangle(img, (x1, y1), (x2, y2), (52, 52, 235), 2)
        label = f"Pothole #{i+1} ({confidences[i]:.2f})"
        cv2.putText(img, label, (x1, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        
    # Draw Top HUD Banner
    cv2.rectangle(img, (0, 0), (width, 50), (20, 24, 30), -1)
    status_str = "HAZARD DETECTED" if count > 0 else "ROAD CLEAR"
    cv2.putText(img, f"Potholes Count: {count} | Status: {status_str}", (15, 32),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
                
    return img, count

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Pothole Detection and Counting")
    parser.add_argument("--image", type=str, help="Path to input image")
    parser.add_argument("--model", type=str, default="yolo11n.pt", help="YOLO model path or weight file")
    parser.add_argument("--conf", type=float, default=0.25, help="Confidence threshold")
    
    args = parser.parse_args()
    dataset_folder = Path("./Pothole detection YOLOv8.v1i.yolov11")
    
    if dataset_folder.exists():
        configure_dataset_paths(dataset_folder)
        
    model = YOLO(args.model)
    
    if args.image:
        annotated_img, cnt = detect_and_count(args.image, model, conf_thresh=args.conf)
        out_name = f"output_{Path(args.image).name}"
        cv2.imwrite(out_name, annotated_img)
        print(f"✅ Processed {args.image} -> Found {cnt} potholes. Saved to {out_name}")
    else:
        print("Please provide --image path or open the Jupyter Notebook: pothole_detection_and_counting.ipynb")
