# Person Tracking and Face Recognition

This project detects, tracks, and recognizes people in a video and logs their appearance times.

## Features
- Person detection and tracking using YOLO  
- Face recognition using InsightFace  
- Assigns unique IDs (person_X)  
- Saves face thumbnails  
- Logs time intervals in CSV format  

## Installation
```bash
pip install insightface onnxruntime-gpu ultralytics numpy opencv-python pandas
```

## Setup
Update the video path in the script:
```python
VIDEO_PATH = "your_video.mp4"
```

## Run
```bash
python improved_cctv.py
```

## Output
- final_activity_log.csv → appearance times  
- known_faces_db.json → face embeddings database  
- face_thumbnails/ → saved person images  

## How It Works
1. YOLO detects and tracks people  
2. InsightFace extracts face embeddings  
3. Faces are matched using cosine similarity  
4. Time intervals are logged per person  

## Notes
- Increase FACE_CHECK_INTERVAL to improve speed  
- Adjust SIMILARITY_THRESHOLD for stricter matching  
- Works best with clear faces and GPU acceleration  
