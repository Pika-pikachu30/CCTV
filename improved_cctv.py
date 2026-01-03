# ==========================================
# 1. INSTALL DEPENDENCIES
# ==========================================
!pip install insightface onnxruntime-gpu ultralytics numpy opencv-python pandas

import cv2
import numpy as np
import json
import os
import csv
from datetime import timedelta
from insightface.app import FaceAnalysis
from ultralytics import YOLO

# ==========================================
# 2. CONFIGURATION & CONSTANTS
# ==========================================
VIDEO_PATH = "/content/NTU_fight0196_run_1.mp4"  # Change this to your video
DB_FILE = "known_faces_db.json"
LOG_CSV = "final_activity_log.csv"
THUMBNAIL_FOLDER = "face_thumbnails"

# Tuning Parameters
SIMILARITY_THRESHOLD = 0.60  # Lowered slightly as we confirm matches with tracking
FACE_CHECK_INTERVAL = 30     # Run face rec only every 30 frames to save speed
MIN_TRACK_SECONDS = 1.0      # Ignore people who appear for less than 1 second
MAX_GAP_SECONDS = 2.0        # Merge segments if gap is less than 2 seconds

# ==========================================
# 3. HELPER FUNCTIONS
# ==========================================
def normalize_embedding(embedding):
    norm = np.linalg.norm(embedding)
    return embedding / norm if norm > 0 else embedding

def calculate_similarity(emb1, emb2):
    return np.dot(emb1, emb2)

def merge_time_intervals(intervals, fps, max_gap_seconds):
    """
    Merges fragmented timestamps (e.g., frame 10-50 and 55-100)
    into single continuous events if they are close enough.
    """
    if not intervals:
        return []
    
    # Sort by start time
    intervals.sort(key=lambda x: x[0])
    
    merged = [intervals[0]]
    max_gap_frames = int(max_gap_seconds * fps)

    for current_start, current_end in intervals[1:]:
        last_start, last_end = merged[-1]
        
        # If the gap between current start and last end is small, merge them
        if current_start - last_end <= max_gap_frames:
            merged[-1] = [last_start, max(last_end, current_end)]
        else:
            merged.append([current_start, current_end])
            
    return merged

# ==========================================
# 4. INITIALIZATION
# ==========================================
print("--> Initializing Models...")

# Initialize YOLO (Tracking)
# 'yolo11n.pt' is nano (fastest), use 'yolo11s.pt' for better accuracy
model_yolo = YOLO('yolo11n.pt') 

# Initialize InsightFace (Recognition)
face_app = FaceAnalysis(name='buffalo_l', providers=['CUDAExecutionProvider'])
face_app.prepare(ctx_id=0, det_size=(640, 640))

# Load Existing Database
known_faces = {}
next_pid = 0

if os.path.exists(DB_FILE):
    print("--> Loading existing face database...")
    with open(DB_FILE, "r") as f:
        data = json.load(f)
        for pid, info in data.items():
            # Convert list back to numpy array for fast calculation
            info['embedding'] = np.array(info['embedding'], dtype=np.float32)
            known_faces[pid] = info
        
        if known_faces:
            # Find the highest existing ID to continue numbering
            ids = [int(k.split('_')[-1]) for k in known_faces.keys() if '_' in k]
            next_pid = max(ids) + 1 if ids else 0

os.makedirs(THUMBNAIL_FOLDER, exist_ok=True)

# ==========================================
# 5. MAIN VIDEO PROCESSING LOOP
# ==========================================
print(f"--> Processing Video: {VIDEO_PATH}")
cap = cv2.VideoCapture(VIDEO_PATH)
fps = cap.get(cv2.CAP_PROP_FPS)
if fps == 0: fps = 30.0

# Mapping YOLO Track IDs -> Real Person IDs
# Structure: { track_id: "person_5" }
track_id_map = {} 

# Logging raw frame appearances
# Structure: { "person_5": [[start_frame, end_frame], ...] }
raw_appearances = {}

frame_count = 0

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    # 1. YOLO Tracking
    # persist=True maintains IDs (1, 2, 3...) across frames
    results = model_yolo.track(frame, persist=True, classes=[0], verbose=False) # class 0 = person

    if results[0].boxes.id is not None:
        boxes = results[0].boxes.xyxy.cpu().numpy().astype(int)
        track_ids = results[0].boxes.id.cpu().numpy().astype(int)

        for box, track_id in zip(boxes, track_ids):
            x1, y1, x2, y2 = box
            
            # Identify "Who is this?"
            # We only run expensive Face Rec if:
            # A) We haven't identified this Track ID yet
            # B) It's been a while (interval) just to double-check
            
            final_name = track_id_map.get(track_id)

            if final_name is None or frame_count % FACE_CHECK_INTERVAL == 0:
                
                # Crop the *Person* from the frame
                person_img = frame[y1:y2, x1:x2]
                
                if person_img.size > 0:
                    # Run InsightFace on the person crop
                    faces = face_app.get(person_img)
                    
                    # If a face is found inside the person box
                    if len(faces) > 0:
                        # Get the largest face in the crop (main person)
                        face = sorted(faces, key=lambda x: x.bbox[2] * x.bbox[3])[-1]
                        curr_emb = normalize_embedding(face.embedding)

                        # Search Database
                        best_score = -1
                        best_match = None

                        for pid, data in known_faces.items():
                            score = calculate_similarity(curr_emb, data['embedding'])
                            if score > best_score:
                                best_score = score
                                best_match = pid
                        
                        # Decide Match or New
                        if best_score > SIMILARITY_THRESHOLD:
                            final_name = best_match
                        else:
                            # Create New Person
                            final_name = f"person_{next_pid}"
                            known_faces[final_name] = {
                                'embedding': curr_emb,
                                'created_at_frame': frame_count
                            }
                            # Save Thumbnail
                            thumb_path = os.path.join(THUMBNAIL_FOLDER, f"{final_name}.jpg")
                            cv2.imwrite(thumb_path, person_img)
                            next_pid += 1
                        
                        # Cache the result for this YOLO track_id
                        track_id_map[track_id] = final_name

            # Log the appearance
            if final_name:
                if final_name not in raw_appearances:
                    raw_appearances[final_name] = []
                
                # Simple logic: Extend last segment if close, else new segment
                # We store just [frame, frame] temporarily, we merge later
                raw_appearances[final_name].append([frame_count, frame_count])
                
                # Optional: Draw on frame (for debugging, commented out for speed)
                # cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                # cv2.putText(frame, final_name, (x1, y1-10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0,255,0), 2)

    frame_count += 1
    if frame_count % 100 == 0:
        print(f"Processed {frame_count} frames...")

cap.release()
print("--> Video Processing Complete.")

# ==========================================
# 6. POST-PROCESSING & SAVING
# ==========================================
print("--> Generating Logs...")

final_logs = []

for pid, frames in raw_appearances.items():
    # Merge frame lists into time intervals
    merged = merge_time_intervals(frames, fps, MAX_GAP_SECONDS)
    
    for start_f, end_f in merged:
        duration = (end_f - start_f) / fps
        
        if duration >= MIN_TRACK_SECONDS:
            start_time = str(timedelta(seconds=int(start_f / fps)))
            end_time = str(timedelta(seconds=int(end_f / fps)))
            
            final_logs.append({
                "Person_ID": pid,
                "Start_Time": start_time,
                "End_Time": end_time,
                "Duration_Sec": round(duration, 2)
            })

# Save CSV
keys = ["Person_ID", "Start_Time", "End_Time", "Duration_Sec"]
with open(LOG_CSV, "w", newline='') as f:
    writer = csv.DictWriter(f, fieldnames=keys)
    writer.writeheader()
    writer.writerows(final_logs)

# Save JSON Database (Embeddings)
serializable_db = {}
for k, v in known_faces.items():
    serializable_db[k] = {
        'embedding': v['embedding'].tolist(), # Numpy to list
        'created_at_frame': v.get('created_at_frame', 0)
    }

with open(DB_FILE, "w") as f:
    json.dump(serializable_db, f, indent=4)

print(f"--> Done! Saved logs to {LOG_CSV} and database to {DB_FILE}")
print(f"--> Found {len(known_faces)} unique faces.")
