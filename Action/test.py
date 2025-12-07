import cv2
import mediapipe as mp
from multiprocessing import Process, Queue
import time
import os
import csv

QUEUE_MAX_SIZE = 1

POSE_MODEL_COMPLEXITY = 0
POSE_MIN_DETECTION_CONFIDENCE = 0.9
POSE_MIN_TRACKING_CONFIDENCE = 0.9
NO_POSE_FRAMES_THRESHOLD = 10 

def capture_frame(queue, video_path):
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print("Loi: Khong the mo video.")
        return

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    print(f"Capture: Mo video {video_path} voi kich thuoc {width}x{height}")

    while True:
        ret, frame = cap.read()
        if not ret:
            print("Capture: Het video hoac loi khi doc.")
            break

        if queue.full():
            try:
                queue.get_nowait()
            except:
                pass

        queue.put(frame)

    cap.release()
    print("Capture: Da thoat.")
    queue.put(None)
import cv2
import mediapipe as mp
from multiprocessing import Process, Queue
import time
import os
import csv

QUEUE_MAX_SIZE = 1

POSE_MODEL_COMPLEXITY = 0
POSE_MIN_DETECTION_CONFIDENCE = 0.9
POSE_MIN_TRACKING_CONFIDENCE = 0.9
NO_POSE_FRAMES_THRESHOLD = 10 

def capture_frame(queue, video_path):
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print("Loi: Khong the mo video.")
        return

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    print(f"Capture: Mo video {video_path} voi kich thuoc {width}x{height}")

    while True:
        ret, frame = cap.read()
        if not ret:
            print("Capture: Het video hoac loi khi doc.")
            break

        if queue.full():
            try:
                queue.get_nowait()
            except:
                pass

        queue.put(frame)

    cap.release()
    print("Capture: Da thoat.")
    queue.put(None)

def pose_inference(input_queue, output_queue):
    mp_pose = mp.solutions.pose
    mp_drawing = mp.solutions.drawing_utils

    # Mo file CSV de ghi landmark
    csv_file = open("pose_landmarks.csv", mode="w", newline="")
    csv_writer = csv.writer(csv_file)

    # Header: frame,x_0,y_0,z_0,x_1,y_1,z_1,...,x_32,y_32,z_32
    header = ['frame']
    for i in range(33):
        header.append(f'x_{i}')
        header.append(f'y_{i}')
        header.append(f'z_{i}')
    csv_writer.writerow(header)

    with mp_pose.Pose(
        model_complexity=POSE_MODEL_COMPLEXITY,
        static_image_mode=False,
        min_detection_confidence=POSE_MIN_DETECTION_CONFIDENCE,
        min_tracking_confidence=POSE_MIN_TRACKING_CONFIDENCE
    ) as pose:
        print("Pose: Bat dau.")
        frame_count = 0 
        last_valid_pose_landmarks = None 
        no_pose_detected_count = 0 
        
        while True:
            frame = input_queue.get()
            if frame is None:
                print("Pose: Nhan tin hieu thoat.")
                break

            annotated_frame = frame.copy()
            frame_count += 1
            
            image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            image.flags.writeable = False
            results = pose.process(image)
            image.flags.writeable = True

            if results.pose_landmarks:
                last_valid_pose_landmarks = results.pose_landmarks
                no_pose_detected_count = 0

                # ? Ghi vao CSV: x, y, z cua 33 landmarks
                row = [frame_count]
                landmarks = results.pose_landmarks.landmark
                for i in range(33):
                    if i < len(landmarks):
                        row.append(landmarks[i].x)
                        row.append(landmarks[i].y)
                        row.append(landmarks[i].z)
                    else:
                        row.append('')
                        row.append('')
                        row.append('')
                csv_writer.writerow(row)
            else:
                no_pose_detected_count += 1
            
            if no_pose_detected_count >= NO_POSE_FRAMES_THRESHOLD:
                last_valid_pose_landmarks = None 
            
            if last_valid_pose_landmarks:
                mp_drawing.draw_landmarks(
                    annotated_frame,
                    last_valid_pose_landmarks,
                    mp_pose.POSE_CONNECTIONS,
                    mp_drawing.DrawingSpec(color=(0,255,0), thickness=2, circle_radius=2),
                    mp_drawing.DrawingSpec(color=(0,0,255), thickness=2)
                )
            
            annotated_frame = cv2.flip(annotated_frame, 1)

            if output_queue.full():
                try:
                    output_queue.get_nowait()
                except:
                    pass

            output_queue.put(annotated_frame)

    csv_file.close()
    print("Pose: Da ghi xong CSV va thoat.")
    output_queue.put(None)

def display_frame(queue):
    print("Display: Bat dau.")
    while True:
        frame = queue.get()
        if frame is None:
            print("Display: Nhan tin hieu thoat.")
            break

        cv2.imshow('Pose Estimation', frame)
        
        if cv2.waitKey(1) & 0xFF == ord('q'):
            print("Display: Nhan phim 'q'. Thoat.")
            break
            
    cv2.destroyAllWindows()
    print("Display: Da thoat.")


if __name__ == '__main__':
    video_path = '/home/pi/Long/Action/vid/nằm.mp4' 

    if not os.path.exists(video_path):
        print(f"Khong tim thay file video: {video_path}")
        exit(1)

    input_q = Queue(maxsize=QUEUE_MAX_SIZE)
    output_q = Queue(maxsize=QUEUE_MAX_SIZE)

    p_capture = Process(target=capture_frame, args=(input_q, video_path))
    p_infer = Process(target=pose_inference, args=(input_q, output_q))
    p_display = Process(target=display_frame, args=(output_q,))

    p_capture.start()
    p_infer.start()
    p_display.start()

    print("Main: Dang chay. Bam 'q' de thoat.")

    p_display.join()

    print("Main: Da thoat Display. Gui tin hieu ket thuc.")
    input_q.put(None)
    output_q.put(None)
    
    p_infer.join()
    p_capture.join()

    print("Main: Tat ca da thoat. Ket thuc.")
