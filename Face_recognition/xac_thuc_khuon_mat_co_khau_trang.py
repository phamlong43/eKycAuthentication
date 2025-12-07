import cv2
import numpy as np
import os
import pickle
from insightface.app import FaceAnalysis
from sklearn.metrics.pairwise import cosine_similarity

DB_PATH = "arcface_db.pkl"
THRESHOLD = 0.43

app = FaceAnalysis(name='buffalo_s')
app.prepare(ctx_id=-1, det_size=(320, 320))

def load_db():
    return pickle.load(open(DB_PATH, 'rb')) if os.path.exists(DB_PATH) else {}

def save_db(db):
    with open(DB_PATH, 'wb') as f:
        pickle.dump(db, f)

def register_user(name, cam):
    print(f"[+] ng k? ng?i '{name}'. Nh?n 'c' ? ch?p ?nh, ESC  h?y.")
    embeddings = []
    while True:
        ret, frame = cam.read()
        if not ret:
            continue

        faces = app.get(frame)
        key = cv2.waitKey(1) & 0xFF

        if key == 27:  # ESC
            print("[x] H?y ng k?.")
            break
        elif key == ord('c') and faces:
            emb = faces[0].embedding
            embeddings.append(emb)
            bbox = faces[0].bbox.astype(int)
            cv2.rectangle(frame, tuple(bbox[:2]), tuple(bbox[2:]), (255, 255, 0), 2)
            print(f"[+] ? ch?p {len(embeddings)} ?nh.")

            if len(embeddings) >= 5:
                db = load_db()
                db[name] = np.mean(embeddings, axis=0)
                save_db(db)
                print(f"[?] g k? '{name}' hon t?t.")
                break

        if faces:
            bbox = faces[0].bbox.astype(int)
            cv2.rectangle(frame, tuple(bbox[:2]), tuple(bbox[2:]), (255, 255, 0), 2)
            cv2.putText(frame, f"Press 'c' to capture ({len(embeddings)}/5)", (20, 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 0), 2)

        cv2.imshow("Registering", frame)

    cv2.destroyWindow("Registering")


def recognize(frame):
    db = load_db()
    results = []
    faces = app.get(frame)
    for face in faces:
        emb = face.embedding.reshape(1, -1)
        name, best_sim = "Unknown", 0
        for db_name, db_emb in db.items():
            sim = cosine_similarity(emb, db_emb.reshape(1, -1))[0][0]
            if sim > best_sim:
                best_sim, name = sim, db_name
        if best_sim < THRESHOLD:
            name = "Unknown"
        results.append((face.bbox.astype(int), name, best_sim))
    return results

def main():
    cam = cv2.VideoCapture(0)
    mode = "idle"
    print("[i] Nh?n 'r' ng k?, 'v' c th?c, ESC t")

    while True:
        ret, frame = cam.read()
        if not ret:
            continue

        key = cv2.waitKey(1) & 0xFF
        if key == 27:
            break
        elif key == ord('r'):
            name = input("Nh?p tng k?: ").strip()
            if name:
                register_user(name, cam)
        elif key == ord('v'):
            mode = "verify"
        elif key == ord('i'):
            mode = "idle"

        if mode == "verify":
            results = recognize(frame)
            for bbox, name, sim in results:
                x1, y1, x2, y2 = bbox
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                cv2.putText(frame, f"{name} {sim:.2f}", (x1, y1 - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

        cv2.imshow("ArcFace Camera", frame)

    cam.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
