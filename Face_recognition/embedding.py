from deepface import DeepFace
import numpy as np


reference_embedding = DeepFace.represent(img_path="path_to_sample_image.jpg", model_name="Facenet")
