import cv2
import mediapipe as mp
import numpy as np
from typing import List, Tuple, Dict, Optional

class Landmarks_detector(): #Creazione classe per sgamare i punti
    def __init__(self,
                 static_image_mode: bool = False,
                 max_num_faces: int= 1,
                 refine_landmarks: bool = True,
                 min_detection_confidence: float = 0.5,
                 min_tracking_confidence: float = 0.5
    ):
        self.mp_face_mesh = mp.solutions.face_mesh #Da Mediapipe, rete neurale per landmark facciale.
        self.mp_drawing = mp.solutions.drawing_utils #Da mediapipe per disegnare i punti, le funzioni.
        self.mp_drawing_styles = mp.solutions.drawing_styles #Da mediapipe per lo stile predefinito, per disengare.
        self.mp_face_mesh = self.mp_face_mesh.FaceMesh(
            static_image_mode = static_image_mode,
            max_num_faces = max_num_faces,
            refine_landmarks = refine_landmarks,
            min_detection_confidence = min_detection_confidence,
            min_tracking_confidence = min_tracking_confidence
        )
        self.define_lms_index()

    def define_lms_index(self): 
    #Quelli qui sotto sono punti cardinali, ipotetici, per ogni differenza fisica, in modo da azzeccare, quanto meno, cosa si vede
    #Infatti alcuni punti hanno più numeri o punti perché hanno più similarità tra i volti, mediamente. Si prende l'apertura della bocca, ad esempio.
            
        # Indici per l'occhio sinistro (dal punto di vista dell'osservatore)
            self.left_eye_indices = [
                33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246
            ]
            
            # Indici per l'occhio destro (dal punto di vista dell'osservatore)
            self.right_eye_indices = [
                362, 382, 381, 380, 374, 373, 390, 249, 263, 466, 388, 387, 386, 385, 384, 398
            ]
            
            # Indici per il naso
            self.nose_indices = [
                1, 2, 5, 4, 6, 19, 20, 94, 125, 141, 235, 236, 237, 238, 239, 240, 241, 242,
                115, 131, 134, 102, 48, 64, 98, 97
            ]
            
            # Indici per la bocca
            self.mouth_indices = [
                0, 11, 12, 13, 14, 15, 16, 17, 18, 200, 199, 175, 0, 269, 270, 267, 271, 272,
                61, 84, 17, 314, 405, 320, 307, 375, 321, 308, 324, 318
            ]
            
            # Indici più specifici per le labbra
            self.lips_indices = [
                61, 146, 91, 181, 84, 17, 314, 405, 320, 307, 375, 269, 271, 272, 12, 15
            ]
    def detect_lms(self,image:np.ndarray)->Optional[List]: #Potrebbe essere una lista di immagini
         image_rgb = cv2.cvtColor(image,cv2.COLOR_BGR2RGB)
         
