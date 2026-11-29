import os
import cv2
import mediapipe as mp
from mediapipe.tasks.python import BaseOptions
from mediapipe.tasks.python import vision

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
FACE_MODEL = os.path.join(BASE_DIR, "face_landmarker.task")
GESTURE_MODEL = os.path.join(BASE_DIR, "gesture_recognizer.task")

# Tradução dos gestos do modelo para português
TRADUCAO_GESTOS = {
    "Thumb_Up": "Legal (Joinha)",
    "Thumb_Down": "Deslike",
    "Victory": "Sinal da Paz (V)",
    "Open_Palm": "Mao Aberta",
    "Closed_Fist": "Punho Fechado",
    "Pointing_Up": "Apontando",
    "ILoveYou": "Sinal Eu Te Amo",
}

# Conexões dos ossos da mão para desenhar o esqueleto
CONEXOES_MAO = [
    (0, 1), (1, 2), (2, 3), (3, 4),        # Polegar
    (0, 5), (5, 6), (6, 7), (7, 8),        # Indicador
    (0, 9), (9, 10), (10, 11), (11, 12),   # Médio
    (0, 13), (13, 14), (14, 15), (15, 16), # Anelar
    (0, 17), (17, 18), (18, 19), (19, 20), # Mindinho
    (5, 9), (9, 13), (13, 17),             # Palma
]


def classificar_expressao(blendshapes):
    """Classifica a expressão facial usando os blendshapes do MediaPipe."""
    scores = {b.category_name: b.score for b in blendshapes}

    sorriso = (scores.get("mouthSmileLeft", 0) + scores.get("mouthSmileRight", 0)) / 2
    tristeza_boca = (scores.get("mouthFrownLeft", 0) + scores.get("mouthFrownRight", 0)) / 2
    sobrancelha_triste = scores.get("browInnerUp", 0)

    if sorriso > 0.35:
        return "Sorrindo :)", (0, 255, 0)
    if tristeza_boca > 0.22 or (tristeza_boca > 0.12 and sobrancelha_triste > 0.35):
        return "Triste :(", (0, 140, 255)
    return "Normal :|", (255, 255, 255)


def desenhar_mao(frame, hand_landmarks):
    """Desenha os 21 pontos e as conexões da mão."""
    h, w, _ = frame.shape
    pontos = [(int(lm.x * w), int(lm.y * h)) for lm in hand_landmarks]

    for a, b in CONEXOES_MAO:
        cv2.line(frame, pontos[a], pontos[b], (255, 200, 0), 2)

    for px, py in pontos:
        cv2.circle(frame, (px, py), 4, (0, 255, 255), -1)


face_options = vision.FaceLandmarkerOptions(
    base_options=BaseOptions(model_asset_path=FACE_MODEL),
    running_mode=vision.RunningMode.VIDEO,
    num_faces=1,
    output_face_blendshapes=True,
    min_face_detection_confidence=0.5,
    min_face_presence_confidence=0.5,
    min_tracking_confidence=0.5,
)

gesture_options = vision.GestureRecognizerOptions(
    base_options=BaseOptions(model_asset_path=GESTURE_MODEL),
    running_mode=vision.RunningMode.VIDEO,
    num_hands=2,
    min_hand_detection_confidence=0.5,
    min_hand_presence_confidence=0.5,
    min_tracking_confidence=0.5,
)

cap = cv2.VideoCapture(0)

with (
    vision.FaceLandmarker.create_from_options(face_options) as face_landmarker,
    vision.GestureRecognizer.create_from_options(gesture_options) as gesture_recognizer,
):
    print("Pressione 'q' na janela do vídeo para sair.")
    timestamp_ms = 0

    while cap.isOpened():
        sucesso, frame = cap.read()
        if not sucesso:
            print("Não foi possível acessar a câmera.")
            break

        frame = cv2.flip(frame, 1)
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)

        timestamp_ms += 33

        # 1. Rosto + Expressão
        face_res = face_landmarker.detect_for_video(mp_image, timestamp_ms)
        expressao_texto = "Rosto nao detectado"
        expressao_cor = (180, 180, 180)

        if face_res.face_landmarks:
            h, w, _ = frame.shape
            for lm in face_res.face_landmarks[0]:
                cv2.circle(frame, (int(lm.x * w), int(lm.y * h)), 1, (0, 255, 0), -1)

        if face_res.face_blendshapes:
            expressao_texto, expressao_cor = classificar_expressao(face_res.face_blendshapes[0])

        # 2. Mãos + Gestos
        gesture_res = gesture_recognizer.recognize_for_video(mp_image, timestamp_ms)
        gestos_detectados = []

        if gesture_res.hand_landmarks:
            for i, hand_lm in enumerate(gesture_res.hand_landmarks):
                desenhar_mao(frame, hand_lm)
                if gesture_res.gestures and i < len(gesture_res.gestures) and gesture_res.gestures[i]:
                    nome_en = gesture_res.gestures[i][0].category_name
                    if nome_en != "None":
                        gestos_detectados.append(TRADUCAO_GESTOS.get(nome_en, nome_en))

        gesto_texto = ", ".join(gestos_detectados) if gestos_detectados else "Nenhum gesto"

        # 3. Painel de informações na tela
        cv2.rectangle(frame, (10, 10), (430, 95), (20, 20, 20), -1)
        cv2.putText(frame, f"Expressao: {expressao_texto}", (20, 42),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, expressao_cor, 2)
        cv2.putText(frame, f"Gesto: {gesto_texto}", (20, 78),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)

        cv2.imshow("Detector Completo - Rosto + Maos", frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

cap.release()
cv2.destroyAllWindows()
