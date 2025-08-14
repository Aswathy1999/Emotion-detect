import cv2
import pygame
from deepface import DeepFace

# Initialize music player
pygame.mixer.init()

# Emotion → Music mapping
emotion_music_map = {
    'happy': 'music/happy.mp3',
    'sad': 'music/sad.mp3',
    'angry': 'music/angry.mp3',
    'fear': 'music/fear.mp3',
    'neutral': 'music/neutral.mp3',
    'surprise': 'music/surprise.mp3',
    'disgust': 'music/disgust.mp3'
}

# To track the last played emotion
current_emotion = None

# Stress mapping function
def get_stress_level(emotion):
    if emotion in ['angry', 'fear', 'sad', 'disgust']:
        return 'High Stress'
    elif emotion == 'neutral':
        return 'Moderate Stress'
    else:
        return None  # happy or surprise → No stress shown

# Play music based on emotion
def play_music(emotion):
    global current_emotion
    if emotion != current_emotion and emotion in emotion_music_map:
        pygame.mixer.music.stop()
        pygame.mixer.music.load(emotion_music_map[emotion])
        pygame.mixer.music.play(-1)  # Loop indefinitely
        print(f"Playing music for: {emotion}")
        current_emotion = emotion

# Load face detection model
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")

# Start webcam
video = cv2.VideoCapture(0, cv2.CAP_DSHOW)
if not video.isOpened():
    raise IOError("Cannot open webcam")

while True:
    ret, frame = video.read()
    if not ret:
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5)

    for x, y, w, h in faces:
        try:
            face_img = frame[y:y+h, x:x+w]
            analysis = DeepFace.analyze(face_img, actions=['emotion'], enforce_detection=False)
            emotion = analysis[0]['dominant_emotion']
            stress_level = get_stress_level(emotion)
            
            play_music(emotion)

            # Draw face rectangle and emotion
            cv2.rectangle(frame, (x, y), (x + w, y + h), (89, 2, 236), 2)
            cv2.putText(frame, f"Emotion: {emotion}", (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)

            # Only show stress if not happy/surprise
            if stress_level:
                cv2.putText(frame, f"Stress: {stress_level}", (x, y + h + 25), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
                print(f"{emotion} → {stress_level}")
            else:
                print(f"{emotion} (No stress shown)")

        except Exception as e:
            print("Detection error:", str(e))

    cv2.imshow('Emotion Music Player + Stress', frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

video.release()
cv2.destroyAllWindows()
pygame.mixer.music.stop()

