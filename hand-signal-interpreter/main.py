import cv2   #Importing our libraries
import mediapipe as mp

#Initializes Mediapipe
mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils

#Configures Hand Detection
hands = mp_hands.Hands(
    max_num_hands=1,
    min_detection_confidence=0.7
)

#Access our default webcam(In that case thats our phone)
camera = cv2.VideoCapture(0)

while True:
    #Capture a frame from our webcam
    success, frame = camera.read()

    if not success:
        print("Could not access webcam")
        break

    frame = cv2.flip(frame, 1)

    #Converting BGR image to RGB 
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    #Detects the hand
    results = hands.process(rgb_frame)

    #Draw hand landmarks
    if results.multi_hand_landmarks:
        for hand_landmarks in results.multi_hand_landmarks:
            mp_drawing.draw_landmarks(
                frame,
                hand_landmarks,
                mp_hands.HAND_CONNECTIONS
            )

    #Display webcam
    cv2.imshow("Hand Signal Interpreter", frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

    #Release sources
    camera.release()
    cv2.destroyAllWindows()
    hands.close()