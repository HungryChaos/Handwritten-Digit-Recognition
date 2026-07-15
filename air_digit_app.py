import cv2
import numpy as np
import mediapipe as mp
import tensorflow as tf

model = tf.keras.models.load_model("digit_model.keras")

mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils

hands = mp_hands.Hands(
    static_image_mode=False, max_num_hands=1,
    min_detection_confidence=0.7, min_tracking_confidence=0.7)

cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print("Error: Could not open webcam.")
    exit()

canvas = np.zeros((480, 640), dtype=np.uint8)
prev_x = None
prev_y = None
predicted_digit = ""
while True:
    success, frame = cap.read()
    if not success:
        break

    frame = cv2.flip(frame, 1)
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = hands.process(rgb)
    if results.multi_hand_landmarks:
        for hand_landmarks in results.multi_hand_landmarks:
            
            mp_draw.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)

            index_tip = hand_landmarks.landmark[8]  # Index finger tip

            h,w,_ = frame.shape
            x = int(index_tip.x * w)
            y = int(index_tip.y * h)
            cv2.circle(frame, (x, y), 10, (0, 0, 255), -1)

            cv2.putText(img = frame,
                        text = f"Index Tip: ({x}, {y})",
                        org = (x+15, y),
                        fontFace = cv2.FONT_HERSHEY_SIMPLEX,
                        fontScale = 1,
                        color = (0, 255, 0),
                        thickness = 2) # syntax = cv2.putText(image, text, org, fontFace, fontScale, color[, thickness[, lineType[, bottomLeftOrigin]]])

            if prev_x is not None and prev_y is not None:
                cv2.line(canvas, (prev_x, prev_y), (x, y), 255, 8)
            prev_x, prev_y = x, y
    else:
        prev_x, prev_y = None, None
    cv2.putText(img = frame,
                text = f"Predicted Digit: {predicted_digit}",
                org = (10, 30),
                fontFace = cv2.FONT_HERSHEY_SIMPLEX,
                fontScale = 1,
                color = (0, 255, 0),
                thickness = 2)


    cv2.imshow("Hand Tracking", frame)
    cv2.imshow("Canvas", canvas)
    key = cv2.waitKey(1) & 0xFF
    if key == ord('c'):
        canvas[:] = 0
        prev_x, prev_y = None, None
    elif key == ord('p'):
        points = cv2.findNonZero(canvas)
        if points is None:
            predicted_digit = "Nothing has been drawn"
        else:
            x, y, w, h = cv2.boundingRect(points)
            cropped = canvas[y:y+h, x:x+w]
            padding = 20
            cropped = cv2.copyMakeBorder(
                cropped, padding, padding, padding, padding,
                cv2.BORDER_CONSTANT, value=0
            )
            digit = cv2.resize(cropped, (28, 28))
            digit = digit.astype('float32') / 255.0
            digit = digit.reshape(1, 28, 28, 1)
            cv2.imshow("Processed Digit", digit.reshape(28, 28))
            processed_display = (digit.reshape(28, 28) * 255).astype(np.uint8)
            cv2.imshow("Processed Display", processed_display)
            prediction = model.predict(digit,verbose=0)
            predicted_digit = str(np.argmax(prediction))
    elif key == 27:  # ESC key
        break
cap.release()
cv2.destroyAllWindows()