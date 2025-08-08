from flask import Flask, render_template, Response
import threading
import cv2
from vedo import Mesh, Plotter
import mediapipe
import numpy

app = Flask(__name__)

# تحميل المجسم
mesh = Mesh("tinker.obj").color('white').scale(0.08).alpha(0.5)
mesh.points -= mesh.points.mean(axis=0)
vp = Plotter(bg='black', interactive=False, offscreen=True)  # مهم: offscreen عشان نستخدمه بدون نافذة GUI
vp.show(mesh, axes=0, viewup="z", camera={'pos': (0, -50, 0), 'viewup': (0, 0, 1)}, resetcam=True)

# إعداد mediapipe
hands = mediapipe.solutions.hands.Hands(
    max_num_hands=2,
    min_detection_confidence=0.8,
    min_tracking_confidence=0.8
)

# فتح الكاميرا
cap = cv2.VideoCapture(0)

# المتغيرات المستخدمة
prev_angle_right = None
prev_distance_right = None
prev_angle_left = None
scale = 1.0

frame_lock = threading.Lock()
output_frame = None

def calc_angle(p1, p2):
    return numpy.degrees(numpy.arctan2(p2.y - p1.y, p2.x - p1.x))

def calc_distance(p1, p2):
    return ((p1.x - p2.x)**2 + (p1.y - p2.y)**2 + (p1.z - p2.z)**2) ** 0.5

def process_video():
    global output_frame, prev_angle_right, prev_distance_right, prev_angle_left, scale

    while True:
        success, frame = cap.read()
        if not success:
            continue

        frame = cv2.flip(frame, 1)
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = hands.process(rgb)

        if results.multi_hand_landmarks and results.multi_handedness:
            for i in range(len(results.multi_hand_landmarks)):
                lm = results.multi_hand_landmarks[i]
                label = results.multi_handedness[i].classification[0].label
                wrist = lm.landmark[0]
                pinky = lm.landmark[17]
                index = lm.landmark[8]

                if label == "Right":
                    angle = calc_angle(wrist, pinky)
                    if prev_angle_right is not None:
                        mesh.rotate(angle - prev_angle_right, axis=[0, 1, 0])
                    prev_angle_right = angle

                    dist = calc_distance(wrist, index)
                    if prev_distance_right is not None:
                        delta = dist - prev_distance_right
                        scale = max(0.1, min(scale + delta * 5, 3.0))
                        mesh.scale(1 + delta * 5)
                    prev_distance_right = dist

                elif label == "Left":
                    angle_x = calc_angle(wrist, index)
                    if prev_angle_left is not None:
                        mesh.rotate(angle_x - prev_angle_left, axis=[1, 0, 0])
                    prev_angle_left = angle_x
        else:
            prev_angle_right = prev_distance_right = prev_angle_left = None

        # تحديث العرض
        vp.render()
        img = vp.screenshot(returnNumpy=True)
        if img is not None:
            img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)

            with frame_lock:
                output_frame = img.copy()


# Flask route لعرض الفيديو
@app.route('/')
def index():
    return render_template('index.html')


def generate():
    global output_frame
    while True:
        with frame_lock:
            if output_frame is None:
                continue
            ret, buffer = cv2.imencode('.jpg', output_frame)
            frame = buffer.tobytes()

        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame + b'\r\n')


@app.route('/video_feed')
def video_feed():
    return Response(generate(), mimetype='multipart/x-mixed-replace; boundary=frame')


# تشغيل المعالجة في خيط منفصل
threading.Thread(target=process_video, daemon=True).start()

# تشغيل التطبيق
if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000, debug=True)
