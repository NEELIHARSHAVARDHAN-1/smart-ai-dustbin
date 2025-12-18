import cv2
import numpy as np
import urllib.request
import time
import pyfirmata

# ============================
# ARDUINO + STEPPER SETUP
# ============================
board = pyfirmata.Arduino('COM5')  # Change COM port if needed

# Stepper pins (ULN2003 → D8-D11)
stepper_pins = [
    board.get_pin('d:8:o'),
    board.get_pin('d:9:o'),
    board.get_pin('d:10:o'),
    board.get_pin('d:11:o')
]

# LED pins
green_led = board.get_pin('d:3:o')  # Recyclable
red_led   = board.get_pin('d:4:o')  # Non-recyclable

# Full-step sequence for 28BYJ-48
step_sequence = [
    [1,0,0,1],
    [1,1,0,0],
    [0,1,1,0],
    [0,0,1,1]
]

def step_motor(steps, direction=1, delay=0.001):
    """Rotate stepper motor with max speed. direction=1=CCW, -1=CW"""
    seq = step_sequence if direction == 1 else step_sequence[::-1]
    for _ in range(steps):
        for step in seq:
            for pin, val in zip(stepper_pins, step):
                pin.write(val)
            time.sleep(delay)

# Stepper 28BYJ-48 = 2048 steps/rev → ~512 steps = 1/4 turn
quarter_turn = 64

def move_left():
    step_motor(quarter_turn, direction=1)   # 1/4 anticlockwise
    step_motor(quarter_turn, direction=-1)  # return

def move_right():
    step_motor(quarter_turn, direction=-1)  # 1/4 clockwise
    step_motor(quarter_turn, direction=1)   # return

# ============================
# YOLO + CAMERA SETUP
# ============================
url = 'http://10.197.175.51/cam-hi.jpg'  # ESP32-CAM snapshot URL
whT = 320
confThreshold = 0.5
nmsThreshold = 0.3

classesfile = 'coco.names'
with open(classesfile, 'rt') as f:
    classNames = f.read().rstrip('\n').split('\n')

modelConfig = 'yolov3.cfg'
modelWeights = 'yolov3.weights'
net = cv2.dnn.readNetFromDarknet(modelConfig, modelWeights)
net.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
net.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)

# ============================
# RECYCLABLE MATERIALS LIST
# ============================
recyclables = [
    # Plastics, glass, metals
    'bottle', 'wine glass', 'cup', 'fork', 'knife', 'spoon', 'bowl', 'vase',

    # Paper & cardboard
    'book', 'pottedplant', 'chair', 'sofa', 'bed', 'diningtable',

    # Electronics (can be recycled at e-waste centers)
    'tvmonitor', 'laptop', 'mouse', 'remote', 'keyboard', 'cell phone',

    # Organic recyclables (compostables)
    'banana', 'apple', 'orange', 'broccoli', 'carrot',

    # Containers / bags
    'backpack', 'handbag', 'suitcase'
]

# Classes to ignore
ignored_classes = ['person']

last_action_time = 0
cooldown = 3  # seconds to avoid multiple triggers

# ============================
# OBJECT DETECTION FUNCTION
# ============================
def findObject(outputs, im):
    global last_action_time
    hT, wT, cT = im.shape
    bbox, classIds, confs = [], [], []

    for output in outputs:
        for det in output:
            scores = det[5:]
            classId = np.argmax(scores)
            confidence = scores[classId]
            if confidence > confThreshold:
                w, h = int(det[2] * wT), int(det[3] * hT)
                x, y = int((det[0] * wT) - w / 2), int((det[1] * hT) - h / 2)
                bbox.append([x, y, w, h])
                classIds.append(classId)
                confs.append(float(confidence))

    indices = cv2.dnn.NMSBoxes(bbox, confs, confThreshold, nmsThreshold)

    for i in indices:
        i = i[0] if isinstance(i, (list, tuple, np.ndarray)) else i
        box = bbox[i]
        x, y, w, h = box

        label = classNames[classIds[i]]
        cv2.rectangle(im, (x, y), (x + w, y + h), (255, 0, 255), 2)
        cv2.putText(im, f'{label.upper()} {int(confs[i]*100)}%',
                    (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX,
                    0.6, (255, 0, 255), 2)

        # ====================
        # Waste Segregation
        # ====================
        current_time = time.time()
        if current_time - last_action_time > cooldown:  # prevent rapid repeat
            if label in ignored_classes:
                print("🚫 Ignored:", label)
                continue

            if label in recyclables:   # Recyclable
                print("♻ Recyclable detected:", label, "→ Moving Left + Green Light")
                green_led.write(1)
                red_led.write(0)
                move_left()
            else:                      # Non-recyclable
                print("🗑 Non-recyclable detected:", label, "→ Moving Right + Red Light")
                green_led.write(0)
                red_led.write(1)
                move_right()

            last_action_time = current_time

# ============================
# MAIN LOOP
# ============================
print("🚀 Smart Waste Segregation System started with Stepper Motor...")

while True:
    img_resp = urllib.request.urlopen(url)
    imgnp = np.array(bytearray(img_resp.read()), dtype=np.uint8)
    im = cv2.imdecode(imgnp, -1)

    blob = cv2.dnn.blobFromImage(im, 1/255, (whT, whT), [0,0,0], 1, crop=False)
    net.setInput(blob)
    layernames = net.getLayerNames()
    outputNames = [layernames[i - 1] for i in net.getUnconnectedOutLayers()]
    outputs = net.forward(outputNames)

    findObject(outputs, im)
    cv2.imshow('Smart Waste Segregation', im)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cv2.destroyAllWindows()
