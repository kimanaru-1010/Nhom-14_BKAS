import numpy, cv2, onnxruntime as ort
print("NumPy:", numpy.__version__, "| OpenCV:", cv2.__version__)
print("ORT providers:", ort.get_available_providers())

from insightface.app import FaceAnalysis
app = FaceAnalysis(providers=["CUDAExecutionProvider","CPUExecutionProvider"])
app.prepare(ctx_id=0, det_size=(640,640))
print("InsightFace OK")
