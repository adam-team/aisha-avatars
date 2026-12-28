set -e
sudo apt-get update -qq; sudo apt-get install -y -qq ffmpeg libgl1 libegl1 libgles2
pip install -q mediapipe opencv-python-headless numpy
B=https://storage.googleapis.com/mediapipe-models
curl -sSfL --retry 5 $B/face_landmarker/face_landmarker/float16/1/face_landmarker.task -O
curl -sSfL --retry 5 $B/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task -O
curl -sSfL --retry 5 $B/pose_landmarker/pose_landmarker_full/float16/1/pose_landmarker_full.task -O
