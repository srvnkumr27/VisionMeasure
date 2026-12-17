import cv2 
import os

os.makedirs("markers",exist_ok=True)

dictionary = cv2.aruco.getPredefinedDictionary(
    cv2.aruco.DICT_4X4_50
)
marker = cv2.aruco.generateImageMarker(
    dictionary,
    0,
    500
)

cv2.imwrite("markers/aruco_5cm.png",marker)

print("ArUco marker generated!")
print("Marker ID: 0")
print("Required printed black-square size: 5cm x 5cm")