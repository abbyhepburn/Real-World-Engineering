import cv2
import numpy as np

#declare board size
BOARD_SIZE_CM = 10  #change depending on board size/background

camera = cv2.VideoCapture(0) #opens camera 

#(ret -> tells you if it worked),(frame -> matrix of pixels)
ret, frame = camera.read() 
camera.release()

if not ret:
    print("Camera capture failed")
    exit()

#Get image dimensions in pixels
height, width, _ = frame.shape

#Convert to grayscale for more accurate measurements
gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

#Threshold image to isolate dark dot
_, thresh = cv2.threshold(gray, 200, 255, cv2.THRESH_BINARY_INV)

#Find contours
contours, _, = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

#Run if cant find dot
if len(contours) == 0:
    print("No dot detected")
    exit()

#Assume largest contour is the dot
dot = max(contours, key=cv2.contourArea)

#Compute center using moments
M = cv2.moments(dot)

if M["m00"] == 0:
    print("Dot detected but center could not be computed")
    exit()

#Declare pixels 
x_pixel = int(M["m10"] / M["m00"])
y_pixel = int(M["m01"] / M["m00"])

#Convert pixels to centimeters
x_cm = (x_pixel / width) * BOARD_SIZE_CM
y_cm = (y_pixel / height) * BOARD_SIZE_CM

print("Pixel coordinates:" , x_pixel , y_pixel)
print("Real coordinates (cm):" , round(x_cm, 2), round(y_cm, 2))

#Visualize results
cv2.circle(frame, (x_pixel, y_pixel), 6, (0, 255, 0), -1)
cv2.imshow("Detected Dot", frame)

cv2.waitKey(0)
cv2.destroyAllWindows()