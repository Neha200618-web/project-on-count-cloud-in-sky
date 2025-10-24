import cv2
import numpy as np

# Read the image
img = cv2.imread("sky.jpeg")

# Check if image is loaded
if img is None:
    print("Error: sky.jpeg not found! Make sure it's in the same folder as this file.")
    exit()

# Convert to HSV color space
hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)

# Define white color range for clouds
lower_white = np.array([0, 0, 200])
upper_white = np.array([180, 30, 255])

# Create mask for white regions (clouds)
mask = cv2.inRange(hsv, lower_white, upper_white)

# Find contours (edges) in the mask
contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

# Draw green outlines around detected clouds
for c in contours:
    if cv2.contourArea(c) > 500:  # ignore tiny noise
        cv2.drawContours(img, [c], -1, (0, 255, 0), 2)

# Show the result
cv2.imshow("Detected Clouds", img)
print("Number of Clouds Detected:", len(contours))

# Save the result image
cv2.imwrite("cloud_result.jpg", img)
print("Saved as cloud_result.jpg")

cv2.waitKey(0)
cv2.destroyAllWindows()
