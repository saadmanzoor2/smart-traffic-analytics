🚦 Can a laptop watch a road and understand the traffic on it?

That was the question behind my Data Mining course project at Riphah International University (BS Data Science, 5th semester). I built an AI-Based Smart Traffic Video Analytics & Data Mining System, and it runs on an ordinary laptop CPU, with no GPU and no cloud.

The problem: cities record hours of traffic footage, but video is unstructured. A human has to watch it to answer simple questions like how many vehicles passed, what kind they were, or when the road was busiest.

What the system does:
🎥 Reads the video frame by frame with OpenCV
🚗 Detects cars, motorcycles, buses and trucks with YOLOv8
🔢 Gives every vehicle a unique ID with ByteTrack, so it is counted only once
📊 Turns pixels into a structured dataset: type, colour, position, direction, speed, time
🧠 Mines that dataset: peak detection, K-Means to discover Low / Medium / High traffic states, Decision Tree and Random Forest classification, and short-term forecasting
📄 Shows everything in a Streamlit dashboard, with CSV downloads and a PDF report

On a 21-second 4K highway clip it produced 1,312 detections and tracked 12 vehicles (9 cars, 3 trucks). K-Means then split the clip into Low, Medium and High traffic.

The most valuable lesson was being honest about limits. My first version counted 16 vehicles, until I saw that some "vehicles" were visible for only a tenth of a second: distant cars flickering in and out. Now a vehicle must be tracked for at least half a second. On such a short clip the classifier barely beat its baseline (0.68 vs 0.64 accuracy), and no forecasting model beat a simple "same as last time" guess, so the app says so. Reliable prediction needs hours of footage from the same camera, and that is the next step.

Code is open source: https://github.com/saadmanzoor2/smart-traffic-analytics

I'd love feedback from anyone working in computer vision or smart cities.

#DataScience #DataMining #ComputerVision #ObjectDetection #YOLO #OpenCV #MachineLearning #Python #Streamlit #SmartCities #StudentProject #RiphahInternationalUniversity
