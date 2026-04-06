import cv2
import numpy as np
import tensorflow as tf

def main():
    print("Loading model...")
    try:
        model = tf.keras.models.load_model('mnist_cnn_model.keras')
    except Exception as e:
        print(f"Error loading model: {e}")
        print("Please run train.py first to generate the model.")
        return

    cap = cv2.VideoCapture(0)
    
    if not cap.isOpened():
        print("Error: Could not open video capture.")
        return

    print("Press 'q' to quit.")

    while True:
        ret, frame = cap.read()
        if not ret:
            break
         
        height, width, _ = frame.shape
        x, y, w, h = int(width/2 - 100), int(height/2 - 100), 200, 200
        
        cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)
        
        roi = frame[y:y+h, x:x+w]

        gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
       
        gray = cv2.GaussianBlur(gray, (5, 5), 0)
        
        thresh = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, 
                                      cv2.THRESH_BINARY_INV, 11, 2)
        
        resized = cv2.resize(thresh, (28, 28), interpolation=cv2.INTER_AREA)
        
        normalized = resized / 255.0
        
        reshaped = normalized.reshape(1, 28, 28, 1)
        
        prediction = model.predict(reshaped, verbose=0)
        digit = np.argmax(prediction)
        confidence = np.max(prediction)
        
        if confidence > 0.5:
            text = f"Digit: {digit} ({confidence:.2f})"
            color = (0, 255, 0)
        else:
            text = "Digit: ?"
            color = (0, 0, 255)
            
        cv2.putText(frame, text, (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2)
        
        cv2.imshow('Thresholded (Model Input)', resized)
        cv2.imshow('Handwritten Digit Recognition', frame)
        
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
            
    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
