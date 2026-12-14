import cv2
import time
import os
import sys

# Enable UTF-8 for terminal output to avoid errors with emojis/special chars
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding='utf-8')

# Enable OpenCV Debugging
os.environ["OPENCV_VIDEOIO_DEBUG"] = "1"
os.environ["OPENCV_LOG_LEVEL"] = "debug"

def test_cameras():
    print("="*50)
    print("AI BEHAVIOR ANALYZER - CAMERA DEBUGGER")
    print("="*50)
    
    # List of common backends for Windows
    backends = [
        (cv2.CAP_DSHOW, "DirectShow (Recommended)"),
        (cv2.CAP_MSMF, "Media Foundation (Modern Windows)"),
        (None, "OpenCV Default Backend")
    ]
    
    found = False
    for backend_id, backend_name in backends:
        print(f"\n[SCAN] Testing with {backend_name}...")
        for idx in range(3): # Test indices 0 to 2
            print(f"  > Attempting Index {idx}...", end=" ", flush=True)
            
            try:
                if backend_id is not None:
                    cap = cv2.VideoCapture(idx, backend_id)
                else:
                    cap = cv2.VideoCapture(idx)
                    
                if cap.isOpened():
                    print("SUCCESS! [OK]")
                    # Try to read one frame
                    ret, test_frame = cap.read()
                    if not ret:
                        print("  [ERROR] Cap opened but could not read frame.")
                        cap.release()
                        continue
                        
                    print(f"  [INFO] Resolution: {cap.get(cv2.CAP_PROP_FRAME_WIDTH)}x{cap.get(cv2.CAP_PROP_FRAME_HEIGHT)}")
                    
                    # Show a test window for 3 seconds
                    print("  [ACTION] Opening test window for 3 seconds...")
                    start_time = time.time()
                    while time.time() - start_time < 3:
                        ret, frame = cap.read()
                        if not ret:
                            break
                        cv2.putText(frame, f"WORKING: Index {idx} | Backend {backend_name}", (10, 30),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
                        cv2.imshow("CAMERA TEST", frame)
                        if cv2.waitKey(1) == 27: # ESC to exit early
                            break
                            
                    cap.release()
                    cv2.destroyAllWindows()
                    found = True
                    print(f"\n[FINAL RESULT] Use Index {idx} with {backend_name}")
                    return 
                else:
                    print("Failed.")
                    cap.release()
            except Exception as e:
                print(f"Error: {e}")

    if not found:
        print("\n[CRITICAL] No camera detected on any index/backend.")
        print("Please check Windows Privacy Settings -> Camera Access.")

if __name__ == "__main__":
    test_cameras()
    print("\nPress Enter to exit...")
    input()
