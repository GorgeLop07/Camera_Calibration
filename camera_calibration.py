from __future__ import print_function 
import cv2 
import numpy as np 
import glob 
import os 

# Configuration
number_of_squares_X = 10 
number_of_squares_Y = 7  
nX = number_of_squares_X - 1 
nY = number_of_squares_Y - 1
square_size = 0.021  # Size, in meters, of a square side 

# Camera settings
DESIRED_RESOLUTION = (640, 480)  # Set to None for native resolution, Resolucion Nativa de OpenCv: 640x480
USE_MJPEG = True  # Set to False for native format

# Set termination criteria
criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001) 

# Define real world coordinates for points in the 3D coordinate frame
object_points_3D = np.zeros((nX * nY, 3), np.float32)  
object_points_3D[:,:2] = np.mgrid[0:nY, 0:nX].T.reshape(-1, 2) 
object_points_3D = object_points_3D * square_size

def capture_images():
    """
    Simple camera stream - capture images with SPACE, exit with ESC
    """
    print("Starting camera capture...")
    print("Press SPACE to capture image (need 30 images)")
    print("Press ESC to exit")
    
    # Initialize camera
    cap = None
    for camera_index in [0, 1, 2, 3]:
        cap = cv2.VideoCapture(camera_index)
        if cap.isOpened():
            print(f"Camera {camera_index} opened successfully")
            break
        cap.release()
    
    if cap is None or not cap.isOpened():
        print("Error: Could not open any camera")
        return False
    
    # Apply settings
    if USE_MJPEG:
        try:
            cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*'MJPG'))
            print("Using MJPEG format")
        except:
            print("MJPEG not available, using native format")
    
    if DESIRED_RESOLUTION is not None:
        w, h = DESIRED_RESOLUTION
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, w)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, h)
        actual_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        actual_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        print(f"Resolution: {actual_w}x{actual_h}")
    
    captured_count = 0
    target_images = 30
    
    while captured_count < target_images:
        ret, frame = cap.read()
        if not ret:
            break
        
        # Convert to grayscale for display
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        
        # Add capture counter
        cv2.putText(gray, f"Images captured: {captured_count}/{target_images}", 
                   (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, 255, 2)
        cv2.putText(gray, "SPACE: capture, ESC: exit", 
                   (10, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.7, 255, 2)
        
        cv2.imshow("Camera Stream", gray)
        
        key = cv2.waitKey(1) & 0xFF
        
        if key == 32:  # Space bar
            image_name = f"calibration_image_{captured_count:02d}.jpg"
            cv2.imwrite(image_name, frame)  # Save color image
            print(f"Captured: {image_name}")
            captured_count += 1
            
        elif key == 27:  # ESC key
            print("Capture stopped by user")
            break
    
    cap.release()
    cv2.destroyAllWindows()
    
    print(f"Captured {captured_count} images")
    return captured_count > 0

def process_images():
    """
    Process captured images for calibration
    """
    print("\nProcessing images...")
    
    # Reset arrays
    object_points = []
    image_points = []
    
    # Get captured images
    images = glob.glob('calibration_image_*.jpg')
    
    if not images:
        print("No calibration images found!")
        return False
    
    print(f"Found {len(images)} images to process")
    
    # Process each image
    for i, image_file in enumerate(images):
        print(f"Processing: {image_file}")
        
        image = cv2.imread(image_file)
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        
        # Find chessboard corners
        success, corners = cv2.findChessboardCorners(gray, (nY, nX), None)
        
        # Create display image
        display_image = image.copy()
        
        if success:
            print(f"✓ Chessboard detected")
            object_points.append(object_points_3D)
            corners_refined = cv2.cornerSubPix(gray, corners, (11,11), (-1,-1), criteria)
            image_points.append(corners_refined)
            
            # Draw detected corners
            cv2.drawChessboardCorners(display_image, (nY, nX), corners_refined, success)
            cv2.putText(display_image, "CHESSBOARD DETECTED", 
                       (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        else:
            print(f"✗ No chessboard detected")
            cv2.putText(display_image, "NO CHESSBOARD DETECTED", 
                       (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
        
        # Add progress info
        cv2.putText(display_image, f"Processing: {i+1}/{len(images)}", 
                   (10, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        cv2.putText(display_image, f"Valid images: {len(object_points)}", 
                   (10, 110), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        
        # Show the image
        cv2.imshow("Processing Images", display_image)
        cv2.waitKey(500)  # Show for 500ms
    
    cv2.destroyAllWindows()  # Close processing window
    
    if len(object_points) == 0:
        print("ERROR: No chessboard patterns detected!")
        return False
    
    print(f"\nCalibrating with {len(object_points)} images...")
    
    # Perform calibration
    ret, mtx, dist, rvecs, tvecs = cv2.calibrateCamera(
        object_points, image_points, gray.shape[::-1], None, None)
    
    print(f"Calibration completed with RMS error: {ret:.4f}")
    
    # Save results
    save_calibration_data(mtx, dist, rvecs, tvecs, ret)
    
    return True

def save_calibration_data(mtx, dist, rvecs, tvecs, rms_error):
    """
    Save calibration data in 3 formats
    """
    # 1. YAML format
    cv_file = cv2.FileStorage('calibration_chessboard.yaml', cv2.FILE_STORAGE_WRITE)
    cv_file.write('K', mtx)
    cv_file.write('D', dist)
    cv_file.release()
    
    # 2. IMAV detailed format
    with open('calib_IMAV.txt', 'w') as f:
        f.write("# Camera Calibration Results (IMAV Format)\n")
        f.write(f"# Generated on: {np.datetime64('now')}\n")
        f.write(f"# Chessboard size: {number_of_squares_X}x{number_of_squares_Y} squares\n")
        f.write(f"# Square size: {square_size} meters\n\n")
        
        f.write("Camera Matrix (K):\n")
        for row in mtx:
            f.write(" ".join([f"{val:.6f}" for val in row]) + "\n")
        
        f.write("\nDistortion Coefficients (D):\n")
        f.write(" ".join([f"{val:.6f}" for val in dist[0]]) + "\n")
        
        f.write(f"\nNumber of calibration images used: {len(rvecs)}\n")
        
        fx, fy = mtx[0, 0], mtx[1, 1]
        cx, cy = mtx[0, 2], mtx[1, 2]
        
        f.write(f"\nFocal lengths:\nfx = {fx:.6f} pixels\nfy = {fy:.6f} pixels\n")
        f.write(f"\nPrincipal point:\ncx = {cx:.6f} pixels\ncy = {cy:.6f} pixels\n")
        
        f.write("\nRotation Vectors (rvecs):\n")
        for i, rvec in enumerate(rvecs):
            f.write(f"Image {i+1}: " + " ".join([f"{val[0]:.6f}" for val in rvec]) + "\n")
        
        f.write("\nTranslation Vectors (tvecs):\n")
        for i, tvec in enumerate(tvecs):
            f.write(f"Image {i+1}: " + " ".join([f"{val[0]:.6f}" for val in tvec]) + "\n")
    
    # 3. KITTI format
    P = np.hstack([mtx, np.zeros((3, 1))])
    with open('calib.txt', 'w') as f:
        P_flat = P.flatten()
        f.write(" ".join([f"{val:.12e}" for val in P_flat]) + "\n")
    
    print("\nCalibration data saved:")
    print("- calibration_chessboard.yaml (OpenCV format)")
    print("- calib_IMAV.txt (detailed format)")
    print("- calib.txt (KITTI format)")
    
    print(f"\nCamera matrix:\n{mtx}")
    print(f"\nDistortion coefficients:\n{dist}")
    print(f"\nRMS error: {rms_error:.4f} pixels")

def main():
    print("Camera Calibration Tool")
    print("="*40)
    
    # Check if calibration images already exist
    existing_images = glob.glob('calibration_image_*.jpg')
    
    if existing_images:
        print(f"Found {len(existing_images)} existing calibration images")
        print("1. Use existing images")
        print("2. Capture new images (will overwrite existing)")
        
        choice = input("Choose option (1 or 2): ").strip()
        
        if choice == "1":
            print("Using existing images...")
            if process_images():
                print("Calibration completed successfully!")
            return
        elif choice == "2":
            print("Will capture new images...")
            # Remove existing images
            for img in existing_images:
                os.remove(img)
                print(f"Removed: {img}")
        else:
            print("Invalid choice. Exiting.")
            return
    
    # Step 1: Capture images
    if capture_images():
        # Step 2: Process images
        if process_images():
            print("Calibration completed successfully!")
    else:
        print("No images captured, exiting.")

if __name__ == '__main__':
    main()