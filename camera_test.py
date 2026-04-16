import cv2
import mediapipe as mp

# Khởi tạo thư viện MediaPipe Pose để nhận diện cơ thể
mp_pose = mp.solutions.pose
pose = mp_pose.Pose()
mp_draw = mp.solutions.drawing_utils

# Bật Camera (số 0 thường là camera mặc định của máy tính/laptop)
cap = cv2.VideoCapture(0)

print("Đang mở Camera... Bấm phím 'q' trên bàn phím để thoát.")

while True:
    # Đọc từng khung hình từ camera
    ret, frame = cap.read()
    if not ret:
        print("Không thể kết nối với Camera!")
        break

    # OpenCV dùng hệ màu BGR, trong khi MediaPipe dùng RGB nên cần chuyển đổi
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    
    # Đưa khung hình cho AI phân tích tư thế
    results = pose.process(rgb_frame)

    # Nếu AI phát hiện ra người, tiến hành vẽ các điểm neo và đường nối
    if results.pose_landmarks:
        mp_draw.draw_landmarks(
            frame, 
            results.pose_landmarks, 
            mp_pose.POSE_CONNECTIONS,
            mp_draw.DrawingSpec(color=(0, 255, 0), thickness=2, circle_radius=2), # Màu điểm xanh lá
            mp_draw.DrawingSpec(color=(0, 0, 255), thickness=2, circle_radius=2)  # Màu đường nối đỏ
        )

        # --- PHẦN TRÍCH XUẤT TỶ LỆ VAI VÀ HÔNG ---
        landmarks = results.pose_landmarks.landmark
        
        # Lấy tọa độ X của 2 vai (Điểm số 11 và 12 trong MediaPipe)
        vai_trai = landmarks[mp_pose.PoseLandmark.LEFT_SHOULDER.value].x
        vai_phai = landmarks[mp_pose.PoseLandmark.RIGHT_SHOULDER.value].x
        khoang_cach_vai = abs(vai_trai - vai_phai)
        
        # Lấy tọa độ X của 2 hông (Điểm số 23 và 24)
        hong_trai = landmarks[mp_pose.PoseLandmark.LEFT_HIP.value].x
        hong_phai = landmarks[mp_pose.PoseLandmark.RIGHT_HIP.value].x
        khoang_cach_hong = abs(hong_trai - hong_phai)

        # Tránh chia cho 0 nếu chưa nhận diện rõ phần hông
        if khoang_cach_hong > 0:
            ty_le_vai_hong = round(khoang_cach_vai / khoang_cach_hong, 2)
            
            # Hiển thị tỷ lệ trực tiếp lên màn hình Camera
            cv2.putText(frame, f"Ty le Vai/Hong: {ty_le_vai_hong}", (20, 50), 
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 0, 0), 2)

    # Hiển thị khung hình lên màn hình
    cv2.imshow("Module 2: Nhan Dien Tu The - Du An AI", frame)

    # Lệnh chờ: Nếu người dùng bấm phím 'q' thì sẽ thoát vòng lặp
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Dọn dẹp và tắt camera khi kết thúc
cap.release()
cv2.destroyAllWindows()