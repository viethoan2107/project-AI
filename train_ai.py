import pandas as pd
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score
import joblib
import os

def train_and_evaluate_models():
    print("="*50)
    print("🚀 BẮT ĐẦU QUÁ TRÌNH HUẤN LUYỆN TRÍ TUỆ NHÂN TẠO")
    print("="*50)
    
    file_name = 'body_metrics_dataset.csv'
    
    # 1. KIỂM TRA TỒN TẠI VÀ NẠP DỮ LIỆU
    if not os.path.exists(file_name):
        print(f"❌ LỖI NGHIÊM TRỌNG: Không tìm thấy file dữ liệu '{file_name}'!")
        print("Vui lòng đảm bảo file CSV 250 mẫu đang nằm cùng thư mục với file code này.")
        return

    print(f"⏳ Đang nạp bộ dữ liệu '{file_name}'...")
    try:
        df = pd.read_csv(file_name, encoding='utf-8-sig')
        df.columns = df.columns.str.strip() # Dọn dẹp khoảng trắng ẩn trong tên cột
        print(f"✅ Đã nạp thành công {len(df)} mẫu dữ liệu.")
    except Exception as e:
        print(f"❌ Lỗi đọc file CSV: {e}")
        return

    # 2. ĐỊNH NGHĨA INPUT (X) VÀ OUTPUT (Y)
    print("\n🔍 Đang trích xuất Đặc trưng (Features) và Nhãn (Labels)...")
    features = ['Gioi_Tinh', 'Tuoi', 'BMI', 'WHtR', 'BFP', 'Ty_Le_Vai_Hong', 'Ty_Le_Eo_Hong']
    
    # Kiểm tra xem file có đủ 7 cột này không
    for col in features:
        if col not in df.columns:
            print(f"❌ LỖI: File CSV bị thiếu cột '{col}'. Vui lòng kiểm tra lại data!")
            return
            
    X = df[features]
    targets = {
        'model_status': 'Nhan_The_Trang',
        'model_shape': 'Nhan_Voc_Dang',
        'model_risk': 'Nhan_Rui_Ro',
        'model_special': 'Nhan_Truong_Hop_Dac_Biet'
    }

    # 3. HUẤN LUYỆN VÀ ĐÁNH GIÁ TỪNG MÔ HÌNH
    print("\n🧠 ĐANG HUẤN LUYỆN VÀ KIỂM ĐỊNH MÔ HÌNH (Decision Tree):")
    models = {}
    
    for model_name, target_col in targets.items():
        if target_col not in df.columns:
            print(f"⚠️ Cảnh báo: Không tìm thấy cột nhãn '{target_col}', bỏ qua huấn luyện {model_name}.")
            continue
            
        y = df[target_col]
        
        # Khởi tạo thuật toán Decision Tree
        # random_state=42: Cố định hạt giống ngẫu nhiên để kết quả luôn đồng nhất qua các lần chạy
        clf = DecisionTreeClassifier(random_state=42)
        
        # Cho AI học
        clf.fit(X, y)
        
        # Kiểm tra độ chính xác (AI tự làm bài test trên chính dữ liệu nó vừa học)
        y_pred = clf.predict(X)
        accuracy = accuracy_score(y, y_pred) * 100
        
        print(f"  👉 {model_name}.pkl (Dự đoán {target_col}): Độ chính xác đạt {accuracy:.2f}%")
        
        # Lưu mô hình vào bộ nhớ đệm
        models[model_name] = clf

    # 4. XUẤT MÔ HÌNH RA FILE
    print("\n💾 ĐANG XUẤT CÁC BỘ NÃO AI RA TỆP (.pkl)...")
    for name, model in models.items():
        joblib.dump(model, f"{name}.pkl")
        print(f"  ✔️ Đã lưu: {name}.pkl")

    print("="*50)
    print("🎯 BƯỚC 1: HUẤN LUYỆN HOÀN TẤT XUẤT SẮC!")
    print("Hệ thống đã sẵn sàng cho bước tích hợp vào Backend.")
    print("="*50)

if __name__ == "__main__":
    train_and_evaluate_models()