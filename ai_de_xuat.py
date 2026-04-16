def phan_loai_voc_dang_chuan(ty_le_vai_hong, ty_le_eo_hong):
    """Phân loại 5 vóc dáng chuẩn dựa trên Tỷ lệ Vai/Hông và Eo/Hông"""
    if ty_le_vai_hong >= 1.2:
        return "Dáng Tam giác ngược (V-Shape)"
    elif ty_le_vai_hong < 0.9:
        return "Dáng Quả lê (Pear)"
    else: 
        if ty_le_eo_hong < 0.8:
            return "Dáng Đồng hồ cát (Hourglass)"
        elif ty_le_eo_hong > 0.9:
            return "Dáng Quả táo (Apple)"
        else:
            return "Dáng Chữ nhật / Cân đối (Rectangle)"

# Demo chạy thử thuật toán offline
print("=== DEMO THUẬT TOÁN ĐỊNH DẠNG VÓC DÁNG ===")
print("Người 1:", phan_loai_voc_dang_chuan(1.3, 0.85)) # Trả về V-Shape
print("Người 2:", phan_loai_voc_dang_chuan(1.0, 0.75)) # Trả về Đồng hồ cát
print("Người 3:", phan_loai_voc_dang_chuan(1.0, 0.95)) # Trả về Quả táo