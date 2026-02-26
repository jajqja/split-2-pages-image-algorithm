import cv2
import numpy as np
import os
from typing import Optional, Tuple

def preprocess(img: np.ndarray) -> np.ndarray:
    """Tạo mask nhị phân sạch từ ảnh gốc."""
    
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    mask = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                   cv2.THRESH_BINARY_INV, 21, 48)
    
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (15, 1))
    
    # Thực hiện phép nối ngang
    mask = cv2.dilate(mask, kernel)
    
    # Lọc nhiễu đốm nhỏ
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    clean_mask = np.zeros_like(mask)
    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area > 15: 
            cv2.drawContours(clean_mask, [cnt], -1, 255, -1)
    
    return clean_mask

def search_range(mask: np.ndarray) -> Tuple[int, int]:
    """Giới hạn vùng tìm kiếm quanh tâm nội dung thực tế."""
    coords = cv2.findNonZero(mask)
    if coords is None: 
        return 0, mask.shape[1]
    x, y, w, h = cv2.boundingRect(coords)
    
    center = x + (w // 2)
    margin = int(w * 0.07)
    return max(0, center - margin), min(mask.shape[1], center + margin)

def detect_valley(mask: np.ndarray, s_start: int, s_end: int) -> Optional[int]:
    """Tìm điểm chia tối ưu trong vùng thung lũng."""
    h, w = mask.shape[:2]
    roi = mask[:, s_start:s_end]
    v_sum = np.sum(roi, axis=0)
    smoothed = np.convolve(v_sum, np.ones(10)/10, mode='same')
    min_idx = np.argmin(smoothed)
    
    actual_density = v_sum[min_idx]
    
    max_allowed_density = h * 255 * 0.015
    if actual_density > max_allowed_density:
        print(f">>>>> Hủy: Vùng chia quá dày đặc (Mật độ: {actual_density/max_allowed_density:.2f}x ngưỡng cho phép)")
        return None
    
    split_x = s_start + min_idx
    return split_x
    
def find_split_line(img: np.ndarray, debug: bool = False) -> Optional[int]:
    # Kiểm tra tỉ lệ cơ bản
    h, w = img.shape[:2]

    if w < h * 0.9: # Nếu chiều rộng nhỏ hơn 90% chiều cao thì không thể là ảnh có 2 trang (ví dụ: ảnh A4)
        return None

    # Thực hiện các giai đoạn
    print(">>>> Giai đoạn 1: Tiền xử lý ảnh...")
    mask = preprocess(img)
    if debug:
        cv2.imwrite("debug/stage1_preprocess_image.png", mask)
        
    print(">>>> Giai đoạn 2: Tìm kiếm vùng thung lũng và điểm chia...")
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    start, end = search_range(gray)
    split_x = detect_valley(mask, start, end)

    # Lưu ảnh debug cuối cùng
    if debug:
        debug_img = img.copy()
        cv2.rectangle(debug_img, (start, 0), (end, h), (0, 255, 255), 2) # ROI
        if split_x:
            cv2.line(debug_img, (split_x, 0), (split_x, h), (0, 0, 255), 3) # Split line
        cv2.imwrite("debug/stage_final_decision.png", debug_img)

    return split_x


def split_image(image_bytes: bytes, debug: bool = False) -> Tuple[Optional[bytes], Optional[bytes]]:
    """Decode, split, and re-encode document image into two pages."""
    # Convert bytes to numpy array
    nparr = np.frombuffer(image_bytes, np.uint8)
    img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

    if img is None:
        return image_bytes, None

    split_x = find_split_line(img, debug)

    if split_x is None:
        return image_bytes, None

    # Slice image and encode back to bytes
    left_page = img[:, 0:split_x]
    right_page = img[:, split_x:]

    _, left_buffer = cv2.imencode(".png", left_page)
    _, right_buffer = cv2.imencode(".png", right_page)

    return left_buffer.tobytes(), right_buffer.tobytes()


if __name__ == "__main__":
    # Cấu hình đường dẫn
    output_dir = "results"
    from glob import glob 
    files = glob("examples/*.*")
    debug_mode = False
    
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)

    if debug_mode:
        debug_dir = "debug"
        if not os.path.exists(debug_dir):
            os.makedirs(debug_dir)
    for input_path in files:
        try:
            if not os.path.exists(input_path):
                print(f"Lỗi: Không tìm thấy file {input_path}")
            else:
                with open(input_path, "rb") as f:
                    image_bytes = f.read()

                base_name = os.path.basename(input_path).split('.')[0]

                print(f">>> Đang xử lý: {input_path}...")
                
                left_page_bytes, right_page_bytes = split_image(image_bytes, debug=debug_mode)

                if right_page_bytes is None:
                    print(">>> Kết quả: Thuật toán quyết định KHÔNG cắt (giữ nguyên gốc).")
                    with open(os.path.join(output_dir, f"{base_name}.png"), "wb") as f:
                        f.write(left_page_bytes)
                else:
                    print(">>> Kết quả: Đã cắt thành 2 trang thành công.")
                    with open(os.path.join(output_dir, f"{base_name}_left_page.png"), "wb") as f:
                        f.write(left_page_bytes)
                    with open(os.path.join(output_dir, f"{base_name}_right_page.png"), "wb") as f:
                        f.write(right_page_bytes)
                    
                print(f"Xong! Kiểm tra kết quả trong thư mục: {output_dir}")

        except Exception as e:
            print(f"Đã xảy ra lỗi hệ thống: {e}")

