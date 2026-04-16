from flask import Flask, render_template, request
import json
import random
from pathlib import Path

import joblib
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent
TEMPLATE_DIR = BASE_DIR / "templates"
INDEX_TEMPLATE = "index.html"
RESULT_TEMPLATE = "result.html"

app = Flask(__name__, template_folder=str(TEMPLATE_DIR))

MODEL_FILES = {
    "status": "model_status.pkl",
    "shape": "model_shape.pkl",
    "risk": "model_risk.pkl",
    "special": "model_special.pkl",
}
ADVICE_FILE = "body_dataset.csv"
MEAL_PLAN_FILE = "meal_plans.json"

SHAPE_LABELS = {
    "Chu_Nhat": "Chữ nhật / cân đối",
    "Dong_Ho_Cat": "Đồng hồ cát",
    "Qua_Tao": "Quả táo",
    "Qua_Le": "Quả lê",
    "V_Shape": "Tam giác ngược (V-Shape)",
}

SPECIAL_LABELS = {
    "Khong": "Không phát hiện dấu hiệu đặc biệt",
    "False_Normal": "Mỡ ẩn / béo bụng tiềm ẩn",
    "Bodybuilder": "Thể trạng cơ bắp",
    "Skinny_Fat": "Gầy nhưng tỷ lệ mỡ cao",
    "Da_Chung_Hau_Sinh_Giam_Can": "Thể trạng cần phục hồi sau thay đổi cân nặng",
}

REQUIRED_MEAL_PLAN_KEYS = {"title", "goal", "principles", "days"}
REQUIRED_DAY_KEYS = {"day", "breakfast", "lunch", "snack", "dinner", "focus"}


# =========================
# Utility helpers
# =========================
def clean_string(value):
    if pd.isna(value):
        return ""
    return str(value).strip()


def safe_float(value, default=0.0):
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def parse_float_form(field_name: str, default: float = 0.0) -> float:
    raw = request.form.get(field_name, str(default))
    return safe_float(raw, default)


def load_csv(file_path: Path) -> pd.DataFrame:
    df = pd.read_csv(file_path, encoding="utf-8-sig")
    df.columns = df.columns.str.strip()

    for col in df.select_dtypes(include=["object"]).columns:
        df[col] = df[col].astype(str).str.strip()

    return df


def validate_template_files() -> None:
    if not TEMPLATE_DIR.exists():
        raise FileNotFoundError(f"Không tìm thấy thư mục templates: {TEMPLATE_DIR}")

    missing = []
    for template_name in (INDEX_TEMPLATE, RESULT_TEMPLATE):
        template_path = TEMPLATE_DIR / template_name
        if not template_path.exists():
            missing.append(template_name)

    if missing:
        raise FileNotFoundError(
            "Thiếu file template: " + ", ".join(missing) + f" trong {TEMPLATE_DIR}"
        )


def load_models():
    models = {}

    for key, filename in MODEL_FILES.items():
        full_path = BASE_DIR / filename
        if not full_path.exists():
            raise FileNotFoundError(f"Không tìm thấy file model: {filename}")
        models[key] = joblib.load(full_path)

    return models


def validate_advice_db(df: pd.DataFrame):
    required_cols = {"Loai", "Tag", "Noi_Dung"}
    missing = required_cols - set(df.columns)
    if missing:
        raise ValueError(f"body_dataset.csv đang thiếu cột: {', '.join(sorted(missing))}")


def load_weekly_plans():
    meal_plan_path = BASE_DIR / MEAL_PLAN_FILE
    if not meal_plan_path.exists():
        raise FileNotFoundError(f"Không tìm thấy file dữ liệu meal plan: {MEAL_PLAN_FILE}")

    with meal_plan_path.open("r", encoding="utf-8") as f:
        data = json.load(f)

    if not isinstance(data, dict) or not data:
        raise ValueError("meal_plans.json không hợp lệ hoặc đang rỗng")

    for plan_key, plan_value in data.items():
        if not isinstance(plan_value, dict):
            raise ValueError(f"meal_plans.json: nhóm '{plan_key}' không đúng định dạng object")

        missing_plan_keys = REQUIRED_MEAL_PLAN_KEYS - set(plan_value.keys())
        if missing_plan_keys:
            raise ValueError(
                f"meal_plans.json: nhóm '{plan_key}' thiếu khóa: {', '.join(sorted(missing_plan_keys))}"
            )

        if not isinstance(plan_value["principles"], list) or not plan_value["principles"]:
            raise ValueError(f"meal_plans.json: nhóm '{plan_key}' phải có principles là list không rỗng")

        if not isinstance(plan_value["days"], list) or not plan_value["days"]:
            raise ValueError(f"meal_plans.json: nhóm '{plan_key}' phải có days là list không rỗng")

        for i, day_item in enumerate(plan_value["days"], start=1):
            if not isinstance(day_item, dict):
                raise ValueError(f"meal_plans.json: ngày {i} của '{plan_key}' không đúng định dạng object")

            missing_day_keys = REQUIRED_DAY_KEYS - set(day_item.keys())
            if missing_day_keys:
                raise ValueError(
                    f"meal_plans.json: ngày {i} của '{plan_key}' thiếu khóa: {', '.join(sorted(missing_day_keys))}"
                )

    return data


def load_resources():
    print("⏳ Đang khởi động hệ thống AI...")
    validate_template_files()
    models = load_models()

    advice_path = BASE_DIR / ADVICE_FILE
    if not advice_path.exists():
        raise FileNotFoundError(f"Không tìm thấy file dữ liệu lời khuyên: {ADVICE_FILE}")

    advice_df = load_csv(advice_path)
    validate_advice_db(advice_df)

    meal_plans = load_weekly_plans()

    print("✅ Khởi động thành công: template, model, body_dataset.csv và meal_plans.json đã sẵn sàng")
    print(f"📁 Template folder: {app.template_folder}")
    return models, advice_df, meal_plans


def pick_advice(db: pd.DataFrame, loai: str, tag: str, n: int = 3):
    subset = db[
        (db["Loai"] == clean_string(loai)) &
        (db["Tag"] == clean_string(tag))
    ]

    if subset.empty:
        return []

    rows = subset["Noi_Dung"].dropna().tolist()
    rows = [clean_string(x) for x in rows if clean_string(x)]
    if not rows:
        return []

    sample_size = min(n, len(rows))
    return random.sample(rows, sample_size)


def format_points(items):
    if not items:
        return ""
    return "\n".join([f"{idx + 1}. {text}" for idx, text in enumerate(items)])


def get_long_term_tag(risk_label: str) -> str:
    risk_label = clean_string(risk_label)
    if risk_label in {"Cao", "Trung bình"}:
        return risk_label
    return "Chung"


def get_shape_display(shape_label: str) -> str:
    return SHAPE_LABELS.get(clean_string(shape_label), clean_string(shape_label))


def get_special_display(special_label: str) -> str:
    return SPECIAL_LABELS.get(clean_string(special_label), clean_string(special_label))


# =========================
# Model input and advice
# =========================
def build_input_features(gender, age, height_cm, weight, estimated_waist_cm, shoulder_hip_ratio, waist_hip_ratio):
    height_m = height_cm / 100.0 if height_cm > 0 else 0
    bmi = round(weight / (height_m ** 2), 2) if height_m > 0 else 0
    whtr = round(estimated_waist_cm / height_cm, 2) if height_cm > 0 else 0
    bfp = round((1.20 * bmi) + (0.23 * age) - (10.8 * gender) - 5.4, 2)

    input_df = pd.DataFrame(
        [[gender, age, bmi, whtr, bfp, shoulder_hip_ratio, waist_hip_ratio]],
        columns=[
            "Gioi_Tinh",
            "Tuoi",
            "BMI",
            "WHtR",
            "BFP",
            "Ty_Le_Vai_Hong",
            "Ty_Le_Eo_Hong",
        ],
    )

    return input_df, bmi, whtr, bfp


def build_advice_texts(advice_db, res_status, res_shape, res_risk, res_special):
    is_special_case = clean_string(res_special) != "Khong"

    if is_special_case:
        nutrition_items = pick_advice(advice_db, "Dinh_Duong", res_special, n=3)
        workout_items = pick_advice(advice_db, "Tap_Luyen", res_special, n=3)

        if not nutrition_items:
            nutrition_items = pick_advice(advice_db, "Dinh_Duong", res_status, n=3)
        if not workout_items:
            workout_items = pick_advice(advice_db, "Tap_Luyen", res_shape, n=3)

        display_status = f"{res_status} (Lưu ý: {SPECIAL_LABELS.get(res_special, res_special)})"
    else:
        nutrition_items = pick_advice(advice_db, "Dinh_Duong", res_status, n=3)
        workout_items = pick_advice(advice_db, "Tap_Luyen", res_shape, n=3)
        display_status = res_status

    long_term_tag = get_long_term_tag(res_risk)
    long_term_items = pick_advice(advice_db, "Dai_Han", long_term_tag, n=2)
    if not long_term_items and long_term_tag != "Chung":
        long_term_items = pick_advice(advice_db, "Dai_Han", "Chung", n=2)

    nutrition_text = format_points(nutrition_items)
    workout_text = format_points(workout_items)

    if long_term_items:
        long_term_text = format_points(long_term_items)
        if workout_text:
            workout_text = f"{workout_text}\nLưu ý dài hạn:\n{long_term_text}"
        else:
            workout_text = f"Lưu ý dài hạn:\n{long_term_text}"

    if not nutrition_text:
        nutrition_text = (
            f"Hệ thống chưa có đủ dữ liệu dinh dưỡng cho nhãn {res_status}. "
            "Hãy ưu tiên ăn uống cân bằng, đủ đạm, rau xanh và kiểm soát tổng năng lượng."
        )

    if not workout_text:
        workout_text = (
            f"Hệ thống chưa có đủ dữ liệu tập luyện cho nhãn {res_shape}. "
            "Hãy duy trì vận động đều đặn 3-5 buổi/tuần và theo dõi phản ứng cơ thể."
        )

    return display_status, nutrition_text, workout_text, is_special_case


# =========================
# Doctor-like assessment
# =========================
def assess_bfp(gender: int, bfp: float) -> str:
    if gender == 1:
        if bfp < 10:
            return "tỷ lệ mỡ cơ thể đang khá thấp"
        if bfp < 20:
            return "tỷ lệ mỡ cơ thể đang ở vùng tương đối ổn"
        if bfp < 25:
            return "mỡ cơ thể hơi cao"
        return "mỡ cơ thể ở mức cao"

    if bfp < 18:
        return "tỷ lệ mỡ cơ thể đang khá thấp"
    if bfp < 28:
        return "tỷ lệ mỡ cơ thể đang ở vùng tương đối ổn"
    if bfp < 33:
        return "mỡ cơ thể hơi cao"
    return "mỡ cơ thể ở mức cao"


def assess_whtr(whtr: float) -> str:
    if whtr < 0.5:
        return "vòng eo so với chiều cao đang ở vùng tương đối an toàn"
    if whtr < 0.6:
        return "vòng eo đã bắt đầu tăng và nên theo dõi kỹ hơn"
    return "mỡ vùng bụng đang ở mức cần ưu tiên cải thiện"


def assess_image_distribution(gender: int, shape_label: str, waist_hip_ratio: float, shoulder_hip_ratio: float):
    shape_display = get_shape_display(shape_label)
    central_cutoff = 0.90 if gender == 1 else 0.85
    caution_cutoff = central_cutoff - 0.05

    if waist_hip_ratio >= central_cutoff:
        waist_comment = "mỡ đang có xu hướng tập trung quanh vùng eo/bụng"
    elif waist_hip_ratio >= caution_cutoff:
        waist_comment = "vùng eo chưa quá lớn nhưng đã có dấu hiệu tích mỡ nhẹ"
    else:
        waist_comment = "vùng eo nhìn khá gọn so với phần hông"

    if shoulder_hip_ratio >= 1.2:
        upper_comment = "phần thân trên nổi trội hơn phần hông"
    elif shoulder_hip_ratio < 0.92:
        upper_comment = "phần hông nổi trội hơn vai"
    else:
        upper_comment = "vai và hông tương đối cân"

    return (
        f"Từ hình ảnh camera, cơ thể đang nghiêng về dáng {shape_display}. "
        f"Tỷ lệ vai/hông {shoulder_hip_ratio:.2f} cho thấy {upper_comment}; "
        f"tỷ lệ eo/hông {waist_hip_ratio:.2f} gợi ý {waist_comment}."
    )


def build_consistency_message(status_label, risk_label, special_label, bmi, whtr, waist_hip_ratio):
    status_label = clean_string(status_label)
    special_label = clean_string(special_label)

    if special_label == "False_Normal":
        return (
            "Điểm cần lưu ý là cân nặng có thể chưa làm bạn trông quá thừa cân, "
            "nhưng số đo vòng eo và hình ảnh lại gợi ý mỡ tích tụ ở vùng trung tâm cơ thể. "
            "Đây là kiểu trường hợp dễ bị chủ quan nếu chỉ nhìn vào cân nặng."
        )

    if special_label == "Bodybuilder":
        return (
            "BMI có thể bị đẩy lên cao do khối cơ, nên trong trường hợp này cần ưu tiên nhìn thêm "
            "vòng eo, tỷ lệ mỡ và cảm nhận vận động thay vì đánh giá chỉ qua cân nặng."
        )

    if status_label == "Bình thường" and (risk_label in {"Cao", "Trung bình"} or whtr >= 0.5 or waist_hip_ratio >= 0.9):
        return (
            "Tổng thể bạn có thể vẫn nằm trong vùng cân nặng chưa quá xấu, "
            "nhưng phân bố mỡ chưa thật sự tối ưu. Trọng tâm hiện tại không phải giảm cân mạnh, "
            "mà là siết nhẹ vòng eo và cải thiện chất lượng cơ thể."
        )

    if status_label in {"Thừa cân", "Béo phì"} and whtr < 0.5 and waist_hip_ratio < 0.85:
        return (
            "Cân nặng hiện tại đang cao hơn mức nên có, nhưng ảnh cho thấy mỡ chưa dồn quá mạnh vào bụng. "
            "Bạn có thể đi theo hướng giảm chậm, bền và bảo toàn cơ thay vì siết quá gắt."
        )

    if status_label == "Thiếu cân" and bmi < 18.5:
        return (
            "Hiện tại ưu tiên chính nên là phục hồi thể lực và tăng cân lành mạnh. "
            "Việc tăng cơ nhẹ và ăn đủ chất sẽ quan trọng hơn việc chỉ cố tăng số ký."
        )

    return (
        "Kết quả từ chỉ số và hình ảnh nhìn chung khá đồng nhất. "
        "Bạn nên tập trung vào việc duy trì nhịp sinh hoạt ổn định và cải thiện dần từng bước thay vì thay đổi cực đoan."
    )


def build_priority_actions(status_label, risk_label, special_label, bmi, whtr, bfp, estimated_waist_cm):
    priorities = []

    if special_label == "False_Normal":
        priorities.extend([
            "Ưu tiên giảm mỡ vùng bụng bằng cách giữ bữa ăn sạch hơn và tăng vận động sau ăn.",
            "Tập trung vào đạm đủ, ngủ đủ và 2-3 buổi sức mạnh mỗi tuần để tái cấu trúc cơ thể.",
        ])
    elif special_label == "Bodybuilder":
        priorities.extend([
            "Theo dõi vòng eo và cảm giác vận động thay vì quá ám ảnh với BMI.",
            "Duy trì lượng đạm ổn định và kiểm soát ngày nghỉ để tránh tăng mỡ ngoài ý muốn.",
        ])
    elif status_label == "Thiếu cân":
        priorities.extend([
            "Tăng năng lượng ăn vào một cách từ từ, không bỏ bữa và ưu tiên món dễ tiêu.",
            "Kết hợp tập sức mạnh nhẹ để tăng cân theo hướng có cơ, không chỉ tăng mỡ.",
        ])
    elif status_label == "Bình thường":
        priorities.extend([
            "Giữ nhịp 3 bữa chính đều, hạn chế bỏ bữa rồi ăn bù vào tối muộn.",
            "Duy trì vận động 4-5 ngày/tuần để ổn định mỡ nội tạng và sức bền.",
        ])
    elif status_label == "Thừa cân":
        priorities.extend([
            "Giảm nhẹ tổng năng lượng ăn vào nhưng vẫn giữ đủ đạm và rau trong mỗi bữa.",
            "Ưu tiên đi bộ nhanh, tập sức mạnh cơ bản và cắt bớt đồ ngọt lỏng.",
        ])
    else:
        priorities.extend([
            "Bắt đầu bằng mục tiêu nhỏ và bền: ăn đúng giờ, đi bộ hằng ngày, ngủ sớm hơn.",
            "Không nên nhịn ăn cực đoan; mục tiêu đầu tiên là giảm mỡ từ từ và cải thiện chỉ số eo.",
        ])

    if whtr >= 0.5:
        priorities.append("Vòng eo hiện cần được theo dõi định kỳ vì đây là dấu hiệu liên quan đến nguy cơ chuyển hóa.")
    if bfp > 25:
        priorities.append("Tỷ lệ mỡ cơ thể đang khá cao, nên ưu tiên tăng chất lượng bữa ăn hơn là chỉ nhìn vào cân nặng.")
    if estimated_waist_cm > 0:
        priorities.append(
            f"Nên đo lại vòng eo thật ngoài đời mỗi 2-3 tuần để đối chiếu với số camera ước lượng ({estimated_waist_cm:.1f} cm)."
        )
    if risk_label == "Cao":
        priorities.append(
            "Mức rủi ro hiện tại ở nhóm cao, nên tái đánh giá sớm hơn nếu bạn thấy mệt, khó ngủ hoặc tăng mỡ bụng nhanh."
        )

    deduped = []
    for item in priorities:
        if item not in deduped:
            deduped.append(item)
    return deduped[:5]


def calculate_bmr_tdee(gender, age, height_cm, weight):
    if gender == 1:
        bmr = 10 * weight + 6.25 * height_cm - 5 * age + 5
    else:
        bmr = 10 * weight + 6.25 * height_cm - 5 * age - 161
    tdee = bmr * 1.35
    return round(bmr), round(tdee)


def build_calorie_target(status_label, special_label, tdee, gender):
    floor = 1600 if gender == 1 else 1400

    if clean_string(special_label) == "Bodybuilder":
        return f"Duy trì quanh mức {max(floor, tdee - 50)} - {tdee + 150} kcal/ngày để giữ cơ và hạn chế tăng mỡ."
    if clean_string(special_label) == "False_Normal":
        low = max(floor, tdee - 250)
        high = max(low + 100, tdee - 100)
        return f"Đi theo mức {low} - {high} kcal/ngày, ưu tiên siết mỡ nhẹ nhưng vẫn giữ cơ."
    if status_label == "Thiếu cân":
        return f"Tăng dần lên khoảng {tdee + 200} - {tdee + 350} kcal/ngày để tăng cân an toàn."
    if status_label == "Bình thường":
        return f"Duy trì quanh mức {max(floor, tdee - 50)} - {tdee + 100} kcal/ngày để giữ cân và ổn định mỡ."
    if status_label == "Thừa cân":
        low = max(floor, tdee - 350)
        high = max(low + 100, tdee - 200)
        return f"Giảm nhẹ còn khoảng {low} - {high} kcal/ngày, không cần cắt quá sâu."
    low = max(floor, tdee - 450)
    high = max(low + 100, tdee - 250)
    return f"Giảm từ từ về khoảng {low} - {high} kcal/ngày, ưu tiên bền vững hơn là giảm sốc."


def get_plan_key(status_label, special_label):
    special_label = clean_string(special_label)
    if special_label == "False_Normal":
        return "false_normal"
    if special_label == "Bodybuilder":
        return "bodybuilder"

    mapping = {
        "Thiếu cân": "underweight",
        "Bình thường": "normal",
        "Thừa cân": "overweight",
        "Béo phì": "obesity",
    }
    return mapping.get(clean_string(status_label), "normal")


def build_weekly_meal_plan(status_label, special_label, tdee, gender):
    plan_key = get_plan_key(status_label, special_label)
    plan = MEAL_PLANS.get(plan_key, MEAL_PLANS["normal"])

    return {
        "title": plan["title"],
        "goal": plan["goal"],
        "calories": build_calorie_target(status_label, special_label, tdee, gender),
        "principles": plan["principles"],
        "days": plan["days"],
        "feasibility_note": (
            "Đây là lịch tham khảo theo hướng dễ áp dụng với bữa ăn Việt hằng ngày. "
            "Bạn có thể đổi món tương đương miễn là vẫn giữ cấu trúc: đủ đạm, nhiều rau, tinh bột vừa phải."
        ),
    }


def build_doctor_assessment(
    gender,
    age,
    height_cm,
    weight,
    bmi,
    whtr,
    bfp,
    estimated_waist_cm,
    res_status,
    res_shape,
    res_risk,
    res_special,
    shoulder_hip_ratio,
    waist_hip_ratio,
):
    bmr, tdee = calculate_bmr_tdee(gender, age, height_cm, weight)
    shape_display = get_shape_display(res_shape)
    special_display = get_special_display(res_special)

    numeric_summary = (
        f"Dựa trên chiều cao {height_cm:.0f} cm, cân nặng {weight:.1f} kg và tuổi {age:.0f}, "
        f"BMI của bạn là {bmi:.2f}. Chỉ số này cho thấy bạn đang ở nhóm {clean_string(res_status).lower()}. "
        f"WHtR ở mức {whtr:.2f} nghĩa là {assess_whtr(whtr)}, còn BFP khoảng {bfp:.1f}% cho thấy {assess_bfp(gender, bfp)}."
    )

    image_summary = assess_image_distribution(gender, res_shape, waist_hip_ratio, shoulder_hip_ratio)

    if estimated_waist_cm > 0:
        image_summary += (
            f" Camera hiện ước lượng vòng eo khoảng {estimated_waist_cm:.1f} cm để bạn tiện đối chiếu lại bằng số đo thực tế."
        )

    consistency_summary = build_consistency_message(
        res_status, res_risk, res_special, bmi, whtr, waist_hip_ratio
    )

    conclusion = (
        f"Tổng hợp lại, hệ thống đang đánh giá bạn thuộc nhóm vóc dáng {shape_display} với mức rủi ro {clean_string(res_risk).lower()}. "
        f"{'Có phát hiện thêm yếu tố đặc biệt: ' + special_display + '. ' if clean_string(res_special) != 'Khong' else ''}"
        "Đây là nhận định định hướng chăm sóc sức khỏe, không thay thế chẩn đoán y khoa trực tiếp."
    )

    priorities = build_priority_actions(
        res_status, res_risk, res_special, bmi, whtr, bfp, estimated_waist_cm
    )

    return {
        "numeric_summary": numeric_summary,
        "image_summary": image_summary,
        "consistency_summary": consistency_summary,
        "conclusion": conclusion,
        "priorities": priorities,
        "bmr": bmr,
        "tdee": tdee,
    }


# =========================
# Startup
# =========================
try:
    AI_MODELS, ADVICE_DB, MEAL_PLANS = load_resources()
    STARTUP_ERROR = None
except Exception as e:
    AI_MODELS = None
    ADVICE_DB = None
    MEAL_PLANS = {}
    STARTUP_ERROR = str(e)
    print(f"❌ LỖI KHỞI ĐỘNG: {STARTUP_ERROR}")


# =========================
# Routes
# =========================
@app.route("/")
def index():
    if STARTUP_ERROR:
        return (
            "<h3>Hệ thống chưa sẵn sàng.</h3>"
            f"<p style='color:red;'>{STARTUP_ERROR}</p>"
        )
    return render_template(INDEX_TEMPLATE)


@app.route("/analyze", methods=["POST"])
def analyze():
    if STARTUP_ERROR or AI_MODELS is None or ADVICE_DB is None:
        return (
            "<h3>Hệ thống chưa sẵn sàng.</h3>"
            f"<p style='color:red;'>{STARTUP_ERROR or 'Không rõ lỗi khởi động.'}</p>"
        )

    try:
        gender = int(parse_float_form("gender", 0))
        age = parse_float_form("age", 0)
        height_cm = parse_float_form("height", 0)
        weight = parse_float_form("weight", 0)

        estimated_waist_cm = parse_float_form("estimated_waist_cm", 0)
        shoulder_hip_ratio = parse_float_form("shoulder_hip_ratio", 0)
        waist_hip_ratio = parse_float_form("waist_hip_ratio", 0)
        front_waist_width_cm = parse_float_form("front_waist_width_cm", 0)
        side_waist_depth_cm = parse_float_form("side_waist_depth_cm", 0)

        if height_cm <= 0 or weight <= 0:
            return (
                "<h3>Dữ liệu đầu vào chưa hợp lệ.</h3>"
                "<p style='color:red;'>Chiều cao và cân nặng phải lớn hơn 0.</p>"
            )

        if estimated_waist_cm <= 0 or shoulder_hip_ratio <= 0 or waist_hip_ratio <= 0:
            return (
                "<h3>Dữ liệu quét từ camera chưa hợp lệ.</h3>"
                "<p style='color:red;'>Vui lòng chụp đủ 2 tư thế và đứng đúng khung hình.</p>"
            )

        input_features, bmi, whtr, bfp = build_input_features(
            gender,
            age,
            height_cm,
            weight,
            estimated_waist_cm,
            shoulder_hip_ratio,
            waist_hip_ratio,
        )

        res_status = clean_string(AI_MODELS["status"].predict(input_features)[0])
        res_shape = clean_string(AI_MODELS["shape"].predict(input_features)[0])
        res_risk = clean_string(AI_MODELS["risk"].predict(input_features)[0])
        res_special = clean_string(AI_MODELS["special"].predict(input_features)[0])

        if bmi < 18.5 and res_shape in ["Qua_Tao", "Qua_Le"] and res_special == "Khong":
            res_shape = "Chu_Nhat"

        display_status, nutrition_text, workout_text, is_special_case = build_advice_texts(
            ADVICE_DB, res_status, res_shape, res_risk, res_special
        )

        doctor_report = build_doctor_assessment(
            gender=gender,
            age=age,
            height_cm=height_cm,
            weight=weight,
            bmi=bmi,
            whtr=whtr,
            bfp=bfp,
            estimated_waist_cm=estimated_waist_cm,
            res_status=res_status,
            res_shape=res_shape,
            res_risk=res_risk,
            res_special=res_special,
            shoulder_hip_ratio=shoulder_hip_ratio,
            waist_hip_ratio=waist_hip_ratio,
        )

        meal_plan = build_weekly_meal_plan(
            status_label=res_status,
            special_label=res_special,
            tdee=doctor_report["tdee"],
            gender=gender,
        )

        return render_template(
            RESULT_TEMPLATE,
            status=display_status,
            shape=res_shape,
            shape_display=get_shape_display(res_shape),
            special_display=get_special_display(res_special),
            risk=res_risk,
            bmi=f"{bmi:.2f}",
            whtr=f"{whtr:.2f}",
            bfp=f"{bfp:.1f}",
            bmr=doctor_report["bmr"],
            tdee=doctor_report["tdee"],
            estimated_waist_cm=f"{estimated_waist_cm:.1f}",
            front_waist_width_cm=f"{front_waist_width_cm:.1f}" if front_waist_width_cm > 0 else "--",
            side_waist_depth_cm=f"{side_waist_depth_cm:.1f}" if side_waist_depth_cm > 0 else "--",
            shoulder_hip_ratio=f"{shoulder_hip_ratio:.2f}",
            waist_hip_ratio=f"{waist_hip_ratio:.2f}",
            nutrition=nutrition_text,
            workout=workout_text,
            is_special=is_special_case,
            doctor_report=doctor_report,
            meal_plan=meal_plan,
        )

    except Exception as e:
        return (
            "<h3>Hệ thống gặp lỗi trong quá trình phân tích:</h3>"
            f"<p style='color:red;'>{str(e)}</p>"
        )


if __name__ == "__main__":
    app.run(debug=True)
