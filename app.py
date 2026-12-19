import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_absolute_error

# ==========================================
# 1. CẤU HÌNH TRANG
# ==========================================
st.set_page_config(
    page_title="Chỉ số VĐV Cầu lông Đơn nam",
    page_icon="🏸",
    layout="wide"
)

# ==========================================
# 2. DỮ LIỆU GỐC (16 BẢN GHI)
# ==========================================
@st.cache_data
def load_data():
    df_toc_do = pd.DataFrame({
        "Loại cú đánh": ["Smash đỉnh (Top 10)", "Smash trung bình", "Phông cầu (Clear)"],
        "Tốc độ (km/h)": [400, 325, 195]
    })

    df_quang_duong = pd.DataFrame({
        "Thể thức": ["Trận 2 set nhanh", "Trận 2 set căng", "Trận 3 set tiêu chuẩn"],
        "Quãng đường (km)": [3.2, 4.5, 6.0]
    })

    df_ky_luc = pd.DataFrame({
        "Vận động viên / Mốc": [
            "Satwiksairaj Rankireddy",
            "Tan Boon Heong",
            "Mads Pieler Kolding",
            "Giao bóng Tennis nhanh nhất"
        ],
        "Tốc độ (km/h)": [565, 493, 456, 263]
    })

    df_dien_bien = pd.DataFrame({
        "Giai đoạn": [
            "Đầu Set 1", "Cuối Set 1",
            "Đầu Set 2", "Cuối Set 2",
            "Đầu Set 3", "Cuối Set 3"
        ],
        "Phút thi đấu": [10, 25, 40, 55, 65, 75],
        "Nhịp tim (bpm)": [148, 165, 162, 178, 175, 188],
        "Cường độ rally (điểm/phút)": [6.5, 8.0, 7.8, 9.2, 8.8, 10.2],
        "Quãng đường tích lũy (km)": [0.78, 1.97, 3.16, 4.35, 5.15, 5.96]
    })

    # Làm sạch dữ liệu mẫu cho mô hình
    df_dien_bien = df_dien_bien.drop_duplicates().dropna().copy()
    return df_toc_do, df_quang_duong, df_ky_luc, df_dien_bien

df_toc_do, df_quang_duong, df_ky_luc, df_dien_bien = load_data()

# ==========================================
# 3. HUẤN LUYỆN MÔ HÌNH HỒI QUY (67/33 SPLIT)
# ==========================================
X = df_dien_bien[["Phút thi đấu"]]
y = df_dien_bien["Quãng đường tích lũy (km)"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.33, random_state=42
)

model = LinearRegression()
model.fit(X_train, y_train)
y_pred_test = model.predict(X_test)

r2 = r2_score(y_test, y_pred_test)
mae = mean_absolute_error(y_test, y_pred_test)
coef = model.coef_[0]
intercept = model.intercept_

# ==========================================
# 4. THANH ĐIỀU HƯỚNG (SIDEBAR)
# ==========================================
st.sidebar.title("🏸 Điều hướng")
page = st.sidebar.radio(
    "Chọn mục muốn xem:",
    [
        "🏠 Tổng quan",
        "⚡ Tốc độ & Kỷ lục",
        "📈 Diễn biến 3 set",
        "🤖 Dự đoán hồi quy",
        "🧠 Tâm lý Match Point",
        "📚 Nguồn dữ liệu"
    ]
)

st.sidebar.markdown("---")
st.sidebar.caption("Dự án: Chỉ số VĐV Cầu lông Đơn nam\nCông cụ: Python • Pandas • Scikit-learn • Streamlit")

# ==========================================
# 5. NỘI DUNG TỪNG TRANG
# ==========================================
if page == "🏠 Tổng quan":
    st.title("🏸 Chỉ số Vận động viên Cầu lông Đơn nam")
    st.markdown(
        "Dashboard tổng hợp số liệu định lượng về **tốc độ**, **thể lực**, "
        "mô hình **dự đoán quãng đường di chuyển** và góc nhìn **tâm lý thi đấu ở Match Point**."
    )

    st.subheader("Chỉ số nổi bật")
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Smash trung bình", "325 km/h", "BWF Tour")
    col2.metric("Smash đỉnh", "400+ km/h", "Top 10")
    col3.metric("Quãng đường 3 set", "6.0 km", "Trung bình trận")
    col4.metric("Nhịp tim thi đấu", "170–190 bpm", "Cường độ cao")

    st.markdown("---")
    st.subheader("Mục tiêu phân tích")
    st.markdown("""
    - **Tốc độ & kỷ lục:** So sánh các cú đánh cơ bản và đối chiếu kỷ lục cầu lông với giao bóng tennis.
    - **Thể lực trận 3 set:** Theo dõi biến thiên nhịp tim, cường độ rally và quãng đường tích lũy qua 6 giai đoạn.
    - **Dự đoán hồi quy:** Ước lượng quãng đường di chuyển (km) theo thời gian thi đấu (phút) bằng `LinearRegression`.
    - **Chiến thuật tâm lý:** Gợi ý cách giữ vững bản lĩnh khi đối mặt điểm số quyết định (*Match Point*).
    """)

elif page == "⚡ Tốc độ & Kỷ lục":
    st.header("⚡ Tốc độ cú đánh & Kỷ lục thế giới")

    c1, c2 = st.columns(2)
    with c1:
        st.subheader("Tốc độ các loại cú đánh (km/h)")
        fig1, ax1 = plt.subplots(figsize=(6, 4))
        bars = ax1.bar(df_toc_do["Loại cú đánh"], df_toc_do["Tốc độ (km/h)"], color=["#10b981", "#3b82f6", "#64748b"])
        ax1.set_ylabel("km/h")
        ax1.bar_label(bars, padding=3)
        ax1.set_ylim(0, 480)
        plt.xticks(rotation=10)
        st.pyplot(fig1)

    with c2:
        st.subheader("Quãng đường theo thể thức trận (km)")
        fig2, ax2 = plt.subplots(figsize=(6, 4))
        bars2 = ax2.bar(df_quang_duong["Thể thức"], df_quang_duong["Quãng đường (km)"], color=["#94a3b8", "#38bdf8", "#0ea5e9"])
        ax2.set_ylabel("km")
        ax2.bar_label(bars2, padding=3)
        ax2.set_ylim(0, 7.2)
        plt.xticks(rotation=10)
        st.pyplot(fig2)

    st.markdown("---")
    st.subheader("So sánh kỷ lục đập cầu thực tế & Giao bóng Tennis (km/h)")
    fig3, ax3 = plt.subplots(figsize=(9, 4))
    colors = ["#ef4444", "#f97316", "#eab308", "#64748b"]
    bars3 = ax3.bar(df_ky_luc["Vận động viên / Mốc"], df_ky_luc["Tốc độ (km/h)"], color=colors)
    ax3.set_ylabel("km/h")
    ax3.bar_label(bars3, padding=3)
    ax3.set_ylim(0, 650)
    plt.xticks(rotation=8)
    st.pyplot(fig3)
    st.dataframe(df_ky_luc, use_container_width=True)

elif page == "📈 Diễn biến 3 set":
    st.header("📈 Diễn biến thể lực trận đấu 3 set")

    options = st.multiselect(
        "Chọn chỉ số muốn hiển thị trên biểu đồ đường:",
        ["Nhịp tim (bpm)", "Cường độ rally (điểm/phút)"],
        default=["Nhịp tim (bpm)", "Cường độ rally (điểm/phút)"]
    )

    if options:
        chart_df = df_dien_bien.set_index("Giai đoạn")[options]
        st.line_chart(chart_df)
    else:
        st.info("Hãy chọn ít nhất 1 chỉ số để hiển thị.")

    st.subheader("Quãng đường tích lũy qua từng giai đoạn (km)")
    area_df = df_dien_bien.set_index("Giai đoạn")[["Quãng đường tích lũy (km)"]]
    st.area_chart(area_df)

    with st.expander("Xem bảng dữ liệu chi tiết (6 bản ghi)"):
        st.dataframe(df_dien_bien, use_container_width=True)

elif page == "🤖 Dự đoán hồi quy":
    st.header("🤖 Dự đoán quãng đường bằng Linear Regression")

    st.markdown(f"""
    - **Tỷ lệ chia dữ liệu:** 67% Train (4 bản ghi) – 33% Test (2 bản ghi)
    - **Phương trình hồi quy:** `y = {coef:.4f}x + ({intercept:.4f})`
    - **Độ phù hợp ($R^2$ trên tập test):** `{r2:.4f}` | **MAE:** `{mae:.4f} km`
    """)

    minutes = st.slider("Kéo chọn thời gian thi đấu (phút):", min_value=5, max_value=120, value=60, step=1)
    pred_km = model.predict(pd.DataFrame({"Phút thi đấu": [minutes]}))[0]
    st.success(f"Ước lượng quãng đường di chuyển sau **{minutes} phút**: **{pred_km:.2f} km**")

    # Vẽ biểu đồ phân tán + đường hồi quy
    fig4, ax4 = plt.subplots(figsize=(8, 4.5))
    ax4.scatter(X, y, color="#2563eb", s=80, label="Dữ liệu thực tế (6 mốc)")
    x_line = np.linspace(0, 120, 100).reshape(-1, 1)
    y_line = model.predict(pd.DataFrame(x_line, columns=["Phút thi đấu"]))
    ax4.plot(x_line, y_line, color="#ef4444", linewidth=2, label="Đường hồi quy tuyến tính")
    ax4.scatter([minutes], [pred_km], color="#10b981", s=130, zorder=5, label=f"Dự đoán ({minutes} phút)")
    ax4.set_xlabel("Phút thi đấu")
    ax4.set_ylabel("Quãng đường tích lũy (km)")
    ax4.legend()
    ax4.grid(True, linestyle="--", alpha=0.5)
    st.pyplot(fig4)

    st.caption("Lưu ý: Do mẫu dữ liệu diễn biến chỉ gồm 6 mốc tham chiếu nên mô hình dùng để minh họa xu hướng tuyến tính.")

elif page == "🧠 Tâm lý Match Point":
    st.header("🧠 Phân tích tâm lý & Chiến thuật Match Point")

    choice = st.radio(
        "Chọn yếu tố tâm lý muốn phân tích:",
        [
            "Tư duy từng điểm một",
            "Tái thiết lập nhịp thở",
            "Chấp nhận rủi ro có tính toán"
        ]
    )

    if choice == "Tư duy từng điểm một":
        st.info(
            "**Nguyên tắc:** Quên tỷ số tổng thể và chỉ tập trung vào pha cầu hiện tại.\n\n"
            "**Hành động trên sân:** Đưa ra mục tiêu nhỏ cho đường cầu giao/trả giao bóng đầu tiên thay vì nghĩ đến kết quả thắng thua."
        )
    elif choice == "Tái thiết lập nhịp thở":
        st.info(
            "**Nguyên tắc:** Khi nhịp tim lên trên 180 bpm, việc hít thở sâu giúp giảm căng thẳng thần kinh và giữ độ chính xác cổ tay.\n\n"
            "**Hành động trên sân:** Dành 3–5 giây lau mồ hôi, chỉnh dây vợt và hít sâu trước khi giao cầu hoặc đỡ giao cầu."
        )
    else:
        st.info(
            "**Nguyên tắc:** Ở Match Point, chơi quá an toàn dễ bị đối thủ ép góc và kết liễu.\n\n"
            "**Hành động trên sân:** Chọn 1–2 mảng chiến thuật tủ (như đập dọc biên hoặc bỏ nhỏ sát lưới) và thực hiện dứt khoát khi có cơ hội."
        )

elif page == "📚 Nguồn dữ liệu":
    st.header("📚 Xuất xứ & Ghi chú dữ liệu")
    st.dataframe(pd.DataFrame({
        "Bảng dữ liệu": ["df_toc_do", "df_quang_duong", "df_ky_luc", "df_dien_bien"],
        "Số bản ghi": [len(df_toc_do), len(df_quang_duong), len(df_ky_luc), len(df_dien_bien)],
        "Mô tả": [
            "Tốc độ tham chiếu các loại cú đánh BWF World Tour",
            "Quãng đường di chuyển theo thể thức 2 set / 3 set",
            "Kỷ lục tốc độ đập cầu thực tế và đối chiếu tennis",
            "Dữ liệu 6 giai đoạn trận 3 set dùng cho trực quan & hồi quy"
        ]
    }), use_container_width=True)
    st.caption("Tổng cộng 16 bản ghi khai báo sẵn trong code để phục vụ phân tích minh họa và xây dựng dashboard tương tác.")