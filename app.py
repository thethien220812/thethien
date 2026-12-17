import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score
import streamlit as st

st.set_page_config(
    page_title="Chỉ số VĐV Cầu lông Đơn nam",
    page_icon="🏸",
    layout="wide",
)

st.title("🏸 Chỉ số Vận động viên Cầu lông Đơn nam")
st.markdown(
    "Tổng hợp dữ liệu **định lượng** (tốc độ, thể lực, nhịp tim) và **định tính** "
    "(tâm lý thi đấu) tại các giải đấu đỉnh cao."
)
st.divider()

# --- PHẦN 1: TỔNG QUAN CHỈ SỐ ---
st.header("1. Chỉ số nổi bật (BWF World Tour)")
m1, m2, m3, m4 = st.columns(4)
m1.metric("Tốc độ Smash trung bình", "325 km/h", "Nhanh nhất các môn vợt")
m2.metric("Tốc độ Smash đỉnh", "400+ km/h", "Kỷ lục giải đấu")
m3.metric("Quãng đường di chuyển", "6.0 km", "Trung bình trận 3 set")
m4.metric("Nhịp tim thi đấu", "170–190 bpm", "Cường độ cực đại")

st.divider()

# --- PHẦN 2: DỮ LIỆU ĐỊNH LƯỢNG ---
st.header("2. Phân tích Định lượng: Tốc độ & Quãng đường")

df_toc_do = pd.DataFrame({
    "Chỉ số": ["Smash TB (km/h)", "Smash đỉnh (km/h)", "Phông cầu TB (km/h)"],
    "Giá trị": [325, 400, 195],
    "Đơn vị": ["km/h", "km/h", "km/h"],
    "Ghi chú": [
        "Tốc độ trung bình trong các pha tấn công",
        "Cú đập uy lực nhất trong điều kiện thi đấu",
        "Đưa cầu sâu về cuối sân",
    ],
})

df_quang_duong = pd.DataFrame({
    "Hình thức trận đấu": [
        "Trận 2 set (ngắn)",
        "Trận 2 set (căng thẳng)",
        "Trận 3 set (tiêu chuẩn)",
    ],
    "Quãng đường (km)": [3.2, 4.5, 6.0],
    "Thời gian TB (phút)": [35, 50, 75],
})

col1, col2 = st.columns(2)

with col1:
    st.subheader("Biểu đồ cột — Tốc độ các cú đánh (km/h)")
    st.bar_chart(df_toc_do.set_index("Chỉ số")["Giá trị"])
    st.caption("📋 Bảng giá trị tốc độ (đối chiếu với biểu đồ cột)")
    st.dataframe(df_toc_do, width="stretch", hide_index=True)

with col2:
    st.subheader("Biểu đồ cột — Quãng đường di chuyển theo trận (km)")
    st.bar_chart(df_quang_duong.set_index("Hình thức trận đấu")["Quãng đường (km)"])
    st.caption("📋 Bảng giá trị quãng đường & thời gian (đối chiếu với biểu đồ cột)")
    st.dataframe(df_quang_duong, width="stretch", hide_index=True)

st.divider()

# --- PHẦN 2B: KỶ LỤC TỐC ĐỘ THỰC TẾ ---
st.header("2b. Dữ liệu thực tế: Kỷ lục tốc độ đập cầu (km/h)")

df_ky_luc = pd.DataFrame({
    "Mốc ghi nhận": [
        "Satwiksairaj Rankireddy",
        "Tan Boon Heong",
        "Mads Pieler Kolding",
        "Giao bóng Tennis nhanh nhất",
    ],
    "Tốc độ (km/h)": [565, 493, 456, 263],
    "Ghi chú": [
        "Kỷ lục Guinness thế giới (2023)",
        "Kỷ lục ghi nhận tháng 5/2013 tại Nhật Bản",
        "Mốc ghi nhận trong buổi đo kỷ lục đập cầu",
        "Mốc đối chiếu với môn quần vợt",
    ],
})

c_chart, c_table = st.columns([3, 2])
with c_chart:
    st.subheader("Biểu đồ cột — So sánh kỷ lục tốc độ thực tế (km/h)")
    st.bar_chart(df_ky_luc.set_index("Mốc ghi nhận")["Tốc độ (km/h)"])

with c_table:
    st.subheader("Bảng dữ liệu thực tế")
    st.dataframe(df_ky_luc, width="stretch", hide_index=True)

st.divider()

# --- PHẦN 2C: DIỄN BIẾN TRẬN ĐẤU ---
st.header("2c. Diễn biến thể lực & nhịp tim trong trận 3 set")

df_dien_bien = pd.DataFrame({
    "Giai đoạn trận đấu": [
        "Khởi đầu Set 1",
        "Cuối Set 1",
        "Giữa Set 2",
        "Cuối Set 2",
        "Đầu Set 3",
        "Match Point Set 3",
    ],
    "Phút thi đấu": [10, 25, 40, 52, 62, 75],
    "Nhịp tim (bpm)": [152, 174, 168, 182, 177, 190],
    "Quãng đường tích lũy (km)": [0.8, 2.0, 3.1, 4.1, 4.9, 6.0],
    "Cường độ rally (điểm/10)": [6.5, 8.2, 7.4, 9.0, 8.6, 9.6],
})

chon_chi_so = st.multiselect(
    "Chọn chỉ số muốn hiển thị trên biểu đồ đường:",
    ["Nhịp tim (bpm)", "Cường độ rally (điểm/10)"],
    default=["Nhịp tim (bpm)", "Cường độ rally (điểm/10)"],
)

col_line, col_area = st.columns(2)

with col_line:
    st.subheader("Biểu đồ đường — Nhịp tim & cường độ")
    if chon_chi_so:
        st.line_chart(df_dien_bien.set_index("Giai đoạn trận đấu")[chon_chi_so])
    else:
        st.warning("Hãy chọn ít nhất một chỉ số để hiển thị biểu đồ đường.")

with col_area:
    st.subheader("Biểu đồ vùng — Quãng đường tích lũy (km)")
    st.area_chart(
        df_dien_bien.set_index("Giai đoạn trận đấu")[["Quãng đường tích lũy (km)"]]
    )

st.caption(
    "📋 Bảng dữ liệu diễn biến từng giai đoạn (đối chiếu với biểu đồ đường và biểu đồ vùng)"
)
st.dataframe(df_dien_bien, width="stretch", hide_index=True)

st.divider()

# --- PHẦN 2D: BIỂU ĐỒ TUYẾN TÍNH & MÔ HÌNH HỒI QUY TUYẾN TÍNH ---
st.header("2d. Mô hình hồi quy tuyến tính dự đoán quãng đường theo thời gian")

x_train = df_dien_bien[["Phút thi đấu"]].values
y_train = df_dien_bien["Quãng đường tích lũy (km)"].values

model = LinearRegression()
model.fit(x_train, y_train)

y_pred_train = model.predict(x_train)
r2 = r2_score(y_train, y_pred_train)

he_so_goc = float(model.coef_[0])
he_so_chan = float(model.intercept_)

m_lin1, m_lin2, m_lin3 = st.columns(3)
m_lin1.metric("Hệ số góc (km/phút)", f"{he_so_goc:.4f}")
m_lin2.metric("Hệ số chặn (km)", f"{he_so_chan:.3f}")
m_lin3.metric("Độ phù hợp R²", f"{r2:.4f}")

st.markdown("### Phương trình hồi quy tuyến tính")
st.latex(rf"\hat{{y}} = {he_so_goc:.4f}x + {he_so_chan:.3f}")
st.caption(
    "Trong đó: x là thời gian thi đấu (phút), ŷ là quãng đường tích lũy dự đoán (km)."
)

x_line = np.linspace(0, 110, 100).reshape(-1, 1)
y_line = model.predict(x_line)

col_lin_chart, col_lin_sim = st.columns([3, 2])

with col_lin_chart:
    st.subheader("Biểu đồ tuyến tính — Thực tế vs. Đường hồi quy")
    fig, ax = plt.subplots(figsize=(9, 4.5))
    ax.scatter(x_train, y_train, label="Dữ liệu thực tế")
    ax.plot(x_line, y_line, label="Đường hồi quy tuyến tính")
    ax.set_title("Hồi quy tuyến tính: Thời gian thi đấu và quãng đường")
    ax.set_xlabel("Thời gian thi đấu (phút)")
    ax.set_ylabel("Quãng đường tích lũy (km)")
    ax.legend()
    ax.grid(True)
    st.pyplot(fig)
    plt.close(fig)

    df_so_sanh = pd.DataFrame({
        "Phút thi đấu": df_dien_bien["Phút thi đấu"],
        "Thực tế (km)": np.round(y_train, 2),
        "Dự đoán tuyến tính (km)": np.round(y_pred_train, 2),
    })
    st.caption("📋 Bảng đối chiếu giá trị thực tế và dự đoán theo mốc phút")
    st.dataframe(df_so_sanh, width="stretch", hide_index=True)

with col_lin_sim:
    st.subheader("Dự đoán nhanh bằng mô hình tuyến tính")
    phut_nhap = st.slider(
        "Chọn thời gian thi đấu (phút):",
        min_value=5,
        max_value=110,
        value=60,
        step=5,
    )
    quang_duong_du_doan = float(model.predict(np.array([[phut_nhap]]))[0])
    st.metric(
        label=f"Quãng đường dự đoán tại phút {phut_nhap}",
        value=f"{max(0.0, quang_duong_du_doan):.2f} km",
    )
    st.info(
        "Mô hình hồi quy tuyến tính (`LinearRegression`) ước lượng xu hướng tích lũy "
        "quãng đường di chuyển theo thời gian thi đấu."
    )

st.divider()

# --- PHẦN 3: PHÂN TÍCH ĐỊNH TÍNH ---
st.header("3. Phân tích Định tính: Tâm lý khi đối mặt Match Point")

col_left, col_right = st.columns([1, 2])

with col_left:
    khia_canh = st.radio(
        "Chọn yếu tố tâm lý muốn xem phân tích:",
        [
            "Tư duy từng điểm một",
            "Tái thiết lập nhịp thở & nhịp đấu",
            "Chấp nhận rủi ro có tính toán",
        ],
    )

phan_tich = {
    "Tư duy từng điểm một": {
        "tieu_de": "🎯 Tập trung vào hiện tại",
        "noi_dung": (
            "Tập trung toàn bộ vào chất lượng pha cầu hiện tại thay vì lo lắng "
            "về chuỗi điểm cần gỡ."
        ),
        "hanh_dong": (
            "Quan sát kỹ vị trí đứng của đối thủ trước khi giao/trả giao cầu."
        ),
    },
    "Tái thiết lập nhịp thở & nhịp đấu": {
        "tieu_de": "🧘 Kiểm soát nhịp độ trận đấu",
        "noi_dung": (
            "Chủ động xin lau mồ hôi, chỉnh dây vợt để hạ nhịp tim và ngắt nhịp "
            "hưng phấn của đối thủ."
        ),
        "hanh_dong": "Hít sâu 4 giây, thở ra 6 giây giữa hai pha cầu.",
    },
    "Chấp nhận rủi ro có tính toán": {
        "tieu_de": "⚡ Bứt phá tâm lý",
        "noi_dung": (
            "Ở thế không còn gì để mất, tâm lý bớt gò bó giúp các cú đánh trở nên "
            "thanh thoát và táo bạo hơn."
        ),
        "hanh_dong": (
            "Chủ động gài cầu sát lưới hoặc tung cú đập chéo sân bất ngờ."
        ),
    },
}

with col_right:
    muc_chon = phan_tich[khia_canh]
    st.subheader(muc_chon["tieu_de"])
    st.info(muc_chon["noi_dung"])
    st.success(f"**Ứng dụng thực tế:** {muc_chon['hanh_dong']}")

st.divider()

# --- PHẦN 4: NGUỒN DỮ LIỆU & GHI CHÚ PHƯƠNG PHÁP ---
st.header("4. Nguồn dữ liệu & Ghi chú phương pháp")

df_nguon = pd.DataFrame({
    "Hạng mục": [
        "Chỉ số giải đấu & thể lực (Mục 1, 2, 2c)",
        "Kỷ lục tốc độ đập cầu & đối chiếu (Mục 2b)",
        "Mô hình hồi quy tuyến tính (Mục 2d)",
        "Phân tích tâm lý thi đấu (Mục 3)",
    ],
    "Nguồn / Cơ sở dữ liệu": [
        "Tổng hợp từ thống kê thi đấu cầu lông nam BWF World Tour & tài liệu khoa học thể thao cầu lông",
        "Hồ sơ kỷ lục tốc độ đập cầu (Kỷ lục Guinness thế giới 2023 của Satwiksairaj Rankireddy 565 km/h; Yonex/BWF 2013 của Tan Boon Heong 493 km/h) và mốc tốc độ giao bóng quần vợt tham chiếu",
        "Huấn luyện trực tiếp bằng LinearRegression (scikit-learn) trên chuỗi diễn biến trận 3 set (Phút thi đấu → Quãng đường tích lũy)",
        "Tổng hợp nguyên tắc tâm lý thể thao áp dụng cho các tình huống điểm quyết định (Match Point)",
    ],
    "Tính chất dữ liệu": [
        "Số liệu tổng hợp tham chiếu",
        "Mốc kỷ lục thực tế",
        "Mô hình thống kê ước lượng",
        "Nhận định định tính",
    ],
})

st.dataframe(df_nguon, width="stretch", hide_index=True)
st.caption(
    "Lưu ý: Các chuỗi diễn biến theo từng mốc phút và tham số mô phỏng phục vụ "
    "mục đích trực quan hóa, học tập và phân tích xu hướng."
)

st.divider()
st.caption(
    "Dự án phân tích dữ liệu thể thao • Xây dựng bằng Python, Pandas, NumPy, "
    "Matplotlib, Scikit-learn & Streamlit"
)