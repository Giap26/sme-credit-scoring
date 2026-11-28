import json
import sys
from pathlib import Path

import streamlit as st
import pandas as pd
import numpy as np
import joblib
import plotly.express as px
from streamlit_option_menu import option_menu

# ==============================================================================
# 0. CẤU HÌNH TRANG & CUSTOM CSS (UI/UX CHUYÊN NGHIỆP)
# ==============================================================================
st.set_page_config(page_title="Hệ thống Quản trị Rủi ro Tín dụng", layout="wide", page_icon="🏦")

st.markdown("""
<style>
    .block-container { padding-top: 2rem; padding-bottom: 2rem; }
    .module-header {
        background: linear-gradient(135deg, #005b96 0%, #03396c 100%);
        padding: 20px;
        border-radius: 12px;
        color: white;
        margin-bottom: 25px;
        box-shadow: 0 4px 6px rgba(0,0,0,0.1);
    }
    .module-header h2 { color: white; margin: 0; padding-bottom: 5px; font-weight: 700;}
    .module-header p { margin: 0; font-size: 15px; opacity: 0.9; }
    .stButton>button { border-radius: 8px; font-weight: 600; transition: all 0.3s ease; border: 1px solid #e0e0e0; }
    .stButton>button:hover { border-color: #005b96; color: #005b96; box-shadow: 0px 4px 10px rgba(0, 91, 150, 0.1); }
</style>
""", unsafe_allow_html=True)

def display_card(title, value, sub_text, color_code, icon):
    st.markdown(f"""
    <div style="background-color: white; padding: 20px; border-radius: 12px; border-top: 5px solid {color_code}; box-shadow: 0 4px 6px rgba(0, 0, 0, 0.05); margin-bottom: 15px; transition: transform 0.2s ease-in-out;" onmouseover="this.style.transform='translateY(-5px)'" onmouseout="this.style.transform='translateY(0)'">
        <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 10px;">
            <h4 style="margin: 0; color: #6c757d; font-size: 15px; font-weight: 600;">{title}</h4>
            <span style="font-size: 24px; background-color: #f8f9fa; padding: 5px 10px; border-radius: 8px;">{icon}</span>
        </div>
        <h2 style="margin: 0; color: #212529; font-size: 32px; font-weight: 800;">{value}</h2>
        <p style="margin: 8px 0 0 0; color: {color_code}; font-size: 13px; font-weight: 500;">
            <span style="display: inline-block; width: 8px; height: 8px; background-color: {color_code}; border-radius: 50%; margin-right: 5px;"></span>{sub_text}
        </p>
    </div>
    """, unsafe_allow_html=True)

STATUS_COLORS = {'Trong Hạn': '#005b96', 'Trễ Nhẹ (1-15)': '#f39c12', 'Quá Hạn (>15)': '#e74c3c', 'Lỗi DL': '#bdc3c7'}

# ==============================================================================
# Hàm chuẩn hóa dữ liệu chung (Dùng cho cả file Lịch sử và Đang nợ)
# ==============================================================================
# ==============================================================================
# Hàm chuẩn hóa dữ liệu (CHỐNG LỖI ĐỊNH DẠNG NGÀY THÁNG)
# ==============================================================================
def parse_date_custom(x):
    # 1. Bỏ qua các ô rỗng, khoảng trắng hoặc số 0 do gõ nhầm
    if pd.isna(x) or x in [0, '0', '', ' ', 'NaT', 'nan', 'NaN']:
        return pd.NaT
    
    # 2. TRỊ LỖI EXCEL SERIAL DATE (Biến các số như 45000 thành ngày chuẩn)
    if isinstance(x, (int, float)):
        if x > 10000:  # Mốc an toàn (Lớn hơn 10000 tương đương năm 1927 trở đi)
            return pd.to_datetime(x, unit='D', origin='1899-12-30')
        return pd.NaT
        
    # 3. Nếu Pandas đã tự đọc đúng thành dạng Datetime từ trước
    if isinstance(x, pd.Timestamp) or hasattr(x, 'year'):
        return pd.to_datetime(x)
        
    # 4. Nếu là Chuỗi Text (Ưu tiên ép chuẩn Tháng/Ngày/Năm)
    x_str = str(x).strip()
    try:
        return pd.to_datetime(x_str, format='%m/%d/%Y')
    except:
        # Nếu vẫn không được, để Pandas tự đoán (Fallback)
        return pd.to_datetime(x_str, errors='coerce')

def clean_and_prepare_data(df):
    if 'MaKH' in df.columns: df.rename(columns={'MaKH': 'Ma_Khach_Hang'}, inplace=True)
    if 'Da_Tra' in df.columns: df.rename(columns={'Da_Tra': 'So_Tien_Da_Tra'}, inplace=True)
    if 'So_Tien_Da_Tra' not in df.columns: df['So_Tien_Da_Tra'] = 0
    
    # --- ÁP DỤNG HÀM ÉP NGÀY ---
    for col in ['Ngay_Hoa_Don', 'Han_Thanh_Toan', 'Ngay_Tat_Toan']:
        if col in df.columns:
            df[col] = df[col].apply(parse_date_custom)
            
    df = df.dropna(subset=['Ma_Khach_Hang'])
    for col in ['So_Tien_Hoa_Don', 'So_Tien_Da_Tra']:
        df[col] = pd.to_numeric(df[col], errors='coerce').fillna(0)

    df['Con_Lai'] = df['So_Tien_Hoa_Don'] - df['So_Tien_Da_Tra']
    df.loc[df['Con_Lai'] < 0.1, 'Con_Lai'] = 0 
    return df

sys.path.insert(0, str(Path(__file__).parent / "src"))
from features import customer_features  # noqa: E402

MODEL_DIR = Path(__file__).parent / "models"
MODEL_PATH = MODEL_DIR / "scorecard_logistic.pkl"      # huấn luyện trong notebooks/scorecard.ipynb
WOE_CONFIG = json.loads((MODEL_DIR / "woe_config.json").read_text(encoding="utf-8"))

# ==============================================================================
# 1. CORE PIPELINE & MODEL
# ==============================================================================
class CreditScoringPipeline:
    def __init__(self, config=WOE_CONFIG):
        self.features = config["features"]
        self.bins = {c: [-np.inf if e is None and i == 0 else np.inf if e is None else e
                         for i, e in enumerate(b)] for c, b in config["bins"].items()}
        self.woe = config["woe"]

    def calculate_days_late(self, row):
        if pd.notna(row['Ngay_Tat_Toan']): return max(0, (row['Ngay_Tat_Toan'] - row['Han_Thanh_Toan']).days)
        today = pd.Timestamp.now()
        return max(0, (today - row['Han_Thanh_Toan']).days) if today > row['Han_Thanh_Toan'] else 0

    def step_1_etl_clean(self, df_raw):
        df = clean_and_prepare_data(df_raw.copy())
        required_cols = ['Ma_Khach_Hang', 'Han_Thanh_Toan', 'So_Tien_Hoa_Don']
        if not all(col in df.columns for col in required_cols): return None

        df['So_Ngay_Tre_Han_Calc'] = df.apply(self.calculate_days_late, axis=1)

        feats = customer_features(df, late_col='So_Ngay_Tre_Han_Calc')
        pending = df[df['Ngay_Tat_Toan'].isna()]
        feats['Tong_No_Phai_Thu'] = ((pending['So_Tien_Hoa_Don'] - pending['So_Tien_Da_Tra'])
                                     .groupby(pending['Ma_Khach_Hang']).sum().clip(lower=0))
        feats['Tong_No_Phai_Thu'] = feats['Tong_No_Phai_Thu'].fillna(0)
        return feats.reset_index()

    def step_2_woe_transform(self, df_cleaned):
        df_model = pd.DataFrame({'Ma_Khach_Hang': df_cleaned['Ma_Khach_Hang']})
        for col in self.features:
            idx = pd.cut(df_cleaned[col].fillna(0), self.bins[col], labels=False, include_lowest=True)
            df_model[f"{col}_woe"] = [self.woe[col][int(i)] for i in idx]
        return df_model

    def run(self, df_raw):
        df_cleaned = self.step_1_etl_clean(df_raw)
        if df_cleaned is not None: return df_cleaned, self.step_2_woe_transform(df_cleaned)
        return None, None

MODEL_FEATURES = [f"{c}_woe" for c in WOE_CONFIG["features"]]

@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)

def get_risk_rank(prob):
    if prob <= 0.02: return "A", "Rất Thấp", "#2ecc71"
    if prob <= 0.05: return "B", "Thấp", "#3498db"
    if prob <= 0.20: return "C", "Trung Bình", "#f1c40f"
    if prob <= 0.60: return "D", "Cao", "#e67e22"
    return "E", "Rất Cao", "#e74c3c"

# ==============================================================================
# 2. CÁC TRANG CHỨC NĂNG (ĐÃ TÁCH BIỆT LOGIC 2 FILE)
# ==============================================================================

def page_data_management():
    st.markdown("""<div class="module-header" style="background: linear-gradient(135deg, #4b6cb7 0%, #182848 100%);">
        <h2>🗄️ Quản Lý Dữ Liệu Nguồn (Master Data)</h2>
        <p>Phân tách rõ ràng Dữ liệu Lịch sử (cho chấm điểm) và Dữ liệu Đang nợ (cho Dashboard & Thu hồi nợ).</p>
    </div>""", unsafe_allow_html=True)

    tab1, tab2 = st.tabs(["📚 Nạp Dữ Liệu Lịch Sử (Cho Thẩm Định)", "⏳ Nạp Dữ Liệu Đang Nợ (Cho Theo Dõi & Dashboard)"])
    
    # --- TAB 1: FILE LỊCH SỬ ---
    with tab1:
        st.info("File này chứa các giao dịch trong quá khứ (bao gồm đã tất toán). Dùng để mô hình Machine Learning học hỏi hành vi khách hàng.")
        uploaded_hist = st.file_uploader("Kéo thả file LỊCH SỬ (.xlsx)", type=['xlsx'], key='hist_upload')
        if uploaded_hist:
            with st.spinner("Đang xử lý dữ liệu lịch sử..."):
                df_hist = pd.read_excel(uploaded_hist)
                st.session_state['history_data'] = clean_and_prepare_data(df_hist)
                st.success(f"✅ Đã nạp thành công {len(st.session_state['history_data'])} dòng lịch sử!")
        
        if 'history_data' in st.session_state and st.session_state['history_data'] is not None:
            # ĐÃ THÊM STYLE ĐỂ HIỂN THỊ CHUẨN THÁNG/NGÀY/NĂM
            st.dataframe(
                st.session_state['history_data'].head(50).style.format({
                    'Ngay_Hoa_Don': lambda t: t.strftime('%m/%d/%Y') if pd.notnull(t) else "",
                    'Han_Thanh_Toan': lambda t: t.strftime('%m/%d/%Y') if pd.notnull(t) else "",
                    'Ngay_Tat_Toan': lambda t: t.strftime('%m/%d/%Y') if pd.notnull(t) else ""
                }), 
                use_container_width=True
            )
            if st.button("🗑️ Xóa file Lịch sử", key='del_hist'): 
                st.session_state['history_data'] = None
                st.rerun()

    # --- TAB 2: FILE ĐANG NỢ HIỆN TẠI ---
    with tab2:
        st.info("File này CHỈ CHỨA các hóa đơn đang nợ hiện tại. Dùng để hiển thị lên Dashboard, nhắc nợ và đối soát ngân hàng.")
        uploaded_curr = st.file_uploader("Kéo thả file CÔNG NỢ HIỆN TẠI (.xlsx)", type=['xlsx'], key='curr_upload')
        if uploaded_curr:
            with st.spinner("Đang xử lý dữ liệu công nợ hiện tại..."):
                df_curr = pd.read_excel(uploaded_curr)
                st.session_state['current_debt_data'] = clean_and_prepare_data(df_curr)
                st.success(f"✅ Đã nạp thành công {len(st.session_state['current_debt_data'])} hồ sơ đang nợ!")
        
        if 'current_debt_data' in st.session_state and st.session_state['current_debt_data'] is not None:
            # ĐÃ THÊM STYLE ĐỂ HIỂN THỊ CHUẨN THÁNG/NGÀY/NĂM
            st.dataframe(
                st.session_state['current_debt_data'].head(50).style.format({
                    'Ngay_Hoa_Don': lambda t: t.strftime('%m/%d/%Y') if pd.notnull(t) else "",
                    'Han_Thanh_Toan': lambda t: t.strftime('%m/%d/%Y') if pd.notnull(t) else "",
                    'Ngay_Tat_Toan': lambda t: t.strftime('%m/%d/%Y') if pd.notnull(t) else ""
                }), 
                use_container_width=True
            )
            if st.button("🗑️ Xóa file Đang nợ", key='del_curr'): 
                st.session_state['current_debt_data'] = None
                st.rerun()

def page_dashboard_overview():
    st.markdown("""<div class="module-header">
        <h2>📊 Dashboard Tổng Quan & Dự Báo</h2>
        <p>Theo dõi bức tranh toàn cảnh về rủi ro và dòng tiền doanh nghiệp.</p>
    </div>""", unsafe_allow_html=True)

    # ĐIỂM CHÚ Ý: DASHBOARD BÂY GIỜ CHỈ LẤY TỪ current_debt_data
    if 'current_debt_data' not in st.session_state or st.session_state['current_debt_data'] is None:
        st.warning("⚠️ Vui lòng vào phân hệ 'Quản Lý Dữ Liệu' (Tab 2) và nạp file 'Công Nợ Hiện Tại' trước.")
        return

    df_receivable = st.session_state['current_debt_data'].copy()
    
    # Loại bỏ các hóa đơn đã trả hết (nếu lỡ nạp nhầm vào file này)
    df_receivable = df_receivable[df_receivable['Con_Lai'] > 0] 

    today = pd.Timestamp.now().normalize()
    total_debt = df_receivable['Con_Lai'].sum()
    
    def classify_debt(row):
        deadline = row['Han_Thanh_Toan']
        if pd.isna(deadline): return 'Loi_Data'
        delta = (today - deadline).days
        if delta <= 0: return 'Trong_Han'
        if delta <= 15: return 'Tre_Nhe'
        return 'Qua_Han'

    df_receivable['Phan_Loai'] = df_receivable.apply(classify_debt, axis=1)
    late_debt = df_receivable[df_receivable['Phan_Loai'].isin(['Qua_Han', 'Tre_Nhe'])]['Con_Lai'].sum()
    next_7_days = df_receivable[(df_receivable['Han_Thanh_Toan'] >= today) & (df_receivable['Han_Thanh_Toan'] <= today + pd.Timedelta(days=7))]['Con_Lai'].sum()

    c1, c2, c3, c4 = st.columns(4)
    with c1: display_card("Tổng Phải Thu", f"{total_debt:,.0f}", "Dư nợ thực tế", "#005b96", "💳")
    with c2: display_card("Nợ Quá Hạn", f"{late_debt:,.0f}", "Cần ưu tiên thu hồi", "#e74c3c", "🚨")
    with c3: display_card("Dự Thu 7 Ngày", f"{next_7_days:,.0f}", "Dòng tiền ngắn hạn", "#2ecc71", "📈")
    with c4: display_card("Hồ Sơ Đang Nợ", f"{len(df_receivable)}", "Số hóa đơn cần theo dõi", "#f39c12", "📄")

    st.subheader("📅 Dự Báo Dòng Tiền (Cash Flow Forecast)")
    df_future = df_receivable[df_receivable['Han_Thanh_Toan'] >= today].copy()
    if not df_future.empty:
        df_future = df_future.set_index('Han_Thanh_Toan')
        weekly_cash = df_future['Con_Lai'].resample('W-MON').sum().reset_index()
        weekly_cash.rename(columns={'Con_Lai': 'So_Tien'}, inplace=True)
        weekly_cash['Loai_Tien'] = 'Dự Thu Tương Lai'
    else: weekly_cash = pd.DataFrame(columns=['Han_Thanh_Toan', 'So_Tien', 'Loai_Tien'])

    past_amount = df_receivable[df_receivable['Han_Thanh_Toan'] < today]['Con_Lai'].sum()
    if past_amount > 0:
        overdue_row = pd.DataFrame({'Han_Thanh_Toan': [today], 'So_Tien': [past_amount], 'Loai_Tien': ['Nợ Quá Hạn (Thu Ngay)']})
        chart_data = pd.concat([overdue_row, weekly_cash], ignore_index=True)
    else: chart_data = weekly_cash

    if not chart_data.empty:
        fig_cash = px.bar(chart_data, x='Han_Thanh_Toan', y='So_Tien', color='Loai_Tien', text_auto='.2s', color_discrete_map={'Nợ Quá Hạn (Thu Ngay)': '#ff4b4b', 'Dự Thu Tương Lai': '#005b96'})
        fig_cash.update_layout(plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)", margin=dict(t=20, b=20))
        st.plotly_chart(fig_cash, use_container_width=True)

    st.markdown("<br>", unsafe_allow_html=True)
    c_pie, c_bar = st.columns(2)
    with c_pie:
        st.markdown("<h4 style='color: #2c3e50;'>Phân Bổ Trạng Thái Công Nợ</h4>", unsafe_allow_html=True)
        name_map = {'Trong_Han': 'Trong Hạn', 'Tre_Nhe': 'Trễ Nhẹ (1-15)', 'Qua_Han': 'Quá Hạn (>15)', 'Loi_Data': 'Lỗi DL'}
        df_receivable['Ten_Trang_Thai'] = df_receivable['Phan_Loai'].map(name_map)
        status_counts = df_receivable['Ten_Trang_Thai'].value_counts().reset_index()
        status_counts.columns = ['TrangThai', 'SoLuong']
        
        fig_pie = px.pie(status_counts, values='SoLuong', names='TrangThai', hole=0.5, color='TrangThai', color_discrete_map=STATUS_COLORS)
        fig_pie.update_layout(margin=dict(t=20, b=20), paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
        st.plotly_chart(fig_pie, use_container_width=True)
        
    with c_bar:
        st.markdown("<h4 style='color: #2c3e50;'>Top 5 Khách Nợ Lớn Nhất</h4>", unsafe_allow_html=True)
        top_5_ids = df_receivable.groupby('Ma_Khach_Hang')['Con_Lai'].sum().nlargest(5).index.tolist()
        df_top5 = df_receivable[df_receivable['Ma_Khach_Hang'].isin(top_5_ids)]
        top_debt_detail = df_top5.groupby(['Ma_Khach_Hang', 'Ten_Trang_Thai'])['Con_Lai'].sum().reset_index()
        
        fig_bar = px.bar(top_debt_detail, x='Ma_Khach_Hang', y='Con_Lai', color='Ten_Trang_Thai', text_auto='.2s', color_discrete_map=STATUS_COLORS, labels={'Con_Lai': 'Dư Nợ Còn Lại', 'Ma_Khach_Hang': 'Mã KH', 'Ten_Trang_Thai': 'Trạng thái'})
        fig_bar.update_layout(barmode='stack', showlegend=False, margin=dict(t=20, b=20), paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
        fig_bar.update_xaxes(categoryorder='array', categoryarray=top_5_ids)
        st.plotly_chart(fig_bar, use_container_width=True)

def page_credit_scoring_tool():
    st.markdown("""<div class="module-header">
        <h2>📝 Thẩm Định & Đề Xuất Hạn Mức</h2>
        <p>Chạy mô hình học máy để đánh giá rủi ro cấp tín dụng cho hồ sơ mới.</p>
    </div>""", unsafe_allow_html=True)
    
    # ĐIỂM CHÚ Ý: THẨM ĐỊNH LẤY TỪ history_data
    has_history = 'history_data' in st.session_state and st.session_state['history_data'] is not None
    if not has_history:
        st.info("ℹ️ Bạn chưa nạp 'Dữ liệu Lịch sử'. Mô hình sẽ coi đây là khách hàng hoàn toàn mới và cấp hạn mức dè dặt.")

    show_expander = ('scoring_res' not in st.session_state)
    with st.expander("🆕 BƯỚC 1: NẠP HỒ SƠ XIN VAY MỚI (.XLSX)", expanded=show_expander):
        uploaded_new = st.file_uploader("Kéo thả file Vay Mới vào đây", type=['xlsx'], key='new_upload')
        if uploaded_new: st.session_state['scoring_new'] = pd.read_excel(uploaded_new)

        if st.button("🚀 Chạy Thẩm Định Tự Động", use_container_width=True):
            if 'scoring_new' in st.session_state:
                with st.spinner("Đang chấm điểm..."):
                    df_new = st.session_state['scoring_new'].copy()
                    df_history = st.session_state['history_data'].copy() if has_history else pd.DataFrame()
                    
                    df_combined = pd.concat([df_history, df_new], ignore_index=True)
                    pipeline = CreditScoringPipeline()
                    df_clean_all, df_woe_all = pipeline.run(df_combined)
                    
                    if df_clean_all is not None:
                        model = load_model()
                        features = MODEL_FEATURES
                        target_customers = df_new['Ma_Khach_Hang'].unique() if 'MaKH' in df_new.columns else df_new['Ma_Khach_Hang'].unique()
                        
                        df_target_woe = df_woe_all[df_woe_all['Ma_Khach_Hang'].isin(target_customers)]
                        df_target_clean = df_clean_all[df_clean_all['Ma_Khach_Hang'].isin(target_customers)]

                        if not df_target_woe.empty:
                            X_input = df_target_woe[features]
                            try: probs = model.predict_proba(X_input)[:, 1]
                            except: probs = model.predict_proba(X_input.values)[:, 1]

                            results = []
                            limit_multiplier = {'A': 4.0, 'B': 3.0, 'C': 1.5, 'D': 0.5, 'E': 0.0}

                            for i in range(len(probs)):
                                group, desc, _ = get_risk_rank(probs[i])
                                cust_id = df_target_clean.iloc[i]['Ma_Khach_Hang']
                                req_amount = df_new[df_new['Ma_Khach_Hang'] == cust_id]['So_Tien_Hoa_Don'].sum()
                                
                                cust_history = df_history[df_history['Ma_Khach_Hang'] == cust_id] if not df_history.empty else pd.DataFrame()
                                if not cust_history.empty:
                                    avg_bill = cust_history['So_Tien_Hoa_Don'].mean()
                                    if avg_bill < 1000: avg_bill = cust_history['So_Tien_Hoa_Don'].max()
                                else: avg_bill = req_amount * 0.5
                                
                                suggested_limit = avg_bill * limit_multiplier.get(group, 0)
                                if group == 'E': final_verdict = "❌ TỪ CHỐI"
                                elif req_amount <= suggested_limit: final_verdict = "✅ DUYỆT NGAY"
                                else: final_verdict = "⚠️ DUYỆT 1 PHẦN"

                                results.append({'Mã KH': cust_id, 'Xếp Hạng': f"{group} ({desc})", 'TB Lịch Sử': avg_bill, 'Xin Vay': req_amount, 'Hạn Mức Gợi Ý': suggested_limit, 'Quyết Nghị': final_verdict})
                            
                            st.session_state['scoring_res'] = pd.DataFrame(results)
                            st.rerun() 

    if 'scoring_res' in st.session_state:
        st.subheader("📋 Bảng Tư Vấn Cấp Tín Dụng")
        def color_row(row):
            verdict = row['Quyết Nghị']
            if 'TỪ CHỐI' in verdict: return ['background-color: #ffe6e6'] * len(row)
            elif 'DUYỆT NGAY' in verdict: return ['background-color: #e6ffe6'] * len(row)
            else: return ['background-color: #fff4e6'] * len(row)

        st.dataframe(
            st.session_state['scoring_res'].style.apply(color_row, axis=1).format({
                'TB Lịch Sử': '{:,.0f}', 'Xin Vay': '{:,.0f}', 'Hạn Mức Gợi Ý': '{:,.0f}'
            }), use_container_width=True
        )
        if st.button("🗑️ Xóa kết quả và Chạy lại"):
            del st.session_state['scoring_res']
            st.rerun()

def page_receivables_monitoring():
    st.markdown("""<div class="module-header">
        <h2>📋 Theo Dõi & Nhắc Nợ</h2>
        <p>Kiểm soát hóa đơn, tính tuổi nợ và cảnh báo trễ hạn tự động.</p>
    </div>""", unsafe_allow_html=True)
    
    # ĐIỂM CHÚ Ý: THEO DÕI NỢ LẤY TỪ current_debt_data
    if 'current_debt_data' not in st.session_state or st.session_state['current_debt_data'] is None:
        st.warning("⚠️ Vui lòng vào trang 'Quản Lý Dữ Liệu' nạp file 'Công Nợ Hiện Tại' trước.")
        return

    df = st.session_state['current_debt_data'].copy()
    
    # Lọc ra những dòng còn nợ (Con_Lai > 0)
    df_active = df[df['Con_Lai'] > 0].copy()
    
    if df_active.empty:
        st.success("🎉 Xuất sắc! Không có khoản nợ nào cần theo dõi.")
        return

    today = pd.Timestamp.now().normalize()
    def get_status(row):
        deadline = row.get('Han_Thanh_Toan')
        if pd.isna(deadline): return "⚠️ Lỗi Format Ngày"
        delta = (today - deadline).days
        if delta < 0: status_text = f"🟢 Trong hạn (Còn {abs(delta)} ngày)"
        elif delta == 0: status_text = "🟡 Đến hạn hôm nay"
        elif delta <= 15: status_text = f"🟠 Trễ nhẹ ({delta} ngày)"
        else: status_text = f"🔴 TRỄ LỚN ({delta} ngày)"
        if row['So_Tien_Da_Tra'] > 0: return f"{status_text} | 🔹 Đã trả {(row['So_Tien_Da_Tra']/row['So_Tien_Hoa_Don'])*100:.0f}%"
        return status_text

    df_active['Trang_Thai'] = df_active.apply(get_status, axis=1)

    k1, k2, k3 = st.columns(3)
    k1.metric("Tổng Dư Nợ Đang Theo Dõi", f"{df_active['Con_Lai'].sum():,.2f} VNĐ")
    k2.metric("Số Hồ Sơ Còn Nợ", f"{len(df_active)}")
    k3.metric("Nợ Quá Hạn", f"{len(df_active[df_active['Trang_Thai'].str.contains('🔴|🟠')])}")

    st.dataframe(
        df_active[['Ma_Khach_Hang', 'So_Tien_Hoa_Don', 'So_Tien_Da_Tra', 'Con_Lai', 'Han_Thanh_Toan', 'Trang_Thai']]
        .style.format({
            'So_Tien_Hoa_Don': '{:,.2f}', 
            'So_Tien_Da_Tra': '{:,.2f}', 
            'Con_Lai': '{:,.2f}', 
            # ĐỔI THÀNH %m/%d/%Y
            'Han_Thanh_Toan': lambda t: t.strftime('%m/%d/%Y') if pd.notnull(t) else ""
        }), use_container_width=True
    )

def page_update_payment():
    st.markdown("""<div class="module-header" style="background: linear-gradient(135deg, #11998e 0%, #38ef7d 100%);">
        <h2>💰 Cập Nhật Thanh Toán Tự Động</h2>
        <p>Đối soát dòng tiền từ sao kê ngân hàng và cấn trừ tự động vào file Công Nợ Hiện Tại.</p>
    </div>""", unsafe_allow_html=True)

    # ĐIỂM CHÚ Ý: CẬP NHẬT THANH TOÁN LẤY TỪ current_debt_data
    if 'current_debt_data' not in st.session_state or st.session_state['current_debt_data'] is None:
        st.warning("⚠️ Vui lòng vào trang 'Quản Lý Dữ Liệu' nạp file 'Công Nợ Hiện Tại' trước.")
        return

    show_expander = ('pay_updated' not in st.session_state)
    with st.expander("🏦 BƯỚC 1: NẠP FILE SAO KÊ NGÂN HÀNG", expanded=show_expander):
        uploaded_paid = st.file_uploader("Upload Sao Kê Ngân Hàng (.xlsx)", type=['xlsx'], key='up_paid')
        if uploaded_paid: st.session_state['pay_bank'] = pd.read_excel(uploaded_paid)

        if st.button("🔄 Thực hiện Khớp lệnh Tự Động", use_container_width=True):
            if 'pay_bank' in st.session_state:
                with st.spinner("Đang chạy logic đối soát FIFO..."):
                    df_master = st.session_state['current_debt_data'].copy()
                    df_paid = st.session_state['pay_bank'].copy()
                    
                    df_paid.columns = df_paid.columns.str.strip()
                    
                    # 2. Đổi tên cột chuẩn (Lúc này chắc chắn sẽ thành công)
                    df_paid.rename(columns={'MaKH': 'Ma_Khach_Hang', 'Amount': 'So_Tien_Tra', 'Date': 'Ngay_Tra'}, inplace=True)
                    
                    # 3. CHỐT CHẶN: Nếu lỡ file gõ sai hẳn chữ Amount (VD: Ammount), báo lỗi rõ ràng để bạn sửa
                    if 'So_Tien_Tra' not in df_paid.columns:
                        st.error(f"❌ File Excel gõ sai tên cột! Hệ thống đang đọc được các cột này: {list(df_paid.columns)}. Hãy mở file ra sửa lại.")
                        return

                    count_updated = 0
                    for index, row in df_paid.iterrows():
                        mask = (df_master['Ma_Khach_Hang'] == row['Ma_Khach_Hang']) & (df_master['So_Tien_Da_Tra'] < df_master['So_Tien_Hoa_Don'])
                        
                        if mask.any():
                            df_master.loc[mask, 'So_Tien_Da_Tra'] += row['So_Tien_Tra']
                            df_master.loc[mask, 'Con_Lai'] = df_master.loc[mask, 'So_Tien_Hoa_Don'] - df_master.loc[mask, 'So_Tien_Da_Tra']
                            
                            updated_row = df_master.loc[mask].iloc[0]
                            if updated_row['So_Tien_Da_Tra'] >= updated_row['So_Tien_Hoa_Don']:
                                df_master.loc[mask, 'Ngay_Tat_Toan'] = pd.to_datetime(row.get('Ngay_Tra'))
                                df_master.loc[mask, 'Con_Lai'] = 0
                                
                            count_updated += 1
                    
                    # CẬP NHẬT TRỰC TIẾP VÀO BỘ NHỚ "ĐANG NỢ" CỦA HỆ THỐNG
                    st.session_state['current_debt_data'] = df_master
                    st.session_state['pay_updated'] = True
                    st.session_state['pay_count'] = count_updated
                    st.rerun()

    if st.session_state.get('pay_updated', False):
        st.success(f"✅ Khớp lệnh thành công! Đã cập nhật dòng tiền cho {st.session_state.get('pay_count', 0)} giao dịch.")
        st.markdown("### 📊 Bảng Công Nợ Sau Khi Cập Nhật")
        
        df_master = st.session_state['current_debt_data']
        def highlight_tat_toan(row):
            if row['So_Tien_Da_Tra'] >= row['So_Tien_Hoa_Don']: return ['background-color: #d4edda; color: #155724'] * len(row)
            return [''] * len(row)
        
        st.dataframe(df_master.style.apply(highlight_tat_toan, axis=1), use_container_width=True, hide_index=True)
        
        from io import BytesIO
        output = BytesIO()
        with pd.ExcelWriter(output, engine='xlsxwriter') as writer:
            df_master.to_excel(writer, index=False)
        st.download_button("⬇️ Tải File Đang Nợ Mới Nhất", output.getvalue(), "Current_Debt_Updated.xlsx", type="primary")
        
        if st.button("✅ Hoàn thành"):
            del st.session_state['pay_updated']
            st.rerun()

# ==============================================================================
# MAIN BỐ CỤC (KÈM TRẠNG THÁI HIỂN THỊ TRÊN SIDEBAR)
# ==============================================================================
def main():
    with st.sidebar:
        st.markdown("<h2 style='text-align: center; color: #005b96; font-weight: 800;'>FIN-RISK PRO</h2>", unsafe_allow_html=True)
        st.markdown("---")
        menu = option_menu(
            menu_title=None,  
            options=["Quản Lý Dữ Liệu", "Dashboard Tổng Quan", "Thẩm Định Vay Mới", "Theo Dõi & Nhắc Nợ", "Cập Nhật Thanh Toán"],
            icons=["database-fill", "bar-chart-fill", "clipboard2-data", "calendar2-check", "wallet2"],
            menu_icon="cast", default_index=0,
            styles={
                "container": {"padding": "0!important", "background-color": "transparent"},
                "icon": {"color": "#f39c12", "font-size": "18px"},
                "nav-link": {"font-size": "15px", "text-align": "left", "margin":"5px 0px"},
                "nav-link-selected": {"background-color": "#005b96", "color": "white", "font-weight": "bold"},
            }
        )
        st.markdown("---")
        
        # HIỂN THỊ TRẠNG THÁI CỦA 2 FILE RÕ RÀNG
        st.markdown("**TRẠNG THÁI DỮ LIỆU:**")
        if 'history_data' in st.session_state and st.session_state['history_data'] is not None:
            st.success("📚 Lịch sử (Scoring): Đã nạp")
        else:
            st.warning("📚 Lịch sử (Scoring): Trống")
            
        if 'current_debt_data' in st.session_state and st.session_state['current_debt_data'] is not None:
            st.success("⏳ Đang nợ (Dashboard): Đã nạp")
        else:
            st.warning("⏳ Đang nợ (Dashboard): Trống")

    if menu == "Quản Lý Dữ Liệu": page_data_management()
    elif menu == "Dashboard Tổng Quan": page_dashboard_overview()
    elif menu == "Thẩm Định Vay Mới": page_credit_scoring_tool()
    elif menu == "Theo Dõi & Nhắc Nợ": page_receivables_monitoring()
    elif menu == "Cập Nhật Thanh Toán": page_update_payment()

if __name__ == "__main__":
    main()