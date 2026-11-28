"""Biến hành vi thanh toán theo từng khách hàng và quy tắc gán nhãn xấu."""
import pandas as pd

DISPUTE_YES = {"yes", "co", "có", "1", "true"}
EINVOICE = {"dien tu", "điện tử", "electronic"}


def customer_features(df, late_col="So_Ngay_Tre_Han", id_col="Ma_Khach_Hang"):
    d = df.copy()
    d["_late"] = d[late_col].astype(float)
    d["_disp"] = d["Tranh_Chap"].astype(str).str.strip().str.lower().isin(DISPUTE_YES) if "Tranh_Chap" in d else False
    d["_einv"] = (d["Hinh_Thuc_Hoa_Don"].astype(str).str.strip().str.lower().isin(EINVOICE)
                  if "Hinh_Thuc_Hoa_Don" in d else False)

    def agg(g):
        total = g["So_Tien_Hoa_Don"].sum() or 1.0
        late = g["_late"]
        return pd.Series({
            "Ngay_Tre_TB": late.mean(),
            "Ngay_Tre_Toi_Da": late.max(),
            "Ty_Le_Tre_Han": (late > 0).mean(),
            "Ty_No_0_15_Ngay": g.loc[late <= 15, "So_Tien_Hoa_Don"].sum() / total * 100,
            "Ty_No_16_30_Ngay": g.loc[(late > 15) & (late <= 30), "So_Tien_Hoa_Don"].sum() / total * 100,
            "Ty_No_Tren_31_Ngay": g.loc[late > 30, "So_Tien_Hoa_Don"].sum() / total * 100,
            "Ty_Le_Tranh_Chap": g["_disp"].mean(),
            "Ty_Le_HD_Dien_Tu": g["_einv"].mean(),
            "Tong_Gia_Tri_HD": g["So_Tien_Hoa_Don"].sum(),
            "Gia_Tri_HD_TB": g["So_Tien_Hoa_Don"].mean(),
            "So_Hoa_Don": len(g),
        })

    return d.groupby(id_col).apply(agg)


def label_bad(f):
    """Khách hàng xấu: trễ tối đa >= 35 ngày, hoặc >= 5% giá trị nợ trễ trên 30 ngày,
    hoặc trễ tối đa >= 20 ngày và >= 60% số hóa đơn bị trễ."""
    hard = (f["Ngay_Tre_Toi_Da"] >= 35) | (f["Ty_No_Tren_31_Ngay"] >= 5)
    soft = (f["Ngay_Tre_Toi_Da"] >= 20) & (f["Ty_Le_Tre_Han"] >= 0.6)
    return (hard | soft).astype(int)
