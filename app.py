import streamlit as st
from ultralytics import YOLO
from PIL import Image
import numpy as np

st.title("ระบบตรวจจับจุดบกพร่องบนพื้นผิวโลหะ")
st.write("อัปโหลดรูปภาพเพื่อตรวจสอบสภาพดี/เสีย")

# 1. โหลดโมเดล (วางไฟล์ best.pt ไว้ที่เดียวกับ app.py)
model = YOLO('best.pt')

# 2. ส่วนอัปโหลดรูปภาพ
uploaded_file = st.file_uploader("เลือกรูปภาพพื้นผิวโลหะ...", type=['jpg', 'jpeg', 'png'])

if uploaded_file is not None:
    # แสดงรูปต้นฉบับ
    image = Image.open(uploaded_file)
    st.image(image, caption='รูปภาพที่อัปโหลด', use_column_width=True)
    st.write("กำลังประมวลผล...")

    # 3. ทำ Prediction
    results = model(image)

    # 4. แสดงผลลัพธ์
    for result in results:
        res_plotted = result.plot() # วาดกรอบสี่เหลี่ยมลงบนภาพ
        st.image(res_plotted, caption='ผลการตรวจจับ', use_column_width=True)
        
        # แสดงสถานะ
        if len(result.boxes) > 0:
            st.error(f"ตรวจพบจุดเสีย! จำนวน: {len(result.boxes)} แห่ง")
        else:
            st.success("สภาพดี: ไม่พบจุดบกพร่อง")