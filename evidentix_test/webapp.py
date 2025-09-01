import streamlit as st
from src.pipeline import run


st.set_page_config(page_title="Product Extractor", layout="centered")
st.title(" Product Extractor")

url = st.text_input("URL сайта/категории")  
mode = st.selectbox("Режим", ["gpt", "local"])
limit = st.slider("Макс. страниц", 5, 20, 1)
model_dir = st.text_input("Путь к локальной модели (для local)", "models/ner-product")

if st.button("Extract", type="primary") and url:
    with st.spinner("Работаю..."):
        products = run(url, mode=mode, limit=limit, model_dir=model_dir if mode == "local" else None)
    st.success(f"Найдено: {len(products)}")
    for i, p in enumerate(products, 1):
        brand = f" — {p['brand']}" if p.get("brand") else ""
        st.write(f"{i}. **{p['name']}**{brand}")


