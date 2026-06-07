import streamlit as st
import pandas as pd
import numpy as np
import os
from src.detector import run_single_pipeline, run_comparison_pipeline
from src.visualizer import (
    plot_price_with_anomalies,
    plot_reconstruction_error,
    plot_training_loss,
    plot_technical_indicators,
    plot_anomaly_summary
)

# Sayfa ayarları
st.set_page_config(
    page_title="Stock Anomaly Detector",
    page_icon="📈",
    layout="wide"
)

st.title("📈 Stock Anomaly Detector")
st.markdown("**LSTM & GRU Autoencoder** ile hisse senedi anomali tespiti")
st.divider()

# Sidebar
with st.sidebar:
    st.header("⚙️ Model Ayarları")
    
    uploaded_file = st.file_uploader("CSV Dosyası Yükle", type=["csv"])
    
    mode = st.radio("Mod Seç", ["Tek Model", "LSTM vs GRU Karşılaştırma"])
    
    if mode == "Tek Model":
        model_type = st.selectbox("Model", ["LSTM", "GRU"])
    
    window_size = st.slider("Window Size", 10, 60, 20, 5)
    hidden_size = st.slider("Hidden Size", 32, 128, 64, 16)
    epochs = st.slider("Epoch Sayısı", 10, 100, 30, 10)
    sensitivity = st.slider("Anomali Hassasiyeti", 1.0, 4.0, 2.0, 0.5,
                            help="Düşük = daha fazla anomali")
    
    run_button = st.button("🚀 Analizi Başlat", use_container_width=True)

# Ana içerik
if run_button:
    if uploaded_file is None:
        st.error("Lütfen bir CSV dosyası yükleyin!")
    else:
        filepath = f"data/{uploaded_file.name}"
        with open(filepath, "wb") as f:
            f.write(uploaded_file.getbuffer())
        
        with st.spinner("🔄 Model eğitiliyor, lütfen bekleyin..."):
            try:
                if mode == "Tek Model":
                    results = run_single_pipeline(
                        filepath=filepath,
                        model_type=model_type,
                        window_size=window_size,
                        hidden_size=hidden_size,
                        epochs=epochs,
                        sensitivity=sensitivity
                    )
                    show_comparison = False
                else:
                    results = run_comparison_pipeline(
                        filepath=filepath,
                        window_size=window_size,
                        hidden_size=hidden_size,
                        epochs=epochs,
                        sensitivity=sensitivity
                    )
                    show_comparison = True
            except Exception as e:
                st.error(f"Hata: {e}")
                st.stop()
        
        st.success("✅ Analiz tamamlandı!")

        # --- TEK MODEL MODU ---
        if not show_comparison:
            col1, col2, col3, col4 = st.columns(4)
            col1.metric("📅 Toplam Gün", f"{len(results['df']):,}")
            col2.metric("🚨 Anomali Sayısı", f"{results['anomaly_mask'].sum()}")
            col3.metric("📊 Anomali Oranı", f"{results['anomaly_mask'].mean()*100:.1f}%")
            col4.metric("⏱️ Eğitim Süresi", f"{results['train_time']:.1f}s")
            
            st.divider()
            
            tab1, tab2, tab3, tab4, tab5 = st.tabs([
                "📈 Fiyat & Anomaliler",
                "📉 Reconstruction Error",
                "📊 Teknik İndikatörler",
                "🏋️ Eğitim",
                "📋 Anomali Listesi"
            ])
            
            with tab1:
                st.subheader("Fiyat Grafiği & Anomali Noktaları")
                fig = plot_price_with_anomalies(
                    results["dates"], results["prices"],
                    results["anomaly_mask"], results["anomaly_dates"],
                    results["anomaly_prices"]
                )
                st.pyplot(fig)
                st.subheader("Aylara Göre Anomali Dağılımı")
                fig2 = plot_anomaly_summary(results["anomaly_dates"], results["anomaly_prices"])
                st.pyplot(fig2)
            
            with tab2:
                fig = plot_reconstruction_error(
                    results["dates"], results["errors"],
                    results["threshold"], results["anomaly_mask"]
                )
                st.pyplot(fig)
            
            with tab3:
                fig = plot_technical_indicators(results["df"])
                st.pyplot(fig)
            
            with tab4:
                fig = plot_training_loss(results["detector"].train_losses)
                st.pyplot(fig)
            
            with tab5:
                anomaly_df = pd.DataFrame({
                    "Tarih": results["anomaly_dates"].strftime("%Y-%m-%d"),
                    "Fiyat ($)": results["anomaly_prices"].round(2),
                    "Reconstruction Error": results["errors"][results["anomaly_mask"]].round(6)
                })
                st.dataframe(anomaly_df, use_container_width=True)
                csv = anomaly_df.to_csv(index=False)
                st.download_button("⬇️ CSV İndir", csv, "anomalies.csv", "text/csv")

        # --- KARŞILAŞTIRMA MODU ---
        else:
            lstm = results["lstm"]
            gru = results["gru"]
            
            # Kazanan banner
            winner = results["winner"]
            st.info(f"🥇 Kazanan Model: **{winner}** (daha düşük MSE)")
            
            # Karşılaştırma metrikleri
            col1, col2, col3 = st.columns(3)
            with col1:
                st.markdown("### LSTM")
                st.metric("Ortalama MSE", f"{results['lstm_mse']:.6f}")
                st.metric("Anomali Sayısı", lstm["anomaly_mask"].sum())
                st.metric("Eğitim Süresi", f"{lstm['train_time']:.1f}s")
            with col2:
                st.markdown("### GRU")
                st.metric("Ortalama MSE", f"{results['gru_mse']:.6f}")
                st.metric("Anomali Sayısı", gru["anomaly_mask"].sum())
                st.metric("Eğitim Süresi", f"{gru['train_time']:.1f}s")
            with col3:
                st.markdown("### Fark")
                mse_diff = abs(results["lstm_mse"] - results["gru_mse"])
                time_diff = abs(lstm["train_time"] - gru["train_time"])
                st.metric("MSE Farkı", f"{mse_diff:.6f}")
                st.metric("Süre Farkı", f"{time_diff:.1f}s")
            
            st.divider()
            
            tab1, tab2, tab3, tab4 = st.tabs([
                "📈 Fiyat & Anomaliler",
                "📉 Reconstruction Error",
                "🏋️ Eğitim Karşılaştırması",
                "📋 Anomali Listeleri"
            ])
            
            with tab1:
                col1, col2 = st.columns(2)
                with col1:
                    st.subheader("LSTM")
                    fig = plot_price_with_anomalies(
                        lstm["dates"], lstm["prices"],
                        lstm["anomaly_mask"], lstm["anomaly_dates"],
                        lstm["anomaly_prices"]
                    )
                    st.pyplot(fig)
                with col2:
                    st.subheader("GRU")
                    fig = plot_price_with_anomalies(
                        gru["dates"], gru["prices"],
                        gru["anomaly_mask"], gru["anomaly_dates"],
                        gru["anomaly_prices"]
                    )
                    st.pyplot(fig)
            
            with tab2:
                col1, col2 = st.columns(2)
                with col1:
                    st.subheader("LSTM")
                    fig = plot_reconstruction_error(
                        lstm["dates"], lstm["errors"],
                        lstm["threshold"], lstm["anomaly_mask"]
                    )
                    st.pyplot(fig)
                with col2:
                    st.subheader("GRU")
                    fig = plot_reconstruction_error(
                        gru["dates"], gru["errors"],
                        gru["threshold"], gru["anomaly_mask"]
                    )
                    st.pyplot(fig)
            
            with tab3:
                col1, col2 = st.columns(2)
                with col1:
                    st.subheader("LSTM Loss")
                    fig = plot_training_loss(lstm["detector"].train_losses)
                    st.pyplot(fig)
                with col2:
                    st.subheader("GRU Loss")
                    fig = plot_training_loss(gru["detector"].train_losses)
                    st.pyplot(fig)
            
            with tab4:
                col1, col2 = st.columns(2)
                with col1:
                    st.subheader("LSTM Anomalileri")
                    lstm_df = pd.DataFrame({
                        "Tarih": lstm["anomaly_dates"].strftime("%Y-%m-%d"),
                        "Fiyat ($)": lstm["anomaly_prices"].round(2)
                    })
                    st.dataframe(lstm_df, use_container_width=True)
                with col2:
                    st.subheader("GRU Anomalileri")
                    gru_df = pd.DataFrame({
                        "Tarih": gru["anomaly_dates"].strftime("%Y-%m-%d"),
                        "Fiyat ($)": gru["anomaly_prices"].round(2)
                    })
                    st.dataframe(gru_df, use_container_width=True)

else:
    st.info("👈 Sol panelden CSV dosyanı yükle ve **Analizi Başlat** butonuna bas!")
    col1, col2, col3 = st.columns(3)
    col1.markdown("""
    ### 🧠 Modeller
    - LSTM Autoencoder
    - GRU Autoencoder
    - Karşılaştırmalı analiz
    """)
    col2.markdown("""
    ### 📊 Özellikler
    - RSI, MACD, Bollinger Bands
    - Volume analizi
    - 14 teknik indikatör
    """)
    col3.markdown("""
    ### 🔍 Tespit
    - Reconstruction error
    - Ayarlanabilir hassasiyet
    - CSV export
    """)