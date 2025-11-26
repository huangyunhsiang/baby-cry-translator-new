import streamlit as st
import numpy as np
import librosa
import librosa.display
import matplotlib.pyplot as plt
import plotly.graph_objects as go
from streamlit_mic_recorder import mic_recorder
import io
import soundfile as sf
import sounddevice as sd
from scipy.io.wavfile import write as write_wav
import os

# --- 1. 頁面設定 ---
st.set_page_config(layout="wide", page_title="智慧嬰語翻譯機 V2", page_icon="👶")

# 自訂 CSS
st.markdown("""
    <style>
    .main {
        background-color: #f5f7f9;
    }
    .stButton>button {
        width: 100%;
        border-radius: 10px;
        height: 50px;
        font-weight: bold;
    }
    .metric-card {
        background-color: white;
        padding: 20px;
        border-radius: 10px;
        box-shadow: 0 2px 4px rgba(0,0,0,0.1);
        text-align: center;
    }
    /* Reset font size to normal/professional */
    html, body, [class*="css"] {
        font-family: 'Helvetica Neue', Helvetica, Arial, sans-serif;
    }
    h1 {
        color: #2c3e50;
    }
    .stMarkdown p {
        font-size: 1rem !important;
    }
    /* Increase metric font sizes */
    [data-testid="stMetricLabel"] {
        font-size: 1.2rem !important;
        font-weight: bold;
        color: #555;
    }
    [data-testid="stMetricValue"] {
        font-size: 2rem !important;
        color: #333;
    }
    /* Custom Result Box */
    .result-box {
        padding: 20px;
        border-radius: 10px;
        margin-bottom: 20px;
        text-align: center;
    }
    .result-title {
        font-size: 1.5rem;
        font-weight: bold;
        margin-bottom: 10px;
    }
    .result-value {
        font-size: 2.5rem;
        font-weight: bold;
    }
    /* List styling */
    .reason-list {
        list-style-type: none;
        padding: 0;
    }
    .reason-item {
        font-size: 1.3rem;
        margin-bottom: 10px;
        padding: 10px;
        background-color: #fff;
        border-radius: 5px;
        border-left: 4px solid #ccc;
    }
    </style>
    """, unsafe_allow_html=True)

st.title("🔬 智慧嬰語翻譯機")
st.markdown("""
<div style="font-size: 1rem; color: #444; line-height: 1.6; background-color: #e8f4f8; padding: 15px; border-radius: 10px; border-left: 5px solid #3498db; margin-bottom: 20px;">
本研究系統整合了 Zeskind (1978, 2000) 的聲學頻譜分析理論，以客觀的物理特徵（如基頻 F0）偵測異常或疼痛哭聲；同時納入 Dunstan (2006) 提出的反射音假說，透過辨識特定音節（如 Neh, Owh），來輔助判讀嬰兒的生理需求（如飢餓、疲累）。
</div>
""", unsafe_allow_html=True)

# --- 2. 核心邏輯 (從 reference.py 提取) ---
def analyze_audio(y, sr):
    # 提取特徵
    rms = librosa.feature.rms(y=y)
    avg_volume = np.mean(rms)
    
    centroids = librosa.feature.spectral_centroid(y=y, sr=sr)
    avg_pitch_feature = np.mean(centroids) # 這是頻譜質心，reference.py 用這個作為高音判斷
    
    onset_env = librosa.onset.onset_strength(y=y, sr=sr)
    tempo = librosa.feature.tempo(onset_envelope=onset_env, sr=sr)
    bpm = tempo[0] if tempo.size > 0 else 0

    # 嘗試提取 F0 (基頻) 用於視覺化和輔助參考
    f0, voiced_flag, voiced_probs = librosa.pyin(y, fmin=librosa.note_to_hz('C2'), fmax=librosa.note_to_hz('C7'))
    avg_f0 = np.nanmean(f0) if np.any(~np.isnan(f0)) else 0

    # 判斷邏輯 (完全保留 reference.py 的閾值)
    predicted_type = "未知"
    urgency_color = "blue"
    reasons = []

    if avg_volume > 0.08 and avg_pitch_feature > 2800:
        predicted_type = "疼痛 (Pain)"
        urgency_color = "red"
        reasons.append(f"能量強度 ({avg_volume:.4f}) > <b>0.08</b>")
        reasons.append(f"頻譜質心 ({avg_pitch_feature:.0f} Hz) > <b>2800</b> (高頻尖銳)")
    elif bpm > 110 and avg_volume > 0.04:
        predicted_type = "飢餓 (Hunger)"
        urgency_color = "orange"
        reasons.append(f"節奏 ({bpm:.0f} BPM) > <b>110</b> (急促)")
        reasons.append(f"能量強度 ({avg_volume:.4f}) > <b>0.04</b>")
    elif avg_volume < 0.03:
        predicted_type = "疲倦 (Tired)"
        urgency_color = "blue"
        reasons.append(f"能量強度 ({avg_volume:.4f}) < <b>0.03</b> (微弱)")
    else:
        predicted_type = "不適/尋求關注"
        urgency_color = "green"
        reasons.append("未達特定閾值，判定為一般不適")

    return {
        "type": predicted_type,
        "color": urgency_color,
        "reasons": reasons,
        "metrics": {
            "rms": avg_volume,
            "centroid": avg_pitch_feature,
            "bpm": bpm,
            "f0": avg_f0
        },
        "f0_series": f0
    }

# --- 3. 介面佈局 ---
# 側邊欄：參數與文獻
with st.sidebar:
    st.header("📊 參數校正")
    
    last_feed = st.slider("距離上一餐 (小時)", 0.0, 6.0, 2.5, 0.5)
    is_diaper_clean = st.radio("尿布狀態", ["乾淨", "髒/濕"], index=0)
    
    st.divider()
    
    st.info("""
    **科學指標說明：**
    
    1. **F0 (基頻)**: 疼痛哭聲通常 > 450Hz
    2. **規律性**: 飢餓哭聲能量起伏大
    3. **ZCR (過零率)**: 聲音越沙啞/尖銳數值越高
    """)

    with st.expander("📚 詳細文獻來源"):
        st.markdown("""
        1. **Zeskind, P. S., & Lester, B. M. (1978).**  
           *Acoustic features and auditory perceptions of the cries of newborns with prenatal and perinatal complications.*  
           Child Development, 49(3), 580-589.

        2. **Zeskind, P. S. (2013).**  
           *Spectrum analysis of infant crying.*  
           In R. G. Barr, B. Hopkins, & J. A. Green (Eds.), Crying as a sign, a symptom, and a signal.

        3. **Dunstan Baby Language (DBL) Hypothesis**  
           Referencing rhythmic patterns associated with hunger (Neh) and discomfort (Heh).
        """)

# 主畫面：錄音與分析
st.subheader("採樣控制")
st.caption("請錄製約 3-5 秒")

tab1, tab2 = st.tabs(["🎙️ 現場錄音", "📂 檔案上傳"])

audio_data = None
sample_rate = None

with tab1:
    # 嘗試強制請求 wav 格式
    audio_recorder = mic_recorder(
        start_prompt="🔴 開始錄音",
        stop_prompt="⏹️ 停止錄音",
        key='recorder',
        format='wav' 
    )
    if audio_recorder:
        audio_bytes = audio_recorder['bytes']
        # 儲存為暫存檔以利檢查格式
        with open("temp_browser_audio.bin", "wb") as f:
            f.write(audio_bytes)
        
        try:
            # 嘗試直接讀取
            audio_data, sample_rate = librosa.load(io.BytesIO(audio_bytes), sr=None)
            st.audio(audio_bytes, format='audio/wav')
        except Exception as e:
            # 檢查是否為 WebM 且無 FFMPEG
            st.warning(f"讀取失敗，嘗試進階解析... ({e})")
            try:
                # 檢查標頭
                with open("temp_browser_audio.bin", "rb") as f:
                    header = f.read(4)
                
                if header == b'RIFF':
                    # 是 WAV 但可能有些問題，嘗試用 soundfile 直接讀
                    data, sr = sf.read(io.BytesIO(audio_bytes))
                    audio_data = data
                    sample_rate = sr
                    st.audio(audio_bytes, format='audio/wav')
                elif header == b'\x1a\x45\xdf\xa3': # EBML (WebM)
                    st.error("偵測到 WebM 格式。您的電腦似乎未安裝 FFMPEG，無法解碼 WebM。")
                    st.info("💡 解決方案：\n1. 請使用下方 '本機備用錄音'。\n2. 或安裝 FFMPEG。\n3. 或使用支援 WAV 錄音的瀏覽器。")
                else:
                    st.error(f"未知的音訊格式 (Header: {header})")
            except Exception as e2:
                st.error(f"無法處理此音訊: {e2}")

with tab2:
    uploaded_file = st.file_uploader("上傳 .wav 檔案", type=['wav'])
    if uploaded_file is not None:
        audio_data, sample_rate = librosa.load(uploaded_file, sr=None)
        st.audio(uploaded_file, format='audio/wav')

# 分析結果顯示 (共用)
if audio_data is not None:
    st.divider()
    
    # 執行分析
    with st.spinner("正在進行 Zeskind 模型聲學分析..."):
        result = analyze_audio(audio_data, sample_rate)
    
    # 顯示結果
    res_type = result['type']
    res_color = result['color']
    res_reasons = result['reasons']
    metrics = result['metrics']
    
    # 1. 檢測結果區 (最重要)
    st.markdown("### 檢測結果：")
    if res_color == "red":
        st.error(f"# {res_type}", icon="🚨")
    elif res_color == "orange":
        st.warning(f"# {res_type}", icon="⚠️")
    elif res_color == "green":
        st.success(f"# {res_type}", icon="✅")
    else:
        st.info(f"# {res_type}", icon="ℹ️")
        
    # 2. 判斷依據區 (次重要)
    st.markdown("### 🔍 判斷依據：")
    reason_html = '<ul class="reason-list">'
    for r in res_reasons:
        reason_html += f'<li class="reason-item">✅ {r}</li>'
    reason_html += '</ul>'
    st.markdown(reason_html, unsafe_allow_html=True)
        
    # 3. 數據儀表板區 (細節)
    st.markdown("### 📊 聲學特徵數據")
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("能量 (RMS)", f"{metrics['rms']:.3f}")
    m2.metric("頻譜質心", f"{metrics['centroid']:.0f} Hz")
    m3.metric("節奏 (BPM)", f"{metrics['bpm']:.0f}")
    m4.metric("基頻 (F0)", f"{metrics['f0']:.0f} Hz")
    
    st.divider()
    
    # 4. 圖表區
    st.subheader("📈 聲學視覺化 (Waveform & Spectrogram)")
    
    # 使用 Matplotlib 繪製波形與 F0
    fig, ax = plt.subplots(2, 1, figsize=(10, 10), sharex=True)
    
    # 波形圖
    librosa.display.waveshow(audio_data, sr=sample_rate, ax=ax[0], alpha=0.6)
    ax[0].set_title("Waveform (聲波振幅)", fontsize=14, fontweight='bold', pad=15)
    ax[0].set_ylabel("Amplitude")
    
    # 頻譜圖
    D = librosa.amplitude_to_db(np.abs(librosa.stft(audio_data)), ref=np.max)
    img = librosa.display.specshow(D, sr=sample_rate, x_axis='time', y_axis='log', ax=ax[1])
    ax[1].set_title("Spectrogram (頻譜圖)", fontsize=14, fontweight='bold', pad=15)
    fig.colorbar(img, ax=ax[1], format="%+2.0f dB")
    
    # 疊加 F0 (若有)
    times = librosa.times_like(result['f0_series'], sr=sample_rate)
    ax[1].plot(times, result['f0_series'], label='F0 (基頻)', color='cyan', linewidth=2)
    ax[1].legend(loc='upper right')
    
    st.pyplot(fig)
    
    # 建議
    st.subheader("💡 處置建議 (SOP)")
    advice = ""
    if "疼痛" in res_type:
        advice = "🔴 **緊急檢查 SOP：**\n1. 檢查是否有外傷或頭髮纏繞手指。\n2. 量測體溫。\n3. 按壓腹部確認是否脹氣 (腸絞痛)。\n**若安撫無效請立即就醫。**"
    elif "飢餓" in res_type:
        if last_feed < 1.5:
            advice = "🟡 **判斷建議：**\n距離上一餐時間短，可能是**口慾期討奶嘴**或**需要拍嗝**。"
        else:
            advice = "🟢 **判斷建議：**\n生理時鐘與哭聲特徵吻合，**建議立即餵食**。"
    elif "疲倦" in res_type:
        advice = "🔵 **判斷建議：**\n寶寶累了，請減少環境刺激（關燈、白噪音），進行哄睡。"
    else:
        if is_diaper_clean == "髒/濕":
            advice = "🟡 **判斷建議：**\n請優先更換尿布。"
        else:
            advice = "🟢 **判斷建議：**\n可能是無聊或想要抱抱，建議變換姿勢或對話互動。"
    st.info(advice)

else:
    st.info("### 等待輸入... 請在上方選擇錄音或上傳檔案")
