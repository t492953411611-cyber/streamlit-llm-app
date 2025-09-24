# app.py
# -*- coding: utf-8 -*-

import os
import streamlit as st
from dotenv import load_dotenv

from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser


# ============== 基本設定 ==============
st.set_page_config(page_title="LLMアプリ（Streamlit × LangChain）", page_icon="🤖", layout="centered")

# ① .env を読む（ローカル用）
load_dotenv()

# ② ローカル優先で環境変数から取得。無ければ（＝本番時など）secrets を試す。
api_key = os.getenv("OPENAI_API_KEY")
try:
    if not api_key:
        # ここに来るのは主に Streamlit Cloud（secrets 設定済み）を想定
        api_key = st.secrets["OPENAI_API_KEY"]
except Exception:
    # ローカルで secrets.toml が無い場合などは無視
    pass

# ③ LangChain / OpenAI SDK が参照できるように環境変数へ反映
if api_key:
    os.environ["OPENAI_API_KEY"] = api_key
else:
    st.warning("OPENAI_API_KEY が見つかりません。.env か（本番）Secrets を設定してください。")


# ─────────────────────────────────────────────
# LLM呼び出し関数（要件：「入力テキスト」と「ラジオ選択」を引数に受け取り、回答を返す）
def ask_llm(user_text: str, expert_choice: str) -> str:
    # 専門家ごとのシステムメッセージ
    system_messages = {
        "電気工事アドバイザー（A）": (
            "あなたは電気工事全般のプロです。"
            "安全第一・法令遵守・実務的なコスト感を重視し、"
            "必要なら注意喚起や代替案も具体的に示してください。"
            "専門用語は中学生にもわかる言葉で補足説明を付けてください。"
        ),
        "旅行プランナー（B）": (
            "あなたは旅行計画のプロです。"
            "移動時間や費用感、混雑回避のコツ、雨天時の代替案なども含め、"
            "初めての人にもわかりやすく、手順で提案してください。"
        ),
    }
    system_msg = system_messages.get(expert_choice, "You are a helpful assistant.")

    # LLM本体（コスト重視で 'gpt-4o-mini' を例示）
    llm = ChatOpenAI(model="gpt-4o-mini", temperature=0.2)

    # プロンプト（System + Human）
    prompt = ChatPromptTemplate.from_messages(
        [
            ("system", system_msg),
            ("human", "{user_text}")
        ]
    )

    # LangChainのパイプライン（→ 文字列出力）
    chain = prompt | llm | StrOutputParser()

    # 実行
    return chain.invoke({"user_text": user_text})
# ─────────────────────────────────────────────


# ============== Streamlit UI ==============
st.title("🤖 LLMアプリ（Streamlit × LangChain）")
st.write(
    """
**使い方**
1. 下のラジオで「専門家の役割」を選びます（A: 電気工事アドバイザー / B: 旅行プランナー）。  
2. テキスト欄に質問を入力 → 送信ボタンで回答が表示されます。  
※ 個人情報や機密情報は入力しないでください。
"""
)

# ラジオ（専門家A/B）
expert = st.radio(
    "専門家を選択してください：",
    ["電気工事アドバイザー（A）", "旅行プランナー（B）"],
    horizontal=True
)

# 入力フォーム（1つ）
with st.form(key="main_form"):
    user_text = st.text_area(
        "質問（プロンプト）を入力",
        height=150,
        placeholder="例：倉庫のLED化で注意点は？ / 2泊3日で京都旅行、混雑を避けたい など"
    )
    submitted = st.form_submit_button("送信")

if submitted:
    if not user_text.strip():
        st.warning("入力が空です。質問を入力してください。")
    else:
        with st.spinner("LLMに問い合わせ中…"):
            try:
                answer = ask_llm(user_text, expert)
                st.success("回答")
                st.write(answer)
            except Exception as e:
                st.error("エラーが発生しました。APIキー設定や通信状況を確認してください。")
                st.exception(e)

