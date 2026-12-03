@echo off
title RAGather // Local Multi-Agent RAG Pipeline
cd /d "C:\Users\Tyler\RAGather"
if exist ".venv\Scripts\python.exe" (
    echo Starting RAGather with local .venv...
    ".venv\Scripts\python.exe" -m streamlit run chat.py
) else (
    "C:\Users\Tyler\miniconda3\python.exe" -m streamlit run chat.py
)
pause
