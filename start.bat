@echo off
chcp 65001 >nul
title RAG 知识库问答系统

set PROJECT_DIR=%~dp0
set VENV=%PROJECT_DIR%backend\venv\Scripts

echo ============================================
echo   RAG 知识库问答系统 - 启动中...
echo ============================================

echo [1/2] 启动后端 API (FastAPI)...
start "RAG-Backend" /d "%PROJECT_DIR%backend" cmd /c "%VENV%\activate.bat && set PYTHONPATH=%PROJECT_DIR%backend && uvicorn app.main:app --host 0.0.0.0 --port 8000"

echo [2/2] 启动前端 UI (Streamlit)...
start "RAG-Frontend" /d "%PROJECT_DIR%" cmd /c "%VENV%\activate.bat && streamlit run frontend/app.py"

echo.
echo ============================================
echo   后端 API : http://localhost:8000/docs
echo   前端界面 : http://localhost:8501
echo ============================================
echo.
echo 关闭此窗口不影响服务运行。按任意键退出。
pause >nul
