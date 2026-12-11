@echo off
chcp 65001 >nul
title CS115 - Chay mo hinh cay tren Kaggle (tu dong)
cd /d "%~dp0"
set PYTHONUTF8=1

echo ============================================================
echo  CS115 - Trees / Forests / Bagging / Boosting tren Kaggle
echo  Cua so nay can DE MO cho den khi xong (co the tat man hinh).
echo  Tat ngang cung khong sao: chay lai file nay se tu tiep tuc.
echo ============================================================

where python >nul 2>nul
if errorlevel 1 (
  echo [LOI] Khong tim thay Python. Cai Python 3.10+ tu python.org ^(tick "Add to PATH"^).
  pause & exit /b 1
)

echo [1/2] Cai thu vien can thiet (lan dau mat 1-2 phut)...
python -m pip install --upgrade --quiet kaggle pandas pyarrow numpy matplotlib openpyxl scikit-learn
if errorlevel 1 (
  echo [LOI] pip install that bai. Kiem tra mang roi chay lai.
  pause & exit /b 1
)

echo [2/2] Bat dau dieu phoi...
python orchestrator.py %*
echo.
echo Ket thuc. Ket qua: modeling\results\  ^|  Nhat ky: modeling\runs\orchestrator.log
pause
