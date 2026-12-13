@echo off
REM Compile KitLearn en .exe (a lancer sous Windows avec Python 3.10+ installe)
python -m pip install -r requirements.txt
python -m PyInstaller --noconfirm --windowed --name KitLearn --exclude-module tkinter --exclude-module pkg_resources main.py
echo.
echo Termine : dist\KitLearn\KitLearn.exe
echo Pour distribuer l'application, copiez TOUT le dossier dist\KitLearn.
pause
