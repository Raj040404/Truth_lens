@echo off
echo Starting ProTruth Backend and Frontend...

echo Installing backend dependencies...
cd backend
pip install -r requirements.txt
echo Starting FastAPI...
start cmd /c "python -m uvicorn api.main:app --reload --host 127.0.0.1 --port 8000"
cd ..

echo Installing frontend dependencies...
cd frontend
npm install
echo Starting React...
start cmd /c "npm run dev"
cd ..

echo Servers are launching in separate windows!
echo - Backend: http://127.0.0.1:8000
echo - Frontend: http://localhost:5173
timeout /t 3 >nul
exit
