$root = $PSScriptRoot

# 1) Python (FastAPI)
Start-Process powershell -ArgumentList "-NoExit", "-Command", "cd '$root'; .\venv\Scripts\Activate.ps1; uvicorn api:app"
Start-Sleep -Seconds 10

# 2) ASP.NET Core
Start-Process powershell -ArgumentList "-NoExit", "-Command", "cd '$root\web\TidWeb'; dotnet run"
Start-Sleep -Seconds 10

# 3) Tarayıcı
Start-Process "http://localhost:5143"