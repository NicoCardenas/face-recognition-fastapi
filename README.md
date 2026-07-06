# Face Recognition FastAPI

This is a baseline FastAPI project for face recognition. 

## Setup and Installation

1. **Activate the virtual environment:**
   ```powershell
   .\.venv\Scripts\Activate.ps1
   ```

2. **Install the dependencies:**
   ```powershell
   pip install -r requirements.txt
   ```

## Running the Application

To start the development server with live reloading, run:
```powershell
uvicorn main:app --reload
```

The API will be available at: http://127.0.0.1:8000
You can access the interactive Swagger UI documentation at: http://127.0.0.1:8000/docs