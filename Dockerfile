# 1. Lightweight Python
FROM python:3.11-slim

# 2. Directory inside container
WORKDIR /app

# 3. Install dependencies

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# 4. Copy the project folders (src and models)
COPY ./src ./src
COPY ./models ./models

# 5. Open the port for the API 
EXPOSE 8000

# 6. Default command to run  test
CMD ["uvicorn", "src.app:app", "--host", "0.0.0.0", "--port", "8000"]