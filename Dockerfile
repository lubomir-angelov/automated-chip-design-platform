FROM python:3.13-slim

WORKDIR /app
COPY requirements.txt pyproject.toml README.md ./
COPY src ./src
RUN pip install --no-cache-dir -r requirements.txt && pip install --no-cache-dir --no-deps .

ENTRYPOINT ["photonic-eng"]
CMD ["--help"]
