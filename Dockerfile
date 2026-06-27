FROM python:3.12

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

# Give execution permission
RUN chmod +x start.sh
# Expose ports
EXPOSE 7860
EXPOSE 8000

CMD ["./start.sh"]