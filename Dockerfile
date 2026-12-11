FROM python:3.12-slim

# Copy a full JDK 21 from the Temurin image (avoids apt version issues)
COPY --from=eclipse-temurin:21-jdk /opt/java/openjdk /opt/java/openjdk
ENV JAVA_HOME=/opt/java/openjdk
ENV PATH="${JAVA_HOME}/bin:${PATH}"

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Pre-download Fiji + dependencies at build time so they're baked into the image
RUN python -c "import imagej; imagej.init('sc.fiji:fiji', mode='headless')"

COPY . .
RUN mkdir -p outputs

CMD ["sh", "-c", "uvicorn main:app --host 0.0.0.0 --port ${PORT:-8080}"]