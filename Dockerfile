FROM python:3.13
WORKDIR /app
RUN mkdir -p prod_output

# install python packages
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# run the dFerritePipeline class to always have java instance downloaded
COPY pipeline.py main.py dferrite_8.classifier ./
RUN ls -l  dferrite_8.classifier && head -c 100 dferrite_8.classifier

RUN python -c "import imagej, scyjava as sj; sj.config.set_java_constraints(fetch=True, vendor='zulu', version='21'); imagej.init('sc.fiji:fiji', mode='headless')"

# RUN python -c "from pipeline import dFerritePipeline; dFerritePipeline('dferrite_8.classifier')" 

# start app
CMD exec uvicorn main:app --host 0.0.0.0 --port ${PORT:-8080}