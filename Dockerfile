FROM python:3.13
WORKDIR /app
RUN mkdir -p prod_output

# install python packages
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# run the dFerritePipeline class to always have java instance downloaded
COPY pipeline.py main.py draft.classifier ./
RUN ls -l  draft.classifier && head -c 100 draft.classifier

RUN python -c "from pipeline import dFerritePipeline; dFerritePipeline('draft.classifier')" 

# start app
CMD exec uvicorn main:app --host 0.0.0.0 --port ${PORT:-8080}