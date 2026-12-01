FROM python:3.10.1-buster

## DO NOT EDIT these 3 lines.
RUN mkdir /challenge
COPY ./ /challenge
WORKDIR /challenge

## Install your dependencies here using apt install, etc.

## Include the following line if you have a requirements.txt file.
## Retry pip like the successful Lotus Sleep Analysts plain-tag entries (2353 / slot3).
RUN set -eu; \
    attempt=1; \
    while [ "$attempt" -le 3 ]; do \
        if pip install --disable-pip-version-check -r requirements.txt; then \
            break; \
        fi; \
        if [ "$attempt" -eq 3 ]; then \
            exit 1; \
        fi; \
        attempt=$((attempt + 1)); \
    done; \
    rm -rf /root/.cache/pip
