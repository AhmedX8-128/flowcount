FROM python:3.12-slim
WORKDIR /demo
COPY report.py report.html ./
RUN python report.py && mv docs/demo.html docs/index.html && chmod 755 docs && chmod 644 docs/index.html
USER 65534
EXPOSE 8000
CMD ["python", "-m", "http.server", "8000", "--directory", "docs"]
