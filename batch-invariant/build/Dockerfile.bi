# Batch-invariant spark-ergo: the reviewed d7f8397 image plus the BI patch series (pure Python plugin files only).
# Build context = the plugin directory at the series' head commit. Every BI flag defaults to off.
ARG BASE=spark-ergo-exl3:d7f8397
FROM ${BASE}
COPY . /opt/spark-ergo/spark_ergo/vllm_plugin/
