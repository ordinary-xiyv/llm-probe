#!/bin/bash 
python -m llm_probe --config config.yaml -v

echo "运行完成"
cp ./reports/report.html /mnt/d/xiyv_work/tmp
echo "转移完毕"

