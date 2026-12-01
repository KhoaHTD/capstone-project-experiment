#!/usr/bin/env bash
# Dừng mọi job mô tả / chuỗi Table 4 đang chạy (KHÔNG đụng tới job tải ảnh), rồi cất log cũ.
pkill -f 'job_desc_table[s]'
pkill -f 'job_describe_table[s]'
pkill -f 'job_chai[n]'
sleep 1
pkill -f 'describe_item[s].py'
sleep 5
echo "Còn chạy:"; ps -eo pid,args | grep -E '[j]ob_|[d]escribe_items|[d]ownload_arxiv' | cut -c1-120
L=~/capstone-sciver/logs
ts=$(date +%H%M%S)
[ -f $L/describe_tables.log ] && mv $L/describe_tables.log $L/describe_tables.old_$ts.log
[ -f $L/chain_table4.log ] && mv $L/chain_table4.log $L/chain_table4.old_$ts.log
echo "Lô mô tả bảng đã xong: $(ls ~/capstone-sciver/sciverx/processed/validation/descriptions/chunks | grep -c '^table_[0-9]*.jsonl$')"
