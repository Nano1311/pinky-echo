#!/bin/zsh
# Bật trạm xử lý Pinky Echo (chạy trên máy, chỉ nhận game ở localhost:8801). Đóng cửa sổ này để tắt.
cd "$(dirname "$0")"
exec ~/.pinky-echo/.venv/bin/python station.py
