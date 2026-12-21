# Pinky Echo

Game lồng tiếng cho cảnh phim YouTube, theme hồng, có tiếng Việt và tiếng Anh. Dự án cá nhân, không dùng cho mục đích thương mại.

**Chơi:** https://nano1311.github.io/pinky-echo/

1. Dán link YouTube để tạo cảnh, rồi soạn hoặc nhập kịch bản (.srt / .vtt).
2. Chọn lồng tiếng nhân vật, SFX hoặc cả hai, và chọn vai muốn lồng.
3. Thu từng câu, game chấm điểm khớp nhịp.
4. Công chiếu cả cảnh với giọng của cả nhóm, lưu bản lồng tiếng nếu muốn.

Kịch bản, bản thu và các bản đã lưu chỉ nằm trong trình duyệt của người chơi, không gửi đi đâu.

## Trạm xử lý (tuỳ chọn, chạy trên máy)

`station/` là trợ lý chạy ở `127.0.0.1:8802`: lấy phụ đề có sẵn của video (hoặc để Whisper tự nghe và viết), tách giọng người khỏi nhạc nền & SFX, căn giờ từng chữ, đoán ai nói câu nào. Bật bằng `station/Pinky Echo Station.command` (cần môi trường Python trong `~/.pinky-echo`). Nên dùng Chrome khi chơi từ link trên.

Cảnh mẫu: Tears of Steel (CC-BY 3.0) © Blender Foundation, mango.blender.org
