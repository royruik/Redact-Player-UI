# Redact Player — Segmented Structure

## Files

| File | Contents |
|------|----------|
| `main_qt.py` | Entry point. `RedactPlayerQt` assembles all mixins. Run this. |
| `feed_state.py` | `FeedState`, `FeedDecodeThread`, ffmpeg auto-download, imports |
| `feed_canvas.py` | `ClickSlider`, `FeedCanvas`, GL shaders, QSS stylesheet |
| `ui_builder.py` | All `_build_*` methods, feed chips, viewport grid, tab panels |
| `playback.py` | Play/pause, `_on_tick`, scrubbing, transport controls |
| `redaction.py` | BBox selection, static/tracker/face redaction |
| `sync_export.py` | Manual sync, crop, ffmpeg export, OCR auto-sync |
| `audio.py` | Audio extraction, QMediaPlayer sync, GCC-PHAT, audio sync/export |
| `helpers.py` | `_safe_open_cap`, timer, format utils, `closeEvent` |


