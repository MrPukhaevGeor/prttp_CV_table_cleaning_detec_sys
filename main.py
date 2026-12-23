import cv2
import pandas as pd
import numpy as np
import argparse
import time
import sys
from datetime import timedelta
from pathlib import Path

try:
    from ultralytics import YOLO
    YOLO_AVAILABLE = True
except ImportError:
    YOLO_AVAILABLE = False
    print("[INFO] ultralytics не найден, используем MOG2")

# минимальная площадь контура чтобы не реагировать на мусор (пикс²)
MIN_CONTOUR_AREA = 1500

# сколько кадров подряд нужно видеть одно состояние чтобы зафиксировать его
EMPTY_CONFIRM_FRAMES    = 20  # ~0.7 сек при 30 fps
OCCUPIED_CONFIRM_FRAMES = 8

# цвета в BGR
COLOR_EMPTY    = (0, 200,   0)   # зелёный
COLOR_OCCUPIED = (0,   0, 220)   # красный
COLOR_APPROACH = (0, 165, 255)   # оранжевый

OVERLAY_ALPHA   = 0.18  # прозрачность заливки roi
PERSON_CLASS_ID = 0     # class 0 = person в coco
IOU_THRESHOLD   = 0.15  # достаточно чтобы бокс слегка зашёл в roi


def box_in_roi(box_xyxy, roi_xyxy, threshold=IOU_THRESHOLD):
    """проверяет что бокс человека перекрывает roi на нужный процент"""
    bx1, by1, bx2, by2 = box_xyxy
    rx1, ry1, rx2, ry2 = roi_xyxy

    inter_w = max(0, min(bx2, rx2) - max(bx1, rx1))
    inter_h = max(0, min(by2, ry2) - max(by1, ry1))
    roi_area = max(1, (rx2 - rx1) * (ry2 - ry1))

    return (inter_w * inter_h / roi_area) >= threshold


def draw_roi(frame, roi, state):
    """рисует зону столика и подпись с текущим состоянием"""
    colors = {"empty": COLOR_EMPTY, "occupied": COLOR_OCCUPIED, "approach": COLOR_APPROACH}
    labels = {"empty": "EMPTY",     "occupied": "OCCUPIED",     "approach": "APPROACH"}

    color = colors.get(state, COLOR_EMPTY)
    x, y, w, h = roi

    # полупрозрачная заливка
    overlay = frame.copy()
    cv2.rectangle(overlay, (x, y), (x + w, y + h), color, -1)
    cv2.addWeighted(overlay, OVERLAY_ALPHA, frame, 1 - OVERLAY_ALPHA, 0, frame)

    cv2.rectangle(frame, (x, y), (x + w, y + h), color, 3)

    text_y = y - 10 if y > 30 else y + h + 25
    cv2.putText(frame, f"TABLE: {labels.get(state, state.upper())}",
                (x, text_y), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2, cv2.LINE_AA)


def draw_hud(frame, fps_real, event_count, avg_delay_str, frame_no, total_frames):
    """плашка со статистикой в углу"""
    cv2.rectangle(frame, (0, 0), (360, 110), (20, 20, 20), -1)
    cv2.rectangle(frame, (0, 0), (360, 110), (80, 80, 80), 1)

    lines = [
        f"FPS: {fps_real:.1f}",
        f"Events: {event_count}",
        f"Avg clean delay: {avg_delay_str}",
        f"Frame: {frame_no}/{total_frames}",
    ]
    for i, line in enumerate(lines):
        cv2.putText(frame, line, (10, 22 + i * 22),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (220, 220, 220), 1, cv2.LINE_AA)


def format_seconds(sec):
    if sec is None or np.isnan(sec):
        return "N/A"
    return f"{sec:.1f}s"


class Detector:
    """обёртка над yolo и mog2 — снаружи интерфейс одинаковый"""

    def __init__(self, use_yolo: bool):
        self.use_yolo = use_yolo and YOLO_AVAILABLE
        if self.use_yolo:
            print("[INFO] загружаем yolov8n...")
            self.model = YOLO("yolov8n.pt")  # скачается сама если нет
            print("[INFO] yolo готова")
        else:
            print("[INFO] используем вычитание фона (MOG2)")
            self.bg_sub = cv2.createBackgroundSubtractorMOG2(
                history=300, varThreshold=50, detectShadows=True
            )
            self.kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))

    def person_in_roi(self, frame, roi_xyxy):
        """возвращает (bool, frame) — есть ли человек в зоне"""
        if self.use_yolo:
            return self._yolo_detect(frame, roi_xyxy)
        return self._mog2_detect(frame, roi_xyxy)

    def _yolo_detect(self, frame, roi_xyxy):
        results = self.model(frame, verbose=False, classes=[PERSON_CLASS_ID], conf=0.35, iou=0.5)
        detected = False
        for r in results:
            for box in r.boxes:
                bx1, by1, bx2, by2 = map(int, box.xyxy[0])
                if box_in_roi((bx1, by1, bx2, by2), roi_xyxy):
                    detected = True
                    cv2.rectangle(frame, (bx1, by1), (bx2, by2), (255, 200, 0), 2)
                    cv2.putText(frame, f"person {float(box.conf[0]):.2f}",
                                (bx1, by1 - 6), cv2.FONT_HERSHEY_SIMPLEX,
                                0.55, (255, 200, 0), 1, cv2.LINE_AA)
        return detected, frame

    def _mog2_detect(self, frame, roi_xyxy):
        rx1, ry1, rx2, ry2 = roi_xyxy
        roi_frame = frame[ry1:ry2, rx1:rx2]

        fg_mask = self.bg_sub.apply(roi_frame)
        # убираем тени (127) и мелкий шум
        _, fg_mask = cv2.threshold(fg_mask, 200, 255, cv2.THRESH_BINARY)
        fg_mask = cv2.morphologyEx(fg_mask, cv2.MORPH_OPEN,  self.kernel)
        fg_mask = cv2.morphologyEx(fg_mask, cv2.MORPH_CLOSE, self.kernel)

        contours, _ = cv2.findContours(fg_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        detected = False
        for cnt in contours:
            if cv2.contourArea(cnt) >= MIN_CONTOUR_AREA:
                detected = True
                bx, by, bw, bh = cv2.boundingRect(cnt)
                # координаты контура относительны roi, переводим обратно в кадр
                cv2.rectangle(frame,
                              (rx1 + bx, ry1 + by),
                              (rx1 + bx + bw, ry1 + by + bh),
                              (255, 200, 0), 2)
        return detected, frame


class TableStateTracker:
    """
    конечный автомат для одного столика: empty -> occupied -> empty -> ...

    при переходе occupied->empty запоминаем время, при следующем появлении
    человека считаем задержку — это и есть основная метрика.
    """

    def __init__(self, fps: float):
        self.fps   = max(fps, 1.0)
        self.state = "empty"

        self._empty_counter    = 0
        self._occupied_counter = 0
        self._last_empty_time  = None
        self.events            = []

    def update(self, person_present: bool, frame_no: int) -> str:
        """обновляет автомат, возвращает визуальное состояние для отрисовки"""
        ts = frame_no / self.fps

        if person_present:
            self._occupied_counter += 1
            self._empty_counter = 0

            if self._occupied_counter == OCCUPIED_CONFIRM_FRAMES and self.state == "empty":
                # человек появился достаточно надолго — фиксируем подход
                self._log("approach", ts)
                self._log("occupied", ts)
                self.state = "occupied"
        else:
            self._empty_counter += 1
            self._occupied_counter = 0

            if self._empty_counter == EMPTY_CONFIRM_FRAMES and self.state == "occupied":
                # стол освободился
                self._last_empty_time = ts
                self._log("empty", ts)
                self.state = "empty"

        if self.state == "occupied":
            return "occupied"
        if person_present and self.state == "empty":
            return "approach"
        return "empty"

    def _log(self, event: str, ts: float):
        delay = None
        if event == "approach" and self._last_empty_time is not None:
            delay = ts - self._last_empty_time
        self.events.append({
            "event":               event,
            "timestamp_s":         round(ts, 3),
            "time_str":            str(timedelta(seconds=int(ts))),
            "delay_after_empty_s": round(delay, 3) if delay is not None else None,
        })

    def get_dataframe(self) -> pd.DataFrame:
        return pd.DataFrame(self.events)

    def average_delay(self):
        df = self.get_dataframe()
        if df.empty or "event" not in df.columns:
            return None
        delays = df[df["event"] == "approach"]["delay_after_empty_s"].dropna()
        return float(delays.mean()) if len(delays) else None


def generate_demo_video(path: str, fps: int = 25, duration_s: int = 60):
    """генерирует синтетическое видео для проверки пайплайна без реальной камеры"""
    W, H  = 1280, 720
    out   = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H))
    total = fps * duration_s

    # периоды когда "человек" находится в кадре
    presence = [(50, 180), (300, 420), (550, 650), (800, 950), (1050, 1200)]

    for f in range(total):
        frame = np.full((H, W, 3), 40, dtype=np.uint8)

        # рисуем несколько столов на фоне
        cv2.rectangle(frame, (200, 200), (500, 400), (60, 45, 30), -1)
        cv2.rectangle(frame, (700, 200), (1000, 400), (60, 45, 30), -1)
        cv2.rectangle(frame, (200, 450), (500, 650), (60, 45, 30), -1)

        for s, e in presence:
            if s <= f < e:
                progress = (f - s) / max(e - s, 1)
                px = int(200 + progress * 200)
                py = 250
                # тело и голова
                cv2.rectangle(frame, (px, py), (px + 60, py + 140), (180, 120, 80), -1)
                cv2.ellipse(frame, (px + 30, py - 25), (25, 25), 0, 0, 360, (200, 160, 120), -1)
                break

        cv2.putText(frame, f"DEMO  frame {f}/{total}", (10, H - 15),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (150, 150, 150), 1)
        out.write(frame)

    out.release()
    return W, H, fps


def run(video_path: str, select_roi: bool, use_yolo: bool, output_path: str, demo_mode: bool):

    if demo_mode:
        print("[INFO] демо-режим: генерируем видео...")
        video_path = "demo_input.mp4"
        generate_demo_video(video_path)
        use_yolo   = False
        select_roi = False

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"[ERROR] не удалось открыть видео: {video_path}")
        sys.exit(1)

    W            = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    H            = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    src_fps      = cap.get(cv2.CAP_PROP_FPS) or 25.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    print(f"[INFO] видео: {video_path}  |  {W}x{H}  |  {src_fps:.1f} fps  |  {total_frames} кадров")

    if select_roi:
        print("[INFO] выберите зону столика мышью и нажмите enter или пробел")
        ret, first_frame = cap.read()
        if not ret:
            print("[ERROR] не удалось прочитать первый кадр")
            sys.exit(1)
        roi = cv2.selectROI("выберите столик (enter/пробел — подтвердить)",
                            first_frame, fromCenter=False, showCrosshair=True)
        cv2.destroyAllWindows()
        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
        x, y, w, h = roi
    else:
        # дефолтный roi — для демо подогнан под нарисованный стол,
        # для реального видео лучше указать --roi
        x, y, w, h = (190, 180, 330, 250) if demo_mode else (W // 6, H // 4, W // 3, H // 2)
        print(f"[INFO] roi по умолчанию: x={x}, y={y}, w={w}, h={h}  (для ручного выбора: --roi)")

    if w <= 0 or h <= 0:
        cap.release()
        raise ValueError("ROI must have positive dimensions")

    roi_xyxy = (x, y, x + w, y + h)

    detector = Detector(use_yolo=use_yolo and not demo_mode)
    tracker  = TableStateTracker(fps=src_fps)
    writer   = cv2.VideoWriter(output_path, cv2.VideoWriter_fourcc(*"mp4v"), src_fps, (W, H))

    if not writer.isOpened():
        cap.release()
        raise RuntimeError(f"Could not open video output: {output_path}")

    frame_no            = 0
    fps_counter         = 0
    fps_real            = src_fps
    t_fps_start         = time.time()
    problem_frame_saved = False

    print("[INFO] обработка видео... (нажмите q для остановки)")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        fps_counter += 1
        elapsed = time.time() - t_fps_start
        if elapsed >= 1.0:
            fps_real    = fps_counter / elapsed
            fps_counter = 0
            t_fps_start = time.time()

        person_present, frame = detector.person_in_roi(frame, roi_xyxy)
        event_count_before = len(tracker.events)
        visual_state = tracker.update(person_present, frame_no)

        draw_roi(frame, (x, y, w, h), visual_state)

        avg_d   = tracker.average_delay()
        avg_str = format_seconds(avg_d) if avg_d is not None else "N/A"
        draw_hud(frame, fps_real, len(tracker.events), avg_str, frame_no, total_frames)

        # прогресс-бар снизу
        progress = int(W * frame_no / max(total_frames, 1))
        cv2.rectangle(frame, (0, H - 5), (progress, H), (0, 180, 255), -1)

        # сохраняем один кадр момента когда стол освободился — для отчёта
        if (not problem_frame_saved and visual_state == "empty"
                and len(tracker.events) > event_count_before
                and tracker.events[-1]["event"] == "empty"):
            cv2.imwrite("problem_frame.jpg", frame)
            problem_frame_saved = True
            print("[INFO] сохранён кадр перехода: problem_frame.jpg")

        writer.write(frame)

        try:
            cv2.imshow("table detection", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                print("[INFO] остановлено пользователем")
                break
        except Exception:
            pass  # headless-режим без дисплея

        frame_no += 1

        if total_frames > 0 and frame_no % max(1, total_frames // 20) == 0:
            pct = 100 * frame_no // total_frames
            print(f"  [{pct:3d}%] кадр {frame_no}/{total_frames}  events={len(tracker.events)}  avg_delay={avg_str}")

    cap.release()
    writer.release()
    try:
        cv2.destroyAllWindows()
    except Exception:
        pass

    print(f"\n[INFO] видео сохранено: {output_path}")

    df = tracker.get_dataframe()
    avg_delay = tracker.average_delay()

    print("\n" + "=" * 60)
    if df.empty:
        print("  событий не зафиксировано")
    else:
        print(df.to_string(index=False))
        print()
        print(f"  всего событий: {len(df)}")
        print(f"  подходов: {len(df[df['event'] == 'approach'])}")
        if avg_delay is not None:
            print(f"\n  среднее время между уходом гостя и следующим подходом: {avg_delay:.2f} сек")
        else:
            print("  недостаточно данных для расчёта среднего времени")
    print("=" * 60)

    if not df.empty:
        df.to_csv("events.csv", index=False)
        print("\n[INFO] лог событий: events.csv")

    with open("report.txt", "w", encoding="utf-8") as f:
        f.write("отчёт: система детекции уборки столиков\n")
        f.write("=" * 50 + "\n")
        f.write(f"видео:             {video_path}\n")
        f.write(f"roi столика:       x={x}, y={y}, w={w}, h={h}\n")
        f.write(f"детектор:          {'yolov8n' if (use_yolo and YOLO_AVAILABLE) else 'mog2'}\n")
        f.write(f"кадров обработано: {frame_no}\n")
        f.write(f"всего событий:     {len(df)}\n\n")
        if avg_delay is not None:
            f.write(f"среднее время задержки: {avg_delay:.2f} сек ({avg_delay / 60:.2f} мин)\n\n")
        else:
            f.write("среднее время задержки: данных недостаточно\n\n")
        if not df.empty:
            f.write("лог событий:\n")
            f.write(df.to_string(index=False))

    print("[INFO] отчёт: report.txt")
    return df, avg_delay


def parse_args():
    parser = argparse.ArgumentParser(description="детекция событий уборки столиков по видео")
    parser.add_argument("--video",  default="video1.mp4", help="путь к видеофайлу")
    parser.add_argument("--output", default="output.mp4",  help="путь для сохранения результата")
    parser.add_argument("--roi",  action="store_true", help="ручной выбор зоны столика")
    parser.add_argument("--yolo", action="store_true", help="использовать yolov8n вместо mog2")
    parser.add_argument("--demo", action="store_true", help="сгенерировать синтетическое видео")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()

    video_file = args.video
    demo_mode  = args.demo

    if not demo_mode and not Path(video_file).exists():
        print(f"[WARNING] файл '{video_file}' не найден, запускаем демо-режим")
        demo_mode = True

    run(
        video_path  = video_file,
        select_roi  = args.roi,
        use_yolo    = args.yolo,
        output_path = args.output,
        demo_mode   = demo_mode,
    )
